//! Canonical support-sparse curved term and fixed-point inner solve.
//!
//! A row uses the atoms of its support fully and no others, so its only local parameters are
//! their coordinates, `concat_{k in S_i} t_ik`. This term owns that representation directly and
//! evaluates basis values and analytic jets only for active `(row, atom)` pairs.

use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
use ndarray::{Array1, Array2, ArrayView2};
use rayon::prelude::*;
use std::ops::Range;

use super::*;

#[path = "support_evidence.rs"]
mod evidence;
#[path = "support_exact_arrow.rs"]
mod exact_arrow;
#[path = "support_fixed_point.rs"]
mod fixed_point;
#[path = "support_linearized.rs"]
mod linearized;
#[path = "support_routing.rs"]
mod routing;

pub use fixed_point::{SaeSupportFixedPointReport, SaeSupportNewtonDisplacement};

/// Rows per rayon task in the read-only active-set passes (#2575).
///
/// The unit of work is a row, but the unit of ALLOCATION should not be: each
/// task builds its evaluation scratch once and reuses it across the rows it
/// takes, so the chunk width sets how many rows amortise one scratch. Wide
/// enough that the per-task setup is negligible against the `support_k · M · P`
/// work per row, narrow enough that a 4-core host still gets even load at the
/// smallest shapes the lane admits.
const RECONSTRUCT_ROW_CHUNK: usize = 64;

/// Storage for one `(row, slot)` evaluation: the basis row `Φ(t)`, its jet, the decoded image
/// `Φ·B` and its Jacobian by the coordinates. A caller reuses it from row to row, because
/// allocating these for every evaluation once took an eighth of a fit's time (#2575).
#[derive(Debug, Default, Clone)]
struct ActiveAtomScratch {
    /// `(1, m)` — the evaluator's own buffer shape.
    phi: Array2<f64>,
    /// `(1, m, d)`.
    jet: ndarray::Array3<f64>,
    /// `(P,)`.
    decoded: Array1<f64>,
    /// Coordinate-major decoded jet, `(d, P)`.
    jacobian: Array2<f64>,
}

impl ActiveAtomScratch {
    /// Resize to hold one `(m, d)` atom's evaluation against a `p`-wide
    /// response. A no-op when the shapes already match, which is the common
    /// case: the shapes are a property of the atom, not of the row.
    fn fit(&mut self, m: usize, d: usize, p: usize) {
        if self.phi.dim() != (1, m) {
            self.phi = Array2::zeros((1, m));
        }
        if self.jet.dim() != (1, m, d) {
            self.jet = ndarray::Array3::zeros((1, m, d));
        }
        if self.decoded.len() != p {
            self.decoded = Array1::zeros(p);
        }
        if self.jacobian.dim() != (d, p) {
            self.jacobian = Array2::zeros((d, p));
        }
    }

    /// The basis row as a flat `m`-vector view — every consumer reads it as
    /// `phi[basis]`, and the evaluator writes it as `(1, m)`.
    fn phi_row(&self) -> ndarray::ArrayView1<'_, f64> {
        self.phi.row(0)
    }
}

/// One row's atoms and their coordinates, slot by slot.
type RowSupport = (Vec<u32>, Vec<f64>);

/// One hard-TopK curved model with no dense assignment specialization.
#[derive(Debug, Clone)]
pub struct SaeSupportSparseTerm {
    pub atoms: Vec<SaeManifoldAtom>,
    pub assignment: SaeAssignmentState,
    output_dim: usize,
    /// Inverted support index. Total entries are exactly `N·support_k`.
    atom_rows: Vec<Vec<(usize, usize)>>,
    /// Per-atom period of the ARD coordinate prior, `None` on an axis that does not wrap: the
    /// kind's [`SaeAtomBasisKind::ard_axis_periods`] of the wrap periods, so a quotient atom's
    /// half-turned axis carries its deck-invariant half period (#2933 F25). It follows from the
    /// atom's fixed geometry, and the prior needs it each time a row's coordinates are tried, so
    /// it is worked out once (#2575).
    atom_ard_axis_periods: Vec<Vec<Option<f64>>>,
}

/// One active ARD prior entry `(row, slot, axis)` and the outer log-precision
/// coordinate that prices it (#3433), `None` on a held axis. Every field is
/// already its own `∂/∂log α` by degree-1 homogeneity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct SupportArdPriorEntry {
    pub(crate) coordinate: Option<usize>,
    /// `∂V/∂t` at the entry's coordinate.
    pub(crate) grad: f64,
    /// The Gauss–Newton majorizer curvature the row block carries on its diagonal.
    pub(crate) majorizer: f64,
}

/// The support lane's active ARD prior, keyed by outer log-precision
/// coordinate ([`SaeSupportSparseTerm::support_ard_prior_entries`]).
pub(crate) struct SupportArdPriorEntries {
    pub(crate) coordinates: usize,
    /// `rows[i]` in row `i`'s coordinate-block order.
    pub(crate) rows: Vec<Vec<SupportArdPriorEntry>>,
    /// `Σ V` per coordinate: the explicit `∂ℓ_pen/∂u_c`.
    pub(crate) energy: Array1<f64>,
    /// `∂(ARD log partition total)/∂u_c`.
    pub(crate) log_partition_gradient: Array1<f64>,
    /// Active entries per coordinate: the rank of `c`'s prior quadratic.
    pub(crate) priced: Vec<usize>,
}

impl SupportArdPriorEntries {
    /// `Σ_{a ∈ c} vector[a]·part(a)` for each coordinate `c`, over the row coordinates `a` that it
    /// prices.
    pub(crate) fn contract(
        &self,
        vector: &Array1<f64>,
        part: impl Fn(&SupportArdPriorEntry) -> f64,
    ) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.coordinates);
        for (value, entry) in vector.iter().zip(self.rows.iter().flatten()) {
            if let Some(index) = entry.coordinate {
                out[index] += value * part(entry);
            }
        }
        out
    }
}

impl SaeSupportSparseTerm {
    #[must_use = "term construction error must be handled"]
    pub fn new(
        atoms: Vec<SaeManifoldAtom>,
        assignment: SaeAssignmentState,
    ) -> Result<Self, String> {
        let k_atoms = atoms.len();
        if k_atoms == 0 || assignment.k_atoms() != k_atoms {
            return Err(format!(
                "SaeSupportSparseTerm::new: atom count {k_atoms} != assignment K={}",
                assignment.k_atoms()
            ));
        }
        let output_dim = atoms[0].output_dim();
        if output_dim == 0 {
            return Err(
                "SaeSupportSparseTerm::new: decoder output dimension must be positive".into(),
            );
        }
        for (atom, template) in atoms.iter().enumerate() {
            // The kernels below subscript FOUR quantities per atom: the
            // decoder's basis rows, the decoder's output columns, the reference
            // Gram's width, and the coordinate block's latent width. This door
            // used to validate the last two only, so an atom whose decoder did
            // not span its own basis was ADMITTED and aborted later, inside a
            // rayon worker, as a bare `ndarray: index out of bounds` naming no
            // row and no atom (#2572). The atom states its own contract; check
            // it here, where the two shapes can still be named.
            template
                .validate_shape_contract()
                .map_err(|error| format!("SaeSupportSparseTerm::new: atom {atom}: {error}"))?;
            if template.output_dim() != output_dim {
                return Err(format!(
                    "SaeSupportSparseTerm::new: atom {atom} output dimension {} != {output_dim}",
                    template.output_dim()
                ));
            }
            if template.latent_dim() != assignment.atom_coord_dim(atom) {
                return Err(format!(
                    "SaeSupportSparseTerm::new: atom {atom} latent dim {} != assignment dim {}",
                    template.latent_dim(),
                    assignment.atom_coord_dim(atom)
                ));
            }
            if template.basis_evaluator.is_none() {
                return Err(format!(
                    "SaeSupportSparseTerm::new: atom {atom} has no analytic basis evaluator"
                ));
            }
        }
        let mut atom_rows = vec![Vec::new(); k_atoms];
        for row in 0..assignment.n_obs() {
            let support = assignment.support_indices(row);
            for (slot, &atom) in support.iter().enumerate() {
                atom_rows[atom as usize].push((row, slot));
            }
        }
        let atom_ard_axis_periods = atoms
            .iter()
            .enumerate()
            .map(|(atom, own)| {
                own.basis_kind()
                    .ard_axis_periods(&assignment.atom_axis_periods(atom))
            })
            .collect();
        Ok(Self {
            atoms,
            assignment,
            output_dim,
            atom_rows,
            atom_ard_axis_periods,
        })
    }

    /// Period of one atom's ARD coordinate prior per axis; see the
    /// `atom_ard_axis_periods` field.
    pub(crate) fn atom_ard_axis_periods(&self, atom: usize) -> &[Option<f64>] {
        &self.atom_ard_axis_periods[atom]
    }

    /// Negative log normalizer of the ARD coordinate prior, summed over every
    /// active slot (#2933 F27 S1).
    ///
    /// Per slot this is `Σ_factors log Z_ard(α) − log(sheets)`: the per-row partition
    /// over the coordinate's actual support, its Laplace constant, and the quotient
    /// sheet count, as in the dense criterion's `loss.ard` (#2933 F24, F25, F26). A
    /// TopK coordinate exists only on a row's active support, so an atom pays its
    /// normalizer once per row that selects it. A zero precision is the typed
    /// exemption for an embedded-sphere axis, whose Bingham partition stays finite.
    /// On any other support it leaves no normalizer and is refused.
    pub(crate) fn ard_log_partition_total(
        &self,
        ard_precisions: &[Vec<f64>],
    ) -> Result<f64, String> {
        self.validate_ard(ard_precisions)?;
        let mut total = 0.0_f64;
        for atom in 0..self.k_atoms() {
            let slots = self.atom_rows[atom].len();
            if slots == 0 {
                continue;
            }
            let alpha = Array1::from(ard_precisions[atom].clone());
            let log_alpha = alpha.mapv(f64::ln);
            let supports = self.assignment.atom_prior_supports(atom);
            let partition = SaeManifoldTerm::ard_log_partition(
                &supports,
                self.atom_ard_axis_periods(atom),
                log_alpha.view(),
                alpha.view(),
            )?;
            let per_slot = partition.per_factor.iter().sum::<f64>()
                - self.atoms[atom]
                    .basis_kind()
                    .ard_quotient_log_sheets(self.assignment.atom_coord_dim(atom));
            if !per_slot.is_finite() {
                return Err(format!(
                    "SaeSupportSparseTerm::ard_log_partition_total: atom {atom} has no finite ARD \
                     partition at precisions {:?} on supports {supports:?}",
                    ard_precisions[atom]
                ));
            }
            total += slots as f64 * per_slot;
        }
        Ok(total)
    }

    /// Every active ARD prior entry, keyed by the outer log-precision coordinate
    /// it prices, with the criterion's explicit log-precision derivatives (#3433).
    ///
    /// `coordinate[atom][axis]` names the outer coordinate `u_c = log α_c` that
    /// atom `atom`'s axis `axis` reads, `None` for an axis held at its precision.
    /// Several atom-axes may share one. A held axis's entries stay in the row
    /// blocks, which they curve, and price no coordinate. The prior's
    /// value, gradient and majorizer curvature are each degree-1 homogeneous in `α`
    /// ([`ArdAxisPrior::eval`], [`ArdAxisPrior::psd_majorizer_hess`]), so their
    /// `∂/∂u` is the entry itself, and the entry list carries everything the
    /// log-precision gradient contracts:
    /// - `energy[c] = Σ_{entries of c} V(α, t)`: `∂ℓ_pen/∂u_c` at fixed state, the
    ///   whole envelope-theorem derivative of the penalized objective;
    /// - `log_partition_gradient[c] = Σ_{atom-axes of c} slots·∂log Z/∂log α`: the
    ///   derivative of [`Self::ard_log_partition_total`], whose sheet count is
    ///   precision-free;
    /// - each entry's `grad`: `∂(∇_t ℓ_pen)/∂u_c` on its coordinate, the implicit
    ///   response's right-hand side;
    /// - each entry's `majorizer`: `∂H_tt/∂u_c` on its diagonal.
    ///
    /// `rows[i]` lists row `i`'s entries in the row block's own coordinate order.
    pub(crate) fn support_ard_prior_entries(
        &self,
        ard_precisions: &[Vec<f64>],
        coordinate: &[Vec<Option<usize>>],
        coordinates: usize,
    ) -> Result<SupportArdPriorEntries, String> {
        if ard_precisions.len() != self.k_atoms() || coordinate.len() != self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm::support_ard_prior_entries: {} ARD blocks and {} \
                 coordinate maps for K={}",
                ard_precisions.len(),
                coordinate.len(),
                self.k_atoms()
            ));
        }
        for atom in 0..self.k_atoms() {
            let width = self.assignment.atom_coord_dim(atom);
            if ard_precisions[atom].len() != width
                || coordinate[atom].len() != width
                || ard_precisions[atom]
                    .iter()
                    .any(|value| !(value.is_finite() && *value > 0.0))
                || coordinate[atom].iter().flatten().any(|&index| index >= coordinates)
            {
                return Err(format!(
                    "SaeSupportSparseTerm::support_ard_prior_entries: atom {atom} needs {width} \
                     finite positive precisions and {width} coordinates below {coordinates}; got \
                     {:?} on {:?}",
                    ard_precisions[atom], coordinate[atom]
                ));
            }
        }
        let mut energy = Array1::<f64>::zeros(coordinates);
        let mut priced = vec![0usize; coordinates];
        let mut rows = Vec::with_capacity(self.n_obs());
        for row in 0..self.n_obs() {
            let mut entries = Vec::with_capacity(self.assignment.coords_row(row).len());
            for (slot, &atom) in self.assignment.support_indices(row).iter().enumerate() {
                let atom = atom as usize;
                let periods = self.atom_ard_axis_periods(atom);
                for axis in 0..self.assignment.atom_coord_dim(atom) {
                    let prior = ArdAxisPrior::eval(
                        ard_precisions[atom][axis],
                        self.assignment.coords_for_slot(row, slot)[axis],
                        periods[axis],
                    );
                    let index = coordinate[atom][axis];
                    if let Some(index) = index {
                        energy[index] += prior.value;
                        priced[index] += 1;
                    }
                    entries.push(SupportArdPriorEntry {
                        coordinate: index,
                        grad: prior.grad,
                        majorizer: prior.psd_majorizer_hess(),
                    });
                }
            }
            rows.push(entries);
        }
        let mut log_partition_gradient = Array1::<f64>::zeros(coordinates);
        for atom in 0..self.k_atoms() {
            let slots = self.atom_rows[atom].len();
            if slots == 0 {
                continue;
            }
            let alpha = Array1::from(ard_precisions[atom].clone());
            let log_alpha = alpha.mapv(f64::ln);
            let partition = SaeManifoldTerm::ard_log_partition(
                &self.assignment.atom_prior_supports(atom),
                self.atom_ard_axis_periods(atom),
                log_alpha.view(),
                alpha.view(),
            )?;
            for (axis, index) in coordinate[atom].iter().enumerate() {
                if let Some(index) = *index {
                    log_partition_gradient[index] +=
                        slots as f64 * partition.log_precision_gradient[axis];
                }
            }
        }
        if energy
            .iter()
            .chain(log_partition_gradient.iter())
            .chain(rows.iter().flatten().flat_map(|entry| [&entry.grad, &entry.majorizer]))
            .any(|value| !value.is_finite())
        {
            return Err(
                "SaeSupportSparseTerm::support_ard_prior_entries: non-finite ARD prior entry"
                    .to_string(),
            );
        }
        Ok(SupportArdPriorEntries {
            coordinates,
            rows,
            energy,
            log_partition_gradient,
            priced,
        })
    }

    /// The smallest positive and the largest per-slot Gauss–Newton data curvature
    /// `‖∂f/∂t_a‖²` of every atom-axis, over the rows that select the atom (#3433).
    ///
    /// Native ARD curvature carries unit coefficient before `α`, so at `α` equal to
    /// one of these values the prior matches the data's curvature on that slot's
    /// axis; they are the log-precision coordinate's generalized eigenvalues, as the
    /// dense lane's `observed_ard_curvature_range` reads them. The smallest is `+∞`
    /// where no selecting row carries curvature on the axis.
    pub(crate) fn support_ard_axis_curvature_ranges(
        &self,
    ) -> Result<Vec<Vec<(f64, f64)>>, String> {
        let mut scratch = ActiveAtomScratch::default();
        let mut ranges = Vec::with_capacity(self.k_atoms());
        for atom in 0..self.k_atoms() {
            let width = self.assignment.atom_coord_dim(atom);
            let mut atom_ranges = vec![(f64::INFINITY, 0.0_f64); width];
            for &(row, slot) in &self.atom_rows[atom] {
                let point = self.assignment.coords_for_slot(row, slot);
                self.evaluate(atom, point, &mut scratch)?;
                if scratch.jacobian.nrows() != width {
                    return Err(format!(
                        "support ARD curvature: atom {atom} Jacobian spans {} axes but its \
                         coordinate block has {width}",
                        scratch.jacobian.nrows()
                    ));
                }
                for (axis, range) in atom_ranges.iter_mut().enumerate() {
                    let curvature = scratch
                        .jacobian
                        .row(axis)
                        .iter()
                        .map(|value| value * value)
                        .sum::<f64>();
                    if !curvature.is_finite() {
                        return Err(format!(
                            "support ARD curvature: atom {atom} axis {axis} row {row} has \
                             non-finite data curvature {curvature}"
                        ));
                    }
                    if curvature > 0.0 {
                        range.0 = range.0.min(curvature);
                    }
                    range.1 = range.1.max(curvature);
                }
            }
            ranges.push(atom_ranges);
        }
        Ok(ranges)
    }

    pub fn n_obs(&self) -> usize {
        self.assignment.n_obs()
    }

    /// The smallest decrease of the penalized objective that is a measured descent
    /// rather than two roundings of one number (#2634). `penalized_objective` sums
    /// `n_obs · output_dim` residual cells plus the penalty blocks, so its
    /// resolution is `√cells · EPSILON · |f|`. Installing a state that a smaller
    /// "decrease" bought is motion the loop manufactures and then refuses to
    /// certify.
    fn objective_descent_resolution(&self, objective: f64) -> f64 {
        let cells = (self.n_obs() * self.output_dim()).max(1) as f64;
        cells.sqrt() * f64::EPSILON * objective.abs()
    }

    /// The relative tolerance the support fixed point certifies to, derived from the
    /// objective's arithmetic resolution rather than chosen (#2023, #2469).
    ///
    /// `penalized_objective` sums `n_obs · output_dim` residual cells plus the penalty
    /// blocks, so it is known only to `r·|f|` with `r = √(n_obs · output_dim)·ε` (the
    /// #2634 descent resolution). A stationary point is resolved no finer than `√r`:
    /// near a minimum `f − f* ≈ ½·h·δ²`, so a displacement below `√(2·r·|f|/h)` moves
    /// the objective by less than its resolution, and the curvature-scaled first-order
    /// residual `g/h = δ` carries the same bound. Every limb of the certificate
    /// (objective recurrence, first-order residual, state recurrence) and the coupled
    /// step's linear solve are asked for `√r` and no finer.
    pub fn fixed_point_tolerance(&self) -> f64 {
        let cells = (self.n_obs() * self.output_dim()).max(1) as f64;
        (cells.sqrt() * f64::EPSILON).sqrt()
    }

    pub fn k_atoms(&self) -> usize {
        self.atoms.len()
    }

    pub fn output_dim(&self) -> usize {
        self.output_dim
    }

    /// These atoms with other rows, or the same rows on other supports.
    fn with_supports(&self, rows: Vec<RowSupport>) -> Result<Self, String> {
        Self::on_supports(self.atoms.clone(), self.assignment.support_k(), rows)
    }

    /// The same rows without the atoms none of them uses, and the places the others had.
    pub(crate) fn without_unused_atoms(&self) -> Result<(Self, Vec<usize>), String> {
        let used = (0..self.k_atoms())
            .filter(|&atom| !self.atom_rows[atom].is_empty())
            .collect::<Vec<_>>();
        let mut place = vec![0_u32; self.k_atoms()];
        for (new, &old) in used.iter().enumerate() {
            place[old] = new as u32;
        }
        let rows = (0..self.n_obs())
            .map(|row| {
                let (mut atoms, coordinates) = self.row_support(row);
                for atom in &mut atoms {
                    *atom = place[*atom as usize];
                }
                (atoms, coordinates)
            })
            .collect();
        let atoms = used
            .iter()
            .map(|&atom| self.atoms[atom].clone())
            .collect::<Vec<_>>();
        let support_k = self.assignment.support_k().min(atoms.len());
        Ok((Self::on_supports(atoms, support_k, rows)?, used))
    }

    fn row_support(&self, row: usize) -> RowSupport {
        (
            self.assignment.support_indices(row).to_vec(),
            self.assignment.coords_row(row).to_vec(),
        )
    }

    fn on_supports(
        atoms: Vec<SaeManifoldAtom>,
        support_k: usize,
        rows: Vec<RowSupport>,
    ) -> Result<Self, String> {
        let n_rows = rows.len();
        let (indices, coords) = rows.into_iter().unzip();
        let atom_specs = atoms
            .iter()
            .map(|template| SaeAssignmentAtomSpec {
                latent_dim: template.latent_dim(),
                manifold: template.basis_kind().latent_manifold(template.latent_dim()),
                retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
            })
            .collect();
        let assignment = SaeAssignmentState::from_topk_support_heterogeneous(
            n_rows,
            atoms.len(),
            support_k,
            atom_specs,
            indices,
            coords,
        )?;
        Self::new(atoms, assignment)
    }

    pub(crate) fn beta_layout(&self) -> Result<(Vec<usize>, usize), String> {
        let mut offsets = Vec::with_capacity(self.k_atoms());
        let mut cursor = 0usize;
        for atom in &self.atoms {
            offsets.push(cursor);
            cursor =
                cursor
                    .checked_add(atom.basis_size().checked_mul(self.output_dim).ok_or_else(
                        || "SaeSupportSparseTerm: beta block width overflow".to_string(),
                    )?)
                    .ok_or_else(|| "SaeSupportSparseTerm: beta dimension overflow".to_string())?;
        }
        Ok((offsets, cursor))
    }

    /// `I − ttᵀ` where `atom`'s coordinate is a unit vector `t`, which has one component more
    /// than the manifold has dimensions; `None` on a flat or periodic chart.
    fn slot_tangent(&self, atom: usize, t: &[f64]) -> Option<Array2<f64>> {
        (!self.assignment.atom_retraction_adds_the_step(atom)).then(|| {
            Array2::from_shape_fn((t.len(), t.len()), |(a, b)| {
                f64::from(u8::from(a == b)) - t[a] * t[b]
            })
        })
    }

    /// One active slot's analytic second jet `∂²Φ/∂t∂t` at `coordinates`, shape
    /// `(1, m, d, d)`. On a sphere it is the Riemannian one, `P(∂²Φ)P − (t·∂Φ)P` with
    /// `P = I − ttᵀ`: the second derivative along the great circles the coordinate moves on.
    /// It comes from the atom's dedicated second-jet evaluator, else its basis
    /// evaluator's dynamic hook. `None` when the basis exposes neither. Every consumer of
    /// a slot's exact curvature reads this one seam, so no two of them can disagree about
    /// it.
    fn slot_second_jet(
        &self,
        atom_index: usize,
        coordinates: ArrayView2<'_, f64>,
    ) -> Result<Option<ndarray::Array4<f64>>, String> {
        let atom = &self.atoms[atom_index];
        let second = match atom.basis_second_jet.as_ref() {
            Some(evaluator) => Some(evaluator.second_jet(coordinates)?),
            None => atom
                .basis_evaluator
                .as_ref()
                .and_then(|evaluator| evaluator.second_jet_dyn(coordinates))
                .transpose()?,
        };
        let Some(tangent) = self.slot_tangent(atom_index, &coordinates.row(0).to_vec()) else {
            return Ok(second);
        };
        let Some(mut second) = second else {
            return Ok(None);
        };
        let evaluator = atom.basis_evaluator.as_ref().ok_or_else(|| {
            format!("SaeSupportSparseTerm::slot_second_jet: atom {atom_index} has no evaluator")
        })?;
        let (_, jet) = evaluator.evaluate(coordinates)?;
        let point = coordinates.row(0);
        for (mut block, jet) in second
            .index_axis_mut(ndarray::Axis(0), 0)
            .outer_iter_mut()
            .zip(jet.index_axis(ndarray::Axis(0), 0).outer_iter())
        {
            let along = tangent.dot(&block).dot(&tangent) - &tangent * jet.dot(&point);
            block.assign(&along);
        }
        Ok(Some(second))
    }

    /// Decode one atom's image at caller coordinates: `Φ(t)·B_k`, shape
    /// `(n, P)`. The atom's own evaluator is the single source of truth for
    /// the chart convention — callers never re-derive the basis.
    pub fn decode_atom_at(
        &self,
        atom_idx: usize,
        coords: ArrayView2<'_, f64>,
    ) -> Result<Array2<f64>, String> {
        if atom_idx >= self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm::decode_atom_at: atom {atom_idx} out of range K={}",
                self.k_atoms()
            ));
        }
        let atom = &self.atoms[atom_idx];
        if coords.ncols() != atom.latent_dim() {
            return Err(format!(
                "SaeSupportSparseTerm::decode_atom_at: coords width {} != atom latent dim {}",
                coords.ncols(),
                atom.latent_dim()
            ));
        }
        let evaluator = atom.basis_evaluator.as_ref().ok_or_else(|| {
            format!("SaeSupportSparseTerm::decode_atom_at: atom {atom_idx} has no evaluator")
        })?;
        let (phi, _jet) = evaluator.evaluate(coords)?;
        Ok(phi.dot(atom.decoder_coefficients()))
    }

    fn reconstruct_row_into(
        &self,
        row: usize,
        scratch: &mut ActiveAtomScratch,
        fitted: &mut Array1<f64>,
    ) -> Result<(), String> {
        fitted.fill(0.0);
        for (slot, &atom) in self.assignment.support_indices(row).iter().enumerate() {
            let point = self.assignment.coords_for_slot(row, slot);
            self.evaluate(atom as usize, point, scratch)?;
            *fitted += &scratch.decoded;
        }
        Ok(())
    }

    /// The fit of every row. Rows are independent reads of shared state, so they decode in
    /// parallel, with one scratch per task (#2575).
    pub fn reconstruct(&self) -> Result<Array2<f64>, String> {
        let mut fitted = Array2::<f64>::zeros((self.n_obs(), self.output_dim));
        fitted
            .axis_chunks_iter_mut(ndarray::Axis(0), RECONSTRUCT_ROW_CHUNK)
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk, mut block)| -> Result<(), String> {
                let mut scratch = ActiveAtomScratch::default();
                let mut row_fitted = Array1::<f64>::zeros(self.output_dim);
                for (local, mut row) in block.outer_iter_mut().enumerate() {
                    self.reconstruct_row_into(
                        chunk * RECONSTRUCT_ROW_CHUNK + local,
                        &mut scratch,
                        &mut row_fitted,
                    )?;
                    row.assign(&row_fitted);
                }
                Ok(())
            })?;
        Ok(fitted)
    }

    /// Raw response residual `target - fitted`, deliberately before any
    /// smoothing or coordinate-prior transformation.
    pub(crate) fn raw_residual(&self, target: ArrayView2<'_, f64>) -> Result<Array2<f64>, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::raw_residual: target {:?} != ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        Ok(&target - &self.reconstruct()?)
    }

    /// Multiply every decoder by `factor`: the same term for a target scaled by `factor`.
    pub(crate) fn scale_decoders(&mut self, factor: f64) {
        for atom in &mut self.atoms {
            atom.decoder_coefficients_mut()
                .mapv_inplace(|value| value * factor);
        }
    }

    fn validate_smoothing(&self, lambda_smooth: &[f64]) -> Result<(), String> {
        if lambda_smooth.len() != self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm: smoothing length {} != K={}",
                lambda_smooth.len(),
                self.k_atoms()
            ));
        }
        if lambda_smooth
            .iter()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(
                "SaeSupportSparseTerm: smoothing strengths must be finite and non-negative".into(),
            );
        }
        Ok(())
    }

    fn validate_ard(&self, ard_precisions: &[Vec<f64>]) -> Result<(), String> {
        if ard_precisions.len() != self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm: ARD blocks {} != K={}",
                ard_precisions.len(),
                self.k_atoms()
            ));
        }
        for (atom, values) in ard_precisions.iter().enumerate() {
            // alpha == 0.0 is the typed prior EXEMPTION for an axis whose
            // prior family is constant on its manifold (any axis of an
            // ambient unit vector): the prior evaluates to exact zeros there,
            // and the MacKay update never re-selects an exempt axis. Negative,
            // non-finite, and (to keep the exemption deliberate) subnormal
            // values remain refused.
            if values.len() != self.assignment.atom_coord_dim(atom)
                || values
                    .iter()
                    .any(|value| !value.is_finite() || *value < 0.0)
            {
                return Err(format!(
                    "SaeSupportSparseTerm: atom {atom} ARD must contain {} finite non-negative precisions",
                    self.assignment.atom_coord_dim(atom)
                ));
            }
        }
        Ok(())
    }

    /// Gaussian loss plus the declared final-function seminorm
    /// `0.5 λ_k tr(B_k' S_ref,k B_k)`.
    pub fn penalized_objective(
        &self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<f64, String> {
        self.validate_smoothing(lambda_smooth)?;
        self.validate_ard(ard_precisions)?;
        let residual = self.raw_residual(target)?;
        self.penalized_objective_with_residual(&residual, lambda_smooth, ard_precisions)
    }

    /// [`Self::penalized_objective`] against a caller-supplied residual.
    pub(crate) fn penalized_objective_with_residual(
        &self,
        residual: &Array2<f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<f64, String> {
        self.validate_smoothing(lambda_smooth)?;
        self.validate_ard(ard_precisions)?;
        let mut value = 0.5 * residual.iter().map(|entry| entry * entry).sum::<f64>();
        for (atom, &lambda) in self.atoms.iter().zip(lambda_smooth) {
            let sb = atom.smooth_penalty().dot(atom.decoder_coefficients());
            value += 0.5
                * lambda
                * atom
                    .decoder_coefficients()
                    .iter()
                    .zip(sb.iter())
                    .map(|(left, right)| left * right)
                    .sum::<f64>();
        }
        // The ARD prior is summed over rows on the length-only pairwise tree
        // (#2228): the acceptance gates compare this objective against its own
        // arithmetic resolution, so its bits must not move with the pool width
        // or with rayon's work stealing, which `ParallelIterator::sum` lets them.
        value += gam_linalg::pairwise_reduce::par_pairwise_sum(self.n_obs(), |row| {
            self.row_prior(row, ard_precisions)
        });
        if value.is_finite() {
            Ok(value)
        } else {
            Err("SaeSupportSparseTerm::penalized_objective is non-finite".into())
        }
    }

    /// One atom's decoder data Gram `Σ_i φ_k(t_i) φ_k(t_i)ᵀ` over the rows routed
    /// to it, at the current coordinates. The curvature census and the grouped
    /// LAML ρ domain read this one matrix.
    pub(crate) fn atom_decoder_gram(&self, atom_idx: usize) -> Result<Array2<f64>, String> {
        let m = self.atoms[atom_idx].basis_size();
        let mut gram = Array2::<f64>::zeros((m, m));
        let mut scratch = ActiveAtomScratch::default();
        for &(row, slot) in &self.atom_rows[atom_idx] {
            let point = self.assignment.coords_for_slot(row, slot);
            self.evaluate(atom_idx, point, &mut scratch)?;
            let phi = scratch.phi_row();
            for left in 0..m {
                for right in 0..m {
                    gram[[left, right]] += phi[left] * phi[right];
                }
            }
        }
        Ok(gram)
    }

    /// Evaluate one atom at one point into caller-owned storage: its basis functions and their
    /// derivatives, and its image and the derivatives of that.
    fn evaluate(
        &self,
        atom: usize,
        point: &[f64],
        scratch: &mut ActiveAtomScratch,
    ) -> Result<(), String> {
        let own = &self.atoms[atom];
        let (m, d) = (own.basis_size(), own.latent_dim());
        scratch.fit(m, d, self.output_dim);
        let ActiveAtomScratch {
            phi,
            jet,
            decoded,
            jacobian,
        } = scratch;
        let at = ArrayView2::from_shape((1, d), point)
            .map_err(|error| format!("a point on atom {atom}: {error}"))?;
        let evaluator = own
            .basis_evaluator
            .as_ref()
            .ok_or_else(|| format!("atom {atom} ('{}') has no evaluator", own.name))?;
        evaluator.evaluate_into(phi, jet, at)?;
        if let Some(tangent) = self.slot_tangent(atom, point) {
            let along = jet.index_axis(ndarray::Axis(0), 0).dot(&tangent);
            jet.index_axis_mut(ndarray::Axis(0), 0).assign(&along);
        }
        // Hoist the decoder and accumulate BY ROW. This is the hottest
        // function in the fit -- 40% of profiled samples -- and it runs once per
        // (row, slot). Re-resolving `decoder_coefficients()` inside the inner
        // loop cost `m * P` accessor calls and a bounds-checked 2-D index per
        // element; `scaled_add` over a contiguous decoder row is the same
        // arithmetic as an axpy, with one bounds check per row.
        let decoder = own.decoder_coefficients();
        decoded.fill(0.0);
        for basis in 0..m {
            decoded.scaled_add(phi[[0, basis]], &decoder.row(basis));
        }
        jacobian.fill(0.0);
        for axis in 0..d {
            let mut jacobian_axis = jacobian.row_mut(axis);
            for basis in 0..m {
                jacobian_axis.scaled_add(jet[[0, basis, axis]], &decoder.row(basis));
            }
        }
        Ok(())
    }

    /// The prior energy of a point on an atom.
    fn point_prior(&self, atom: usize, point: &[f64], ard_precisions: &[Vec<f64>]) -> f64 {
        point
            .iter()
            .zip(&ard_precisions[atom])
            .zip(self.atom_ard_axis_periods(atom))
            .map(|((&coordinate, &precision), &period)| {
                ArdAxisPrior::eval(precision, coordinate, period).value
            })
            .sum()
    }

    /// The prior energy of one row's coordinates.
    fn row_prior(&self, row: usize, ard_precisions: &[Vec<f64>]) -> f64 {
        let support = self.assignment.support_indices(row);
        (0..support.len())
            .map(|slot| {
                let point = self.assignment.coords_for_slot(row, slot);
                self.point_prior(support[slot] as usize, point, ard_precisions)
            })
            .sum()
    }

    /// Each row's own part of the penalized objective: what it leaves unexplained, and its
    /// coordinates' prior.
    fn row_objectives(&self, residual: &Array2<f64>, ard_precisions: &[Vec<f64>]) -> Vec<f64> {
        residual
            .outer_iter()
            .into_par_iter()
            .enumerate()
            .map(|(row, left)| 0.5 * left.dot(&left) + self.row_prior(row, ard_precisions))
            .collect()
    }
}

#[cfg(test)]
#[path = "support_term_tests.rs"]
mod tests;
