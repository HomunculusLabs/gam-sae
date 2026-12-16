//! Canonical support-sparse curved term and fixed-point inner solve.
//!
//! A row uses the atoms of its support fully and no others, so its only local parameters are
//! their coordinates, `concat_{k in S_i} t_ik`. This term owns that representation directly and
//! evaluates basis values and analytic jets only for active `(row, atom)` pairs.

use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
use gam_math::sparse_grid::CompensatedSum;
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

/// Reusable storage for ONE active `(row, slot)` evaluation (#2575).
///
/// Every read-only pass over the active set — reconstruct, the raw KKT
/// reductions, the penalized objective, the decoder sweep's normal equations,
/// the linearization — needs the same four arrays for each `(row, slot)` pair:
/// the basis row `Φ(t)`, its jet, the decoded image `Φ·B`, and the coordinate
/// Jacobian `∂(Φ·B)/∂t`. The producer used to ALLOCATE all four (plus a coords
/// array and a `dot` result) on every call, and it is called `n·support_k` times
/// per sweep — 358,544 times per sweep at the #2502 flagship shape, which is
/// where the profiled 12.4% of self time in `malloc`/`free`/`memmove` went.
///
/// Held by the caller and reused across rows (per rayon worker, via
/// `map_init`), it is sized once for the first `(m, d, p)` it sees and only
/// resized when a later atom needs a different shape — so a homogeneous atom
/// portfolio allocates once per worker per sweep instead of once per pair.
/// Rows per task in the decoder sweep's row reduction. Sized so a chunk carries
/// enough work to cover task overhead while leaving many chunks per atom; the
/// value affects scheduling only, never the result, since the reduction it
/// splits is a plain sum.
const DECODER_ROW_CHUNK: usize = 512;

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

/// Reusable storage for ONE row's coordinate solve (#2575).
///
/// Held per rayon worker and reused across every row that worker takes. The
/// row solve's working set is a function of the row's SUPPORT SHAPE — the
/// number of active slots, each slot's `(m, d)`, the compact coordinate width
/// `q` — and on this lane those are the same for almost every row (one support
/// width, one atom portfolio), so [`Self::fit`] resizes on the first row and is
/// a no-op thereafter.
#[derive(Debug, Default, Clone)]
struct RowSolveScratch {
    /// Per-slot offsets into the row's compact coordinate block.
    offsets: Vec<Range<usize>>,
    /// The row's support, in slot order.
    support: Vec<u32>,
    /// Per-slot `(basis width, latent dim)`.
    dims: Vec<(usize, usize)>,
    /// Per-slot evaluation at the CURRENT coordinates.
    current: Vec<ActiveAtomScratch>,
    /// Per-slot evaluation at the line search's trial coordinates.
    trial: Vec<ActiveAtomScratch>,
    fitted: Array1<f64>,
    /// `(q, P)` coordinate-major row Jacobian.
    jacobian: Array2<f64>,
    trial_fitted: Array1<f64>,
    trial_residual: Array1<f64>,
    trial_delta: Vec<f64>,
    fitted_delta: Vec<CompensatedSum>,
    old_coords: Vec<f64>,
}

impl RowSolveScratch {
    fn fit(&mut self, term: &SaeSupportSparseTerm, row: usize, q: usize, p: usize) {
        term.slot_offsets_into(row, &mut self.offsets);
        self.support.clear();
        self.support
            .extend_from_slice(term.assignment.support_indices(row));
        self.dims.clear();
        self.dims.extend(self.support.iter().map(|&atom| {
            let atom = atom as usize;
            (term.atoms[atom].basis_size(), term.atoms[atom].latent_dim())
        }));
        let slots = self.dims.len();
        self.current.resize_with(slots, ActiveAtomScratch::default);
        self.trial.resize_with(slots, ActiveAtomScratch::default);
        for (slot, &(m, d)) in self.dims.iter().enumerate() {
            self.current[slot].fit(m, d, p);
            self.trial[slot].fit(m, d, p);
        }
        if self.fitted.len() != p {
            self.fitted = Array1::zeros(p);
            self.trial_fitted = Array1::zeros(p);
            self.trial_residual = Array1::zeros(p);
            self.fitted_delta = vec![CompensatedSum::default(); p];
        }
        if self.jacobian.dim() != (q, p) {
            self.jacobian = Array2::zeros((q, p));
        }
        self.trial_delta.clear();
        self.trial_delta.resize(q, 0.0);
        self.old_coords.clear();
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
    /// Per-atom axis periodicity, resolved ONCE at construction (#2575).
    ///
    /// `SaeAssignmentState::atom_axis_periods` builds a fresh `Vec` on every
    /// call, and the ARD prior needs it at every `(row, slot, axis)` — including
    /// inside the coordinate line search, so up to 25 times per row per sweep.
    /// It is a property of the atom's declared manifold and retraction, both of
    /// which are fixed when the assignment state is built and are never
    /// mutated after, so resolving it per call was re-deriving a constant.
    atom_axis_periods: Vec<Vec<Option<f64>>>,
    /// Per-atom period of the ARD coordinate prior, resolved alongside
    /// `atom_axis_periods` from the same fixed geometry: the kind's
    /// [`SaeAtomBasisKind::ard_axis_periods`] of the wrap periods, so a quotient
    /// atom's half-turned axis carries its deck-invariant half period
    /// (#2933 F25). Every prior consumer reads this cache; `atom_axis_periods`
    /// stays the chart's wrap period.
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

/// Whether a harmonic roughness Gram on `[1, sin ω₁t, cos ω₁t, …]` commutes exactly with
/// every rotation of the harmonic pairs (#3258): diagonal, with bitwise equal entries on
/// each sine–cosine pair (row `2h − 1` with row `2h`), so `T·S·Tᵀ = S` for every such
/// rotation `T` without rounding.
fn support_penalty_commutes_with_harmonic_rotations(penalty: &Array2<f64>, basis_size: usize) -> bool {
    let partner = |index: usize| if index % 2 == 1 { index + 1 } else { index - 1 };
    basis_size % 2 == 1
        && penalty.dim() == (basis_size, basis_size)
        && (0..basis_size).all(|i| {
            (0..basis_size).all(|j| i == j || penalty[[i, j]] == 0.0)
                && (i == 0 || penalty[[i, i]].to_bits() == penalty[[partner(i), partner(i)]].to_bits())
        })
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
        let atom_axis_periods: Vec<Vec<Option<f64>>> = (0..k_atoms)
            .map(|atom| assignment.atom_axis_periods(atom))
            .collect();
        let atom_ard_axis_periods = atom_axis_periods
            .iter()
            .enumerate()
            .map(|(atom, periods)| atoms[atom].basis_kind().ard_axis_periods(periods))
            .collect();
        Ok(Self {
            atoms,
            assignment,
            output_dim,
            atom_rows,
            atom_axis_periods,
            atom_ard_axis_periods,
        })
    }

    /// Axis periodicity of one atom's coordinate block: `None` on a Euclidean
    /// axis, `Some(period)` on a circular one.
    fn atom_axis_periods(&self, atom: usize) -> &[Option<f64>] {
        &self.atom_axis_periods[atom]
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
                self.fill_active(row, slot, &mut scratch)?;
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

    /// Apply one compact step to `T`, retracting each row onto its atoms'
    /// manifolds — the same retraction the coordinate sweep's line search uses,
    /// so an extrapolated step lands on the manifold by construction rather
    /// than by being projected back afterwards.
    fn retract_coordinates(&mut self, step: &[f64]) -> Result<(), String> {
        let mut coords_rows = self.assignment.take_coords();
        let mut cursor = 0usize;
        let mut outcome = Ok(());
        for (row, coords_row) in coords_rows.iter_mut().enumerate() {
            let end = cursor + coords_row.len();
            if end > step.len() {
                outcome = Err(format!(
                    "SaeSupportSparseTerm::retract_coordinates: step width {} is short of \
                     row {row}'s block end {end}",
                    step.len()
                ));
                break;
            }
            if let Err(error) =
                self.assignment
                    .retract_row_coords(row, coords_row, &step[cursor..end])
            {
                outcome = Err(error);
                break;
            }
            cursor = end;
        }
        self.assignment.restore_coords(coords_rows)?;
        outcome?;
        if cursor != step.len() {
            return Err(format!(
                "SaeSupportSparseTerm::retract_coordinates: step width {} != compact \
                 coordinate width {cursor}",
                step.len()
            ));
        }
        Ok(())
    }

    /// Install a whole `T`, projecting each row onto its atoms' manifolds.
    /// Used to restore a rejected extrapolation, where the target state is an
    /// absolute snapshot rather than a step.
    fn install_coordinates(&mut self, values: &[f64]) -> Result<(), String> {
        let mut cursor = 0usize;
        for row in 0..self.n_obs() {
            let width = self.assignment.coords_row(row).len();
            let end = cursor + width;
            if end > values.len() {
                return Err(format!(
                    "SaeSupportSparseTerm::install_coordinates: state width {} is short of                      row {row}'s block end {end}",
                    values.len()
                ));
            }
            self.assignment.set_row_coords(row, &values[cursor..end])?;
            cursor = end;
        }
        if cursor != values.len() {
            return Err(format!(
                "SaeSupportSparseTerm::install_coordinates: state width {} != compact                  coordinate width {cursor}",
                values.len()
            ));
        }
        Ok(())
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
    /// (objective recurrence, first-order residual, state recurrence), the per-row
    /// coordinate skip and the coupled step's linear solve are asked for `√r` and no
    /// finer.
    pub fn fixed_point_tolerance(&self) -> f64 {
        let cells = (self.n_obs() * self.output_dim()).max(1) as f64;
        (cells.sqrt() * f64::EPSILON).sqrt()
    }

    /// Atoms no row selects. A support move can leave some, and each one's decoder
    /// block then carries only its penalty, so that penalty's null space is a
    /// direction the data do not identify (#2576).
    pub(crate) fn atoms_without_rows(&self) -> Vec<usize> {
        self.atom_rows
            .iter()
            .enumerate()
            .filter_map(|(atom, rows)| rows.is_empty().then_some(atom))
            .collect()
    }

    /// Profile the continuous phase-origin gauge of every one-dimensional
    /// periodic atom. A common phase shift of all routed coordinates can be
    /// counter-rotated through the harmonic decoder without changing the
    /// represented function or its reference roughness; only the periodic ARD
    /// prior selects an origin. Leaving that global coordinate split across N
    /// row blocks and one decoder block makes Gauss--Seidel crawl along an
    /// almost-flat orbit. The circular mean is the exact minimizer of that
    /// gauge block.
    ///
    /// The declared periodic basis owns the canonical Fourier ordering
    /// `[1, sin(2πt), cos(2πt), ...]`, so the decoder transport is the
    /// corresponding block-diagonal rotation, not a fitted approximation. It
    /// transports the roughness Gram by the inverse congruence, so data fit and
    /// smoothness are invariant by construction. A phase is installed only
    /// when its analytically evaluated ARD decrease clears a roundoff bound.
    fn profile_periodic_phase_origins(
        &mut self,
        ard_precisions: &[Vec<f64>],
    ) -> Result<usize, String> {
        let mut profiled = 0usize;
        for atom_index in 0..self.k_atoms() {
            if self.atoms[atom_index].basis_kind() != &SaeAtomBasisKind::Periodic
                || self.assignment.atom_coord_dim(atom_index) != 1
                || self.atom_rows[atom_index].is_empty()
            {
                continue;
            }
            let Some(period) = self.atom_axis_periods(atom_index)[0] else {
                return Err(format!(
                    "profile_periodic_phase_origins: periodic atom {atom_index} has no period"
                ));
            };
            if !(period.is_finite() && period > 0.0) {
                return Err(format!(
                    "profile_periodic_phase_origins: atom {atom_index} has invalid period {period}"
                ));
            }
            if ard_precisions[atom_index][0] == 0.0 {
                continue;
            }
            let kappa = std::f64::consts::TAU / period;
            let mut sine = 0.0_f64;
            let mut cosine = 0.0_f64;
            let mut sine_absolute = 0.0_f64;
            let mut cosine_absolute = 0.0_f64;
            for &(row, slot) in &self.atom_rows[atom_index] {
                let phase = kappa * self.assignment.coords_for_slot(row, slot)[0];
                let (sin, cos) = phase.sin_cos();
                sine += sin;
                cosine += cos;
                sine_absolute += sin.abs();
                cosine_absolute += cos.abs();
            }
            let resultant = sine.hypot(cosine);
            // Each phasor term is formed by one product and one `sin_cos`, the
            // terms are summed naively over the atom's rows, and `hypot` rounds
            // once more, so the resultant is uncertain by at most `γ_{rows+2}` of
            // the components' absolute sums.
            let rows = self.atom_rows[atom_index].len();
            let resultant_band = gam_linalg::roundoff::accumulation_growth(rows + 2)
                * sine_absolute.hypot(cosine_absolute);
            if resultant <= resultant_band {
                // The profiled prior is phase-invariant when the circular
                // resultant vanishes, so no origin is statistically selected.
                continue;
            }
            let shift = sine.atan2(cosine) / kappa;
            // A perturbation of the resultant by its band turns its direction by
            // at most band/length, so a shift inside that angle is numerical zero.
            if shift.abs() <= (resultant_band / resultant) / kappa {
                continue;
            }

            let basis_size = self.atoms[atom_index].basis_size();
            if basis_size == 0 || basis_size % 2 == 0 {
                return Err(format!(
                    "profile_periodic_phase_origins: periodic atom {atom_index} basis width \
                     {basis_size} does not follow [1, sin, cos, ...]"
                ));
            }
            let mut transport = Array2::<f64>::eye(basis_size);
            for harmonic in 1..=(basis_size - 1) / 2 {
                let angle = std::f64::consts::TAU * harmonic as f64 * shift;
                let (sin, cos) = angle.sin_cos();
                let sine_index = 2 * harmonic - 1;
                let cosine_index = 2 * harmonic;
                transport[[sine_index, sine_index]] = cos;
                transport[[cosine_index, sine_index]] = sin;
                transport[[sine_index, cosine_index]] = -sin;
                transport[[cosine_index, cosine_index]] = cos;
            }

            let alpha = ard_precisions[atom_index][0];
            let mut old_energy = CompensatedSum::default();
            let mut new_energy = CompensatedSum::default();
            let mut shifted_coordinates = Vec::with_capacity(self.atom_rows[atom_index].len());
            for &(row, slot) in &self.atom_rows[atom_index] {
                let coordinate = self.assignment.coords_for_slot(row, slot)[0];
                let shifted = coordinate - shift;
                old_energy.add(ArdAxisPrior::eval(alpha, coordinate, Some(period)).value);
                new_energy.add(ArdAxisPrior::eval(alpha, shifted, Some(period)).value);
                shifted_coordinates.push((row, slot, shifted));
            }
            let old_energy = old_energy.value();
            let new_energy = new_energy.value();
            // A prior term costs at most eight roundings to form (the shift, `κ`,
            // `κ·t`, the half-angle sine and its square, `κ²`, `α/κ²` and the
            // product). A compensated sum's band carries no row count, and the
            // subtraction rounds once more.
            let resolution =
                gam_linalg::roundoff::compensated_band(9, old_energy.abs() + new_energy.abs());
            if !(old_energy - new_energy > resolution) {
                continue;
            }

            let decoder = fast_ab(
                &transport,
                self.atoms[atom_index].decoder_coefficients(),
            );
            // `B_new = T B_old`, hence `S_new = T S_old Tᵀ` for orthogonal T. A Gram that
            // commutes with every harmonic rotation is its own transport exactly, and is kept
            // bitwise.
            let transported = |penalty: &Array2<f64>| {
                if support_penalty_commutes_with_harmonic_rotations(penalty, basis_size) {
                    penalty.clone()
                } else {
                    fast_ab(&transport, penalty).dot(&transport.t())
                }
            };
            let smooth_penalty = transported(self.atoms[atom_index].smooth_penalty());
            let kappa_derivative = self.atoms[atom_index]
                .smooth_penalty_kappa_derivative()?
                .map(transported);
            let basis_values = self.atoms[atom_index].basis_values.clone();
            let basis_jacobian = self.atoms[atom_index].basis_jacobian.clone();
            self.atoms[atom_index].install_reparameterized_basis(
                basis_values,
                basis_jacobian,
                decoder,
                smooth_penalty,
                kappa_derivative,
            )?;
            for (row, slot, coordinate) in shifted_coordinates {
                self.assignment.set_slot_coords(row, slot, &[coordinate])?;
            }
            profiled += 1;
        }
        Ok(profiled)
    }

    /// #2576 — profile the affine gauge of every one-dimensional `Linear` atom.
    ///
    /// A linear atom `f(t) = β₀ + c·t` represents the same function under
    /// `t = a + b·t'` with `β₀' = β₀ + a·c` and `c' = b·c`, so the data fit is exactly
    /// invariant along that two-parameter orbit and only the priors curve it: the
    /// coordinate ARD energy `½α Σ t²` and the atom's slope ridge `½λ s‖c‖²` (its
    /// function penalty, `polynomial_reference_penalty`). Coordinate sweeps crawl
    /// along such a weakly curved orbit, and the recurrence distance — which removes
    /// only periodic phase gauges — counts the crawl as state change, so the fixed
    /// point cannot recur while it lasts.
    ///
    /// Along the orbit that prior energy is `½α Σ (t − a)²/b² + ½λ s b² ‖c‖²`,
    /// minimised by the mean `a*` of the routed coordinates and `b*⁴ = α S / (λ s ‖c‖²)`
    /// with `S = Σ (t − a*)²`. The candidate is installed only when the exact prior
    /// energy of the atom — its ARD terms and its smoothing quadratic form, both
    /// re-evaluated — decreases by more than a roundoff bound, so a profiled atom is
    /// left where it is.
    fn profile_linear_affine_gauges(
        &mut self,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<usize, String> {
        let mut profiled = 0usize;
        for atom_index in 0..self.k_atoms() {
            if self.atoms[atom_index].basis_kind() != &SaeAtomBasisKind::Linear
                || self.assignment.atom_coord_dim(atom_index) != 1
                || self.atom_rows[atom_index].is_empty()
                || self.atoms[atom_index].basis_size() != 2
                || self.atoms[atom_index]
                    .basis_values
                    .column(0)
                    .iter()
                    .any(|&value| value != 1.0)
            {
                continue;
            }
            let alpha = ard_precisions[atom_index][0];
            let lambda = lambda_smooth[atom_index];
            if !(alpha.is_finite() && alpha > 0.0 && lambda.is_finite() && lambda >= 0.0) {
                continue;
            }
            let rows = self.atom_rows[atom_index].len();
            let mut coordinate_sum = CompensatedSum::default();
            for &(row, slot) in &self.atom_rows[atom_index] {
                coordinate_sum.add(self.assignment.coords_for_slot(row, slot)[0]);
            }
            let shift = coordinate_sum.value() / rows as f64;
            let mut spread = CompensatedSum::default();
            for &(row, slot) in &self.atom_rows[atom_index] {
                let centered = self.assignment.coords_for_slot(row, slot)[0] - shift;
                spread.add(centered * centered);
            }
            let spread = spread.value();
            let slope_ridge = self.atoms[atom_index].smooth_penalty()[[1, 1]];
            let slope_energy = self.atoms[atom_index]
                .decoder_coefficients()
                .row(1)
                .iter()
                .map(|value| value * value)
                .sum::<f64>();
            let curvature = lambda * slope_ridge * slope_energy;
            let scale = if spread > 0.0 && curvature.is_finite() && curvature > 0.0 {
                (alpha * spread / curvature).sqrt().sqrt()
            } else {
                1.0
            };
            if !(scale.is_finite() && scale > 0.0) {
                continue;
            }

            let old_decoder = self.atoms[atom_index].decoder_coefficients().clone();
            let mut new_decoder = old_decoder.clone();
            for output in 0..new_decoder.ncols() {
                let slope = old_decoder[[1, output]];
                new_decoder[[0, output]] += shift * slope;
                new_decoder[[1, output]] = scale * slope;
            }
            let penalty = self.atoms[atom_index].smooth_penalty().clone();
            let smoothing_energy = |decoder: &Array2<f64>| -> f64 {
                let penalized = penalty.dot(decoder);
                0.5 * lambda
                    * decoder
                        .iter()
                        .zip(penalized.iter())
                        .map(|(left, right)| left * right)
                        .sum::<f64>()
            };
            let mut old_energy = CompensatedSum::default();
            let mut new_energy = CompensatedSum::default();
            let mut profiled_coordinates = Vec::with_capacity(rows);
            for &(row, slot) in &self.atom_rows[atom_index] {
                let coordinate = self.assignment.coords_for_slot(row, slot)[0];
                let reparameterized = (coordinate - shift) / scale;
                old_energy.add(ArdAxisPrior::eval(alpha, coordinate, None).value);
                new_energy.add(ArdAxisPrior::eval(alpha, reparameterized, None).value);
                profiled_coordinates.push((row, slot, reparameterized));
            }
            old_energy.add(smoothing_energy(&old_decoder));
            new_energy.add(smoothing_energy(&new_decoder));
            let old_energy = old_energy.value();
            let new_energy = new_energy.value();
            let resolution =
                gam_linalg::roundoff::compensated_band(9, old_energy.abs() + new_energy.abs());
            if !(old_energy - new_energy > resolution) {
                continue;
            }

            let basis_values = self.atoms[atom_index].basis_values.clone();
            let basis_jacobian = self.atoms[atom_index].basis_jacobian.clone();
            // The Gram is kept, so its ∂S/∂κ is kept with it.
            let kappa_derivative = self.atoms[atom_index]
                .smooth_penalty_kappa_derivative()?
                .cloned();
            self.atoms[atom_index].install_reparameterized_basis(
                basis_values,
                basis_jacobian,
                new_decoder,
                penalty,
                kappa_derivative,
            )?;
            for (row, slot, coordinate) in profiled_coordinates {
                self.assignment.set_slot_coords(row, slot, &[coordinate])?;
            }
            profiled += 1;
        }
        Ok(profiled)
    }

    /// #2576 — profile the affine gauge of every one-dimensional degree-2
    /// `EuclideanPatch` atom, the patch counterpart of
    /// [`Self::profile_linear_affine_gauges`].
    ///
    /// A patch `f(t) = β₀ + β₁t + β₂t²` represents the same function under
    /// `t = a + b·t'` with `β₀' = β₀ + aβ₁ + a²β₂`, `β₁' = b(β₁ + 2aβ₂)` and
    /// `β₂' = b²β₂`, so the data fit is invariant along that orbit and only the
    /// coordinate ARD energy and the patch's Dirichlet energy over its fixed
    /// reference rows (the Gram `G`, zero on the constant) curve it.
    ///
    /// The translation is exact: at `b = 1` the orbit energy is quadratic in `a`, so
    /// `a* = (α Σt − 2λ Σ_o (g₁₁β₁β₂ + g₁₂β₂²)) / (αM + 4λ g₁₁ Σ_o β₂²)`. The scale
    /// then minimises `½αS u⁻² + ½λ(c₂u² + 2c₃u³ + c₄u⁴)` by Newton in `ln u` from
    /// `u = 1`, taking only strictly decreasing steps while the log-curvature is
    /// positive; the energy is coercive, so the minimiser is finite, exactly when the
    /// routed coordinates spread (`S > 0`) and the penalty bends the orbit
    /// (`c₂ > 0` or `c₄ > 0`). As for linear atoms, the candidate is installed only
    /// when the atom's exact prior energy decreases by more than a roundoff bound.
    fn profile_euclidean_patch_affine_gauges(
        &mut self,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<usize, String> {
        let mut profiled = 0usize;
        for atom_index in 0..self.k_atoms() {
            if self.atoms[atom_index].basis_kind() != &SaeAtomBasisKind::EuclideanPatch
                || self.assignment.atom_coord_dim(atom_index) != 1
                || self.atom_rows[atom_index].is_empty()
                || self.atoms[atom_index].basis_size() != 3
                || self.atoms[atom_index]
                    .basis_values
                    .column(0)
                    .iter()
                    .any(|&value| value != 1.0)
            {
                continue;
            }
            let alpha = ard_precisions[atom_index][0];
            let lambda = lambda_smooth[atom_index];
            if !(alpha.is_finite() && alpha > 0.0 && lambda.is_finite() && lambda >= 0.0) {
                continue;
            }
            let penalty = self.atoms[atom_index].smooth_penalty().clone();
            if (0..3).any(|index| penalty[[0, index]] != 0.0 || penalty[[index, 0]] != 0.0) {
                continue;
            }
            let (g11, g12, g22) = (penalty[[1, 1]], penalty[[1, 2]], penalty[[2, 2]]);
            let old_decoder = self.atoms[atom_index].decoder_coefficients().clone();
            let rows = self.atom_rows[atom_index].len();
            let mut coordinate_sum = CompensatedSum::default();
            for &(row, slot) in &self.atom_rows[atom_index] {
                coordinate_sum.add(self.assignment.coords_for_slot(row, slot)[0]);
            }
            let (mut q12, mut q22) = (0.0_f64, 0.0_f64);
            for output in 0..old_decoder.ncols() {
                q12 += old_decoder[[1, output]] * old_decoder[[2, output]];
                q22 += old_decoder[[2, output]] * old_decoder[[2, output]];
            }
            let shift = (alpha * coordinate_sum.value() - 2.0 * lambda * (g11 * q12 + g12 * q22))
                / (alpha * rows as f64 + 4.0 * lambda * g11 * q22);
            if !shift.is_finite() {
                continue;
            }
            let mut spread = CompensatedSum::default();
            for &(row, slot) in &self.atom_rows[atom_index] {
                let centered = self.assignment.coords_for_slot(row, slot)[0] - shift;
                spread.add(centered * centered);
            }
            let spread = spread.value();
            let (mut slope_energy, mut cross_energy, mut bend_energy) = (0.0_f64, 0.0_f64, 0.0_f64);
            for output in 0..old_decoder.ncols() {
                let slope = old_decoder[[1, output]] + 2.0 * shift * old_decoder[[2, output]];
                let bend = old_decoder[[2, output]];
                slope_energy += slope * slope;
                cross_energy += slope * bend;
                bend_energy += bend * bend;
            }
            let (c2, c3, c4) = (g11 * slope_energy, g12 * cross_energy, g22 * bend_energy);
            let mut log_scale = 0.0_f64;
            if spread > 0.0 && (c2 > 0.0 || c4 > 0.0) {
                let orbit_energy = |u: f64| {
                    0.5 * alpha * spread / (u * u)
                        + 0.5 * lambda * (c2 * u * u + 2.0 * c3 * u * u * u + c4 * u * u * u * u)
                };
                let mut energy = orbit_energy(1.0);
                loop {
                    let u = log_scale.exp();
                    let gradient = u
                        * (-alpha * spread / (u * u * u)
                            + lambda * (c2 * u + 3.0 * c3 * u * u + 2.0 * c4 * u * u * u));
                    let curvature = gradient
                        + u * u
                            * (3.0 * alpha * spread / (u * u * u * u)
                                + lambda * (c2 + 6.0 * c3 * u + 6.0 * c4 * u * u));
                    if !(gradient.is_finite() && curvature.is_finite() && curvature > 0.0) {
                        break;
                    }
                    let mut step = -gradient / curvature;
                    let mut accepted = false;
                    while step.abs() > f64::EPSILON {
                        let candidate = orbit_energy((log_scale + step).exp());
                        if candidate < energy {
                            log_scale += step;
                            energy = candidate;
                            accepted = true;
                            break;
                        }
                        step *= 0.5;
                    }
                    if !accepted {
                        break;
                    }
                }
            }
            let scale = log_scale.exp();
            if !(scale.is_finite() && scale > 0.0) {
                continue;
            }

            let mut new_decoder = old_decoder.clone();
            for output in 0..new_decoder.ncols() {
                let constant = old_decoder[[0, output]];
                let linear = old_decoder[[1, output]];
                let quadratic = old_decoder[[2, output]];
                new_decoder[[0, output]] = constant + shift * linear + shift * shift * quadratic;
                new_decoder[[1, output]] = scale * (linear + 2.0 * shift * quadratic);
                new_decoder[[2, output]] = scale * scale * quadratic;
            }
            let smoothing_energy = |decoder: &Array2<f64>| -> f64 {
                let penalized = penalty.dot(decoder);
                0.5 * lambda
                    * decoder
                        .iter()
                        .zip(penalized.iter())
                        .map(|(left, right)| left * right)
                        .sum::<f64>()
            };
            let mut old_energy = CompensatedSum::default();
            let mut new_energy = CompensatedSum::default();
            let mut profiled_coordinates = Vec::with_capacity(rows);
            for &(row, slot) in &self.atom_rows[atom_index] {
                let coordinate = self.assignment.coords_for_slot(row, slot)[0];
                let reparameterized = (coordinate - shift) / scale;
                old_energy.add(ArdAxisPrior::eval(alpha, coordinate, None).value);
                new_energy.add(ArdAxisPrior::eval(alpha, reparameterized, None).value);
                profiled_coordinates.push((row, slot, reparameterized));
            }
            old_energy.add(smoothing_energy(&old_decoder));
            new_energy.add(smoothing_energy(&new_decoder));
            let old_energy = old_energy.value();
            let new_energy = new_energy.value();
            let resolution =
                gam_linalg::roundoff::compensated_band(9, old_energy.abs() + new_energy.abs());
            if !(old_energy - new_energy > resolution) {
                continue;
            }

            let basis_values = self.atoms[atom_index].basis_values.clone();
            let basis_jacobian = self.atoms[atom_index].basis_jacobian.clone();
            // The Gram is kept, so its ∂S/∂κ is kept with it.
            let kappa_derivative = self.atoms[atom_index]
                .smooth_penalty_kappa_derivative()?
                .cloned();
            self.atoms[atom_index].install_reparameterized_basis(
                basis_values,
                basis_jacobian,
                new_decoder,
                penalty,
                kappa_derivative,
            )?;
            for (row, slot, coordinate) in profiled_coordinates {
                self.assignment.set_slot_coords(row, slot, &[coordinate])?;
            }
            profiled += 1;
        }
        Ok(profiled)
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

    /// Evaluate one active `(row, slot)` pair into caller-owned storage.
    ///
    /// It delegates to [`Self::fill_active_eval`], the one place that reads the evaluator and
    /// folds the decoder.
    fn fill_active(
        &self,
        row: usize,
        slot: usize,
        scratch: &mut ActiveAtomScratch,
    ) -> Result<(), String> {
        let atom_idx = self.assignment.support_indices(row)[slot] as usize;
        let atom = &self.atoms[atom_idx];
        scratch.fit(atom.basis_size(), atom.latent_dim(), self.output_dim);
        let ActiveAtomScratch {
            phi,
            jet,
            decoded,
            jacobian,
        } = scratch;
        self.fill_active_eval(
            row,
            slot,
            self.assignment.coords_for_slot(row, slot),
            phi,
            jet,
            decoded,
            jacobian,
        )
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
        for slot in 0..self.assignment.support_indices(row).len() {
            self.fill_active(row, slot, scratch)?;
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

    /// Canonical Moore-Penrose solution of a symmetric PSD normal equation.
    /// Null directions are set to zero; an RHS component in the numerical null
    /// space is a malformed normal equation and is refused.
    /// Solve `(G + lambda*S) beta = rhs` WITHOUT ever forming `G + lambda*S`.
    ///
    /// Fellner-Schall legitimately sends `lambda` to ~1e16 for an atom the data
    /// gives no bend to: that is the ladder selecting the linear rung, not a
    /// divergence. Assembling `G + lambda*S` at that point produces a matrix
    /// whose condition number IS `lambda`, so the rank floor
    /// `solve_psd_minimum_norm` derives from the largest eigenvalue
    /// (`eps * max_eig * m`) grows past the atom's real least-squares
    /// information in `null(S)`, which is then misread as null space and the
    /// solve refuses. The data is not missing; the floor is set by the penalty.
    ///
    /// Diagonalising `S` and applying the Jacobi scaling
    /// `d_i = 1/sqrt(1 + lambda*s_i)` removes `lambda` from the conditioning
    /// entirely: the penalty's own contribution becomes
    /// `lambda*s_i/(1 + lambda*s_i)`, which lies in `[0, 1)` for every
    /// `lambda`, up to and including the limit. What remains is the intrinsic
    /// conditioning of `G`. This is an algebraic identity -- there is no
    /// threshold, tolerance, or clamp, and both limits are exact:
    /// `s_i = 0` leaves the unpenalised restricted least squares, and
    /// `lambda*s_i -> infinity` sends that coefficient to zero.
    fn solve_penalized_normal_equations(
        gram: &Array2<f64>,
        penalty: &Array2<f64>,
        lambda: f64,
        rhs: &Array2<f64>,
        context: &str,
    ) -> Result<Array2<f64>, String> {
        let m = gram.nrows();
        if penalty.dim() != (m, m) {
            return Err(format!(
                "{context}: penalty shape {:?} does not match gram {:?}",
                penalty.dim(),
                gram.dim()
            ));
        }
        if !(lambda >= 0.0) || !lambda.is_finite() {
            return Err(format!(
                "{context}: smoothing {lambda} is not a finite non-negative scale"
            ));
        }

        let symmetric_penalty = (penalty + &penalty.t()) * 0.5;
        let (penalty_eigenvalues, penalty_basis) = symmetric_penalty
            .eigh(Side::Lower)
            .map_err(|error| format!("{context}: penalty eigendecomposition failed: {error}"))?;

        // A penalty with a genuinely negative direction is not a roughness
        // measure, and the scaling below would take the square root of a
        // negative number; reject it rather than silently repairing it.
        let penalty_scale = penalty_eigenvalues
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let penalty_tolerance = f64::EPSILON * penalty_scale * m.max(1) as f64;
        if penalty_eigenvalues
            .iter()
            .any(|value| *value < -penalty_tolerance)
        {
            return Err(format!(
                "{context}: smoothing penalty is not positive semidefinite"
            ));
        }

        // Rotate into the basis where the penalty is diagonal.
        let rotated_gram = penalty_basis.t().dot(gram).dot(&penalty_basis);
        let rotated_rhs = penalty_basis.t().dot(rhs);

        let mut scaling = vec![0.0_f64; m];
        for mode in 0..m {
            let eigenvalue = penalty_eigenvalues[mode].max(0.0);
            scaling[mode] = 1.0 / (1.0 + lambda * eigenvalue).sqrt();
        }

        let mut scaled = Array2::<f64>::zeros((m, m));
        for left in 0..m {
            for right in 0..m {
                scaled[[left, right]] =
                    rotated_gram[[left, right]] * scaling[left] * scaling[right];
            }
        }
        for mode in 0..m {
            let eigenvalue = penalty_eigenvalues[mode].max(0.0);
            // `lambda*s/(1 + lambda*s)`, written so that `lambda = inf` would
            // give exactly 1 rather than a NaN from `inf * 0`.
            scaled[[mode, mode]] += lambda * eigenvalue * scaling[mode] * scaling[mode];
        }

        let mut scaled_rhs = rotated_rhs;
        for mode in 0..m {
            for column in 0..scaled_rhs.ncols() {
                scaled_rhs[[mode, column]] *= scaling[mode];
            }
        }

        let solution = Self::solve_psd_minimum_norm(&scaled, &scaled_rhs, context)?;

        // Undo the Jacobi scaling, then rotate back out of the penalty basis.
        let mut unscaled = solution;
        for mode in 0..m {
            for column in 0..unscaled.ncols() {
                unscaled[[mode, column]] *= scaling[mode];
            }
        }
        Ok(penalty_basis.dot(&unscaled))
    }

    fn solve_psd_minimum_norm(
        gram: &Array2<f64>,
        rhs: &Array2<f64>,
        context: &str,
    ) -> Result<Array2<f64>, String> {
        let m = gram.nrows();
        if gram.dim() != (m, m) || rhs.nrows() != m {
            return Err(format!(
                "{context}: normal-equation shape mismatch gram={:?}, rhs={:?}",
                gram.dim(),
                rhs.dim()
            ));
        }
        let symmetric = (gram + &gram.t()) * 0.5;
        let (eigenvalues, eigenvectors) = symmetric
            .eigh(Side::Lower)
            .map_err(|error| format!("{context}: eigendecomposition failed: {error}"))?;
        let scale = eigenvalues
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        let tolerance = f64::EPSILON * scale * m.max(1) as f64;
        if eigenvalues.iter().any(|value| *value < -tolerance) {
            return Err(format!(
                "{context}: normal equation is not positive semidefinite"
            ));
        }
        let projected = eigenvectors.t().dot(rhs);
        let rhs_scale = rhs.iter().map(|value| value.abs()).fold(0.0_f64, f64::max);
        let rhs_tolerance = f64::EPSILON * rhs_scale * m.max(1) as f64;
        let mut scaled = Array2::<f64>::zeros(projected.dim());
        for mode in 0..m {
            if eigenvalues[mode] > tolerance {
                for column in 0..rhs.ncols() {
                    scaled[[mode, column]] = projected[[mode, column]] / eigenvalues[mode];
                }
            } else if projected
                .row(mode)
                .iter()
                .any(|value| value.abs() > rhs_tolerance)
            {
                return Err(format!(
                    "{context}: RHS has a component in the normal-equation null space"
                ));
            }
        }
        Ok(eigenvectors.dot(&scaled))
    }

    /// One deterministic Gauss-Seidel decoder sweep. Each block update is the
    /// exact minimum-norm minimizer of the current final-function-penalized
    /// quadratic, not a coefficient-ridge surrogate.
    /// Greedy conflict coloring of atoms by shared rows: atoms in one color
    /// class touch pairwise-disjoint row sets, so their Gauss-Seidel updates
    /// commute exactly.
    fn decoder_conflict_colors(&self) -> Vec<Vec<usize>> {
        let mut row_atoms: Vec<Vec<u32>> = vec![Vec::new(); self.n_obs()];
        for (atom_idx, rows) in self.atom_rows.iter().enumerate() {
            for &(row, _slot) in rows {
                row_atoms[row].push(atom_idx as u32);
            }
        }
        let mut color_of: Vec<u32> = vec![u32::MAX; self.k_atoms()];
        let mut classes: Vec<Vec<usize>> = Vec::new();
        let mut used: Vec<u32> = Vec::new();
        for atom_idx in 0..self.k_atoms() {
            used.clear();
            for &(row, _slot) in &self.atom_rows[atom_idx] {
                for &other in &row_atoms[row] {
                    let color = color_of[other as usize];
                    if color != u32::MAX {
                        used.push(color);
                    }
                }
            }
            used.sort_unstable();
            used.dedup();
            let mut color = 0u32;
            for &taken in &used {
                if taken == color {
                    color += 1;
                } else if taken > color {
                    break;
                }
            }
            color_of[atom_idx] = color;
            if classes.len() <= color as usize {
                classes.resize(color as usize + 1, Vec::new());
            }
            classes[color as usize].push(atom_idx);
        }
        classes
    }

    /// One atom's decoder data Gram `Σ_i φ_k(t_i) φ_k(t_i)ᵀ` over the rows routed
    /// to it, at the current coordinates. The curvature census and the grouped
    /// LAML ρ domain read this one matrix.
    pub(crate) fn atom_decoder_gram(&self, atom_idx: usize) -> Result<Array2<f64>, String> {
        let m = self.atoms[atom_idx].basis_size();
        let mut gram = Array2::<f64>::zeros((m, m));
        let mut scratch = ActiveAtomScratch::default();
        for &(row, slot) in &self.atom_rows[atom_idx] {
            self.fill_active(row, slot, &mut scratch)?;
            let phi = scratch.phi_row();
            for left in 0..m {
                for right in 0..m {
                    gram[[left, right]] += phi[left] * phi[right];
                }
            }
        }
        Ok(gram)
    }

    /// Solve each atom's decoder given all the others, one after another.
    fn decoder_sweep(
        &mut self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
    ) -> Result<(), String> {
        self.validate_smoothing(lambda_smooth)?;
        let mut fitted = self.reconstruct()?;
        let classes = self.decoder_conflict_colors();
        // Parallel width of this sweep is the SIZE of a colour class, not the atom
        // count: atoms in one class are row-disjoint and solved together, but the
        // classes run in sequence. With top_k = s every row forces its s atoms into
        // s distinct classes, so a dense conflict graph collapses the width.
        if !classes.is_empty() {
            let widest = classes.iter().map(|c| c.len()).max().unwrap_or(0);
            let narrowest = classes.iter().map(|c| c.len()).min().unwrap_or(0);
            let mean = self.k_atoms() as f64 / classes.len() as f64;
            log::debug!(
                "decoder sweep colouring: {} classes over {} atoms (widest {}, narrowest {}, mean {:.1} atoms/class)",
                classes.len(),
                self.k_atoms(),
                widest,
                narrowest,
                mean
            );
        }
        for class in &classes {
            // Atoms in one class are row-disjoint: solve in parallel against
            // the shared `fitted` snapshot (each atom reads only its own rows),
            // then apply the disjoint updates.
            let fitted_snapshot = &fitted;
            let solved: Vec<(usize, Array2<f64>, Array2<f64>)> = class
                .par_iter()
                .map(|&atom_idx| -> Result<_, String> {
                    let m = self.atoms[atom_idx].basis_size();
                    // G ALONE. The penalty is applied inside
                    // `solve_penalized_normal_equations`, which never forms
                    // `G + lambda*S` -- assembling that sum is what made a
                    // legitimately large `lambda` unsolvable.
                    let mut gram = Array2::<f64>::zeros((m, m));
                    let mut rhs = Array2::<f64>::zeros((m, self.output_dim));
                    // #2575: the atom's basis rows and decoded images used to be
                    // two fresh `Array1`s PER ROW on the atom's support, plus
                    // six more inside the allocating evaluator, and a third per
                    // row for the delta. They are one `(rows, m)` and one
                    // `(rows, P)` block now — which also turns the decoded
                    // refresh below into a single GEMM instead of a GEMV per row.
                    let atom_rows = &self.atom_rows[atom_idx];
                    let row_count = atom_rows.len();
                    let mut phi_rows = Array2::<f64>::zeros((row_count, m));
                    let mut decoded_rows = Array2::<f64>::zeros((row_count, self.output_dim));
                    // ROW-PARALLEL reduction. `gram` and `rhs` are sums over this
                    // atom's OWN rows, so they parallelise as a reduction without
                    // changing the update: the shared `fitted` snapshot is read,
                    // never written, and the Gauss-Seidel order across atoms and
                    // colour classes is untouched. This is the parallelism the
                    // colouring cannot provide -- with top_k = 8 the conflict
                    // graph is dense and the sweep degenerates to a mean width of
                    // three atoms per class, so the width has to come from the
                    // rows instead.
                    let chunk = phi_rows
                        .axis_chunks_iter_mut(ndarray::Axis(0), DECODER_ROW_CHUNK)
                        .into_par_iter()
                        .zip(
                            decoded_rows
                                .axis_chunks_iter_mut(ndarray::Axis(0), DECODER_ROW_CHUNK)
                                .into_par_iter(),
                        )
                        .enumerate()
                        .map(
                            |(block, (mut phi_block, mut decoded_block))|
                             -> Result<(Array2<f64>, Array2<f64>), String> {
                                let base = block * DECODER_ROW_CHUNK;
                                let mut local_gram = Array2::<f64>::zeros((m, m));
                                let mut local_rhs =
                                    Array2::<f64>::zeros((m, self.output_dim));
                                let mut scratch = ActiveAtomScratch::default();
                                // `residual_without` does not depend on the basis
                                // index, but it was rebuilt inside the `left` loop:
                                // the same `output_dim`-vector recomputed m times per
                                // row (2x for a linear atom, 7x for a sphere). Form it
                                // once per row into a reused buffer, then accumulate
                                // each basis`s contribution as a scaled row add.
                                let mut residual_without =
                                    Array1::<f64>::zeros(self.output_dim);
                                for local in 0..phi_block.nrows() {
                                    let (row, slot) = atom_rows[base + local];
                                    self.fill_active(row, slot, &mut scratch)?;
                                    let phi = scratch.phi_row();
                                    for output in 0..self.output_dim {
                                        residual_without[output] = target[[row, output]]
                                            - fitted_snapshot[[row, output]]
                                            + scratch.decoded[output];
                                    }
                                    for left in 0..m {
                                        for right in 0..m {
                                            local_gram[[left, right]] += phi[left] * phi[right];
                                        }
                                        local_rhs
                                            .row_mut(left)
                                            .scaled_add(phi[left], &residual_without);
                                    }
                                    phi_block.row_mut(local).assign(&phi);
                                    decoded_block.row_mut(local).assign(&scratch.decoded);
                                }
                                Ok((local_gram, local_rhs))
                            },
                        )
                        .collect::<Result<Vec<_>, String>>()?;
                    for (local_gram, local_rhs) in chunk {
                        gram += &local_gram;
                        rhs += &local_rhs;
                    }
                    let decoder = Self::solve_penalized_normal_equations(
                        &gram,
                        self.atoms[atom_idx].smooth_penalty(),
                        lambda_smooth[atom_idx],
                        &rhs,
                        "SaeSupportSparseTerm::decoder_sweep",
                    )?;
                    let mut deltas = phi_rows.dot(&decoder);
                    deltas -= &decoded_rows;
                    Ok((atom_idx, decoder, deltas))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (atom_idx, decoder, deltas) in solved {
                self.atoms[atom_idx].set_decoder_coefficients(decoder)?;
                for (index, &(row, _slot)) in self.atom_rows[atom_idx].iter().enumerate() {
                    // Whole-row add rather than a scalar loop over outputs. The
                    // sweep applies rows*top_k row-updates of width `output_dim`
                    // -- 250k x 8 x 128 = 2.56e8 scalar adds per sweep at the
                    // sizes this issue runs -- and the scalar form gives the
                    // compiler nothing to vectorise across. Same arithmetic, same
                    // order within a row, so the result is unchanged.
                    let mut target = fitted.row_mut(row);
                    target += &deltas.row(index);
                }
            }
        }
        Ok(())
    }

    /// One step of every row's coordinates on fixed decoders. Returns whether any row moved.
    fn coordinate_sweep(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        trust_radius: f64,
        stationarity_tolerance: f64,
    ) -> Result<bool, String> {
        self.validate_ard(ard_precisions)?;
        if !(trust_radius.is_finite() && trust_radius > 0.0) {
            return Err(format!(
                "SaeSupportSparseTerm::coordinate_sweep: trust_radius must be finite and positive; got {trust_radius}"
            ));
        }
        if !(stationarity_tolerance.is_finite() && stationarity_tolerance > 0.0) {
            return Err(format!(
                "SaeSupportSparseTerm::coordinate_sweep: stationarity tolerance must be finite and positive; got {stationarity_tolerance}"
            ));
        }
        // Rows are independent given the frozen decoder: each owns a disjoint
        // coordinate block. Take the storage so rows solve in parallel with
        // `self` shared-read, then put it back (also on a row error).
        let mut coords_rows = self.assignment.take_coords();
        // #2575: one scratch per rayon worker, not one per row. The row solve's
        // working set is ~18 allocations sized by the row's support shape, which
        // is identical for almost every row on this lane, so a worker allocates
        // once and reuses across every row it takes.
        let moved: Vec<Result<bool, String>> = coords_rows
            .par_iter_mut()
            .enumerate()
            .map_init(RowSolveScratch::default, |scratch, (row, coords_row)| {
                self.row_coordinate_solve(
                    row,
                    coords_row,
                    scratch,
                    target,
                    ard_precisions,
                    trust_radius,
                    stationarity_tolerance,
                )
            })
            .collect();
        self.assignment.restore_coords(coords_rows)?;
        moved
            .into_iter()
            .try_fold(false, |any, moved| Ok(any | moved?))
    }

    /// Per-slot offset ranges into a row's compact coordinate block.
    fn slot_offsets_into(&self, row: usize, out: &mut Vec<Range<usize>>) {
        out.clear();
        let mut cursor = 0usize;
        for &atom in self.assignment.support_indices(row) {
            let d = self.assignment.atom_coord_dim(atom as usize);
            out.push(cursor..cursor + d);
            cursor += d;
        }
    }

    /// Fill one active slot's basis row, jet, decoded image, and coordinate
    /// Jacobian into caller-owned buffers: allocating them for every trial of every row was
    /// once most of a fit's time.
    fn fill_active_eval(
        &self,
        row: usize,
        slot: usize,
        slot_coords: &[f64],
        phi: &mut Array2<f64>,
        jet: &mut ndarray::Array3<f64>,
        decoded: &mut Array1<f64>,
        jacobian: &mut Array2<f64>,
    ) -> Result<(), String> {
        let atom_idx = self.assignment.support_indices(row)[slot] as usize;
        let atom = &self.atoms[atom_idx];
        let d = atom.latent_dim();
        let m = atom.basis_size();
        if slot_coords.len() != d
            || phi.dim() != (1, m)
            || jet.dim() != (1, m, d)
            || decoded.len() != self.output_dim
            || jacobian.dim() != (d, self.output_dim)
        {
            return Err(format!(
                "SaeSupportSparseTerm::fill_active_eval: atom {atom_idx} buffer shapes \
                 coords={}, phi={:?}, jet={:?}, decoded={}, jacobian={:?} do not match \
                 (m={m}, d={d}, p={})",
                slot_coords.len(),
                phi.dim(),
                jet.dim(),
                decoded.len(),
                jacobian.dim(),
                self.output_dim
            ));
        }
        let coords = ndarray::ArrayView2::from_shape((1, d), slot_coords)
            .map_err(|error| format!("SaeSupportSparseTerm::fill_active_eval: {error}"))?;
        let evaluator = atom.basis_evaluator.as_ref().ok_or_else(|| {
            format!("SaeSupportSparseTerm::fill_active_eval: atom {atom_idx} has no evaluator")
        })?;
        evaluator.evaluate_into(phi, jet, coords)?;
        if let Some(tangent) = self.slot_tangent(atom_idx, slot_coords) {
            let along = jet.index_axis(ndarray::Axis(0), 0).dot(&tangent);
            jet.index_axis_mut(ndarray::Axis(0), 0).assign(&along);
        }
        // Hoist the decoder and accumulate BY ROW. This is the hottest
        // function in the fit -- 40% of profiled samples -- and it runs once per
        // (row, slot). Re-resolving `decoder_coefficients()` inside the inner
        // loop cost `m * P` accessor calls and a bounds-checked 2-D index per
        // element; `scaled_add` over a contiguous decoder row is the same
        // arithmetic as an axpy, with one bounds check per row.
        let decoder = atom.decoder_coefficients();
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

    /// The exact Hessian of one row's frozen-decoder coordinate objective
    /// `½‖y − Σ_s f_s(t_s)‖² + Σ V_ard(t)`: the Gauss-Newton gram `J Jᵀ`, less the
    /// residual's second-jet term `Σ_o r_o ∂²f_o/∂t_a∂t_b` within each slot (the slots'
    /// decodes add, so cross-slot second derivatives vanish), plus each axis's exact
    /// prior curvature. `None` when a slot's retraction does not add the step, so a
    /// coordinate Newton step is not the motion the retraction takes, or when a slot's
    /// basis exposes no analytic second jet.
    fn exact_row_coordinate_hessian(
        &self,
        row: usize,
        coords_row: &[f64],
        offsets: &[Range<usize>],
        support: &[u32],
        jacobian: &Array2<f64>,
        residual: &Array1<f64>,
        ard_precisions: &[Vec<f64>],
    ) -> Result<Option<Array2<f64>>, String> {
        let mut hessian = jacobian.dot(&jacobian.t());
        for (slot, &atom_index) in support.iter().enumerate() {
            let atom_index = atom_index as usize;
            if !self.assignment.atom_retraction_adds_the_step(atom_index) {
                return Ok(None);
            }
            let atom = &self.atoms[atom_index];
            let d = atom.latent_dim();
            let m = atom.basis_size();
            let start = offsets[slot].start;
            let coordinates = ArrayView2::from_shape((1, d), &coords_row[offsets[slot].clone()])
                .map_err(|error| {
                    format!(
                        "support row {row} exact coordinate Hessian: atom {atom_index} \
                         coordinate view: {error}"
                    )
                })?;
            let Some(second) = self.slot_second_jet(atom_index, coordinates)? else {
                return Ok(None);
            };
            if second.dim() != (1, m, d, d) {
                return Err(format!(
                    "support row {row} exact coordinate Hessian: atom {atom_index} second jet \
                     shape {:?} != (1, {m}, {d}, {d})",
                    second.dim()
                ));
            }
            // `D_basis · r` once per basis function, so the residual curvature of an axis
            // pair is one pass over the basis.
            let decoder = atom.decoder_coefficients();
            let weighted: Vec<f64> = (0..m)
                .map(|basis| decoder.row(basis).dot(residual))
                .collect();
            let periods = self.atom_ard_axis_periods(atom_index);
            for axis_a in 0..d {
                for axis_b in 0..d {
                    let residual_curvature: f64 = (0..m)
                        .map(|basis| second[[0, basis, axis_a, axis_b]] * weighted[basis])
                        .sum();
                    hessian[[start + axis_a, start + axis_b]] -= residual_curvature;
                }
                hessian[[start + axis_a, start + axis_a]] += ArdAxisPrior::eval(
                    ard_precisions[atom_index][axis_a],
                    coords_row[start + axis_a],
                    periods[axis_a],
                )
                .hess;
            }
        }
        Ok(Some(hessian))
    }

    /// Whether a row Hessian makes the trust-region model strictly convex: every
    /// eigenvalue above the REML positive-eigenspace band, the rank rule the support
    /// lane's penalty spectra use.
    fn row_hessian_is_positive_definite(hessian: &Array2<f64>) -> Result<bool, String> {
        let (eigenvalues, _) = hessian
            .eigh(Side::Lower)
            .map_err(|error| format!("support row coordinate Hessian eigh: {error}"))?;
        let values = eigenvalues.to_vec();
        let threshold =
            gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(&values);
        Ok(values.iter().all(|&value| value > threshold))
    }

    /// One row's coordinate step with manifold-aware backtracking, on the row's
    /// caller-held coordinate block. Semantically the serial sweep's row iteration.
    /// The trust-region model is the row's exact Hessian where every slot's retraction
    /// adds the step and that Hessian is positive definite, and the Gauss-Newton
    /// majorizer otherwise. Returns whether the row moved.
    ///
    /// Storage-wise: the Gauss-Newton path allocates nothing. The scratch is the CALLER's, held
    /// per rayon worker and reused across every row that worker takes (#2575).
    /// It used to be per-row — eighteen allocations per row, `N` rows per
    /// sweep, hundreds of sweeps per fit — and the doc comment's claim that
    /// "the line-search halvings allocate nothing" was true within a row and
    /// misleading across them; the profiled 12.4% of self time in
    /// `malloc`/`free`/`memmove` is what that cost.
    ///
    /// A row that takes a step also evaluates each slot's analytic second jet for the exact
    /// Hessian (#2576): one allocation per active slot, which buys a quadratic local rate
    /// where the majorizer contracts linearly.
    fn row_coordinate_solve(
        &self,
        row: usize,
        coords_row: &mut Vec<f64>,
        scratch: &mut RowSolveScratch,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        trust_radius: f64,
        stationarity_tolerance: f64,
    ) -> Result<bool, String> {
        let q = coords_row.len();
        let p = self.output_dim;
        scratch.fit(self, row, q, p);
        let RowSolveScratch {
            offsets,
            support,
            dims,
            current,
            trial,
            fitted,
            jacobian,
            trial_fitted,
            trial_residual,
            trial_delta,
            fitted_delta,
            old_coords,
        } = scratch;
        let n_slots = offsets.len();
        fitted.fill(0.0);
        jacobian.fill(0.0);

        for slot in 0..n_slots {
            let slot_scratch = &mut current[slot];
            self.fill_active_eval(
                row,
                slot,
                &coords_row[offsets[slot].clone()],
                &mut slot_scratch.phi,
                &mut slot_scratch.jet,
                &mut slot_scratch.decoded,
                &mut slot_scratch.jacobian,
            )?;
            *fitted += &slot_scratch.decoded;
            for axis in 0..dims[slot].1 {
                jacobian
                    .row_mut(offsets[slot].start + axis)
                    .assign(&slot_scratch.jacobian.row(axis));
            }
        }
        let residual = &target.row(row) - &*fitted;
        let mut row_objective_scale =
            1.0 + 0.5 * residual.iter().map(|value| value * value).sum::<f64>();
        let mut rhs_vector = jacobian.dot(&residual);
        let mut gram = jacobian.dot(&jacobian.t());
        // Each raw gradient component's rounding band is γ over the terms it sums: the
        // residual-weighted jet cells and the prior gradient (#2469).
        let gradient_ops = p + 1;
        let gradient_gamma = gam_linalg::roundoff::accumulation_growth(gradient_ops);
        let mut raw_gradient_band = 0.0_f64;
        let mut prior_cursor = 0usize;
        for (slot, &atom) in support.iter().enumerate() {
            let atom = atom as usize;
            let periods = self.atom_ard_axis_periods(atom);
            for axis in 0..self.assignment.atom_coord_dim(atom) {
                let prior = ArdAxisPrior::eval(
                    ard_precisions[atom][axis],
                    coords_row[offsets[slot].start + axis],
                    periods[axis],
                );
                row_objective_scale += prior.value.abs();
                rhs_vector[prior_cursor] -= prior.grad;
                let terms = jacobian
                    .row(prior_cursor)
                    .iter()
                    .zip(residual.iter())
                    .map(|(jet, residual_cell)| (jet * residual_cell).abs())
                    .sum::<f64>()
                    + prior.grad.abs();
                raw_gradient_band = raw_gradient_band.max(gradient_gamma * terms);
                gram[[prior_cursor, prior_cursor]] += prior.psd_majorizer_hess();
                prior_cursor += 1;
            }
        }
        // The certified measure is each slot's feasible-direction gradient `P g`, the
        // same one the solve-level certificate reads (#4006); `rhs = -g`.
        let mut raw_gradient_max = 0.0_f64;
        for (slot, &atom) in support.iter().enumerate() {
            let gradient = rhs_vector
                .slice(ndarray::s![offsets[slot].clone()])
                .mapv(|value| -value);
            let (_, projected) = self.slot_feasible_gradient(
                atom as usize,
                &coords_row[offsets[slot].clone()],
                &gradient,
            )?;
            raw_gradient_max = projected
                .iter()
                .fold(raw_gradient_max, |max, value| max.max(value.abs()));
        }
        // A row already satisfying the caller's KKT request is a certified
        // fixed point of this coordinate block. The row gradient scales
        // with the row's own residual energy, so the skip threshold is
        // relative to the row objective (mirroring the solve-level
        // certificate); an absolute threshold left every near-converged
        // row re-solving its trust region on every cycle.
        if raw_gradient_max <= stationarity_tolerance * row_objective_scale {
            return Ok(false);
        }
        // #2576: the Gauss-Newton gram drops the residual's second-jet term and clamps the
        // signed periodic ARD curvature, so a row whose residual does not vanish contracts
        // only linearly near its fixed point. Job 609612's frozen-decoder polish lowered its
        // raw coordinate KKT only from 1.02e-2 to 4.83e-3 between sweeps 64 and 200. Where
        // the row's exact Hessian is available and positive definite, the trust-region model
        // is that Hessian and the step is the exact Newton step.
        let curvature = match self.exact_row_coordinate_hessian(
            row,
            coords_row,
            offsets,
            support,
            jacobian,
            &residual,
            ard_precisions,
        )? {
            Some(hessian) if Self::row_hessian_is_positive_definite(&hessian)? => hessian,
            _ => gram,
        };
        // `retract_row_coords` moves the point with the manifold exponential map,
        // which travels only the TANGENT component of a step -- anything radial is
        // discarded. So a step certified in the full ambient chart space is not the
        // step taken. MEASURED on a failing row: one axis asked to move 7.12e-1 --
        // the largest component of the whole step -- realized exactly 0.0, while
        // every other axis realized its request to rel ~1e-9. That is why intrinsic
        // dimension >= 2 had never fitted, while every 1-D chart was fine: on a flat
        // chart the tangent space is everything and the projector is the identity.
        //
        // The trust-region model is therefore posed ON the row's linearized feasible
        // update space `range(P)` (#3746): curvature `P H P`, right-hand side
        // `P rhs`. `(PHP + λI)` maps `range(P)` to itself, so the exact PSD
        // trust-region solution lies in `range(P)` and has norm `<= trust_radius`
        // in the metric the retraction travels. Its certificate
        // `rhsᵀ delta = (P rhs)ᵀ delta` is positive by the PSD construction, so no
        // ascent-direction repair is needed. The projector is linearized at `rhs`
        // (the descent direction) only for interval endpoints, which hold a
        // coordinate exactly when descent points outward; the gradient itself is
        // never passed through the sign-reversed gradient projection, which
        // zeroed genuine inward components (-6.08 at a coordinate pinned at pi/2).
        let tangent_projector = self.assignment.row_tangent_projector(
            row,
            coords_row,
            rhs_vector
                .as_slice()
                .expect("row right-hand side is contiguous"),
        )?;
        let tangent_curvature = tangent_projector.dot(&curvature).dot(&tangent_projector);
        let tangent_rhs = tangent_projector.dot(&rhs_vector);
        // SPEC-22: the exact PSD trust-region subproblem is general outer
        // optimizer machinery and lives in `opt`. gam kept a private copy
        // until #2574.
        let mut delta =
            opt::solve_psd_trust_region(tangent_curvature.view(), tangent_rhs.view(), trust_radius)
                .map_err(|error| format!("SaeSupportSparseTerm::coordinate_sweep: {error}"))?;
        // `range(P)` membership is exact in real arithmetic; the velocity
        // projection removes the rounding-level normal component (and, at an
        // interval endpoint, an outward component the Hessian coupling can put on a
        // coordinate whose own descent is inward, which only raises `rhsᵀ delta`),
        // so the certified step and the travelled step are the same vector.
        self.assignment.project_row_tangent(
            row,
            coords_row,
            delta
                .as_slice_mut()
                .expect("trust-region step is contiguous"),
        )?;
        let directional = rhs_vector.dot(&delta);

        let delta_max = delta
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        if !directional.is_finite() || directional < 0.0 {
            return Err(format!(
                "SaeSupportSparseTerm::coordinate_sweep: trust-region step is not a finite descent direction (rhs_dot_delta={directional})"
            ));
        }
        // `rhsᵀ delta` is quadratic in the gradient near a stationary point.
        // Comparing it with an absolute machine epsilon therefore invents a
        // sqrt(EPSILON) gradient floor (~1.5e-8 for f64), preventing tighter
        // KKT tolerances from ever being reached. Exact zero is the only
        // no-direction case; any positive value remains a valid descent
        // certificate regardless of magnitude.
        if directional == 0.0 {
            return Ok(false);
        }
        old_coords.clear();
        old_coords.extend_from_slice(coords_row);
        let mut moved = false;
        let mut best_step = 0.0_f64;
        let mut best_objective_delta = f64::INFINITY;
        let evaluation_ops = 1usize + p + q + dims.iter().map(|&(m, _)| m * p).sum::<usize>();
        let gamma = gam_linalg::roundoff::accumulation_growth(evaluation_ops);
        let objective_resolution = gamma * row_objective_scale;
        let mut step = 1.0_f64;
        loop {
            self.assignment
                .project_row_coords(row, old_coords, coords_row)?;
            for (target_slot, value) in trial_delta.iter_mut().zip(delta.iter()) {
                *target_slot = step * value;
            }
            self.assignment
                .retract_row_coords(row, coords_row, trial_delta)?;
            // Evaluate f(trial) - f(old) directly. Near stationarity the
            // decrease is O(||g||^2), so subtracting two O(1) objective
            // values loses the Armijo signal at exactly sqrt(EPSILON).
            // For r = y-f and prediction change d, the data-loss increment
            // is -r'd + 1/2 d'd; the prior authority supplies equally stable
            // per-axis energy increments. Kahan accumulation preserves their
            // first-order cancellation in a wide output/coordinate block.
            let mut objective_delta = CompensatedSum::default();
            for accumulator in fitted_delta.iter_mut() {
                *accumulator = CompensatedSum::default();
            }
            for slot in 0..n_slots {
                let atom = support[slot] as usize;
                let slot_trial = &mut trial[slot];
                self.fill_active_eval(
                    row,
                    slot,
                    &coords_row[offsets[slot].clone()],
                    &mut slot_trial.phi,
                    &mut slot_trial.jet,
                    &mut slot_trial.decoded,
                    &mut slot_trial.jacobian,
                )?;
                for basis in 0..dims[slot].0 {
                    // Subtract basis values before multiplying by decoder
                    // coefficients. This cancels shared constant/intercept
                    // components before rounding, instead of subtracting two
                    // already-decoded O(1) predictions to recover an O(step)
                    // difference.
                    let phi_delta = trial[slot].phi[[0, basis]] - current[slot].phi[[0, basis]];
                    for output in 0..p {
                        fitted_delta[output].add(
                            phi_delta * self.atoms[atom].decoder_coefficients()[[basis, output]],
                        );
                    }
                }
            }
            for (output, delta_sum) in fitted_delta.iter().enumerate() {
                let fitted_delta = delta_sum.value();
                objective_delta
                    .add(fitted_delta.mul_add(0.5 * fitted_delta - residual[output], 0.0));
            }
            let mut coord_cursor = 0usize;
            for (slot, &atom) in support.iter().enumerate() {
                let atom = atom as usize;
                let periods = self.atom_ard_axis_periods(atom);
                for axis in 0..self.assignment.atom_coord_dim(atom) {
                    objective_delta.add(ArdAxisPrior::value_delta(
                        ard_precisions[atom][axis],
                        old_coords[coord_cursor],
                        coords_row[offsets[slot].start + axis],
                        periods[axis],
                    ));
                    coord_cursor += 1;
                }
            }
            let objective_delta = objective_delta.value();
            if objective_delta.is_finite() && objective_delta < best_objective_delta {
                best_objective_delta = objective_delta;
                best_step = step;
            }
            trial_fitted.fill(0.0);
            for slot_trial in trial.iter() {
                *trial_fitted += &slot_trial.decoded;
            }
            trial_residual.assign(&target.row(row));
            *trial_residual -= &*trial_fitted;
            let mut trial_gradient_max = 0.0_f64;
            let mut trial_gradient_band = 0.0_f64;
            for (slot, &atom) in support.iter().enumerate() {
                let atom = atom as usize;
                let periods = self.atom_ard_axis_periods(atom);
                let mut slot_gradient = Array1::<f64>::zeros(dims[slot].1);
                for axis in 0..dims[slot].1 {
                    let jacobian_row = trial[slot].jacobian.row(axis);
                    let prior_gradient = ArdAxisPrior::eval(
                        ard_precisions[atom][axis],
                        coords_row[offsets[slot].start + axis],
                        periods[axis],
                    )
                    .grad;
                    slot_gradient[axis] = -jacobian_row.dot(&*trial_residual) + prior_gradient;
                    let terms = jacobian_row
                        .iter()
                        .zip(trial_residual.iter())
                        .map(|(jet, residual_cell)| (jet * residual_cell).abs())
                        .sum::<f64>()
                        + prior_gradient.abs();
                    trial_gradient_band = trial_gradient_band.max(gradient_gamma * terms);
                }
                // Compared with `raw_gradient_max`, so measured the same way (#4006).
                let (_, projected) = self.slot_feasible_gradient(
                    atom,
                    &coords_row[offsets[slot].clone()],
                    &slot_gradient,
                )?;
                trial_gradient_max = projected
                    .iter()
                    .fold(trial_gradient_max, |max, value| max.max(value.abs()));
            }
            // A step is taken only on a resolved change: the row objective falls by more than
            // its rounding band, or it ties inside that band while the gradient falls by more
            // than the two gradients' rounding bands. No fraction of the predicted decrease is
            // asked for (#2469).
            let resolved_decrease =
                objective_delta.is_finite() && objective_delta < -objective_resolution;
            let resolved_gradient_tie = objective_delta.is_finite()
                && objective_delta.abs() <= objective_resolution
                && trial_gradient_max
                    < raw_gradient_max - (raw_gradient_band + trial_gradient_band);
            if resolved_decrease || resolved_gradient_tie {
                moved = true;
                break;
            }
            // Past this rung the step's whole first-order change `step·rhsᵀδ` is within
            // the objective's round-off resolution, so neither test can tell a smaller
            // step from the current point. The negated comparison also stops on NaN.
            if !(step * directional > objective_resolution) {
                break;
            }
            step *= 0.5;
        }
        if !moved {
            self.assignment
                .project_row_coords(row, old_coords, coords_row)?;
            log::trace!(
                "coordinate row {row}: no step shows (rhs_dot_delta={directional:.3e}, \
                 delta_max={delta_max:.3e}, objective resolution {objective_resolution:.3e}, \
                 best_step={best_step:.3e}, best_objective_delta={best_objective_delta:.3e}, \
                 gradient={raw_gradient_max:.3e})"
            );
        }
        Ok(moved)
    }

    /// One support slot's coordinate first-order optimality measure `P g` and its
    /// projector `P`: the ambient coordinate gradient `gradient` of an `atom` block
    /// at `point`, restricted to the block's linearized feasible update space.
    ///
    /// On a sphere or at an interval endpoint the ambient gradient keeps the
    /// constraint's normal (multiplier) component, which stays non-zero at a
    /// constrained stationary point whose residual does not vanish. Certifying it
    /// refused a Riemannian stationary sphere row forever (#4006: ambient
    /// `|g| = 1.40e-3`, tangent `6.0e-16`). A flat chart has `P = I`.
    fn slot_feasible_gradient(
        &self,
        atom: usize,
        point: &[f64],
        gradient: &Array1<f64>,
    ) -> Result<(Array2<f64>, Array1<f64>), String> {
        let projector =
            self.assignment
                .atom_gradient_tangent_projector(atom, point, gradient.view())?;
        let projected = projector.dot(gradient);
        Ok((projector, projected))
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

    /// Solve these rows' coordinates on fixed decoders, and return the number of sweeps.
    ///
    /// No row depends on another, so the sweeps go on until none moves. A row rests when its
    /// gradient is within `tolerance` of its own scale, or when no step changes its objective
    /// or its gradient by more than their rounding. Every step makes such a change and the
    /// objective is bounded below, so the sweeps end without a budget (#2469, SPEC rule 23).
    fn solve_coordinates(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        tolerance: f64,
        trust_radius: f64,
    ) -> Result<usize, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::solve_coordinates: target {:?} != ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        let mut sweeps = 1;
        while self.coordinate_sweep(target, ard_precisions, trust_radius, tolerance)? {
            sweeps += 1;
        }
        Ok(sweeps)
    }
}

#[cfg(test)]
#[path = "support_term_tests.rs"]
mod tests;
