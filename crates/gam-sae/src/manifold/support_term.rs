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
    /// Per-atom axis periodicity, resolved ONCE at construction (#2575).
    ///
    /// `SaeAssignmentState::atom_axis_periods` builds a fresh `Vec` on every
    /// call, and the ARD prior needs it at every `(row, slot, axis)` — including
    /// each time a row's coordinates are tried.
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
