//! Canonical support-sparse curved term and fixed-point inner solve.
//!
//! Hard-TopK gates are read-only binary support. Consequently a row's only
//! live local parameters are the heterogeneous coordinates
//! `concat_{k in S_i} t_ik`; no gate/logit coordinate exists. This term owns
//! that representation directly and evaluates basis values and analytic jets
//! only for active `(row, atom)` pairs.

use crate::assignment::AssignmentMode;
use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
use gam_math::sparse_grid::CompensatedSum;
use ndarray::{Array1, Array2, ArrayView2};
use rayon::prelude::*;
use std::ops::Range;
use std::sync::Arc;

use super::*;

#[path = "support_exact_arrow.rs"]
mod exact_arrow;
#[path = "support_fixed_point.rs"]
mod fixed_point;

use exact_arrow::{ExactHessian, least_shift};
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

#[derive(Debug, Clone, PartialEq)]
pub struct SaeSupportCoordinateFixedPointReport {
    pub iterations: usize,
    pub objective: f64,
    pub coordinate_l2: f64,
    pub coordinate_max_abs: f64,
    pub max_recurrence_change: f64,
    /// True only after two complete frozen-decoder coordinate cycles recur at
    /// the raw coordinate stationarity point.
    pub recurred: bool,
}

/// Reusable storage for ONE active `(row, slot)` evaluation (#2575).
///
/// Every read-only pass over the active set — reconstruct, the raw KKT
/// reductions, the penalized objective, the decoder sweep's normal equations,
/// the arrow assembly — needs the same four arrays for each `(row, slot)` pair:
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

#[derive(Clone)]
struct SupportBasisBlock {
    beta_offset: usize,
    phi: Array1<f64>,
}

#[derive(Clone)]
struct SupportLinearizedRow {
    blocks: Vec<SupportBasisBlock>,
    jacobian: Array2<f64>,
}

#[derive(Clone)]
struct SupportBetaOperator {
    rows: Vec<SupportLinearizedRow>,
    /// For each atom, the `(row, block)` pairs touching it, in INCREASING row
    /// order. `apply`'s scatter walks this, and the ordering is load-bearing:
    /// it reproduces the serial sweep's accumulation order for every output
    /// element, which is what makes the fan-out bit-identical rather than
    /// merely deterministic.
    atom_blocks: Vec<Vec<(u32, u32)>>,
    beta_offsets: Vec<usize>,
    basis_sizes: Vec<usize>,
    penalties: Vec<Array2<f64>>,
    lambda_smooth: Vec<f64>,
    output_dim: usize,
    beta_dim: usize,
}

impl SupportBetaOperator {
    fn apply(&self, vector: ndarray::ArrayView1<'_, f64>, out: &mut Array1<f64>) {
        assert_eq!(
            vector.len(),
            self.beta_dim,
            "SupportBetaOperator input width must equal its declared beta dimension"
        );
        assert_eq!(
            out.len(),
            self.beta_dim,
            "SupportBetaOperator output width must equal its declared beta dimension"
        );
        use rayon::prelude::*;
        let width = self.output_dim;

        // PASS A -- gather, one independent P-wide slot per row. Each row writes
        // only its own slot, so there is no sharing to synchronise and each
        // element accumulates in the serial order.
        let mut gathered = vec![0.0_f64; self.rows.len() * width];
        gathered
            .par_chunks_mut(width)
            .zip(self.rows.par_iter())
            .for_each(|(slot, row)| {
                for block in &row.blocks {
                    for basis in 0..block.phi.len() {
                        let base = block.beta_offset + basis * width;
                        for channel in 0..width {
                            slot[channel] += block.phi[basis] * vector[base + channel];
                        }
                    }
                }
            });

        // PASS B -- scatter, one independent output block per atom. Atoms own
        // disjoint ranges of `out`, and each atom's rows are visited in
        // increasing row order, so every output element sums its contributions
        // in exactly the order the serial sweep did.
        let atom_outputs: Vec<Vec<f64>> = self
            .atom_blocks
            .par_iter()
            .enumerate()
            .map(|(atom, entries)| {
                let mut buffer = vec![0.0_f64; self.basis_sizes[atom] * width];
                for &(row_index, block_index) in entries {
                    let block = &self.rows[row_index as usize].blocks[block_index as usize];
                    let start = row_index as usize * width;
                    let slot = &gathered[start..start + width];
                    for basis in 0..block.phi.len() {
                        let target = basis * width;
                        for channel in 0..width {
                            buffer[target + channel] += block.phi[basis] * slot[channel];
                        }
                    }
                }
                buffer
            })
            .collect();

        out.fill(0.0);
        for (atom, buffer) in atom_outputs.iter().enumerate() {
            let offset = self.beta_offsets[atom];
            for (index, value) in buffer.iter().enumerate() {
                out[offset + index] += value;
            }
        }
        for atom in 0..self.penalties.len() {
            let lambda = self.lambda_smooth[atom];
            let m = self.basis_sizes[atom];
            let offset = self.beta_offsets[atom];
            for left in 0..m {
                for right in 0..m {
                    let weight = lambda * self.penalties[atom][[left, right]];
                    for channel in 0..self.output_dim {
                        out[offset + left * self.output_dim + channel] +=
                            weight * vector[offset + right * self.output_dim + channel];
                    }
                }
            }
        }
    }

    fn htbeta_forward(
        &self,
        row: usize,
        vector: ndarray::ArrayView1<'_, f64>,
        out: &mut Array1<f64>,
    ) {
        let linearized = &self.rows[row];
        let mut output = vec![0.0; self.output_dim];
        for block in &linearized.blocks {
            for basis in 0..block.phi.len() {
                let base = block.beta_offset + basis * self.output_dim;
                for channel in 0..self.output_dim {
                    output[channel] += block.phi[basis] * vector[base + channel];
                }
            }
        }
        out.fill(0.0);
        for axis in 0..linearized.jacobian.nrows() {
            for channel in 0..self.output_dim {
                out[axis] += linearized.jacobian[[axis, channel]] * output[channel];
            }
        }
    }

    fn htbeta_transpose(
        &self,
        row: usize,
        vector: ndarray::ArrayView1<'_, f64>,
        out: &mut Array1<f64>,
    ) {
        let linearized = &self.rows[row];
        let mut output = vec![0.0; self.output_dim];
        for axis in 0..linearized.jacobian.nrows() {
            for channel in 0..self.output_dim {
                output[channel] += linearized.jacobian[[axis, channel]] * vector[axis];
            }
        }
        for block in &linearized.blocks {
            for basis in 0..block.phi.len() {
                let base = block.beta_offset + basis * self.output_dim;
                for channel in 0..self.output_dim {
                    out[base + channel] += block.phi[basis] * output[channel];
                }
            }
        }
    }

    /// Guaranteed upper bounds on `‖H_tβ^(r)‖₂` of [`Self::htbeta_forward`], which is
    /// `jacobian_r · J_r` for the gather `J_r` over the row's basis blocks (#2627):
    /// `‖jacobian_r‖_F · √(‖J_r‖_∞·‖J_r‖₁)`, with the gather factor from
    /// [`super::kronecker::gather_norm_squared_upper_bound`].
    fn row_norm_bounds(&self) -> Arc<[f64]> {
        let width = self.output_dim;
        let bounds: Vec<f64> =
            self.rows
                .iter()
                .map(|row| {
                    let mut support: Vec<(usize, f64)> =
                        row.blocks
                            .iter()
                            .flat_map(|block| {
                                block.phi.iter().enumerate().map(move |(basis, &phi)| {
                                    (block.beta_offset + basis * width, phi)
                                })
                            })
                            .collect();
                    let gather_squared =
                        super::kronecker::gather_norm_squared_upper_bound(&mut support, width);
                    let mut jacobian_squares = 0.0_f64;
                    for &value in row.jacobian.iter() {
                        jacobian_squares += value * value;
                    }
                    let depth = (row.jacobian.len() + 1) + (2 * support.len() + 2) + 1;
                    gam_solve::arrow_schur::guaranteed_norm_upper_bound(
                        jacobian_squares.sqrt() * gather_squared.sqrt(),
                        depth,
                    )
                })
                .collect();
        Arc::from(bounds.into_boxed_slice())
    }

    /// The cross block's declaration for `set_row_htbeta_operator` (#2627):
    /// [`Self::row_norm_bounds`] and the apply depth. [`Self::htbeta_forward`] gathers over
    /// the row's basis blocks (`b_r` terms per channel) and applies the Jacobian
    /// (`output_dim` terms), so its depth is `b_r + output_dim`.
    /// [`Self::htbeta_transpose`] accumulates `jacobianᵀ v` (`d_r` terms) and scatters
    /// `φ·output` into each β entry once per covering basis (at most `b_r` additions after
    /// the product), so its depth is `d_r + b_r + 1`.
    fn htbeta_declaration(&self) -> gam_solve::arrow_schur::RowHtbetaDeclaration {
        let widest_basis = self
            .rows
            .iter()
            .map(|row| {
                row.blocks
                    .iter()
                    .map(|block| block.phi.len())
                    .sum::<usize>()
            })
            .max()
            .unwrap_or(0);
        let widest_latent = self
            .rows
            .iter()
            .map(|row| row.jacobian.nrows())
            .max()
            .unwrap_or(0);
        gam_solve::arrow_schur::RowHtbetaDeclaration {
            row_norm_bounds: self.row_norm_bounds(),
            apply_depth: widest_basis + self.output_dim.max(widest_latent) + 1,
        }
    }
}

/// #2576: the support `H_ββ` states its own blocks and diagonal. Behind the
/// closure adapter the block-Jacobi build probed it one column at a time, a full
/// `apply` over every row per column: k = 7680 applies per coupled step on the
/// 3000x48 chart (profile job 609002). Every method adds the same terms in the
/// order `apply` accumulates them, so the preconditioner it builds is unchanged.
impl gam_solve::arrow_schur::BetaPenaltyOp for SupportBetaOperator {
    fn dim(&self) -> usize {
        self.beta_dim
    }

    fn matvec(&self, x: &[f64], y: &mut [f64]) {
        let mut applied = Array1::<f64>::zeros(self.beta_dim);
        self.apply(ndarray::ArrayView1::from(x), &mut applied);
        for (target, value) in y.iter_mut().zip(applied.iter()) {
            *target += value;
        }
    }

    fn gradient(&self, beta: &[f64], out: &mut [f64]) {
        self.matvec(beta, out);
    }

    fn diagonal(&self, diag: &mut [f64]) {
        let width = self.output_dim;
        for row in &self.rows {
            for block in &row.blocks {
                for basis in 0..block.phi.len() {
                    let base = block.beta_offset + basis * width;
                    for channel in 0..width {
                        diag[base + channel] += block.phi[basis] * block.phi[basis];
                    }
                }
            }
        }
        for atom in 0..self.penalties.len() {
            let lambda = self.lambda_smooth[atom];
            let offset = self.beta_offsets[atom];
            for basis in 0..self.basis_sizes[atom] {
                for channel in 0..width {
                    diag[offset + basis * width + channel] +=
                        lambda * self.penalties[atom][[basis, basis]];
                }
            }
        }
    }

    fn block(
        &self,
        id: gam_solve::arrow_schur::BetaBlockId,
        offsets: &[Range<usize>],
        out: &mut Array2<f64>,
    ) {
        let range = &offsets[id.0];
        let width = self.output_dim;
        let overlaps = |start: usize, len: usize| start < range.end && start + len > range.start;
        let local =
            |index: usize| (range.start <= index && index < range.end).then(|| index - range.start);
        for row in &self.rows {
            for left in &row.blocks {
                if !overlaps(left.beta_offset, left.phi.len() * width) {
                    continue;
                }
                for right in &row.blocks {
                    if !overlaps(right.beta_offset, right.phi.len() * width) {
                        continue;
                    }
                    for li in 0..left.phi.len() {
                        for lj in 0..right.phi.len() {
                            let weight = left.phi[li] * right.phi[lj];
                            for channel in 0..width {
                                if let (Some(bi), Some(bj)) = (
                                    local(left.beta_offset + li * width + channel),
                                    local(right.beta_offset + lj * width + channel),
                                ) {
                                    out[[bi, bj]] += weight;
                                }
                            }
                        }
                    }
                }
            }
        }
        for atom in 0..self.penalties.len() {
            let offset = self.beta_offsets[atom];
            let m = self.basis_sizes[atom];
            if !overlaps(offset, m * width) {
                continue;
            }
            let lambda = self.lambda_smooth[atom];
            for left in 0..m {
                for right in 0..m {
                    let weight = lambda * self.penalties[atom][[left, right]];
                    for channel in 0..width {
                        if let (Some(bi), Some(bj)) = (
                            local(offset + left * width + channel),
                            local(offset + right * width + channel),
                        ) {
                            out[[bi, bj]] += weight;
                        }
                    }
                }
            }
        }
    }

    fn to_dense(&self) -> Array2<f64> {
        let mut dense = Array2::<f64>::zeros((self.beta_dim, self.beta_dim));
        self.block(
            gam_solve::arrow_schur::BetaBlockId(0),
            &[0..self.beta_dim],
            &mut dense,
        );
        dense
    }

    fn fingerprint(&self, hasher: &mut gam_runtime::warm_start::Fingerprinter) {
        hasher.write_str("sae-support-beta-operator-v1");
        hasher.write_usize(self.beta_dim);
        hasher.write_usize(self.output_dim);
        for row in &self.rows {
            hasher.write_usize(row.blocks.len());
            for block in &row.blocks {
                hasher.write_usize(block.beta_offset);
                for &value in block.phi.iter() {
                    hasher.write_f64(value);
                }
            }
        }
        for atom in 0..self.penalties.len() {
            hasher.write_usize(self.beta_offsets[atom]);
            hasher.write_usize(self.basis_sizes[atom]);
            hasher.write_f64(self.lambda_smooth[atom]);
            for &value in self.penalties[atom].iter() {
                hasher.write_f64(value);
            }
        }
    }

    /// `M = Σ_r |J_r|ᵀ|J_r| + ⊕_k |λ_k|·max(|S_k|, |S_k|ᵀ) ⊗ I_P` (#2627): the data
    /// Gram's gather and scatter read `|φ|`, and each smoothing block reads its own
    /// majorant, so `M ≥ |P|` and `M` is symmetric.
    fn accumulate_abs_majorant_matvec(&self, x: &[f64], out: &mut [f64]) -> usize {
        let width = self.output_dim;
        let mut slot = vec![0.0_f64; width];
        let mut widest_row = 0usize;
        let mut total_basis = 0usize;
        for row in &self.rows {
            slot.fill(0.0);
            let row_basis: usize = row.blocks.iter().map(|block| block.phi.len()).sum();
            widest_row = widest_row.max(row_basis);
            total_basis += row_basis;
            for block in &row.blocks {
                for basis in 0..block.phi.len() {
                    let weight = block.phi[basis].abs();
                    let base = block.beta_offset + basis * width;
                    for channel in 0..width {
                        slot[channel] += weight * x[base + channel];
                    }
                }
            }
            for block in &row.blocks {
                for basis in 0..block.phi.len() {
                    let weight = block.phi[basis].abs();
                    let base = block.beta_offset + basis * width;
                    for channel in 0..width {
                        out[base + channel] += weight * slot[channel];
                    }
                }
            }
        }
        let mut widest_penalty = 0usize;
        for atom in 0..self.penalties.len() {
            let lambda = self.lambda_smooth[atom].abs();
            let m = self.basis_sizes[atom];
            widest_penalty = widest_penalty.max(m);
            let offset = self.beta_offsets[atom];
            let penalty = &self.penalties[atom];
            for left in 0..m {
                for channel in 0..width {
                    let mut acc = 0.0_f64;
                    for right in 0..m {
                        acc += penalty[[left, right]]
                            .abs()
                            .max(penalty[[right, left]].abs())
                            * x[offset + right * width + channel];
                    }
                    out[offset + left * width + channel] += lambda * acc;
                }
            }
        }
        widest_row + total_basis + widest_penalty + 4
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

/// One row's atoms, their gates and their coordinates, slot by slot.
type RowSupport = (Vec<u32>, Vec<f64>, Vec<f64>);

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

/// Analytic geometry needed to differentiate the support lane's profiled
/// reduced-Schur Laplace term.  It is deliberately evaluation-local: every
/// entry is tied to one converged `(term, rho)` state and cannot survive a
/// support move or an outer probe.
struct SupportOuterDifferentialSlot {
    atom: usize,
    coordinate_offset: usize,
    beta_offset: usize,
    phi: Array1<f64>,
    jet: Array2<f64>,
    second_jet: Array3<f64>,
    /// The slot's exact prior curvature less the diagonal the majorizer carries.
    prior_hessian_remainder: Array2<f64>,
}

struct SupportOuterDifferentialRow {
    slots: Vec<SupportOuterDifferentialSlot>,
    jacobian: Array2<f64>,
    residual: Array1<f64>,
    prior_majorizer_derivative: Array1<f64>,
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
    /// `Σ_{a ∈ c} t[a]·∂V_a/∂t_a` per coordinate: the pairing of a coordinate-state
    /// vector with `∂(∇_t ℓ_pen)/∂u_c`, the right-hand side of the implicit
    /// state response to `u_c`.
    pub(crate) fn contract_gradient(
        &self,
        t: ndarray::ArrayView1<'_, f64>,
    ) -> Result<Array1<f64>, String> {
        let total = self.rows.iter().map(Vec::len).sum::<usize>();
        if t.len() != total {
            return Err(format!(
                "support ARD gradient contraction: state has {} coordinates, the prior {total}",
                t.len()
            ));
        }
        let mut out = Array1::<f64>::zeros(self.coordinates);
        for (value, entry) in t.iter().zip(self.rows.iter().flatten()) {
            if let Some(index) = entry.coordinate {
                out[index] += value * entry.grad;
            }
        }
        Ok(out)
    }
}

/// Fixed-state log-precision derivatives of the row and reduced Schur
/// log-determinants ([`SaeSupportSparseTerm::support_ard_logdet_channels`]).
pub(crate) struct SupportArdLogdetChannels {
    /// `Σ_i ∂log|H_tt^(i)|/∂u_c`.
    pub(crate) row_log_det: Array1<f64>,
    /// The bundle's `∂log|S|/∂u_c`.
    pub(crate) reduced_log_det: Array1<f64>,
    /// `[probe, coordinate]` Hutchinson samples of `reduced_log_det`, when measured.
    pub(crate) reduced_log_det_probe_samples: Option<Array2<f64>>,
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

fn support_arrow_cross_forward(
    system: &ArrowSchurSystem,
    row: usize,
    beta: ArrayView1<'_, f64>,
) -> Result<Array1<f64>, String> {
    let q = system.row_dims[row];
    let block = &system.rows[row];
    let use_dense = system.htbeta_dense_supplement || system.htbeta_matvec.is_none();
    let mut out = Array1::<f64>::zeros(q);
    if use_dense {
        if block.htbeta.dim() != (q, system.k) {
            return Err(format!(
                "support outer differential: row {row} H_tbeta shape {:?} != ({q}, {})",
                block.htbeta.dim(),
                system.k,
            ));
        }
        out += &block.htbeta.dot(&beta);
    }
    if let Some(operator) = system.htbeta_matvec.as_ref() {
        operator(row, beta, &mut out);
    }
    Ok(out)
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
        let support_k = match assignment.mode() {
            AssignmentMode::TopK { k } => k,
            other => {
                return Err(format!(
                    "SaeSupportSparseTerm::new requires hard TopK assignment state; got {other:?}"
                ));
            }
        };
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
            if support.len() > support_k || support.is_empty() {
                return Err(format!(
                    "SaeSupportSparseTerm::new: row {row} support width {} must be in 1..=top_k={support_k}",
                    support.len()
                ));
            }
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

    /// The fixed-state log-precision derivatives of the two Gauss–Newton
    /// log-determinants the criterion integrates (#3433).
    ///
    /// Only the row blocks carry `α`: `∂H_tt^(i)/∂u_c = D_c^(i)`, the majorizer
    /// diagonal on `c`'s entries, while `H_tβ` and `H_ββ` are precision-free. So
    /// - `∂log|H_tt^(i)|/∂u_c = tr(H_tt^(i)⁻¹ D_c^(i)) = Σ_{a ∈ c} (H_tt^(i)⁻¹)_aa·D_aa`;
    /// - `∂S/∂u_c = Σ_i H_βt^(i) H_tt^(i)⁻¹ D_c^(i) H_tt^(i)⁻¹ H_tβ^(i)`, and the bundle
    ///   contracts it as `(1/r)·Σ_z zᵀ ∂S z = (1/r)·Σ_z Σ_i Σ_{a ∈ c} D_aa·v_a²` with
    ///   `v = H_tt^(i)⁻¹ H_tβ^(i) z`, the representation the value's own `log|S|`
    ///   has, and the one [`RationalLogdetDerivativeBundle::directional_derivative`]
    ///   applies. One pass over the bundle prices every coordinate at once.
    ///
    /// With `measure` on the rational route, `reduced_log_det_probe_samples[j, c]`
    /// is probe `j`'s own sample `w·Σ_{z ∈ probe j} zᵀ ∂S_c z`, the deflation share
    /// left out as [`RationalLogdetDerivativeBundle::per_probe_directional_derivatives`]
    /// leaves it out.
    pub(crate) fn support_ard_logdet_channels(
        &self,
        system: &ArrowSchurSystem,
        entries: &SupportArdPriorEntries,
        bundle: &RationalLogdetDerivativeBundle,
        measure: bool,
    ) -> Result<SupportArdLogdetChannels, String> {
        let n_rows = system.row_dims.len();
        if entries.rows.len() != n_rows || system.rows.len() != n_rows {
            return Err(format!(
                "support ARD log-det channels: {} entry rows for a {n_rows}-row system",
                entries.rows.len()
            ));
        }
        let mut offset = 0usize;
        for (row, row_entries) in entries.rows.iter().enumerate() {
            if row_entries.len() != system.row_dims[row] || system.row_offsets[row] != offset {
                return Err(format!(
                    "support ARD log-det channels: row {row} has {} prior entries at offset \
                     {offset}, its block {} coordinates at offset {}",
                    row_entries.len(),
                    system.row_dims[row],
                    system.row_offsets[row]
                ));
            }
            offset += row_entries.len();
        }
        let vectors = bundle.vectors.as_slice();
        if vectors.is_empty()
            || vectors
                .iter()
                .any(|vector| vector.len() != system.k || vector.iter().any(|value| !value.is_finite()))
        {
            return Err(format!(
                "support ARD log-det channels require a non-empty bundle of finite vectors of \
                 border width {}",
                system.k
            ));
        }
        let factors = CpuBatchedBlockSolver
            .factor_blocks(&system.rows, 0.0, system.d, true)
            .map_err(|error| format!("support ARD log-det channels row factorization: {error}"))?;
        let coordinates = entries.coordinates;
        let mut row_log_det = Array1::<f64>::zeros(coordinates);
        for (row, row_entries) in entries.rows.iter().enumerate() {
            let q = system.row_dims[row];
            let inverse = CpuBatchedBlockSolver
                .solve_block_matrix(factors.factor(row), Array2::<f64>::eye(q).view());
            for (local, entry) in row_entries.iter().enumerate() {
                if let Some(index) = entry.coordinate {
                    row_log_det[index] += inverse[[local, local]] * entry.majorizer;
                }
            }
        }
        // `Σ_{z ∈ vectors[range]} zᵀ ∂S_c z` for every `c`, folded over the
        // length-only tree so the sum does not depend on thread count.
        let schur_quadratic = |range: Range<usize>| -> Result<Array1<f64>, String> {
            gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
                range.len(),
                |block: Range<usize>| -> Result<Array1<f64>, String> {
                    let mut out = Array1::<f64>::zeros(coordinates);
                    for vector in &vectors[range.start + block.start..range.start + block.end] {
                        for (row, row_entries) in entries.rows.iter().enumerate() {
                            let cross = support_arrow_cross_forward(system, row, vector.view())?;
                            let solved = CpuBatchedBlockSolver
                                .solve_block_vector(factors.factor(row), cross.view());
                            for (local, entry) in row_entries.iter().enumerate() {
                                if let Some(index) = entry.coordinate {
                                    out[index] +=
                                        entry.majorizer * solved[local] * solved[local];
                                }
                            }
                        }
                    }
                    Ok(out)
                },
                |mut left: Array1<f64>, right: Array1<f64>| -> Result<Array1<f64>, String> {
                    left += &right;
                    Ok(left)
                },
            )?
            .ok_or_else(|| "support ARD log-det channels folded no bundle vector".to_string())
        };
        let reduced_log_det =
            schur_quadratic(0..vectors.len())? * (1.0 / vectors.len() as f64);
        let probes = bundle.hutchinson_probe_count();
        let reduced_log_det_probe_samples = if measure && probes > 0 {
            let weight = bundle.probe_sample_weight();
            let nodes = bundle.evaluation_metrics().node_count;
            let mut samples = Array2::<f64>::zeros((probes, coordinates));
            for probe in 0..probes {
                if bundle.probe_vectors(probe).is_none_or(<[Array1<f64>]>::is_empty) {
                    return Err(format!("support ARD log-det channels: probe {probe} has no vectors"));
                }
                let sample = schur_quadratic(probe * nodes..(probe + 1) * nodes)? * weight;
                samples.row_mut(probe).assign(&sample);
            }
            Some(samples)
        } else {
            None
        };
        if row_log_det
            .iter()
            .chain(reduced_log_det.iter())
            .chain(reduced_log_det_probe_samples.iter().flatten())
            .any(|value| !value.is_finite())
        {
            return Err("support ARD log-det channels are non-finite".to_string());
        }
        Ok(SupportArdLogdetChannels {
            row_log_det,
            reduced_log_det,
            reduced_log_det_probe_samples,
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

    /// Total width of the compact coordinate state `T` — the concatenation of
    /// every row's active coordinate block.
    pub(crate) fn coordinate_state_len(&self) -> usize {
        (0..self.n_obs())
            .map(|row| self.assignment.coords_row(row).len())
            .sum()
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

    /// Route new rows against this fitted decoder without constructing a
    /// `rows × K` score matrix. Candidate reconstruction improvements are
    /// streamed one atom at a time and only the best `support_k` candidates,
    /// including their heterogeneous coordinates, survive for each row.
    pub fn reroute_fixed_decoder(
        &self,
        target: ArrayView2<'_, f64>,
        support_k: usize,
        random_state: u64,
    ) -> Result<Self, String> {
        let zero_prior: Vec<Vec<f64>> = self
            .atoms
            .iter()
            .map(|atom| vec![0.0_f64; atom.latent_dim()])
            .collect();
        self.reroute_fixed_decoder_ard(target, support_k, random_state, &zero_prior)
    }

    /// [`Self::reroute_fixed_decoder`] scoring the coordinate prior too, so the
    /// greedy step and the caller's acceptance test agree on the objective.
    pub fn reroute_fixed_decoder_ard(
        &self,
        target: ArrayView2<'_, f64>,
        support_k: usize,
        random_state: u64,
        ard_precisions: &[Vec<f64>],
    ) -> Result<Self, String> {
        if ard_precisions.len() != self.k_atoms() {
            return Err(format!(
                "reroute_fixed_decoder_ard: ard_precisions length {} must equal K={}",
                ard_precisions.len(),
                self.k_atoms()
            ));
        }
        if target.ncols() != self.output_dim || target.nrows() == 0 {
            return Err(format!(
                "SaeSupportSparseTerm::reroute_fixed_decoder: target {:?} must have positive rows and P={}",
                target.dim(),
                self.output_dim
            ));
        }
        if support_k == 0 || support_k > self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm::reroute_fixed_decoder requires 1 <= support_k <= K={}; got {support_k}",
                self.k_atoms()
            ));
        }
        if target.iter().any(|value| !value.is_finite()) {
            return Err(
                "SaeSupportSparseTerm::reroute_fixed_decoder: target contains a non-finite value"
                    .into(),
            );
        }

        struct Candidate {
            atom: usize,
            score: f64,
            coords: Vec<f64>,
        }
        let better = |left: &Candidate, right: &Candidate| {
            left.score > right.score || (left.score == right.score && left.atom < right.atom)
        };
        // Each row's routing reads only that row and the frozen decoders, so the
        // sweep is parallel by construction; an indexed `collect` restores row
        // order, making the result identical to the serial sweep it replaces.
        // This is the dominant cost of an out-of-sample reconstruct -- it scores
        // every atom against every row -- and it was leaving a 30-core box at
        // load 10.
        // ---- residual-greedy (OMP) routing --------------------------------
        // Marginal top-s is not the right selection rule for a K > P dictionary:
        // the atoms are necessarily coherent (Welch), so the s best-individually
        // atoms are near-duplicates and span far less than the s best jointly.
        // Greedy against the running residual fixes that; the chart argmax is
        // taken on a grid so the score is a property of the atom's image rather
        // than of its index.
        // One trial coordinate per basis coefficient. A basis carrying `m`
        // coefficients cannot resolve more than about `m` independent features
        // along its chart, so `m` is the basis's own resolution rather than a
        // tuning constant. Atoms may carry different widths, so slots are
        // addressed through a prefix offset instead of a uniform stride.
        //
        // Multi-axis atoms fall through to the marginal path below: a product
        // grid is exponential in the latent dimension, and the overcomplete
        // lane this serves admits 1-D charts.
        if self.atoms.iter().all(|atom| atom.latent_dim() == 1) {
            let k_atoms = self.k_atoms();
            let mut grid_offset = Vec::with_capacity(k_atoms + 1);
            let mut slot_atom = Vec::new();
            let mut slots = 0usize;
            for (atom_index, atom) in self.atoms.iter().enumerate() {
                grid_offset.push(slots);
                let width = atom.basis_size().max(2);
                slot_atom.extend(std::iter::repeat(atom_index).take(width));
                slots += width;
            }
            grid_offset.push(slots);
            let mut gamma = Array2::<f64>::zeros((slots, self.output_dim));
            let mut theta = vec![0.0_f64; slots];
            for (atom_index, atom) in self.atoms.iter().enumerate() {
                let evaluator = atom
                    .basis_evaluator
                    .as_ref()
                    .ok_or_else(|| format!("reroute omp: atom {atom_index} has no evaluator"))?;
                let width = grid_offset[atom_index + 1] - grid_offset[atom_index];
                for g in 0..width {
                    // A periodic cell's endpoints are the same point, so its grid takes
                    // cell centres.
                    let t = if matches!(atom.basis_kind(), SaeAtomBasisKind::Periodic) {
                        (g as f64 + 0.5) / width as f64
                    } else {
                        // Half-open, as it has always been. The closed form
                        // drops `t = 0` at width 2, and `gamma(0) = b0` is the
                        // grid point nearest every row's optimum for a `linear`
                        // atom -- routed coordinates sit in about [-0.02, 0.02]
                        // while this grid spans [-1, 1]. Its gain is a lower
                        // bound on the exact gain, so removing it can only cost.
                        // The real fix for these atoms is the closed-form
                        // optimal-`t` gain, not a redistribution of two points.
                        -1.0 + 2.0 * (g as f64 / width as f64)
                    };
                    let coordinate = Array2::from_shape_vec((1, 1), vec![t])
                        .map_err(|error| format!("reroute grid: {error}"))?;
                    let (phi, _) = evaluator.evaluate(coordinate.view())?;
                    let decoded = phi.row(0).dot(atom.decoder_coefficients());
                    let slot = grid_offset[atom_index] + g;
                    for channel in 0..self.output_dim {
                        gamma[[slot, channel]] = decoded[channel];
                    }
                    theta[slot] = t;
                }
            }
            let self_term: Vec<f64> = (0..slots)
                .map(|slot| {
                    (0..self.output_dim)
                        .map(|c| gamma[[slot, c]] * gamma[[slot, c]])
                        .sum::<f64>()
                })
                .collect();
            // `2 * V(alpha, t)` -- the prior the objective charges for placing a
            // row at this chart coordinate, on the same scale as `gain`.
            let prior_term: Vec<f64> = (0..slots)
                .map(|slot| {
                    let atom_index = slot_atom[slot];
                    let period = self.atom_ard_axis_periods(atom_index)[0];
                    2.0 * ArdAxisPrior::eval(ard_precisions[atom_index][0], theta[slot], period)
                        .value
                })
                .collect();

            let routed: Vec<RowSupport> = (0..target.nrows())
                .into_par_iter()
                .map(|row| {
                    let mut residual: Vec<f64> =
                        (0..self.output_dim).map(|c| target[[row, c]]).collect();
                    let mut taken = vec![false; k_atoms];
                    let mut picked: Vec<(usize, f64, f64)> = Vec::with_capacity(support_k);
                    for _ in 0..support_k {
                        let mut best_gain = f64::NEG_INFINITY;
                        let mut best_atom = usize::MAX;
                        let mut best_theta = 0.0;
                        let mut best_slot = 0usize;
                        for atom_index in 0..k_atoms {
                            if taken[atom_index] {
                                continue;
                            }
                            for slot in grid_offset[atom_index]..grid_offset[atom_index + 1] {
                                let mut cross = 0.0;
                                for c in 0..self.output_dim {
                                    cross += residual[c] * gamma[[slot, c]];
                                }
                                let gain = 2.0 * cross - self_term[slot] - prior_term[slot];
                                if gain > best_gain {
                                    best_gain = gain;
                                    best_atom = atom_index;
                                    best_theta = theta[slot];
                                    best_slot = slot;
                                }
                            }
                        }
                        if best_atom == usize::MAX {
                            break;
                        }
                        taken[best_atom] = true;
                        for c in 0..self.output_dim {
                            residual[c] -= gamma[[best_slot, c]];
                        }
                        picked.push((best_atom, best_gain, best_theta));
                    }
                    picked.sort_by_key(|entry| entry.0);
                    (
                        picked.iter().map(|e| e.0 as u32).collect::<Vec<u32>>(),
                        picked.iter().map(|e| e.1).collect::<Vec<f64>>(),
                        picked.iter().map(|e| e.2).collect::<Vec<f64>>(),
                    )
                })
                .collect();

            return self.with_supports(support_k, routed);
        }
        let per_row: Vec<RowSupport> = target
            .axis_iter(ndarray::Axis(0))
            .into_par_iter()
            .map(|row| -> Result<RowSupport, String> {
            let mut selected = Vec::<Candidate>::with_capacity(support_k);
            for (atom_index, atom) in self.atoms.iter().enumerate() {
                // The hashed coordinate is only a stand-in for "where on this atom's
                // curve does this row sit". Scoring an atom at an arbitrary point
                // makes selection near-uncorrelated with which atoms can actually
                // represent the row, so a 1-D atom searches its own curve at the
                // basis's resolution before being scored. A multi-axis atom, whose
                // product grid is exponential, searches where its own rows sit.
                let route_grid = atom.basis_size().max(2);
                let candidate_coords = if atom.latent_dim() == 1 {
                    let periodic = matches!(
                        atom.basis_kind(),
                        super::SaeAtomBasisKind::Periodic
                    );
                    let mut best_t = 0.0_f64;
                    let mut best_s = f64::NEG_INFINITY;
                    for g in 0..route_grid {
                        let frac = g as f64 / route_grid as f64;
                        let t_try = if periodic { frac } else { -1.0 + 2.0 * frac };
                        let c_try = Array2::from_shape_vec((1, 1), vec![t_try])
                            .map_err(|error| format!("reroute grid: {error}"))?;
                        if let Some(ev) = atom.basis_evaluator.as_ref() {
                            let (phi_try, _) = ev.evaluate(c_try.view())?;
                            let dec = phi_try.row(0).dot(atom.decoder_coefficients());
                            let s_try: f64 = row
                                .iter()
                                .zip(dec.iter())
                                .map(|(truth, fit)| 2.0 * truth * fit - fit * fit)
                                .sum();
                            if s_try > best_s {
                                best_s = s_try;
                                best_t = t_try;
                            }
                        }
                    }
                    vec![best_t]
                } else {
                    // One trial per basis coefficient, the 1-D grid's resolution rule,
                    // taken evenly from the coordinates this atom's own rows converged to:
                    // points on its manifold, where its image is used, in any units.
                    let own = &self.atom_rows[atom_index];
                    let trials = atom.basis_size().max(2).min(own.len());
                    let phase = gam_linalg::utils::splitmix64_hash(
                        random_state.wrapping_add(atom_index as u64),
                    ) as usize;
                    let mut best_s = f64::NEG_INFINITY;
                    let mut best_cand = atom
                        .basis_kind()
                        .latent_manifold(atom.latent_dim())
                        .project_point(Array1::<f64>::zeros(atom.latent_dim()).view())
                        .to_vec();
                    for trial in 0..trials {
                        let (own_row, own_slot) =
                            own[(phase % own.len() + trial * own.len() / trials) % own.len()];
                        let cand = self.assignment.coords_for_slot(own_row, own_slot).to_vec();
                        let c_try =
                            Array2::from_shape_vec((1, atom.latent_dim()), cand.clone())
                                .map_err(|error| {
                                    format!("reroute d>=2 trial: {error}")
                                })?;
                        if let Some(ev) = atom.basis_evaluator.as_ref() {
                            let (phi_try, _) = ev.evaluate(c_try.view())?;
                            let dec = phi_try.row(0).dot(atom.decoder_coefficients());
                            let s_try: f64 = row
                                .iter()
                                .zip(dec.iter())
                                .map(|(truth, fit)| 2.0 * truth * fit - fit * fit)
                                .sum();
                            if s_try > best_s {
                                best_s = s_try;
                                best_cand = cand;
                            }
                        }
                    }
                    best_cand
                };
                let coordinate =
                    Array2::from_shape_vec((1, atom.latent_dim()), candidate_coords.clone())
                        .map_err(|error| {
                            format!("SaeSupportSparseTerm::reroute_fixed_decoder: {error}")
                        })?;
                let evaluator = atom.basis_evaluator.as_ref().ok_or_else(|| {
                    format!(
                        "SaeSupportSparseTerm::reroute_fixed_decoder: atom {atom_index} has no evaluator"
                    )
                })?;
                let (phi, _) = evaluator.evaluate(coordinate.view())?;
                let decoded = phi.row(0).dot(atom.decoder_coefficients());
                let score = row
                    .iter()
                    .zip(decoded.iter())
                    .map(|(truth, fit)| 2.0 * truth * fit - fit * fit)
                    .sum::<f64>();
                let candidate = Candidate {
                    atom: atom_index,
                    score,
                    coords: candidate_coords,
                };
                if selected.len() < support_k {
                    selected.push(candidate);
                } else {
                    let mut worst = 0usize;
                    for slot in 1..selected.len() {
                        if better(&selected[worst], &selected[slot]) {
                            worst = slot;
                        }
                    }
                    if better(&candidate, &selected[worst]) {
                        selected[worst] = candidate;
                    }
                }
            }
            selected.sort_by_key(|candidate| candidate.atom);
            let row_indices: Vec<u32> =
                selected.iter().map(|candidate| candidate.atom as u32).collect();
            let row_gates: Vec<f64> =
                selected.iter().map(|candidate| candidate.score).collect();
            let row_coords: Vec<f64> = selected
                .into_iter()
                .flat_map(|candidate| candidate.coords)
                .collect();
            Ok((row_indices, row_gates, row_coords))
            })
            .collect::<Result<Vec<_>, String>>()?;
        self.with_supports(support_k, per_row)
    }

    /// These atoms with other rows, or the same rows on other supports.
    fn with_supports(&self, support_k: usize, rows: Vec<RowSupport>) -> Result<Self, String> {
        let n_rows = rows.len();
        let mut indices = Vec::with_capacity(n_rows);
        let mut gate_params = Vec::with_capacity(n_rows);
        let mut coords = Vec::with_capacity(n_rows);
        for (row_indices, row_gates, row_coords) in rows {
            indices.push(row_indices);
            gate_params.push(row_gates);
            coords.push(row_coords);
        }
        let atom_specs = self
            .atoms
            .iter()
            .map(|template| SaeAssignmentAtomSpec {
                latent_dim: template.latent_dim(),
                manifold: template.basis_kind().latent_manifold(template.latent_dim()),
                retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
            })
            .collect();
        let assignment = SaeAssignmentState::from_topk_support_heterogeneous(
            n_rows,
            self.k_atoms(),
            support_k,
            atom_specs,
            indices,
            gate_params,
            coords,
        )?;
        Self::new(self.atoms.clone(), assignment)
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

    /// Assemble the exact support-row Gauss-Newton Arrow system. `H_bb` and
    /// every `H_tb` row are installed as sparse matvec/adjoint operators; the
    /// only resident row matrices are `q_i×q_i`, with
    /// `q_i = sum_{k in S_i} d_k`.
    pub fn assemble_arrow_schur(
        &self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<ArrowSchurSystem, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::assemble_arrow_schur: target {:?} != ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        self.validate_smoothing(lambda_smooth)?;
        if ard_precisions.len() != self.k_atoms() {
            return Err(format!(
                "SaeSupportSparseTerm::assemble_arrow_schur: ARD blocks {} != K={}",
                ard_precisions.len(),
                self.k_atoms()
            ));
        }
        for (atom, values) in ard_precisions.iter().enumerate() {
            if values.len() != self.assignment.atom_coord_dim(atom)
                || values
                    .iter()
                    .any(|value| !value.is_finite() || *value <= 0.0)
            {
                return Err(format!(
                    "SaeSupportSparseTerm::assemble_arrow_schur: atom {atom} ARD must contain {} finite positive precisions",
                    self.assignment.atom_coord_dim(atom)
                ));
            }
        }
        let (beta_offsets, beta_dim) = self.beta_layout()?;
        let row_layout = SaeRowLayout::from_assignment_state(&self.assignment)?;
        let per_row_dims = (0..self.n_obs())
            .map(|row| row_layout.row_q_active(row))
            .collect::<Vec<_>>();
        let mut system = ArrowSchurSystem::new_with_per_row_dims_empty_hbb_and_htbeta_cols(
            per_row_dims,
            beta_dim,
            0,
        );
        let mut linearized_rows = Vec::with_capacity(self.n_obs());
        let mut hbb_diag = Array1::<f64>::zeros(beta_dim);
        // One evaluation scratch for the whole assembly (#2575); `blocks` still
        // owns a copy of each active basis row because the linearized operator
        // outlives this loop.
        let mut scratch = ActiveAtomScratch::default();
        for row in 0..self.n_obs() {
            let q = row_layout.row_q_active(row);
            let mut fitted = Array1::<f64>::zeros(self.output_dim);
            let mut jacobian = Array2::<f64>::zeros((q, self.output_dim));
            let mut blocks = Vec::with_capacity(self.assignment.support_indices(row).len());
            for slot in 0..self.assignment.support_indices(row).len() {
                let atom_idx = self.assignment.support_indices(row)[slot] as usize;
                self.fill_active(row, slot, &mut scratch)?;
                fitted += &scratch.decoded;
                let cursor = row_layout.coord_starts[row][slot];
                for axis in 0..scratch.jacobian.nrows() {
                    jacobian
                        .row_mut(cursor + axis)
                        .assign(&scratch.jacobian.row(axis));
                }
                let phi = scratch.phi_row();
                for basis in 0..phi.len() {
                    let base = beta_offsets[atom_idx] + basis * self.output_dim;
                    for channel in 0..self.output_dim {
                        hbb_diag[base + channel] += phi[basis] * phi[basis];
                    }
                }
                blocks.push(SupportBasisBlock {
                    beta_offset: beta_offsets[atom_idx],
                    phi: phi.to_owned(),
                });
            }
            let residual = &target.row(row) - &fitted;
            system.rows[row].htt.assign(&jacobian.dot(&jacobian.t()));
            system.rows[row].gt.assign(&(-jacobian.dot(&residual)));
            let periods = self
                .assignment
                .support_indices(row)
                .iter()
                .flat_map(|&atom| self.atom_ard_axis_periods(atom as usize).iter().copied())
                .collect::<Vec<_>>();
            let mut coord_cursor = 0usize;
            for (slot, &atom) in self.assignment.support_indices(row).iter().enumerate() {
                let atom = atom as usize;
                for axis in 0..self.assignment.atom_coord_dim(atom) {
                    let coordinate = self.assignment.coords_for_slot(row, slot)[axis];
                    let prior = ArdAxisPrior::eval(
                        ard_precisions[atom][axis],
                        coordinate,
                        periods[coord_cursor],
                    );
                    system.rows[row].gt[coord_cursor] += prior.grad;
                    system.rows[row].htt[[coord_cursor, coord_cursor]] +=
                        prior.psd_majorizer_hess();
                    coord_cursor += 1;
                }
                // The jets are already tangent on a sphere; the prior's gradient is not.
                if let Some(tangent) =
                    self.slot_tangent(atom, self.assignment.coords_for_slot(row, slot))
                {
                    let block = ndarray::s![coord_cursor - tangent.nrows()..coord_cursor];
                    let along = tangent.dot(&system.rows[row].gt.slice(block));
                    system.rows[row].gt.slice_mut(block).assign(&along);
                }
            }
            for block in &blocks {
                for basis in 0..block.phi.len() {
                    let base = block.beta_offset + basis * self.output_dim;
                    for channel in 0..self.output_dim {
                        system.gb[base + channel] -= block.phi[basis] * residual[channel];
                    }
                }
            }
            linearized_rows.push(SupportLinearizedRow { blocks, jacobian });
        }
        for atom in 0..self.k_atoms() {
            let m = self.atoms[atom].basis_size();
            let lambda = lambda_smooth[atom];
            let sb = self.atoms[atom]
                .smooth_penalty()
                .dot(self.atoms[atom].decoder_coefficients());
            for basis in 0..m {
                let base = beta_offsets[atom] + basis * self.output_dim;
                for channel in 0..self.output_dim {
                    system.gb[base + channel] += lambda * sb[[basis, channel]];
                    hbb_diag[base + channel] +=
                        lambda * self.atoms[atom].smooth_penalty()[[basis, basis]];
                }
            }
        }
        // Inverted index for `apply`'s scatter. Rows are walked in order here, so
        // each atom's list comes out sorted by row without a separate sort.
        let atom_of_offset: std::collections::HashMap<usize, usize> = beta_offsets
            .iter()
            .enumerate()
            .map(|(atom, &offset)| (offset, atom))
            .collect();
        let mut atom_blocks: Vec<Vec<(u32, u32)>> = vec![Vec::new(); beta_offsets.len()];
        for (row_index, row) in linearized_rows.iter().enumerate() {
            for (block_index, block) in row.blocks.iter().enumerate() {
                let atom = *atom_of_offset.get(&block.beta_offset).ok_or_else(|| {
                    format!(
                        "SupportBetaOperator: block beta_offset {} matches no atom",
                        block.beta_offset
                    )
                })?;
                atom_blocks[atom].push((row_index as u32, block_index as u32));
            }
        }
        // #2502: stage the SAE residency payload (#1017) so the reduced-Schur
        // PCG reads its Jacobi diagonal and its matvec off resident (L_i, Y_i)
        // factors instead of probing the matrix-free operator once per
        // (row, beta-column) with a triangular solve each. Profiled on the
        // manifold coupled joint-Newton phase: the probe build was 93% of all
        // cycles and priced ONE Newton cycle at hours (K=1024, P=128, n=50k).
        // Only `p`, `beta_dim`, `a_phi`, and `local_jac` are read on this
        // (CPU, InexactPcg) lane; every device consumer gates on
        // `frame.is_some()` or Direct mode, so the empty penalty blocks can
        // never engage a device kernel that would drop the smooth term.
        let width = self.output_dim;
        let a_phi: Vec<Vec<(usize, f64)>> =
            linearized_rows
                .iter()
                .map(|row| {
                    row.blocks
                        .iter()
                        .flat_map(|block| {
                            block.phi.iter().enumerate().map(move |(basis, &value)| {
                                (block.beta_offset + basis * width, value)
                            })
                        })
                        .collect()
                })
                .collect();
        let local_jac: Vec<Vec<f64>> = linearized_rows
            .iter()
            .map(|row| row.jacobian.iter().copied().collect())
            .collect();
        // #2502 stage 2: populate the H_bb block families so the DEVICE PCG
        // solves the TRUE system. The legacy kernel composes H_bb entirely from
        // `sparse_g_blocks` (data-fit Gram `A (x) I_p`, mu-space offsets, both
        // orientations incl. the diagonal, accumulated from the SAME phi rows
        // the CPU operator gathers) + `smooth_blocks` (`lambda S_k (x) I_p` at
        // the atom's beta offset) + the caller's ridge. With the coupled phase's
        // preconditioner fixed (#1017 residency above), the profile moved to the
        // CG's H_bb matvec itself (85% across the two apply passes at K=1024,
        // n=50k) - which is exactly the part the device kernel executes.
        let mut mu_offsets = Vec::with_capacity(self.k_atoms());
        {
            let mut cursor = 0usize;
            for atom in &self.atoms {
                mu_offsets.push(cursor);
                cursor += atom.basis_size();
            }
        }
        let mut g_blocks: std::collections::BTreeMap<(usize, usize), Array2<f64>> =
            std::collections::BTreeMap::new();
        for row in &linearized_rows {
            for block_i in &row.blocks {
                let atom_i = atom_of_offset[&block_i.beta_offset];
                for block_j in &row.blocks {
                    let atom_j = atom_of_offset[&block_j.beta_offset];
                    let blk = g_blocks.entry((atom_i, atom_j)).or_insert_with(|| {
                        Array2::<f64>::zeros((block_i.phi.len(), block_j.phi.len()))
                    });
                    for li in 0..block_i.phi.len() {
                        let wi = block_i.phi[li];
                        if wi == 0.0 {
                            continue;
                        }
                        for lj in 0..block_j.phi.len() {
                            blk[[li, lj]] += wi * block_j.phi[lj];
                        }
                    }
                }
            }
        }
        let sparse_g_blocks: Vec<gam_solve::arrow_schur::SparseGBlock> = g_blocks
            .into_iter()
            .filter_map(|((atom_i, atom_j), data)| {
                if data.iter().all(|&v| v == 0.0) {
                    None
                } else {
                    Some(gam_solve::arrow_schur::SparseGBlock {
                        row_off: mu_offsets[atom_i],
                        col_off: mu_offsets[atom_j],
                        data,
                    })
                }
            })
            .collect();
        let smooth_blocks: Vec<gam_solve::arrow_schur::DeviceSaeSmoothBlock> = self
            .atoms
            .iter()
            .enumerate()
            .map(
                |(atom_idx, atom)| gam_solve::arrow_schur::DeviceSaeSmoothBlock {
                    global_offset: beta_offsets[atom_idx],
                    factor_a: atom.smooth_penalty() * lambda_smooth[atom_idx],
                },
            )
            .collect();
        system.set_device_sae_pcg_data(gam_solve::arrow_schur::DeviceSaePcgData {
            p: width,
            beta_dim,
            a_phi: a_phi.into(),
            local_jac: local_jac.into(),
            smooth_blocks,
            sparse_g_blocks,
            frame: None,
        });
        let operator = Arc::new(SupportBetaOperator {
            rows: linearized_rows,
            atom_blocks,
            beta_offsets: beta_offsets.clone(),
            basis_sizes: self.atoms.iter().map(SaeManifoldAtom::basis_size).collect(),
            penalties: self
                .atoms
                .iter()
                .map(|atom| atom.smooth_penalty().clone())
                .collect(),
            lambda_smooth: lambda_smooth.to_vec(),
            output_dim: self.output_dim,
            beta_dim,
        });
        let shared = Arc::clone(&operator);
        system.set_shared_beta_operator(move |vector, out| shared.apply(vector, out), hbb_diag);
        // #2576: every hot path (the reduced-Schur matvec, the Jacobi diagonal and
        // blocks) routes through `penalty_op`. Installing the operator itself gives
        // them its exact blocks; the closure adapter above could only probe
        // columns. `hbb_matvec`/`hbb_diag` stay for the helpers that read them.
        system.set_penalty_op(Arc::clone(&operator) as Arc<dyn gam_solve::arrow_schur::BetaPenaltyOp>);
        let forward = Arc::clone(&operator);
        let transpose = Arc::clone(&operator);
        system.set_row_htbeta_operator(
            move |row, vector, out| forward.htbeta_forward(row, vector, out),
            move |row, vector, out| transpose.htbeta_transpose(row, vector, out),
            operator.htbeta_declaration(),
        );
        let block_offsets: Arc<[Range<usize>]> = self
            .atoms
            .iter()
            .enumerate()
            .map(|(atom, template)| {
                beta_offsets[atom]..beta_offsets[atom] + template.basis_size() * self.output_dim
            })
            .collect::<Vec<_>>()
            .into();
        system.set_block_offsets(block_offsets);
        system.refresh_row_hessian_fingerprint();
        Ok(system)
    }

    fn support_outer_differential_rows(
        &self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        beta_offsets: &[usize],
    ) -> Result<Vec<SupportOuterDifferentialRow>, String> {
        (0..self.n_obs())
            .into_par_iter()
            .map_init(
                ActiveAtomScratch::default,
                |scratch, row| -> Result<SupportOuterDifferentialRow, String> {
                    self.support_outer_differential_row(
                        target,
                        ard_precisions,
                        beta_offsets,
                        row,
                        scratch,
                    )
                },
            )
            .collect::<Result<Vec<_>, String>>()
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

    fn support_outer_differential_row(
        &self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        beta_offsets: &[usize],
        row: usize,
        scratch: &mut ActiveAtomScratch,
    ) -> Result<SupportOuterDifferentialRow, String> {
        {
            let support = self.assignment.support_indices(row);
            let q = support
                .iter()
                .map(|&atom| self.assignment.atom_coord_dim(atom as usize))
                .sum::<usize>();
            let mut fitted = Array1::<f64>::zeros(self.output_dim);
            let mut jacobian = Array2::<f64>::zeros((q, self.output_dim));
            let mut prior_majorizer_derivative = Array1::<f64>::zeros(q);
            let mut slots = Vec::with_capacity(support.len());
            let mut coordinate_offset = 0usize;
            for slot in 0..support.len() {
                let atom_index = support[slot] as usize;
                let atom = &self.atoms[atom_index];
                let d = atom.latent_dim();
                let m = atom.basis_size();
                self.fill_active(row, slot, scratch)?;
                fitted += &scratch.decoded;
                jacobian
                    .slice_mut(ndarray::s![coordinate_offset..coordinate_offset + d, ..])
                    .assign(&scratch.jacobian);

                let coordinates = self.assignment.coords_for_slot(row, slot);
                let coordinate_view = ArrayView2::from_shape((1, d), coordinates).map_err(
                    |error| {
                        format!(
                            "support outer differential: row {row}, atom {atom_index} coordinate view: {error}"
                        )
                    },
                )?;
                let second = self
                    .slot_second_jet(atom_index, coordinate_view)?
                    .ok_or_else(|| {
                        format!(
                            "support outer differential: atom {atom_index} ('{}') does not expose an analytic second jet",
                            atom.name
                        )
                    })?;
                if second.dim() != (1, m, d, d) {
                    return Err(format!(
                        "support outer differential: row {row}, atom {atom_index} second jet shape {:?} != (1, {m}, {d}, {d})",
                        second.dim(),
                    ));
                }

                let periods = self.atom_ard_axis_periods(atom_index);
                let mut prior_hessian_remainder = Array2::<f64>::zeros((d, d));
                for axis in 0..d {
                    let alpha = ard_precisions[atom_index][axis];
                    let coordinate = coordinates[axis];
                    let prior = ArdAxisPrior::eval(alpha, coordinate, periods[axis]);
                    prior_hessian_remainder[[axis, axis]] = prior.negative_hessian_remainder();
                    prior_majorizer_derivative[coordinate_offset + axis] = match periods[axis] {
                        None => 0.0,
                        Some(period) => {
                            let kappa = std::f64::consts::TAU / period;
                            let phase = kappa * coordinate;
                            -alpha * kappa * phase.sin() * ArdAxisPrior::clamp_slope(phase.cos())
                        }
                    };
                }

                // On a sphere `½Σ αₐtₐ²` curves by `P·diag(α)·P − (tᵀdiag(α)t)P`, which is zero
                // for equal precisions. The outward direction is not a coordinate; it keeps the
                // majorizer's stiffness, which the prior's normalizer cancels.
                if let Some(tangent) = self.slot_tangent(atom_index, coordinates) {
                    let precision = Array2::from_diag(&ndarray::ArrayView1::from(
                        ard_precisions[atom_index].as_slice(),
                    ));
                    let outward = coordinates
                        .iter()
                        .zip(&ard_precisions[atom_index])
                        .map(|(t, alpha)| alpha * t * t)
                        .sum::<f64>();
                    prior_hessian_remainder = tangent.dot(&precision).dot(&tangent)
                        - &tangent * (2.0 * outward)
                        + Array2::<f64>::eye(d) * outward
                        - &precision;
                }

                slots.push(SupportOuterDifferentialSlot {
                    atom: atom_index,
                    coordinate_offset,
                    beta_offset: beta_offsets[atom_index],
                    phi: scratch.phi_row().to_owned(),
                    jet: scratch.jet.slice(ndarray::s![0, .., ..]).to_owned(),
                    second_jet: second.slice(ndarray::s![0, .., .., ..]).to_owned(),
                    prior_hessian_remainder,
                });
                coordinate_offset += d;
            }
            Ok(SupportOuterDifferentialRow {
                slots,
                jacobian,
                residual: &target.row(row) - &fitted,
                prior_majorizer_derivative,
            })
        }
    }

    /// The exact coordinate block of one slot less the majorizer's: the prior's remainder
    /// less `Σ_m Σ_p ∂²φ_m/∂t_a∂t_b · B_mp · r_p`, the second derivative of the slot's
    /// decoder output contracted with the row residual.
    fn exact_coordinate_excess(
        &self,
        row: &SupportOuterDifferentialRow,
        slot: &SupportOuterDifferentialSlot,
        axis_a: usize,
        axis_b: usize,
    ) -> f64 {
        let atom = &self.atoms[slot.atom];
        let decoder = atom.decoder_coefficients();
        let mut residual_second = 0.0_f64;
        for basis in 0..atom.basis_size() {
            let coefficient = slot.second_jet[[basis, axis_a, axis_b]];
            for output in 0..self.output_dim {
                residual_second += coefficient * decoder[[basis, output]] * row.residual[output];
            }
        }
        slot.prior_hessian_remainder[[axis_a, axis_b]] - residual_second
    }

    /// Return `(Gamma, A^+ Gamma)`: the inner-state derivative of the
    /// Gauss--Newton arrow's log determinant
    /// `log|H| = Σ_i log|H_tt^(i)| + log|S|`, and the one adjoint needed for its
    /// implicit derivative (#2933 F27 S2). `Gamma` is the exact derivative, with
    /// respect to the fitted inner state, of the row blocks' log determinants and of
    /// the frozen rational surrogate of `log|S|`. The latter is assembled from the
    /// surrogate's own low-rank derivative vectors. `A` is the exact stationarity
    /// Jacobian of the penalized inner objective, not its Gauss--Newton majorizer.
    /// `Gamma` itself prices the log determinant's error at an inexact inner state
    /// (#3340): it moves by `−⟨Gamma, Δ⟩` along the Newton displacement `Δ`.
    pub(crate) fn support_reduced_logdet_profile_adjoint(
        &self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        system: &ArrowSchurSystem,
        derivative: &RationalLogdetDerivativeBundle,
    ) -> Result<(SaeArrowVector, SaeArrowVector), String> {
        let derivative_vectors = derivative.vectors.as_slice();
        if derivative_vectors.is_empty() {
            return Err(
                "support reduced-logdet profile adjoint requires a non-empty derivative bundle"
                    .to_string(),
            );
        }
        if derivative_vectors
            .iter()
            .any(|vector| vector.len() != system.k || vector.iter().any(|value| !value.is_finite()))
        {
            return Err(format!(
                "support reduced-logdet profile adjoint requires finite vectors of border width {}",
                system.k
            ));
        }
        let (beta_offsets, beta_dim) = self.beta_layout()?;
        if beta_dim != system.k {
            return Err(format!(
                "support reduced-logdet profile adjoint beta layout {beta_dim} != system border {}",
                system.k
            ));
        }
        let rows = self.support_outer_differential_rows(target, ard_precisions, &beta_offsets)?;
        let factors = CpuBatchedBlockSolver
            .factor_blocks(&system.rows, 0.0, system.d, true)
            .map_err(|error| {
                format!("support reduced-logdet profile adjoint row factorization: {error}")
            })?;
        let coordinate_dim = *system.row_offsets.last().unwrap_or(&0);
        let inverse_rank = 1.0 / derivative_vectors.len() as f64;
        // #2576: each derivative vector contributes independently, so the vectors
        // fold in parallel over the length-only tree `schur_matvec` uses, and the
        // sum does not depend on thread count. On the 3000x48 chart the dense lane
        // hands this loop k = 7680 vectors. Serially it took about 125 s of one
        // outer evaluation (job 635403: the gap between the evidence line and the
        // adjoint solve).
        let accumulate = |range: core::ops::Range<usize>| -> Result<SaeArrowVector, String> {
            let mut gamma = SaeArrowVector {
                t: Array1::<f64>::zeros(coordinate_dim),
                beta: Array1::<f64>::zeros(beta_dim),
            };
            for border_vector in &derivative_vectors[range] {
                self.support_reduced_logdet_theta_derivative_add(
                    system,
                    &rows,
                    &factors,
                    border_vector.view(),
                    inverse_rank,
                    &mut gamma,
                )?;
            }
            Ok(gamma)
        };
        let mut gamma = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            derivative_vectors.len(),
            accumulate,
            |mut left: SaeArrowVector, right: SaeArrowVector| -> Result<SaeArrowVector, String> {
                left.t += &right.t;
                left.beta += &right.beta;
                Ok(left)
            },
        )?
        .ok_or_else(|| {
            "support reduced-logdet profile adjoint requires a non-empty derivative bundle"
                .to_string()
        })?;
        // The value integrates the row coordinate block as well (#2933 F27 S2), so
        // `Gamma` carries its derivative too, and the one adjoint prices the implicit
        // response of the whole `log|H|`.
        self.support_row_logdet_theta_derivative_add(system, &rows, &factors, &mut gamma)?;
        if gamma
            .t
            .iter()
            .chain(gamma.beta.iter())
            .any(|value| !value.is_finite())
        {
            return Err(
                "support reduced-logdet profile adjoint assembled a non-finite theta derivative"
                    .to_string(),
            );
        }
        let adjoint = self
            .support_reduced_logdet_adjoint_solves(
                system,
                &rows,
                std::slice::from_ref(&gamma),
            )?
            .pop()
            .ok_or_else(|| {
                "support reduced-logdet profile adjoint solve returned no solution".to_string()
            })?;
        Ok((gamma, adjoint))
    }

    /// Per-probe implicit adjoints of a surrogate `log|S|` derivative bundle
    /// (#2933 F29, #3433). Entry `j` is `A⁺ Γ_j` with
    /// `Γ_j = w·Σ_{z ∈ probe j} Γ(z)`, `w` the bundle's
    /// [`RationalLogdetDerivativeBundle::probe_sample_weight`] and `Γ(z)` one
    /// vector's inner-state derivative
    /// ([`Self::support_reduced_logdet_theta_derivative_add`]). `A⁺` is linear, so
    /// the mean over probes is the probe share of the adjoint
    /// [`Self::support_reduced_logdet_profile_adjoint`] feeds the gradient, and
    /// `⟨A⁺Γ_j, g⟩` for any outer direction `g` is probe `j`'s sample of that
    /// direction's implicit response. The cost is one adjoint per probe, however
    /// many outer coordinates (smoothing groups and ARD precisions) read it.
    pub(crate) fn support_reduced_logdet_probe_adjoints(
        &self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        system: &ArrowSchurSystem,
        bundle: &RationalLogdetDerivativeBundle,
    ) -> Result<Vec<SaeArrowVector>, String> {
        let probes = bundle.hutchinson_probe_count();
        if probes == 0 {
            return Err(
                "support reduced-logdet probe adjoints need Hutchinson probes".to_string(),
            );
        }
        let (beta_offsets, beta_dim) = self.beta_layout()?;
        if beta_dim != system.k {
            return Err(format!(
                "support reduced-logdet probe adjoints beta layout {beta_dim} != system border {}",
                system.k
            ));
        }
        let rows = self.support_outer_differential_rows(target, ard_precisions, &beta_offsets)?;
        let factors = CpuBatchedBlockSolver
            .factor_blocks(&system.rows, 0.0, system.d, true)
            .map_err(|error| {
                format!("support reduced-logdet probe adjoints row factorization: {error}")
            })?;
        let coordinate_dim = *system.row_offsets.last().unwrap_or(&0);
        let weight = bundle.probe_sample_weight();
        let accumulate = |range: Range<usize>| -> Result<Vec<SaeArrowVector>, String> {
            let mut gammas = Vec::with_capacity(range.len());
            for probe in range {
                let mut gamma = SaeArrowVector {
                    t: Array1::<f64>::zeros(coordinate_dim),
                    beta: Array1::<f64>::zeros(beta_dim),
                };
                let vectors = bundle.probe_vectors(probe).ok_or_else(|| {
                    format!("support reduced-logdet probe adjoints: probe {probe} has no vectors")
                })?;
                for vector in vectors {
                    if vector.len() != system.k || vector.iter().any(|value| !value.is_finite()) {
                        return Err(format!(
                            "support reduced-logdet probe adjoints require finite vectors of \
                             border width {}",
                            system.k
                        ));
                    }
                    self.support_reduced_logdet_theta_derivative_add(
                        system,
                        &rows,
                        &factors,
                        vector.view(),
                        weight,
                        &mut gamma,
                    )?;
                }
                gammas.push(gamma);
            }
            Ok(gammas)
        };
        let gammas = gam_linalg::pairwise_reduce::par_deterministic_try_block_fold(
            probes,
            accumulate,
            |mut left: Vec<SaeArrowVector>,
             right: Vec<SaeArrowVector>|
             -> Result<Vec<SaeArrowVector>, String> {
                left.extend(right);
                Ok(left)
            },
        )?
        .ok_or_else(|| "support reduced-logdet probe adjoints folded no probe".to_string())?;
        if gammas
            .iter()
            .any(|gamma| gamma.t.iter().chain(gamma.beta.iter()).any(|value| !value.is_finite()))
        {
            return Err(
                "support reduced-logdet probe adjoints assembled a non-finite theta derivative"
                    .to_string(),
            );
        }
        self.support_reduced_logdet_adjoint_solves(system, &rows, &gammas)
    }

    /// `A⁺ b` for every right-hand side `b` in `rhs`, with `A` the exact stationarity
    /// Jacobian of the penalized inner objective.
    fn support_reduced_logdet_adjoint_solves(
        &self,
        system: &ArrowSchurSystem,
        rows: &[SupportOuterDifferentialRow],
        rhs: &[SaeArrowVector],
    ) -> Result<Vec<SaeArrowVector>, String> {
        let hessian = ExactHessian::new(self, system, rows)?;
        let (_, factor) = hessian.damp(least_shift(), 0.0)?;
        rhs.iter().map(|rhs| factor.solve(rhs)).collect()
    }

    /// Add `Σ_i ∂log|H_tt^(i)|/∂θ` to `gamma` (#2933 F27 S2).
    ///
    /// Row `i`'s Gauss--Newton block is `H_tt = J Jᵀ + D`. Here `J_a = Σ_m ∂_aφ_m B_m`
    /// is the model's coordinate Jacobian and `D` the prior majorizer diagonal. With
    /// `M = H_tt⁻¹` and `G = M J`, `∂log|H_tt| = tr(M ∂H_tt) = 2⟨G, ∂J⟩ + Σ_a M_aa ∂D_aa`:
    /// - along a slot's coordinate `t_w`, `∂J_a = Σ_m ∂²_{aw}φ_m B_m` on the slot's
    ///   axes `a`, and `∂D_ww` is the majorizer derivative;
    /// - along a decoder entry `B_{m,o}` of the slot's atom, `∂J_{a,o} = ∂_aφ_m`.
    ///
    /// `H_tt` does not depend on the smoothing strengths, so this is the row
    /// normalizer's whole contribution to the gradient, through the fitted state.
    fn support_row_logdet_theta_derivative_add(
        &self,
        system: &ArrowSchurSystem,
        rows: &[SupportOuterDifferentialRow],
        factors: &ArrowFactorSlab,
        gamma: &mut SaeArrowVector,
    ) -> Result<(), String> {
        for (row_index, row) in rows.iter().enumerate() {
            let row_start = system.row_offsets[row_index];
            let q = system.row_dims[row_index];
            if row.jacobian.nrows() != q {
                return Err(format!(
                    "support row log-det derivative: row {row_index} Jacobian spans {} \
                     coordinates but its block has {q}",
                    row.jacobian.nrows()
                ));
            }
            let inverse = CpuBatchedBlockSolver
                .solve_block_matrix(factors.factor(row_index), Array2::<f64>::eye(q).view());
            let weighted = inverse.dot(&row.jacobian);
            for slot in &row.slots {
                let atom = &self.atoms[slot.atom];
                let d = atom.latent_dim();
                let m = atom.basis_size();
                let decoder = atom.decoder_coefficients();
                for axis_w in 0..d {
                    let local_w = slot.coordinate_offset + axis_w;
                    let mut derivative =
                        inverse[[local_w, local_w]] * row.prior_majorizer_derivative[local_w];
                    for axis_a in 0..d {
                        let local_a = slot.coordinate_offset + axis_a;
                        for basis in 0..m {
                            let curvature = slot.second_jet[[basis, axis_a, axis_w]];
                            for output in 0..self.output_dim {
                                derivative += 2.0
                                    * weighted[[local_a, output]]
                                    * curvature
                                    * decoder[[basis, output]];
                            }
                        }
                    }
                    gamma.t[row_start + local_w] += derivative;
                }
                for basis in 0..m {
                    for output in 0..self.output_dim {
                        let mut derivative = 0.0_f64;
                        for axis_a in 0..d {
                            derivative += weighted[[slot.coordinate_offset + axis_a, output]]
                                * slot.jet[[basis, axis_a]];
                        }
                        gamma.beta[slot.beta_offset + basis * self.output_dim + output] +=
                            2.0 * derivative;
                    }
                }
            }
        }
        Ok(())
    }

    /// Add `weight·Γ(z)` to `gamma` for one border vector `z` of a `log|S|`
    /// derivative bundle. `Γ(z)` is the derivative, with respect to the fitted
    /// coordinates and decoder, of the Schur quadratic form along `z` with the row
    /// block eliminated, `z_t = −H_tt⁻¹ H_tβ z_β`. Summed over a bundle with weight
    /// `1/r`, it is the inner-state derivative of the surrogate the bundle represents.
    fn support_reduced_logdet_theta_derivative_add(
        &self,
        system: &ArrowSchurSystem,
        rows: &[SupportOuterDifferentialRow],
        factors: &ArrowFactorSlab,
        border_vector: ndarray::ArrayView1<'_, f64>,
        weight: f64,
        gamma: &mut SaeArrowVector,
    ) -> Result<(), String> {
        for (row_index, row) in rows.iter().enumerate() {
            let row_start = system.row_offsets[row_index];
            let q = system.row_dims[row_index];
            let cross = support_arrow_cross_forward(system, row_index, border_vector)?;
            let mut local_t =
                CpuBatchedBlockSolver.solve_block_vector(factors.factor(row_index), cross.view());
            local_t.mapv_inplace(|value| -value);

            // Directional model response `df[z] = J z_t + D z_beta` for
            // the Schur envelope vector `z_t = -H_tt^-1 H_tbeta z_beta`.
            let mut directional_fit = row.jacobian.t().dot(&local_t);
            for slot in &row.slots {
                let atom = &self.atoms[slot.atom];
                for basis in 0..atom.basis_size() {
                    let phi = slot.phi[basis];
                    for output in 0..self.output_dim {
                        directional_fit[output] += phi
                            * border_vector[slot.beta_offset + basis * self.output_dim + output];
                    }
                }
            }

            for slot in &row.slots {
                let atom = &self.atoms[slot.atom];
                let d = atom.latent_dim();
                let m = atom.basis_size();
                for axis_w in 0..d {
                    let mut derivative_fit = Array1::<f64>::zeros(self.output_dim);
                    // Coordinate derivative of `J^T z_t`.
                    for axis_a in 0..d {
                        let coefficient_t = local_t[slot.coordinate_offset + axis_a];
                        for basis in 0..m {
                            let coefficient =
                                coefficient_t * slot.second_jet[[basis, axis_a, axis_w]];
                            for output in 0..self.output_dim {
                                derivative_fit[output] +=
                                    coefficient * atom.decoder_coefficients()[[basis, output]];
                            }
                        }
                    }
                    // Coordinate derivative of `D z_beta`.
                    for basis in 0..m {
                        let derivative = slot.jet[[basis, axis_w]];
                        for output in 0..self.output_dim {
                            derivative_fit[output] += derivative
                                * border_vector
                                    [slot.beta_offset + basis * self.output_dim + output];
                        }
                    }
                    let local_index = slot.coordinate_offset + axis_w;
                    gamma.t[row_start + local_index] += weight
                        * (2.0 * directional_fit.dot(&derivative_fit)
                            + row.prior_majorizer_derivative[local_index]
                                * local_t[local_index]
                                * local_t[local_index]);
                }

                // Decoder derivative of `J^T z_t`; `D z_beta` is
                // decoder-independent.
                for basis in 0..m {
                    let mut jet_direction = 0.0_f64;
                    for axis in 0..d {
                        jet_direction +=
                            slot.jet[[basis, axis]] * local_t[slot.coordinate_offset + axis];
                    }
                    for output in 0..self.output_dim {
                        gamma.beta[slot.beta_offset + basis * self.output_dim + output] +=
                            weight * 2.0 * directional_fit[output] * jet_direction;
                    }
                }
            }
            // `assert_eq!` rather than `debug_assert_eq!`: the scanner bans the
            // debug form, and a length invariant that only holds in debug builds
            // is not an invariant. Integer compare, negligible in release.
            assert_eq!(local_t.len(), q);
        }
        Ok(())
    }

    /// Evaluate one active `(row, slot)` pair into caller-owned storage.
    ///
    /// The allocating counterpart this replaces (`evaluate_active`) built six
    /// fresh arrays per call and was called once per active pair per pass —
    /// `n·support_k` times per sweep (#2575). The evaluation itself is
    /// unchanged: it delegates to [`Self::fill_active_eval`], which is the one
    /// place that reads the evaluator and folds the decoder, so the row solve
    /// and every read-only pass now share a single producer.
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

    /// Direct active-row reconstruction. No K-wide gate or basis row exists.
    /// Rows are independent reads of shared state, so they decode in parallel.
    ///
    /// #2575: the per-row decode used to allocate a fresh `(P,)` row and six
    /// arrays per active pair, and the whole `(N, P)` result was collected as a
    /// `Vec` of owned rows before being copied into the output. Each rayon
    /// worker now carries ONE scratch and ONE row accumulator across all the
    /// rows it takes, and writes into its own disjoint slice of the output.
    pub fn reconstruct(&self) -> Result<Array2<f64>, String> {
        let mut fitted = Array2::<f64>::zeros((self.n_obs(), self.output_dim));
        self.reconstruct_into(&mut fitted)?;
        Ok(fitted)
    }

    /// [`Self::reconstruct`] into a caller-owned buffer. This exists because
    /// `solve_fixed_point` maintains ONE fitted matrix across its cycles
    /// instead of decoding all `n x top_k` active pairs from scratch several
    /// times per cycle — profiled at 97% of all frames on the #2502 lane, the
    /// full-matrix decode WAS the fit's runtime, and both sweeps already know
    /// exactly which rows they changed.
    fn reconstruct_into(&self, fitted: &mut Array2<f64>) -> Result<(), String> {
        if fitted.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::reconstruct_into: buffer {:?} != ({}, {})",
                fitted.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        let output_dim = self.output_dim;
        fitted
            .axis_chunks_iter_mut(ndarray::Axis(0), RECONSTRUCT_ROW_CHUNK)
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk, mut block)| -> Result<(), String> {
                let mut scratch = ActiveAtomScratch::default();
                let mut row_fitted = Array1::<f64>::zeros(output_dim);
                let base = chunk * RECONSTRUCT_ROW_CHUNK;
                for local in 0..block.nrows() {
                    self.reconstruct_row_into(base + local, &mut scratch, &mut row_fitted)?;
                    block.row_mut(local).assign(&row_fitted);
                }
                Ok(())
            })?;
        Ok(())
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

    /// `Jᵀy`: the target pulled back through the fit's Jacobian. A change `dy` of the target
    /// moves the penalized objective's state gradient by `−Jᵀdy`.
    pub(crate) fn target_pullback(
        &self,
        target: ArrayView2<'_, f64>,
    ) -> Result<SaeArrowVector, String> {
        let (beta_offsets, beta_dim) = self.beta_layout()?;
        let mut pullback = SaeArrowVector {
            t: Array1::<f64>::zeros(self.coordinate_state_len()),
            beta: Array1::<f64>::zeros(beta_dim),
        };
        let mut scratch = ActiveAtomScratch::default();
        let mut coordinate = 0usize;
        for row in 0..self.n_obs() {
            let truth = target.row(row);
            for (slot, &atom) in self.assignment.support_indices(row).iter().enumerate() {
                self.fill_active(row, slot, &mut scratch)?;
                let along = scratch.jacobian.dot(&truth);
                pullback
                    .t
                    .slice_mut(ndarray::s![coordinate..coordinate + along.len()])
                    .assign(&along);
                coordinate += along.len();
                for (basis, &phi) in scratch.phi_row().iter().enumerate() {
                    let start = beta_offsets[atom as usize] + basis * self.output_dim;
                    pullback
                        .beta
                        .slice_mut(ndarray::s![start..start + self.output_dim])
                        .scaled_add(phi, &truth);
                }
            }
        }
        Ok(pullback)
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

    /// `fitted` is the CALLER's decoded matrix and must be exact for the
    /// current state at entry; the sweep keeps it exact through every decoder
    /// update (it already maintained an internal copy incrementally — the
    /// per-cycle `reconstruct()` here existed only to seed it, and was the
    /// profiled majority of the whole fit).
    fn decoder_sweep(
        &mut self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        fitted: &mut Array2<f64>,
    ) -> Result<f64, String> {
        self.validate_smoothing(lambda_smooth)?;
        if fitted.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::decoder_sweep: fitted {:?} != ({}, {})",
                fitted.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        let mut max_change = 0.0_f64;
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
            let fitted_snapshot: &Array2<f64> = fitted;
            let solved: Vec<(usize, Array2<f64>, Array2<f64>, f64)> = class
                .par_iter()
                .map(|&atom_idx| -> Result<_, String> {
                    let m = self.atoms[atom_idx].basis_size();
                    let old_decoder = self.atoms[atom_idx].decoder_coefficients();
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
                    let mut atom_change = 0.0_f64;
                    for (new, old) in decoder.iter().zip(old_decoder.iter()) {
                        atom_change = atom_change.max((new - old).abs());
                    }
                    let mut deltas = phi_rows.dot(&decoder);
                    deltas -= &decoded_rows;
                    Ok((atom_idx, decoder, deltas, atom_change))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (atom_idx, decoder, deltas, atom_change) in solved {
                max_change = max_change.max(atom_change);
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
        Ok(max_change)
    }

    /// One direct active-row Gauss-Newton coordinate sweep with manifold-aware
    /// backtracking. Exact row snapshots provide rollback; inverse retractions
    /// are never assumed.
    /// When `fitted` is given, rows whose coordinates moved are re-decoded
    /// into it after the sweep, so it leaves exact for the new state. The
    /// refresh is an exact recompute of exactly the changed rows — no
    /// incremental drift enters from the coordinate side — and in the
    /// converged tail, where the per-row KKT skip leaves most rows untouched,
    /// it costs a small fraction of the full-matrix decode it replaces.
    fn coordinate_sweep(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        trust_radius: f64,
        stationarity_tolerance: f64,
        fitted: Option<&mut Array2<f64>>,
    ) -> Result<f64, String> {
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
        let row_results: Vec<Result<f64, String>> = coords_rows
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
        let mut max_change = 0.0_f64;
        let mut row_changes = Vec::with_capacity(row_results.len());
        for row_result in row_results {
            let change = row_result?;
            max_change = max_change.max(change);
            row_changes.push(change);
        }
        if let Some(fitted) = fitted {
            if fitted.dim() != (self.n_obs(), self.output_dim) {
                return Err(format!(
                    "SaeSupportSparseTerm::coordinate_sweep: fitted {:?} != ({}, {})",
                    fitted.dim(),
                    self.n_obs(),
                    self.output_dim
                ));
            }
            let output_dim = self.output_dim;
            fitted
                .axis_chunks_iter_mut(ndarray::Axis(0), RECONSTRUCT_ROW_CHUNK)
                .into_par_iter()
                .enumerate()
                .try_for_each(|(chunk, mut block)| -> Result<(), String> {
                    let mut scratch = ActiveAtomScratch::default();
                    let mut row_fitted = Array1::<f64>::zeros(output_dim);
                    let base = chunk * RECONSTRUCT_ROW_CHUNK;
                    for local in 0..block.nrows() {
                        // A row that took no step (skipped at its KKT
                        // threshold, or every trial was rejected) decodes to
                        // exactly what the buffer already holds.
                        if row_changes[base + local] == 0.0 {
                            continue;
                        }
                        self.reconstruct_row_into(base + local, &mut scratch, &mut row_fitted)?;
                        block.row_mut(local).assign(&row_fitted);
                    }
                    Ok(())
                })?;
        }
        Ok(max_change)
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
    /// Jacobian into caller-owned buffers — the allocation-free counterpart of
    /// [`Self::evaluate_active`] for the parallel row solve. The profiled
    /// inner-cycle cost (98.6% of every core in `__memset`) was these buffers
    /// being freshly zero-allocated for every slot of every line-search trial
    /// of every row; the basis itself goes through the trait's
    /// [`SaeBasisEvaluator::evaluate_into`].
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
    /// majorizer otherwise.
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
    ) -> Result<f64, String> {
        let mut max_change = 0.0_f64;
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
            return Ok(0.0);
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
            return Ok(0.0);
        }
        old_coords.clear();
        old_coords.extend_from_slice(coords_row);
        let mut accepted = None;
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
                accepted = Some(step);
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
        match accepted {
            Some(step) => {
                for value in delta.iter() {
                    max_change = max_change.max((step * value).abs());
                }
            }
            None => {
                self.assignment
                    .project_row_coords(row, old_coords, coords_row)?;
                // The search stops only at the rung whose whole first-order change
                // `step·rhsᵀδ` is within the objective's own round-off resolution, so no
                // trial at any smaller step could certify a decrease. Measured on the #2502
                // REML lane (row 228530): a real gradient (raw KKT 31) whose descent is
                // unresolvable at f64. Taking no step leaves the row's KKT high, so the
                // outer certificate honestly refuses to certify; erroring instead would
                // discard a whole fitted model over one unmeasurable row.
                log::trace!(
                    "coordinate row {row}: line search unmeasurable \
                     (rhs_dot_delta={directional:.3e}, delta_max={delta_max:.3e}, \
                     objective resolution {objective_resolution:.3e}, best_step={best_step:.3e}, \
                     best_objective_delta={best_objective_delta:.3e}, \
                     raw KKT max={raw_gradient_max:.3e}); taking no step"
                );
                return Ok(max_change);
            }
        }
        Ok(max_change)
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

    /// [`Self::raw_coordinate_stationarity`] off a caller-supplied residual —
    /// the frozen-decoder certifier evaluates this every cycle, and the serial
    /// row loop plus its own full-matrix decode was the profiled bulk of the
    /// fallback certification stage.
    fn raw_coordinate_stationarity_with_residual(
        &self,
        residual: &Array2<f64>,
        ard_precisions: &[Vec<f64>],
    ) -> Result<(f64, f64), String> {
        self.validate_ard(ard_precisions)?;
        if residual.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::raw_coordinate_stationarity_with_residual: residual {:?} != ({}, {})",
                residual.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        let (coordinate_sq, coordinate_max) = (0..self.n_obs())
            .into_par_iter()
            .map_init(
                ActiveAtomScratch::default,
                |scratch, row| -> Result<(f64, f64), String> {
                    let mut sq = 0.0_f64;
                    let mut max = 0.0_f64;
                    for slot in 0..self.assignment.support_indices(row).len() {
                        let atom = self.assignment.support_indices(row)[slot] as usize;
                        self.fill_active(row, slot, scratch)?;
                        let periods = self.atom_ard_axis_periods(atom);
                        let point = self.assignment.coords_for_slot(row, slot);
                        let mut ambient_gradient = Array1::<f64>::zeros(scratch.jacobian.nrows());
                        for axis in 0..scratch.jacobian.nrows() {
                            let likelihood_gradient = scratch
                                .jacobian
                                .row(axis)
                                .iter()
                                .zip(residual.row(row).iter())
                                .map(|(jet, error)| -jet * error)
                                .sum::<f64>();
                            ambient_gradient[axis] = likelihood_gradient
                                + ArdAxisPrior::eval(
                                    ard_precisions[atom][axis],
                                    point[axis],
                                    periods[axis],
                                )
                                .grad;
                        }
                        let (_, projected_gradient) =
                            self.slot_feasible_gradient(atom, point, &ambient_gradient)?;
                        for &gradient in projected_gradient.iter() {
                            sq += gradient * gradient;
                            max = max.max(gradient.abs());
                        }
                    }
                    Ok((sq, max))
                },
            )
            .try_reduce(|| (0.0, 0.0), |a, b| Ok((a.0 + b.0, a.1.max(b.1))))?;
        Ok((coordinate_sq.sqrt(), coordinate_max))
    }

    /// The prior energy of one row's coordinates.
    fn row_prior(&self, row: usize, ard_precisions: &[Vec<f64>]) -> f64 {
        let mut value = 0.0_f64;
        for (slot, &atom) in self.assignment.support_indices(row).iter().enumerate() {
            let atom = atom as usize;
            let periods = self.atom_ard_axis_periods(atom);
            for (axis, &coordinate) in
                self.assignment.coords_for_slot(row, slot).iter().enumerate()
            {
                value +=
                    ArdAxisPrior::eval(ard_precisions[atom][axis], coordinate, periods[axis]).value;
            }
        }
        value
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

    fn frozen_decoder_coordinate_objective_with_residual(
        &self,
        residual: &Array2<f64>,
        ard_precisions: &[Vec<f64>],
    ) -> Result<f64, String> {
        let objective = self
            .row_objectives(residual, ard_precisions)
            .iter()
            .sum::<f64>();
        if objective.is_finite() {
            Ok(objective)
        } else {
            Err("SaeSupportSparseTerm::frozen_decoder_coordinate_objective is non-finite".into())
        }
    }

    /// Frozen-decoder OOS coordinate solve over active supports only.
    ///
    /// It sweeps until the certificate holds on two consecutive sweeps, with no
    /// iteration budget (#2469, SPEC rule 23). It refuses only when no later sweep
    /// can meet the certificate: once the objective has recurred, a sweep that moves
    /// no coordinate while the raw coordinate KKT still exceeds its bar. With the
    /// decoder frozen the sweep is deterministic, so a motionless sweep reproduces
    /// itself forever.
    ///
    /// Termination needs no budget either. A row step is accepted only on a resolved
    /// change. Either its row objective falls by more than its rounding band, which is at
    /// least `γ` because a row objective's scale is at least one. Or the objective ties
    /// inside that band while the row's gradient falls by more than its gradients' rounding
    /// bands. The objective is bounded below, and a floating-point gradient cannot keep
    /// falling by resolved amounts, so only finitely many steps are ever accepted.
    ///
    /// The solve runs in units of the target's root mean square, because its certificates
    /// are relative to objectives of order one.
    pub fn solve_coordinates_fixed_decoder(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        tolerance: f64,
        trust_radius: f64,
    ) -> Result<SaeSupportCoordinateFixedPointReport, String> {
        let energy = target.iter().map(|value| value * value).sum::<f64>() / target.len() as f64;
        if !(energy.is_finite() && energy > 0.0) {
            return self.solve_coordinates_near_unit_scale(
                target,
                ard_precisions,
                tolerance,
                trust_radius,
            );
        }
        let decoders = self
            .atoms
            .iter()
            .map(|atom| atom.decoder_coefficients().clone())
            .collect::<Vec<_>>();
        self.scale_decoders(energy.sqrt().recip());
        let precisions = ard_precisions
            .iter()
            .map(|axes| axes.iter().map(|alpha| alpha / energy).collect())
            .collect::<Vec<Vec<f64>>>();
        let report = self.solve_coordinates_near_unit_scale(
            (&target / energy.sqrt()).view(),
            &precisions,
            tolerance,
            trust_radius,
        );
        for (atom, decoder) in self.atoms.iter_mut().zip(decoders) {
            atom.set_decoder_coefficients(decoder)?;
        }
        report.map(|report| SaeSupportCoordinateFixedPointReport {
            objective: report.objective * energy,
            coordinate_l2: report.coordinate_l2 * energy,
            coordinate_max_abs: report.coordinate_max_abs * energy,
            ..report
        })
    }

    fn solve_coordinates_near_unit_scale(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        tolerance: f64,
        trust_radius: f64,
    ) -> Result<SaeSupportCoordinateFixedPointReport, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "SaeSupportSparseTerm::solve_coordinates_fixed_decoder: target {:?} != ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err("SaeSupportSparseTerm::solve_coordinates_fixed_decoder requires a finite positive tolerance".into());
        }
        let mut previous_candidate = false;
        let mut last_objective: Option<f64> = None;
        // Sweeps 1, 2, 4, ... and the motionless sweep, reported with a refusal: a slow
        // linear rate and a row that stopped moving leave different trajectories in the
        // raw coordinate KKT, the objective and the largest coordinate move (#2576, #2023).
        let mut trajectory: Vec<(usize, f64, f64, f64)> = Vec::new();
        // Decoders are frozen here, so the coordinate sweep's per-changed-row
        // refresh is the ONLY thing that moves the decode: the maintained
        // matrix stays exact (each changed row is recomputed from state, not
        // incremented), and no drift re-verification is needed to certify.
        let mut fitted_state = self.reconstruct()?;
        let mut iteration = 0usize;
        loop {
            iteration += 1;
            let max_change = self.coordinate_sweep(
                target,
                ard_precisions,
                trust_radius,
                tolerance,
                Some(&mut fitted_state),
            )?;
            let residual = &target - &fitted_state;
            let (coordinate_l2, coordinate_max_abs) =
                self.raw_coordinate_stationarity_with_residual(&residual, ard_precisions)?;
            // Same scale-invariant certificate as solve_fixed_point: the raw
            // coordinate KKT sums data gradients over the full output width,
            // so it is certified relative to max(1, |objective|).
            let objective =
                self.frozen_decoder_coordinate_objective_with_residual(&residual, ard_precisions)?;
            let kkt_scale = objective.abs().max(1.0);
            let objective_recurred = last_objective
                .map(|previous: f64| (objective - previous).abs() <= tolerance * kkt_scale)
                .unwrap_or(false);
            last_objective = Some(objective);
            let candidate = objective_recurred && coordinate_max_abs <= tolerance * kkt_scale;
            if candidate && previous_candidate {
                return Ok(SaeSupportCoordinateFixedPointReport {
                    iterations: iteration,
                    objective,
                    coordinate_l2,
                    coordinate_max_abs,
                    max_recurrence_change: max_change,
                    recurred: true,
                });
            }
            // No coordinate moved, so the next sweep starts from this sweep's state, takes
            // the same decisions and again moves nothing: the KKT limb that failed here
            // fails at every later sweep.
            let stalled = max_change == 0.0
                && objective_recurred
                && coordinate_max_abs > tolerance * kkt_scale;
            if iteration.is_power_of_two() || stalled {
                trajectory.push((iteration, coordinate_max_abs, objective, max_change));
            }
            if stalled {
                let trajectory = trajectory
                    .iter()
                    .map(|(sweep, kkt, sweep_objective, change)| {
                        format!(
                            "{sweep}: KKT {kkt:.3e}, objective {sweep_objective:.9e}, max change {change:.3e}"
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(format!(
                    "SaeSupportSparseTerm::solve_coordinates_fixed_decoder stalled at sweep {iteration}: no coordinate moved while the raw coordinate KKT max={coordinate_max_abs:.6e} exceeded tolerance {tolerance:.6e} relative to objective {objective:.6e} ({:.6e}); sweeps [{trajectory}]",
                    coordinate_max_abs / kkt_scale
                ));
            }
            previous_candidate = candidate;
        }
    }

}

#[cfg(test)]
#[path = "support_term_tests.rs"]
mod tests;
