//! Grouped LAML smoothing selection for the support-sparse TopK term.
//!
//! A separate smoothing coordinate for every atom makes the outer problem grow
//! as `O(K)` even when thousands of atoms share one declared function space.
//! The sparse lane instead shares a variance component by exact
//! `(basis kind, latent dimension)` family. The generic optimizer therefore
//! sees the number of heterogeneous families, while the inner model still has
//! distinct decoder functions and coordinates for every occupied atom.
//!
//! ## The criterion is ONE functional (#2576), converging on the dense one (#2933 F27)
//!
//! `cost(ρ) = ℓ_pen + Σ log Z_ard + ½·(log|H| − log|S_ρ|₊) − ½·(N·P − M₀)·log τ`, with
//! `log|H| = Σ_i log|H_tt^(ⁱ)| + log|S|`. Here `τ` is the noise precision, an outer
//! coordinate of its own, and `ℓ_pen` is the penalized objective of the target in noise
//! units, `√τ·y`. `M₀` counts the decoder directions no penalty reaches, as in REML.
//! `log Z_ard` is the ARD coordinate prior's normalizer on every
//! active slot. `H_tt^(ⁱ)` is row `i`'s coordinate block, and
//! `S = H_ββ − Σ_i H_βt^(i) H_tt^(ⁱ)⁻¹ H_tβ^(ⁱ)` is the reduced decoder Schur complement,
//! both of the Gauss–Newton system.
//!
//! The data term, both prior normalizers and the integrated coordinate block are the
//! dense SAE criterion's (#2933 F24–F26, F27 S1–S2). The Euclidean ARD log precisions
//! are outer coordinates on the dense lane's layout, one per atom axis at every `K`,
//! and the criterion is minimized over them as the dense one is (#3433, F27 S5;
//! #3824). The value still departs from the dense criterion in four ways:
//! - a periodic axis's precision is held at the caller's value, because its Laplace
//!   criterion has no minimizer where the axis carries no profiled data curvature
//!   ([`SaeSupportArdLayout`]);
//! - the curvature is the majorizer, not the exact observed information `log|A|`;
//! - no realised-rank charge and no collapse-prevention energy enter;
//! - smoothing is shared per family.
//!
//! So a hard-TopK request that crosses `K = P` still changes criteria. The report
//! carries a [`SaeCriterionScore`] of kind [`SaeCriterionKind::SupportQuasiLaplace`],
//! [`SaeCriterionScore::difference`] refuses a dense score, and
//! [`SaeSupportCriterionComponents`] names every term.
//!
//! The log determinant and every derivative of it are exact and come from one factorization
//! ([`SaeSupportSparseTerm::evidence`]). The inner solve holds the decoders' dense curvature anyway, so this
//! needs no more memory than a fit does.

use std::collections::BTreeMap;

use gam_problem::{DeclaredHessianForm, Derivative, EstimationError, HessianValue, OuterEval};
use gam_solve::estimate::outer_eval_capture::{
    InnerResidualCharge, InnerResidualSource, RhoGradientParts, record_certificate_inner_residual,
    record_certificate_parts,
};
use gam_solve::rho_optimizer::{
    OuterCapability, OuterCriterionCertificate, OuterEvalOrder, OuterObjective, OuterProblem,
    SeedOutcome,
};
use ndarray::{Array1, Array2, ArrayView1, ArrayView2};

use super::*;
use crate::front_door::{SaeCriterionKind, SaeCriterionScore};

const SUPPORT_LAML_CONTEXT: &str = "support-sparse TopK grouped LAML";

fn outer_error(message: impl Into<String>) -> EstimationError {
    EstimationError::RemlOptimizationFailed(message.into())
}

#[derive(Clone, Debug)]
pub struct SaeSupportSmoothingLayout {
    pub atom_group: Vec<usize>,
    pub group_keys: Vec<String>,
}

impl SaeSupportSmoothingLayout {
    pub(crate) fn from_term(term: &SaeSupportSparseTerm) -> Self {
        let mut keys = BTreeMap::<String, ()>::new();
        let atom_keys = term
            .atoms
            .iter()
            .map(|atom| {
                format!(
                    "{}:d{}",
                    sae_atom_basis_kind_name(atom.basis_kind()),
                    atom.latent_dim()
                )
            })
            .collect::<Vec<_>>();
        for key in &atom_keys {
            keys.insert(key.clone(), ());
        }
        let group_keys = keys.into_keys().collect::<Vec<_>>();
        let index = group_keys
            .iter()
            .enumerate()
            .map(|(group, key)| (key.clone(), group))
            .collect::<BTreeMap<_, _>>();
        let atom_group = atom_keys.iter().map(|key| index[key]).collect();
        Self {
            atom_group,
            group_keys,
        }
    }

    pub fn expand(&self, rho: &Array1<f64>) -> Result<Vec<f64>, String> {
        if rho.len() != self.group_keys.len() {
            return Err(format!(
                "SaeSupportSmoothingLayout::expand: rho length {} != groups {}",
                rho.len(),
                self.group_keys.len()
            ));
        }
        let lambdas =
            gam_problem::checked_exp_log_strengths(rho.iter().copied()).map_err(|error| {
                format!("SaeSupportSmoothingLayout::expand: invalid log strength: {error}")
            })?;
        Ok(self
            .atom_group
            .iter()
            .map(|&group| lambdas[group])
            .collect())
    }
}

/// Which outer log-precision coordinate prices each atom axis's ARD prior (#3433).
///
/// The layout is the dense lane's (`fit_seed`): one coordinate per Euclidean atom
/// axis, at every atom count. A support route and a dense route of one request
/// therefore search the same Euclidean precision coordinates. There is no
/// atom-count crossover to a per-axis-index coordinate shared by every atom: that
/// mode changed the prior family, and so the criterion, at an arbitrary `K`, and it
/// was deleted from the dense lane with its threshold (#3824). Axis `j` of two
/// unrelated atoms is not a replicate of axis `j` of the other.
///
/// A periodic (von-Mises) axis is held at the caller's precision and is not an
/// outer coordinate. On a circle of period `P` with `κ = 2π/P`, the prior's exact
/// partition is `log Z = log(2π/κ) − α/κ² + log I₀(α/κ²)` per slot, while the
/// criterion integrates the coordinate block by Laplace, `½·log(α + d)` with `d` the
/// profiled data curvature of the slot axis. Where `d = 0`, which happens exactly
/// (for example a single selecting row whose decoder carries an unpenalized
/// constant column absorbs the row's cell for every `λ`), the slot's
/// log-precision derivative is `−α/κ² + (α/κ²)·I₁/I₀(α/κ²) + ½ → ½` as `α → 0`: the
/// criterion decreases without bound toward the prior's flat limit, where the
/// Laplace step integrates a density that is no longer concentrated, and its
/// minimizer is the domain face, at which the row block is singular to working
/// precision. A Gaussian axis has no such limit: its partition's `−½·log α`
/// cancels the Laplace `½·log α`, so a data-free Euclidean axis is exactly flat.
/// Selecting a periodic precision needs the circle's own integrated block, not
/// its Laplace image (#2933 F27 S3.1). Until then the lane holds it, and its
/// entries still curve the row blocks at that precision.
#[derive(Clone, Debug)]
pub struct SaeSupportArdLayout {
    /// `atom_coordinate[atom][axis]`: the coordinate pricing that axis, `None` for
    /// a held periodic axis.
    pub atom_coordinate: Vec<Vec<Option<usize>>>,
    /// The caller's precisions per atom axis: the search's seed, and the value a
    /// held axis keeps.
    pub entry_precisions: Vec<Vec<f64>>,
    /// Number of ARD log-precision coordinates.
    pub coordinates: usize,
}

impl SaeSupportArdLayout {
    /// The layout for `term` at the caller's precisions. A non-positive precision
    /// has no log coordinate and is refused.
    pub(crate) fn from_term(
        term: &SaeSupportSparseTerm,
        ard_precisions: &[Vec<f64>],
    ) -> Result<Self, String> {
        if ard_precisions.len() != term.k_atoms() {
            return Err(format!(
                "support ARD layout: {} precision blocks for {} atoms",
                ard_precisions.len(),
                term.k_atoms()
            ));
        }
        let mut euclidean = Vec::with_capacity(term.k_atoms());
        for (atom, precisions) in ard_precisions.iter().enumerate() {
            let periods = term.atom_ard_axis_periods(atom);
            if precisions.len() != term.assignment.atom_coord_dim(atom)
                || periods.len() != precisions.len()
            {
                return Err(format!(
                    "support ARD layout: atom {atom} has {} precisions for {} axes",
                    precisions.len(),
                    term.assignment.atom_coord_dim(atom)
                ));
            }
            if let Some(precision) = precisions
                .iter()
                .find(|precision| !(precision.is_finite() && **precision > 0.0))
            {
                return Err(format!(
                    "support ARD layout: atom {atom} precision {precision} has no log \
                     coordinate; the support lane searches log precisions"
                ));
            }
            // A unit vector's precision only scales a constant, so a sphere's is held too.
            let flat = term.assignment.atom_retraction_adds_the_step(atom);
            euclidean.push(
                periods
                    .iter()
                    .map(|period| flat && period.is_none())
                    .collect::<Vec<_>>(),
            );
        }
        // One coordinate per Euclidean (atom, axis) at every atom count, the dense
        // lane's only layout since #3824.
        let mut next = 0usize;
        let atom_coordinate = euclidean
            .iter()
            .map(|axes| {
                axes.iter()
                    .map(|&free| {
                        free.then(|| {
                            next += 1;
                            next - 1
                        })
                    })
                    .collect()
            })
            .collect();
        Ok(Self {
            atom_coordinate,
            entry_precisions: ard_precisions.to_vec(),
            coordinates: next,
        })
    }

    /// The per-atom ARD precisions at the log precisions `log_ard`: `exp(u)` on
    /// every priced axis, the entry precision on every held one.
    pub fn expand(&self, log_ard: ArrayView1<'_, f64>) -> Result<Vec<Vec<f64>>, String> {
        if log_ard.len() != self.coordinates {
            return Err(format!(
                "SaeSupportArdLayout::expand: {} log precisions for {} coordinates",
                log_ard.len(),
                self.coordinates
            ));
        }
        let precisions = gam_problem::checked_exp_log_strengths(log_ard.iter().copied())
            .map_err(|error| {
                format!("SaeSupportArdLayout::expand: invalid log precision: {error}")
            })?;
        Ok(self
            .atom_coordinate
            .iter()
            .zip(&self.entry_precisions)
            .map(|(axes, held)| {
                axes.iter()
                    .zip(held)
                    .map(|(index, &held)| index.map_or(held, |index| precisions[index]))
                    .collect()
            })
            .collect())
    }

    /// The caller's precisions on this layout: each coordinate at the geometric
    /// mean of the entry precisions it prices.
    fn seed(&self) -> Array1<f64> {
        let mut sum = Array1::<f64>::zeros(self.coordinates);
        let mut count = vec![0usize; self.coordinates];
        for (axes, precisions) in self.atom_coordinate.iter().zip(&self.entry_precisions) {
            for (index, &precision) in axes.iter().zip(precisions) {
                if let Some(index) = *index {
                    sum[index] += precision.ln();
                    count[index] += 1;
                }
            }
        }
        // Every coordinate prices at least one axis by construction.
        Array1::from_shape_fn(self.coordinates, |index| sum[index] / count[index] as f64)
    }
}

pub struct SaeSupportOuterRequest {
    pub term: SaeSupportSparseTerm,
    pub target: Array2<f64>,
    pub initial_smoothness: f64,
    /// The ARD precisions the search starts from, per atom axis. Each outer
    /// log-precision coordinate starts at the geometric mean of those it prices,
    /// and a periodic axis keeps its value ([`SaeSupportArdLayout`]).
    pub ard_precisions: Vec<Vec<f64>>,
    pub trust_radius: f64,
}

pub struct SaeSupportOuterReport {
    /// The fitted term, its decoders in the units of the request's target.
    pub term: SaeSupportSparseTerm,
    /// The selected noise precision `τ`, the inverse residual variance per response cell.
    pub noise_precision: f64,
    /// The selected smoothing strength of each atom, relative to the noise precision: the
    /// decoder prior's precision is `τ` times this.
    pub lambda_smooth: Vec<f64>,
    /// The ARD precision of each atom axis, relative to the noise precision like
    /// `lambda_smooth`. The term minimizes the penalized objective of the target in its own
    /// units at exactly these strengths, so out-of-sample rows are solved with them.
    pub ard_precisions: Vec<Vec<f64>>,
    /// The terminal criterion, typed as the support quasi-Laplace score this lane
    /// minimizes. It does not compare with a dense quasi-Laplace score (#2933 F27).
    pub criterion: SaeCriterionScore,
    /// The named terms `criterion` is assembled from.
    pub criterion_components: SaeSupportCriterionComponents,
    pub fixed_point: SaeSupportFixedPointReport,
    pub outer_iterations: usize,
    pub outer_certificate: OuterCriterionCertificate,
    /// The relative tolerance the inner fixed point certified to:
    /// [`SaeSupportSparseTerm::fixed_point_tolerance`] of the term the search started
    /// from.
    pub inner_tolerance: f64,
}

impl SaeSupportOuterReport {
    /// Remove the atoms no row uses any more, and return the places the others had. The rows
    /// can leave an atom by exchanging it. No row's fit then contains it, the evidence prices it
    /// at nothing, and it has no place to offer a new row, so all three are the same without it.
    fn drop_unused_atoms(&mut self) -> Result<Vec<usize>, String> {
        let (offsets, end) = self.term.beta_layout()?;
        let (term, used) = self.term.without_unused_atoms()?;
        if used.len() < self.term.k_atoms() {
            log::info!(
                "support fit: no row uses {} of {} atoms any more; they are removed",
                self.term.k_atoms() - used.len(),
                self.term.k_atoms()
            );
        }
        let step = &mut self.fixed_point.newton_displacement.decoder;
        *step = used
            .iter()
            .flat_map(|&atom| {
                let next = offsets.get(atom + 1).copied().unwrap_or(end);
                step.slice(ndarray::s![offsets[atom]..next]).to_vec()
            })
            .collect();
        self.lambda_smooth = used.iter().map(|&atom| self.lambda_smooth[atom]).collect();
        self.ard_precisions = used
            .iter()
            .map(|&atom| self.ard_precisions[atom].clone())
            .collect();
        self.term = term;
        Ok(used)
    }
}

/// What one atom's smoothness penalty `S_k ⊗ I_P` adds to the criterion, apart from its energy.
struct AtomPenalty {
    /// Decoder directions the penalty reaches.
    rank: usize,
    /// `log|S_k ⊗ I_P|₊`.
    log_pdet: f64,
    /// Decoder directions it does not reach.
    nullity: usize,
}

/// The named terms of one support criterion value (#2933 F27):
/// `cost = penalized_objective + ard_log_partition
///   + ½·(row_log_det + reduced_log_det − penalty_log_pdet) + noise_log_normalizer`.
///
/// The data term, both prior normalizers and the integrated coordinate block are the
/// dense quasi-Laplace score's. The departure shows in the two log-determinants: they
/// factor the Gauss–Newton majorizer rather than the exact observed information. No
/// realised-rank charge or collapse-prevention energy enters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SaeSupportCriterionComponents {
    /// `½‖y − ŷ‖² + ½·Σ_k λ_k β̂ᵀS_kβ̂` plus the ARD energy and every other penalty
    /// the inner solve descends, with `y`, `ŷ` and `β̂` in noise units.
    pub penalized_objective: f64,
    /// The ARD prior's log partition summed over active slots, with its Laplace
    /// constant and quotient sheet count.
    pub ard_log_partition: f64,
    /// `Σ_i log|H_tt^(i)|` of the Gauss–Newton row coordinate blocks.
    pub row_log_det: f64,
    /// `log|S|` of the Gauss–Newton reduced decoder Schur complement.
    pub reduced_log_det: f64,
    /// `log|λS|₊` over the atoms that have rows, as `reduced_log_det`.
    pub penalty_log_pdet: f64,
    /// `−½·(N·P − M₀)·log τ`, the Gaussian likelihood's normalizer at noise precision `τ`
    /// less the share the unpenalized decoder directions integrate out.
    pub noise_log_normalizer: f64,
}

impl SaeSupportCriterionComponents {
    /// The support criterion value these terms assemble.
    pub fn value(&self) -> f64 {
        self.penalized_objective
            + self.ard_log_partition
            + 0.5 * (self.row_log_det + self.reduced_log_det - self.penalty_log_pdet)
            + self.noise_log_normalizer
    }
}

#[derive(Clone)]
struct SupportOuterEvaluation {
    cost: f64,
    components: SaeSupportCriterionComponents,
    gradient: Array1<f64>,
    lambda_smooth: Vec<f64>,
    ard_precisions: Vec<Vec<f64>>,
    fixed_point: SaeSupportFixedPointReport,
    /// Each group's gradient split into the channels it is summed from, published
    /// to the outer certificate so it charges each component its own rounding
    /// and resolution (#2954).
    gradient_parts: Vec<RhoGradientParts>,
    /// The error `cost` carries because its inner fixed point stops short of the
    /// exact mode, published with every order so the outer search compares two
    /// values at their own resolution (#3340).
    inner_residual: InnerResidualCharge,
}

#[derive(Clone)]
struct CachedSupportOuterEvaluation {
    rho: Array1<f64>,
    state_revision: u64,
    available_order: OuterEvalOrder,
    evaluation: SupportOuterEvaluation,
}

impl CachedSupportOuterEvaluation {
    fn matches(
        &self,
        rho: &Array1<f64>,
        state_revision: u64,
        requested_order: OuterEvalOrder,
    ) -> bool {
        self.state_revision == state_revision
            && self.rho.len() == rho.len()
            && self
                .rho
                .iter()
                .zip(rho.iter())
                .all(|(cached, requested)| cached.to_bits() == requested.to_bits())
            && match self.available_order {
                OuterEvalOrder::Value => requested_order == OuterEvalOrder::Value,
                OuterEvalOrder::ValueAndGradient => {
                    requested_order != OuterEvalOrder::ValueGradientHessian
                }
                OuterEvalOrder::ValueGradientHessian => true,
            }
    }
}

struct SaeSupportOuterObjective {
    term: SaeSupportSparseTerm,
    initial_term: SaeSupportSparseTerm,
    target: Array2<f64>,
    /// The log noise precision `term`'s decoders are in units of; zero is the target's
    /// own units, which `initial_term` is in.
    decoder_log_precision: f64,
    layout: SaeSupportSmoothingLayout,
    penalties: Vec<AtomPenalty>,
    ard_layout: SaeSupportArdLayout,
    inner_tolerance: f64,
    trust_radius: f64,
    last_evaluation: Option<CachedSupportOuterEvaluation>,
    /// Identity of the mutable fitted term underlying `last_evaluation`.
    /// Every uncached solve and reset advances it before touching the state, so
    /// a cache entry can never survive a failed or intervening evaluation.
    state_revision: u64,
    /// Uncached-solve counter. Unconditional rather than `#[cfg(test)]`:
    /// the ban scanner rejects `#[cfg(test)]` on a `src/` item (it is not a
    /// dead-code escape hatch), and one `usize` per outer solve is not worth a
    /// cfg split.
    uncached_evaluations: usize,
}

fn atom_penalties(term: &SaeSupportSparseTerm) -> Result<Vec<AtomPenalty>, String> {
    let outputs = term.output_dim();
    term.atoms
        .iter()
        .map(|atom| {
            let symmetric = (atom.smooth_penalty() + &atom.smooth_penalty().t()) * 0.5;
            let (values, _) = symmetric
                .eigh(Side::Lower)
                .map_err(|error| format!("support smooth-penalty eigendecomposition: {error}"))?;
            // gam-solve's REML rule. Every install path already refuses a Gram that is not
            // positive semidefinite (`SaeManifoldAtom::validate_reference_function_gram`), so
            // an eigenvalue at or below the threshold is a null mode here, not a refusal.
            let threshold =
                gam_solve::estimate::reml::reml_outer_engine::positive_eigenvalue_threshold(
                    &values.to_vec(),
                );
            let reached = values.iter().filter(|value| **value > threshold);
            let rank = reached.clone().count();
            Ok(AtomPenalty {
                rank: rank * outputs,
                log_pdet: outputs as f64 * reached.map(|value| value.ln()).sum::<f64>(),
                nullity: (values.len() - rank) * outputs,
            })
        })
        .collect()
}

impl SaeSupportOuterObjective {
    fn beta_layout(&self) -> Result<(Vec<usize>, usize), EstimationError> {
        self.term.beta_layout().map_err(outer_error)
    }

    /// Outer coordinates: the smoothing groups, the ARD log precisions, and last the log
    /// noise precision.
    fn n_params(&self) -> usize {
        self.layout.group_keys.len() + self.ard_layout.coordinates + 1
    }

    /// Move the problem to noise units at `log_precision`: the target scaled to unit noise,
    /// and the warm decoders rescaled with it, so the term keeps its image of the target.
    fn enter_noise_units(&mut self, log_precision: f64) -> Array2<f64> {
        self.term
            .scale_decoders((0.5 * (log_precision - self.decoder_log_precision)).exp());
        self.decoder_log_precision = log_precision;
        &self.target * (0.5 * log_precision).exp()
    }

    /// The atoms that have rows, with their penalties. The evidence is over these alone.
    fn used_penalties(&self) -> impl Iterator<Item = (usize, &AtomPenalty)> {
        let unused = self.term.atoms_without_rows();
        self.penalties
            .iter()
            .enumerate()
            .filter(move |(atom, _)| !unused.contains(atom))
    }

    /// `log|λS|₊`.
    fn penalty_log_pdet(&self, lambda_smooth: &[f64]) -> f64 {
        self.used_penalties()
            .map(|(atom, penalty)| {
                penalty.log_pdet + penalty.rank as f64 * lambda_smooth[atom].ln()
            })
            .sum()
    }

    /// `N·P − M₀`: the response cells less the decoder directions no penalty reaches, the
    /// power of `√τ` in the marginal likelihood.
    fn residual_dof(&self) -> f64 {
        let free = self
            .used_penalties()
            .map(|(_, penalty)| penalty.nullity)
            .sum::<usize>();
        self.target.len() as f64 - free as f64
    }

    /// `(λ per atom, α per atom axis)` at the outer point `rho`.
    fn split(&self, rho: &Array1<f64>) -> Result<(Vec<f64>, Vec<Vec<f64>>), EstimationError> {
        if rho.len() != self.n_params() {
            return Err(outer_error(format!(
                "support outer point has {} coordinates; the layout has {} smoothing groups, \
                 {} ARD log precisions and the noise precision",
                rho.len(),
                self.layout.group_keys.len(),
                self.ard_layout.coordinates
            )));
        }
        let groups = self.layout.group_keys.len();
        let lambda_smooth = self
            .layout
            .expand(&rho.slice(ndarray::s![..groups]).to_owned())
            .map_err(outer_error)?;
        let ard = self
            .ard_layout
            .expand(rho.slice(ndarray::s![groups..rho.len() - 1]))
            .map_err(outer_error)?;
        Ok((lambda_smooth, ard))
    }

    /// `g_ρ = ∂(∇_θ ℓ_pen)/∂ρ_g = Σ_{k ∈ g} λ_k (S_k ⊗ I_P) β̂`: the group penalty
    /// applied to the decoder, zero in the coordinate block, in the border layout.
    fn smoothing_state_direction(
        &self,
        group: usize,
        lambda_smooth: &[f64],
        beta_offsets: &[usize],
        beta_dim: usize,
    ) -> Array1<f64> {
        let output_dim = self.term.output_dim();
        let mut beta = Array1::<f64>::zeros(beta_dim);
        for atom in 0..self.term.k_atoms() {
            if self.layout.atom_group[atom] != group {
                continue;
            }
            let offset = beta_offsets[atom];
            let lambda = lambda_smooth[atom];
            let sb = self.term.atoms[atom]
                .smooth_penalty()
                .dot(self.term.atoms[atom].decoder_coefficients());
            for basis in 0..self.term.atoms[atom].basis_size() {
                for output in 0..output_dim {
                    beta[offset + basis * output_dim + output] = lambda * sb[[basis, output]];
                }
            }
        }
        beta
    }

    fn penalty_energy_by_group(&self, lambda_smooth: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.layout.group_keys.len()];
        for atom in 0..self.term.k_atoms() {
            let sb = self.term.atoms[atom]
                .smooth_penalty()
                .dot(self.term.atoms[atom].decoder_coefficients());
            let energy = self.term.atoms[atom]
                .decoder_coefficients()
                .iter()
                .zip(sb.iter())
                .map(|(left, right)| left * right)
                .sum::<f64>();
            out[self.layout.atom_group[atom]] += lambda_smooth[atom] * energy;
        }
        out
    }

    fn evaluate_for_order(
        &mut self,
        rho: &Array1<f64>,
        requested_order: OuterEvalOrder,
    ) -> Result<SupportOuterEvaluation, EstimationError> {
        if let Some(cached) = &self.last_evaluation
            && cached.matches(rho, self.state_revision, requested_order)
        {
            return Ok(cached.evaluation.clone());
        }

        // Invalidate before the inner solve mutates `term`: a refused
        // evaluation must never leave the previous point reusable against a
        // different fitted state. Wrapping is safe because the sole cache entry
        // is gone before the revision advances.
        self.last_evaluation = None;
        self.state_revision = self.state_revision.wrapping_add(1);
        self.uncached_evaluations += 1;
        let evaluation = self.evaluate_uncached(rho)?;
        // The implementation always computes the analytic gradient alongside
        // the value. A value request therefore populates a gradient-capable
        // entry; a declared VGH request additionally establishes that the
        // unavailable-Hessian result is the requested maximum capability.
        let available_order = match requested_order {
            OuterEvalOrder::ValueGradientHessian => OuterEvalOrder::ValueGradientHessian,
            OuterEvalOrder::Value | OuterEvalOrder::ValueAndGradient => {
                OuterEvalOrder::ValueAndGradient
            }
        };
        self.last_evaluation = Some(CachedSupportOuterEvaluation {
            rho: rho.clone(),
            state_revision: self.state_revision,
            available_order,
            evaluation: evaluation.clone(),
        });
        Ok(evaluation)
    }

    fn evaluate(&mut self, rho: &Array1<f64>) -> Result<SupportOuterEvaluation, EstimationError> {
        self.evaluate_for_order(rho, OuterEvalOrder::ValueAndGradient)
    }

    fn evaluate_uncached(
        &mut self,
        rho: &Array1<f64>,
    ) -> Result<SupportOuterEvaluation, EstimationError> {
        let (lambda_smooth, ard) = self.split(rho)?;
        let groups = self.layout.group_keys.len();
        let log_precision = rho[rho.len() - 1];
        let target = self.enter_noise_units(log_precision);
        let fixed_point = self
            .term
            .solve_fixed_point(
                target.view(),
                &lambda_smooth,
                &ard,
                self.inner_tolerance,
                self.trust_radius,
            )
            .map_err(outer_error)?;
        let system = self
            .term
            .assemble_arrow_schur(target.view(), &lambda_smooth, &ard)
            .map_err(outer_error)?;
        let timer = std::time::Instant::now();
        let evidence = self
            .term
            .evidence(&system, target.view(), &lambda_smooth, &ard)
            .map_err(outer_error)?;
        log::debug!(
            "support LAML evidence: border {}, row log|H_tt| = {:.6e}, log|S| = {:.6e}, {:.1}s",
            system.k,
            evidence.row_log_det,
            evidence.reduced_log_det,
            timer.elapsed().as_secs_f64(),
        );
        // The data and prior energy in noise units:
        //   ℓ_pen = ½‖y − ŷ‖² + ½·Σ_k λ_k β̂ᵀS_kβ̂ + ARD energy (+ every other penalty the inner solve descends).
        // At the inner optimum θ̂ minimizes ℓ_pen, so the envelope theorem gives
        // dℓ_pen/dρ_g = ∂_ρ_g ℓ_pen|_θ̂ = ½·Σ_{k∈g} λ_k β̂ᵀS_kβ̂ = ½·energy[g], the numerator
        // the gradient below forms. The raw residual sum of squares would carry an
        // implicit response instead, so value and gradient would describe different
        // functions (#2576).
        let penalized_objective = self
            .term
            .penalized_objective(target.view(), &lambda_smooth, &ard)
            .map_err(outer_error)?;
        // The ARD prior's normalizer on every active slot: the partition, Laplace
        // constant and quotient sheets the dense criterion's `loss.ard` carries
        // (#2933 F24–F26). It moves with the ARD log precisions only.
        let ard_log_partition = self
            .term
            .ard_log_partition_total(&ard)
            .map_err(outer_error)?;
        // Every active ARD entry and the coordinate that prices it (#3433).
        let ard_entries = self
            .term
            .support_ard_prior_entries(
                &ard,
                &self.ard_layout.atom_coordinate,
                self.ard_layout.coordinates,
            )
            .map_err(outer_error)?;
        let (beta_offsets, beta_dim) = self.beta_layout()?;
        let residual_dof = self.residual_dof();
        let components = SaeSupportCriterionComponents {
            penalized_objective,
            ard_log_partition,
            row_log_det: evidence.row_log_det,
            reduced_log_det: evidence.reduced_log_det,
            penalty_log_pdet: self.penalty_log_pdet(&lambda_smooth),
            noise_log_normalizer: -0.5 * residual_dof * log_precision,
        };
        let cost = components.value();
        let energy = self.penalty_energy_by_group(&lambda_smooth);
        // The error `cost` carries because the fixed point stops at a residual
        // rather than at the exact inner mode `θ* ≈ θ̂ − Δ` (#3340). To first order
        // `V(θ̂) − V(θ*) = ½·gᵀA⁻¹g + ½·⟨∂log|H|/∂θ, Δ⟩`: the penalized objective's Newton
        // decrement, and the log determinant's move along the same displacement.
        // Each is charged at its magnitude, so the charge bounds the error rather
        // than correcting it. Without it the outer search compares two of this
        // criterion's values only at its statistical resolution
        // `1/(2n)`, and on a small target it reads every accepted BFGS step as no
        // resolved descent.
        let displacement = &fixed_point.newton_displacement;
        let logdet_move = evidence.state.t.dot(&displacement.coordinates)
            + evidence.state.beta.dot(&displacement.decoder);
        let inner_residual = InnerResidualCharge {
            energy: 0.5 * (displacement.decrement_sq.abs() + logdet_move.abs()),
            source: InnerResidualSource::InnerGradient,
        };
        log::debug!(
            "support LAML inner residual charge {:.3e} (Newton decrement² {:.3e}, log-determinant \
             move {:.3e}) at value {:.6e}",
            inner_residual.energy,
            displacement.decrement_sq,
            logdet_move,
            components.value(),
        );
        let n_params = self.n_params();
        let mut gradient = Array1::<f64>::zeros(n_params);
        let mut gradient_parts = Vec::with_capacity(n_params);
        // `log|H|` moves with an outer coordinate in two ways. The fixed-state half is the
        // coordinate's own part of `H`. The mode response is the move of the fitted state: the
        // coordinate changes the inner gradient by `∂g`, and `log|H|` follows by
        // `−⟨adjoint, ∂g⟩`. Both belong to `logdet_h`. Nothing is folded in after the envelope
        // (this lane charges its inexact inner mode through `inner_residual`), so `total` is
        // exactly `fixed_beta + logdet_h + logdet_s` and the certificate's `kkt` residual is
        // zero.
        let atom_group = &self.layout.atom_group;
        for group in 0..groups {
            let frozen_logdet_h = 0.5
                * evidence
                    .smoothing
                    .iter()
                    .zip(atom_group)
                    .filter(|(_, own)| **own == group)
                    .map(|(moved, _)| moved)
                    .sum::<f64>();
            let mode_response_logdet_h = -0.5
                * evidence.adjoint.beta.dot(&self.smoothing_state_direction(
                    group,
                    &lambda_smooth,
                    &beta_offsets,
                    beta_dim,
                ));
            let rank = self
                .used_penalties()
                .filter(|(atom, _)| atom_group[*atom] == group)
                .map(|(_, penalty)| penalty.rank)
                .sum::<usize>();
            let logdet_h = frozen_logdet_h + mode_response_logdet_h;
            let fixed_beta = 0.5 * energy[group];
            let logdet_s = -0.5 * rank as f64;
            gradient[group] = fixed_beta + logdet_h + logdet_s;
            let lambda = rho[group].exp();
            gradient_parts.push(RhoGradientParts {
                index: group,
                lambda,
                block_quadratic: energy[group] / lambda,
                rank,
                dim: beta_dim,
                fixed_beta,
                logdet_h,
                frozen_logdet_h,
                mode_response_logdet_h,
                logdet_s,
                total: gradient[group],
            });
        }
        // The ARD log precisions `u_c = log α_c` (#3433). The prior's value, gradient
        // and majorizer curvature are degree-1 homogeneous in `α`, so each `∂/∂u_c` is
        // the entry itself restricted to `c`. The rank is the active entries the coordinate
        // prices, and `logdet_s` is the log partition's derivative.
        let ard_logdet = ard_entries.contract(&evidence.variances, |entry| entry.majorizer);
        let ard_response = ard_entries.contract(&evidence.adjoint.t, |entry| entry.grad);
        for coordinate in 0..self.ard_layout.coordinates {
            let index = groups + coordinate;
            let energy = ard_entries.energy[coordinate];
            let frozen_logdet_h = 0.5 * ard_logdet[coordinate];
            let mode_response_logdet_h = -0.5 * ard_response[coordinate];
            let logdet_h = frozen_logdet_h + mode_response_logdet_h;
            let logdet_s = ard_entries.log_partition_gradient[coordinate];
            gradient[index] = energy + logdet_h + logdet_s;
            let lambda = rho[index].exp();
            gradient_parts.push(RhoGradientParts {
                index,
                lambda,
                block_quadratic: 2.0 * energy / lambda,
                rank: ard_entries.priced[coordinate],
                dim: evidence.adjoint.t.len(),
                fixed_beta: energy,
                logdet_h,
                frozen_logdet_h,
                mode_response_logdet_h,
                logdet_s,
                total: gradient[index],
            });
        }
        // The log noise precision `u = log τ`. With `ỹ = √τ·y`, the target enters only the
        // residual, so
        //   ∂ℓ_pen/∂u = ½⟨ỹ − f, ỹ⟩ (envelope theorem), ∂(∇_θ ℓ_pen)/∂u = −½·Jᵀỹ,
        // and the Gauss–Newton `log|H|` moves only through the inner mode.
        let pullback = self
            .term
            .target_pullback(target.view())
            .map_err(outer_error)?;
        {
            let index = n_params - 1;
            let residual = self
                .term
                .raw_residual(target.view())
                .map_err(outer_error)?;
            let fixed_beta = 0.5
                * residual
                    .iter()
                    .zip(target.iter())
                    .map(|(residual, value)| residual * value)
                    .sum::<f64>();
            let logdet_h = 0.25
                * (evidence.adjoint.t.dot(&pullback.t) + evidence.adjoint.beta.dot(&pullback.beta));
            let logdet_s = -0.5 * residual_dof;
            gradient[index] = fixed_beta + logdet_h + logdet_s;
            let lambda = log_precision.exp();
            gradient_parts.push(RhoGradientParts {
                index,
                lambda,
                block_quadratic: 2.0 * fixed_beta / lambda,
                rank: residual_dof.max(0.0) as usize,
                dim: target.len(),
                fixed_beta,
                logdet_h,
                frozen_logdet_h: 0.0,
                mode_response_logdet_h: logdet_h,
                logdet_s,
                total: gradient[index],
            });
        }
        if !cost.is_finite() || gradient.iter().any(|value| !value.is_finite()) {
            return Err(outer_error(
                "support LAML produced a non-finite value or gradient",
            ));
        }
        Ok(SupportOuterEvaluation {
            cost,
            components,
            gradient,
            lambda_smooth,
            ard_precisions: ard,
            fixed_point,
            gradient_parts,
            inner_residual,
        })
    }
}

impl OuterObjective for SaeSupportOuterObjective {
    fn capability(&self) -> OuterCapability {
        OuterCapability {
            gradient: Derivative::Analytic,
            hessian: DeclaredHessianForm::Unavailable,
            n_params: self.n_params(),
            psi_dim: 0,
            fixed_point_available: false,
            barrier_config: None,
            prefer_gradient_only: true,
            disable_fixed_point: true,
        }
    }

    fn eval_cost(&mut self, rho: &Array1<f64>) -> Result<f64, EstimationError> {
        self.evaluate_for_order(rho, OuterEvalOrder::Value)
            .map(|evaluation| {
                record_certificate_inner_residual(evaluation.inner_residual);
                evaluation.cost
            })
    }

    fn eval(&mut self, rho: &Array1<f64>) -> Result<OuterEval, EstimationError> {
        let evaluation = self.evaluate_for_order(rho, OuterEvalOrder::ValueAndGradient)?;
        record_certificate_parts(&evaluation.gradient_parts);
        record_certificate_inner_residual(evaluation.inner_residual);
        Ok(OuterEval {
            cost: evaluation.cost,
            gradient: evaluation.gradient,
            hessian: HessianValue::Unavailable,
            inner_beta_hint: None,
        })
    }

    fn eval_with_order(
        &mut self,
        rho: &Array1<f64>,
        order: OuterEvalOrder,
    ) -> Result<OuterEval, EstimationError> {
        let evaluation = self.evaluate_for_order(rho, order)?;
        record_certificate_inner_residual(evaluation.inner_residual);
        match order {
            OuterEvalOrder::Value => Ok(OuterEval::value_only(evaluation.cost, rho.len(), None)),
            OuterEvalOrder::ValueAndGradient | OuterEvalOrder::ValueGradientHessian => {
                record_certificate_parts(&evaluation.gradient_parts);
                Ok(OuterEval {
                    cost: evaluation.cost,
                    gradient: evaluation.gradient,
                    hessian: HessianValue::Unavailable,
                    inner_beta_hint: None,
                })
            }
        }
    }

    fn reset(&mut self) {
        self.term = self.initial_term.clone();
        self.decoder_log_precision = 0.0;
        self.last_evaluation = None;
        self.state_revision = self.state_revision.wrapping_add(1);
    }

    fn seed_inner_state(&mut self, beta: &Array1<f64>) -> Result<SeedOutcome, EstimationError> {
        if beta.iter().any(|value| !value.is_finite()) {
            return Err(outer_error(
                "support outer seed contains a non-finite value",
            ));
        }
        Ok(SeedOutcome::NoSlot)
    }
}

/// The grouped smoothing coordinates' domain (#2812) at the entry state. Each
/// atom's decoder data Gram against its native smooth penalty gives generalized
/// eigenvalues `γ_j` on the penalty range. A group's eigenvalues are the union
/// over its atoms, and its domain is `[ln(√ε·γ_min), ln(γ_max/√ε)]`: past either
/// face every direction's share of the ρ-gradient is under its own round-off,
/// so a railed strength is a structural result. A group whose penalized
/// directions carry no data curvature keeps the precision box. This replaces
/// the outer engine's ±30 fallback on this lane (SPEC rule 20, #2902 row 8).
fn support_smoothing_domain(
    term: &SaeSupportSparseTerm,
    layout: &SaeSupportSmoothingLayout,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    use gam_solve::estimate::rho_domain;
    let groups = layout.group_keys.len();
    let mut gammas_by_group = vec![Vec::<f64>::new(); groups];
    for atom_idx in 0..term.k_atoms() {
        let gram = term.atom_decoder_gram(atom_idx)?;
        if let Some(gammas) =
            rho_domain::penalty_range_gammas_from_gram(&gram, term.atoms[atom_idx].smooth_penalty())
        {
            gammas_by_group[layout.atom_group[atom_idx]].extend(gammas);
        }
    }
    let mut lower = Array1::<f64>::zeros(groups);
    let mut upper = Array1::<f64>::zeros(groups);
    for (group, gammas) in gammas_by_group.iter().enumerate() {
        let (lo, hi) =
            rho_domain::coordinate_domain(rho_domain::resolvability_interval(gammas), None);
        lower[group] = lo;
        upper[group] = hi;
    }
    Ok((lower, upper))
}

/// The ARD log-precision coordinates' domain at the entry state, on the smoothing
/// domain's rule (#2812, #3433). The prior's curvature on one slot axis is `α` times
/// a unit coefficient, and the data's is that slot's Gauss–Newton `‖∂f/∂t_a‖²`, so
/// the data curvatures are the coordinate's generalized eigenvalues `γ`
/// ([`SaeSupportSparseTerm::support_ard_axis_curvature_ranges`]). A coordinate's
/// eigenvalues are the extremes over the atom axes it prices, and past
/// `[ln(√ε·γ_min), ln(γ_max/√ε)]` every slot's share of its gradient is under
/// round-off. The data curvature is in noise units, so its extremes are taken over the
/// noise precision's own domain. A coordinate whose axes carry no data curvature keeps the
/// precision box.
fn support_ard_domain(
    term: &SaeSupportSparseTerm,
    layout: &SaeSupportArdLayout,
    (noise_lower, noise_upper): (f64, f64),
) -> Result<(Array1<f64>, Array1<f64>), String> {
    use gam_solve::estimate::rho_domain;
    let ranges = term.support_ard_axis_curvature_ranges()?;
    let mut gammas_by_coordinate = vec![Vec::<f64>::new(); layout.coordinates];
    for (atom_ranges, axes) in ranges.iter().zip(&layout.atom_coordinate) {
        for (&(smallest, largest), index) in atom_ranges.iter().zip(axes) {
            if let Some(index) = *index
                && largest > 0.0
            {
                gammas_by_coordinate[index]
                    .extend([smallest * noise_lower.exp(), largest * noise_upper.exp()]);
            }
        }
    }
    let mut lower = Array1::<f64>::zeros(layout.coordinates);
    let mut upper = Array1::<f64>::zeros(layout.coordinates);
    for (index, gammas) in gammas_by_coordinate.iter().enumerate() {
        let (lo, hi) =
            rho_domain::coordinate_domain(rho_domain::resolvability_interval(gammas), None);
        lower[index] = lo;
        upper[index] = hi;
    }
    Ok((lower, upper))
}

/// The log noise precision's domain and start. Its generalized eigenvalue is the target's
/// inverse mean square: below `√ε` of it the data's share of the gradient is under
/// round-off, and above `1/√ε` of it so is the residual's. The search starts where the
/// noise is all of the target.
fn support_noise_domain(target: ArrayView2<'_, f64>) -> (f64, f64, f64) {
    use gam_solve::estimate::rho_domain;
    let precision =
        target.len() as f64 / target.iter().map(|value| value * value).sum::<f64>();
    let (lower, upper) =
        rho_domain::coordinate_domain(rho_domain::resolvability_interval(&[precision]), None);
    (lower, upper, precision.ln().max(lower).min(upper))
}

/// The whole outer box, in the outer coordinates' order.
fn support_outer_domain(
    term: &SaeSupportSparseTerm,
    layout: &SaeSupportSmoothingLayout,
    ard_layout: &SaeSupportArdLayout,
    target: ArrayView2<'_, f64>,
) -> Result<(Array1<f64>, Array1<f64>), String> {
    let (smoothing_lower, smoothing_upper) = support_smoothing_domain(term, layout)?;
    let (noise_lower, noise_upper, _) = support_noise_domain(target);
    let (ard_lower, ard_upper) =
        support_ard_domain(term, ard_layout, (noise_lower, noise_upper))?;
    let concatenate = |smoothing: &Array1<f64>, ard: &Array1<f64>, noise: f64| {
        smoothing
            .iter()
            .chain(ard.iter())
            .copied()
            .chain(std::iter::once(noise))
            .collect::<Array1<f64>>()
    };
    Ok((
        concatenate(&smoothing_lower, &ard_lower, noise_lower),
        concatenate(&smoothing_upper, &ard_upper, noise_upper),
    ))
}

/// Select topology-grouped smoothing strengths, the ARD log precisions and the noise
/// precision through the shared generic outer optimizer. Only a terminal point with an analytic stationarity
/// certificate is returned.
pub fn run_sae_support_outer(
    request: SaeSupportOuterRequest,
) -> Result<SaeSupportOuterReport, EstimationError> {
    if !(request.initial_smoothness.is_finite() && request.initial_smoothness > 0.0) {
        return Err(outer_error(format!(
            "support outer initial_smoothness must be finite and positive; got {}",
            request.initial_smoothness
        )));
    }
    let layout = SaeSupportSmoothingLayout::from_term(&request.term);
    if layout.group_keys.is_empty() {
        return Err(outer_error(
            "support outer requires at least one smoothing group",
        ));
    }
    let penalties = atom_penalties(&request.term).map_err(outer_error)?;
    let ard_layout = SaeSupportArdLayout::from_term(&request.term, &request.ard_precisions)
        .map_err(outer_error)?;
    let (rho_lower, rho_upper) =
        support_outer_domain(&request.term, &layout, &ard_layout, request.target.view())
            .map_err(outer_error)?;
    let (_, _, noise_seed) = support_noise_domain(request.target.view());
    let ard_seed = ard_layout.seed();
    let groups = layout.group_keys.len();
    // #2954: the criterion's rows and the reduced Schur's border are the
    // formation counts the certificate charges each gradient component's
    // rounding at. Its resolution is each group's own O(rank) scale, which the
    // parts `evaluate_uncached` publishes carry; the response-cell count scaled a
    // band the gradient never had.
    let n_cells = request.target.len();
    let (_, beta_dim) = request.term.beta_layout().map_err(outer_error)?;
    let initial_term = request.term.clone();
    // The inner fixed point certifies to the resolution its own objective has, not to
    // a caller's number, so every driver of this engine gets the same derived value.
    let inner_tolerance = request.term.fixed_point_tolerance();
    let mut objective = SaeSupportOuterObjective {
        term: request.term,
        initial_term,
        target: request.target,
        decoder_log_precision: 0.0,
        layout,
        penalties,
        ard_layout,
        inner_tolerance,
        trust_radius: request.trust_radius,
        last_evaluation: None,
        state_revision: 0,
        uncached_evaluations: 0,
    };
    // The caller's smoothness and ARD precisions, placed in the domain the search has.
    let initial_log_smoothness = request.initial_smoothness.ln();
    let initial_rho = std::iter::repeat_n(initial_log_smoothness, groups)
        .chain(ard_seed)
        .chain(std::iter::once(noise_seed))
        .zip(rho_lower.iter().zip(&rho_upper))
        .map(|(seed, (&lower, &upper))| seed.max(lower).min(upper))
        .collect::<Array1<f64>>();
    let problem = OuterProblem::new(objective.n_params())
        .with_gradient(Derivative::Analytic)
        .with_hessian(DeclaredHessianForm::Unavailable)
        .with_disable_fixed_point(true)
        .with_problem_size(n_cells, beta_dim)
        .with_bounds(rho_lower, rho_upper)
        .with_initial_rho(initial_rho);
    let search = problem.run(&mut objective, SUPPORT_LAML_CONTEXT)?;
    let outer_certificate = search
        .criterion_certificate
        .clone()
        .filter(OuterCriterionCertificate::certifies)
        .ok_or_else(|| {
            outer_error(format!(
                "support outer returned without an analytic stationarity certificate after {} iterations",
                search.iterations
            ))
        })?;
    let terminal = objective.evaluate(&search.rho)?;
    // Back to the target's units: `ℓ_pen/τ` is the objective of the raw target, with every
    // prior precision divided by `τ`. The smoothing strengths already are relative.
    let noise_precision = search.rho[search.rho.len() - 1].exp();
    objective.term.scale_decoders(noise_precision.sqrt().recip());
    let mut ard_precisions = terminal.ard_precisions;
    for precision in ard_precisions.iter_mut().flatten() {
        *precision /= noise_precision;
    }
    Ok(SaeSupportOuterReport {
        term: objective.term,
        noise_precision,
        lambda_smooth: terminal.lambda_smooth,
        ard_precisions,
        criterion: SaeCriterionScore::new(SaeCriterionKind::SupportQuasiLaplace, terminal.cost),
        criterion_components: terminal.components,
        fixed_point: terminal.fixed_point,
        outer_iterations: search.iterations,
        outer_certificate,
        inner_tolerance,
    })
}

/// One evaluation's gradient split by probe block: the search's probes `[..seen]` and
/// the unseen rest.
pub(crate) struct ProbeBlockGradients {
    /// The gradient re-estimated from the unseen probes alone.
    pub(crate) unseen_gradient: Array1<f64>,
    /// Its Hutchinson standard error, from the unseen probes' spread.
    pub(crate) unseen_std_err: Array1<f64>,
    /// The Hutchinson standard error of a gradient taken from the seen probes alone.
    pub(crate) seen_std_err: Array1<f64>,
}

/// Split one evaluation's per-probe samples of the gradient's log-determinant half at
/// `seen` (see [`ProbeBlockGradients`]). The rest of `gradient` is deterministic and
/// common to every probe. The dense lane judges its certified points here.
pub(crate) fn probe_block_gradients(
    gradient: &Array1<f64>,
    samples: &Array2<f64>,
    seen: usize,
) -> Result<ProbeBlockGradients, EstimationError> {
    let probes = samples.nrows();
    if seen >= probes || samples.ncols() != gradient.len() {
        return Err(outer_error(format!(
            "per-probe gradient samples {probes}x{} cannot hold {seen} seen probes and {} \
             outer coordinates",
            samples.ncols(),
            gradient.len()
        )));
    }
    let groups = gradient.len();
    let mut unseen_gradient = gradient.clone();
    let mut unseen_std_err = Array1::<f64>::zeros(groups);
    let mut seen_std_err = Array1::<f64>::zeros(groups);
    let unmeasurable = |count: usize| {
        outer_error(format!(
            "cannot measure a gradient standard error from {count} probes"
        ))
    };
    for group in 0..groups {
        let column = samples.column(group).to_vec();
        let mean = column.iter().sum::<f64>() / probes as f64;
        let (seen_block, unseen_block) = column.split_at(seen);
        let unseen_mean = unseen_block.iter().sum::<f64>() / unseen_block.len() as f64;
        unseen_gradient[group] += unseen_mean - mean;
        unseen_std_err[group] = hutchinson_standard_error(unseen_block)
            .ok_or_else(|| unmeasurable(unseen_block.len()))?;
        seen_std_err[group] =
            hutchinson_standard_error(seen_block).ok_or_else(|| unmeasurable(seen_block.len()))?;
    }
    Ok(ProbeBlockGradients {
        unseen_gradient,
        unseen_std_err,
        seen_std_err,
    })
}

/// Refuse a frozen plan the host cannot store: `probes` probe vectors, plus one
/// shifted solve per probe per quadrature node, each of border width. The ceiling is
/// the host's single-materialization cap, the one the rational ladder's deflation
/// rank is admitted against. The dense manifold criterion's streaming evidence sizes its
/// validation plans here.
pub(crate) fn admit_logdet_probe_plan(
    probes: usize,
    nodes: usize,
    border: usize,
) -> Result<(), EstimationError> {
    let cap = gam_runtime::resource::ResourcePolicy::default_library()
        .max_single_materialization_bytes;
    let bytes = probes
        .checked_mul(nodes.saturating_add(1))
        .and_then(|count| count.checked_mul(border))
        .and_then(|count| count.checked_mul(std::mem::size_of::<f64>()));
    match bytes {
        Some(bytes) if bytes <= cap => Ok(()),
        _ => Err(outer_error(format!(
            "the rational log-determinant surrogate cannot check its certified point on \
             {probes} probes: a plan of {nodes} nodes on border {border} needs {} bytes \
             against the host's single-materialization cap of {cap}",
            bytes.map_or_else(|| "more than usize::MAX".to_string(), |bytes| bytes.to_string())
        ))),
    }
}

/// Request for [`fit_sae_support_sparse`]: one hard-TopK support-sparse fit of an uncentered `N×P` target.
pub struct SaeSupportSparseFitRequest<'a> {
    /// Activations `N×P`. The fit centers them on their column mean.
    pub target: ndarray::ArrayView2<'a, f64>,
    /// Per-atom chart family. `"auto"` entries resolve through
    /// [`resolve_support_auto_atoms`].
    pub atom_basis: Vec<String>,
    /// Per-atom public dimension.
    pub atom_dim: Vec<usize>,
    /// Per-row TopK support width.
    pub support_k: usize,
    /// Initial isotropic smoothing strength seeding the outer LAML search.
    pub initial_smoothness: f64,
    /// Inner coordinate trust radius.
    pub trust_radius: f64,
    /// Deterministic seed for the support routing.
    pub random_state: u64,
}

/// A converged support-sparse fit, in target coordinates. It has only atoms that some row
/// uses, so it can have fewer than were asked for.
pub struct SaeSupportSparseFit {
    /// The certified outer report: converged term, selected smoothing, criterion
    /// and both certificates.
    pub outer: SaeSupportOuterReport,
    /// The chart family of each atom of the fitted term.
    pub atom_basis: Vec<String>,
    /// The public dimension of each atom of the fitted term.
    pub atom_dim: Vec<usize>,
    /// Column mean the target was centered on, length `P`.
    pub training_mean: Vec<f64>,
    /// In-sample reconstruction `training_mean + Ĉ`, `N×P`.
    pub fitted: Array2<f64>,
    /// `1 − RSS/TSS` against the training mean; `1` when the target has no
    /// variance about its mean.
    pub reconstruction_r2: f64,
}

/// The one production path for a hard-TopK manifold SAE fit, at any `K` (#2023). It resolves the `"auto"` portfolio, admits the support-sparse
/// lane, centers on the training mean, seeds the support routing and the charts,
/// and selects the grouped-LAML smoothing through [`run_sae_support_outer`].
pub fn fit_sae_support_sparse(
    request: SaeSupportSparseFitRequest<'_>,
) -> Result<SaeSupportSparseFit, String> {
    let (n_obs, output_dim) = request.target.dim();
    let requested_atoms = request.atom_basis.len();
    let mut resolved_basis = request.atom_basis;
    resolve_support_auto_atoms(&mut resolved_basis);
    let effective_dims = sae_support_effective_atom_dims(&resolved_basis, &request.atom_dim)?;
    let d_max = effective_dims.iter().copied().max().unwrap_or(1);
    let admission = crate::front_door::admit_support_manifold(
        n_obs,
        output_dim,
        requested_atoms,
        d_max,
        request.support_k,
    )?;
    let training_mean = request
        .target
        .mean_axis(ndarray::Axis(0))
        .ok_or_else(|| "support-sparse fit requires positive rows".to_string())?
        .to_vec();
    let centered = Array2::from_shape_fn((n_obs, output_dim), |(row, column)| {
        request.target[[row, column]] - training_mean[column]
    });
    let seed = build_sae_support_seed(SaeSupportSeedRequest {
        target: centered.view(),
        atom_basis: &resolved_basis,
        atom_dim: &request.atom_dim,
        support_k: request.support_k,
        random_state: request.random_state,
        admission,
    })?;
    let retained = seed.retained_atom_indices;
    let atom_basis = retained
        .iter()
        .map(|&atom| resolved_basis[atom].clone())
        .collect::<Vec<_>>();
    let atom_dim = retained
        .iter()
        .map(|&atom| request.atom_dim[atom])
        .collect::<Vec<_>>();
    let term_seed = build_sae_support_term_seed(SaeSupportTermSeedRequest {
        assignment: seed.assignment,
        atom_basis: atom_basis.clone(),
        atom_dim: atom_dim.clone(),
        output_dim,
        random_state: request.random_state,
    })?;
    let ard_precisions = (0..term_seed.term.k_atoms())
        .map(|atom| {
            let assignment = &term_seed.term.assignment;
            // On a tangent plane, precision ½ has the density `1/4π` of the uniform prior on
            // the unit sphere.
            let precision = if assignment.atom_retraction_adds_the_step(atom) { 1.0 } else { 0.5 };
            vec![precision; assignment.atom_coord_dim(atom)]
        })
        .collect::<Vec<_>>();
    let mut outer = run_sae_support_outer(SaeSupportOuterRequest {
        term: term_seed.term,
        target: centered,
        initial_smoothness: request.initial_smoothness,
        ard_precisions,
        trust_radius: request.trust_radius,
    })
    .map_err(|error| error.to_string())?;
    let used = outer.drop_unused_atoms()?;
    let mut fitted = outer.term.reconstruct()?;
    let mut residual_ss = 0.0_f64;
    let mut total_ss = 0.0_f64;
    for row in 0..n_obs {
        for column in 0..output_dim {
            fitted[[row, column]] += training_mean[column];
            let truth = request.target[[row, column]];
            residual_ss += (truth - fitted[[row, column]]).powi(2);
            total_ss += (truth - training_mean[column]).powi(2);
        }
    }
    let reconstruction_r2 = if total_ss > 0.0 {
        1.0 - residual_ss / total_ss
    } else {
        1.0
    };
    Ok(SaeSupportSparseFit {
        outer,
        atom_basis: used.iter().map(|&atom| atom_basis[atom].clone()).collect(),
        atom_dim: used.iter().map(|&atom| atom_dim[atom]).collect(),
        training_mean,
        fitted,
        reconstruction_r2,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
    use ndarray::array;
    use std::sync::Arc;

    fn atom(
        name: &str,
        kind: SaeAtomBasisKind,
        d: usize,
        evaluator: Arc<dyn SaeBasisSecondJet>,
        coords: &[f64],
        decoder: Array2<f64>,
    ) -> SaeManifoldAtom {
        let coord = Array2::from_shape_vec((1, d), coords.to_vec()).expect("coords");
        let (phi, jet) = evaluator.evaluate(coord.view()).expect("evaluate");
        let m = phi.ncols();
        SaeManifoldAtom::new_with_provided_function_gram(
            name,
            kind,
            d,
            phi,
            jet,
            decoder,
            Array2::eye(m),
        )
        .expect("atom")
        .with_basis_second_jet(evaluator)
    }

    /// Two-group heterogeneous support fixture (K = 2 atoms > P = 1 response
    /// cells) whose smoothing selection is the exact regime the outer criterion
    /// desync afflicts. The target leaves a genuine residual so the penalized
    /// deviance and every per-group penalty energy are strictly positive.
    ///
    /// The periodic latent coordinate is seeded AWAY from a quarter period. With
    /// one active row per atom the exact ridge decoder block makes the fitted row
    /// interpolate the target, so the likelihood coordinate Jacobian
    /// `b·phi'(t)` collapses and the coordinate normal equation is carried
    /// entirely by the von-Mises PSD majorizer `max(alpha·cos(kappa·t), 0)`. That
    /// majorizer is exactly zero at `t = p/4` (period `p`), where the prior
    /// gradient `(alpha/kappa)·sin(kappa·t)` is still maximal — a zero-curvature
    /// block with a non-zero right-hand side, which `solve_psd_minimum_norm`
    /// (correctly) refuses as an RHS in the normal-equation null space. Seeding at
    /// `t = 0.1` (period 1) keeps `cos(kappa·t) = 0.809 > 0`, and because the
    /// von-Mises prior pulls the coordinate toward its mode at `t = 0`, every
    /// later iterate moves further from `p/4`, so the coordinate block stays
    /// strictly positive definite all the way to the recurring fixed point.
    fn build_objective() -> SaeSupportOuterObjective {
        build_objective_at(&unit_ard_precisions())
    }

    /// [`build_objective`] entering at the ARD precisions `entry_ard`, which the
    /// circle's held axis keeps.
    fn build_objective_at(entry_ard: &[Vec<f64>]) -> SaeSupportOuterObjective {
        let periodic_eval: Arc<dyn SaeBasisSecondJet> =
            Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
        let patch_eval: Arc<dyn SaeBasisSecondJet> =
            Arc::new(EuclideanPatchEvaluator::new(2, 1).expect("patch"));
        let atoms = vec![
            atom(
                "circle",
                SaeAtomBasisKind::Periodic,
                1,
                periodic_eval,
                &[0.3],
                array![[0.2], [1.1], [-0.4]],
            ),
            atom(
                "plane",
                SaeAtomBasisKind::Linear,
                2,
                patch_eval,
                &[0.1, -0.2],
                array![[0.3], [2.0], [-1.0]],
            ),
        ];
        let specs = vec![
            SaeAssignmentAtomSpec {
                latent_dim: 1,
                manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
                retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
            },
            SaeAssignmentAtomSpec::euclidean(2),
        ];
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            2,
            2,
            1,
            specs,
            vec![vec![0], vec![1]],
            vec![vec![0.1], vec![3.0, 1.0]],
        )
        .expect("state");
        let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
        let layout = SaeSupportSmoothingLayout::from_term(&term);
        assert_eq!(layout.group_keys.len(), 2, "fixture must expose two groups");
        let penalties = atom_penalties(&term).expect("spectrum");
        let ard_layout =
            SaeSupportArdLayout::from_term(&term, entry_ard).expect("ARD layout");
        assert_eq!(
            ard_layout.coordinates, 2,
            "fixture must expose one ARD log precision per Euclidean atom axis and hold the \
             periodic one"
        );
        let initial_term = term.clone();
        SaeSupportOuterObjective {
            term,
            initial_term,
            target: array![[1.4], [4.3]],
            decoder_log_precision: 0.0,
            layout,
            penalties,
            ard_layout,
            inner_tolerance: 1.0e-9,
            trust_radius: 1.0,
            last_evaluation: None,
            state_revision: 0,
            uncached_evaluations: 0,
        }
    }

    /// The fixtures' ARD precisions, `α = 1` on every atom axis: the circle's is
    /// held there, the plane's two are the outer coordinates' entry.
    fn unit_ard_precisions() -> Vec<Vec<f64>> {
        vec![vec![1.0], vec![1.0, 1.0]]
    }

    /// The fixtures' ARD log precisions at `α = 1` on every Euclidean atom axis.
    const UNIT_LOG_ARD: [f64; 2] = [0.0; 2];

    /// The outer point `[smoothing log strengths…, ARD log precisions…, 0]`, at unit noise
    /// precision, where the noise units are the target's own.
    fn outer_point(smoothing: &[f64], log_ard: &[f64]) -> Array1<f64> {
        smoothing.iter().chain(log_ard).chain(&[0.0]).copied().collect()
    }

    /// #2634 — the first-order bridge asks for a value during line search and
    /// then for value+gradient at the accepted point. This objective computes
    /// both in one evidence pass, so an exact repeated rho must consume that
    /// pass once. A one-bit-different rho is the negative control: the cache is
    /// exact, never a tolerance-based warm-start shortcut.
    #[test]
    fn identical_value_then_gradient_evaluates_support_laml_once_2634() {
        let mut objective = build_objective();
        let rho = outer_point(&[0.0, 0.0], &UNIT_LOG_ARD);
        let value = objective
            .eval_with_order(&rho, OuterEvalOrder::Value)
            .expect("value evaluation");
        assert_eq!(objective.uncached_evaluations, 1);

        let value_and_gradient = objective
            .eval_with_order(&rho, OuterEvalOrder::ValueAndGradient)
            .expect("the full evaluation reuses the value pass");
        assert_eq!(
            objective.uncached_evaluations, 1,
            "an identical rho must not repeat the inner solve and evidence pass"
        );
        assert_eq!(value.cost.to_bits(), value_and_gradient.cost.to_bits());
        assert!(
            value_and_gradient.gradient.iter().all(|value| value.is_finite()),
            "the reused full evaluation must retain its analytic gradient"
        );

        let mut adjacent = rho.clone();
        adjacent[0] = f64::from_bits(rho[0].to_bits() + 1);
        objective
            .eval_with_order(&adjacent, OuterEvalOrder::Value)
            .expect("one-bit-adjacent rho evaluation");
        assert_eq!(
            objective.uncached_evaluations, 2,
            "a one-bit rho change must invalidate the exact cache"
        );
    }

    /// #2634 root gate: a smoothing gradient is the derivative of the fully
    /// profiled production criterion, not the partial derivative obtained by
    /// freezing the coordinates and decoder at the centre point. The latter
    /// dropped the `Gamma^T theta_hat_rho` Laplace response and, together with a
    /// row-coordinate determinant priced without its derivative, reported an uphill
    /// direction as descent on the filed Tier-2 route. The row determinant now
    /// enters with its implicit response (#2933 F27 S2), and this oracle checks both.
    ///
    /// The Euclidean ARD log precisions are outer coordinates too (#3433, F27 S5), so
    /// the same refitted central difference covers them, at precisions away from one,
    /// with the circle's held away from one as well: their
    /// gradient is the prior energy, the normalizer's derivative and both determinants'
    /// explicit and implicit responses. The noise precision is held away from one too, so
    /// its own derivative and every other one are checked in noise units.
    #[test]
    fn profiled_support_outer_gradient_matches_refitted_value_fd_2634() {
        // The circle's precision is held at 1.3; the plane's two are outer coordinates.
        let mut objective = build_objective_at(&[vec![1.3], vec![0.8, 1.6]]);
        let mut base = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &[0.8_f64.ln(), 1.6_f64.ln()]);
        assert_eq!(base.len(), objective.n_params());
        base[objective.n_params() - 1] = 1.7_f64.ln();
        let analytic = objective
            .evaluate(&base)
            .expect("profiled centre evaluation")
            .gradient;
        let h = 2.0e-4;
        for group in 0..base.len() {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[group] += h;
            minus[group] -= h;

            // Both legs start from the same pristine inner state.
            objective.reset();
            let value_plus = objective
                .evaluate(&plus)
                .expect("profiled plus evaluation")
                .cost;
            objective.reset();
            let value_minus = objective
                .evaluate(&minus)
                .expect("profiled minus evaluation")
                .cost;
            let finite_difference = (value_plus - value_minus) / (2.0 * h);
            let gap = (analytic[group] - finite_difference).abs();
            let scale = 1.0 + analytic[group].abs().max(finite_difference.abs());
            eprintln!(
                "#2634 profiled FD {group}: analytic={:.12e}, central_fd={finite_difference:.12e}, gap={gap:.3e}",
                analytic[group],
            );
            assert!(
                gap <= 5.0e-4 * scale,
                "coordinate {group}: profiled analytic gradient {:.9e} != refitted production-value FD {finite_difference:.9e} (gap {gap:.3e}, scale {scale:.3e})",
                analytic[group],
            );
        }
    }

    /// Solve the inner fixed point cleanly from the initial term at `rho`
    /// (rebuilding the whole cache — never freezing it, per the FD-gate rule)
    /// and read off the penalized deviance `D_p = 2·penalized_objective` and the
    /// raw residual sum of squares at that converged inner optimum.
    fn deviance_and_rss(objective: &mut SaeSupportOuterObjective, rho: &Array1<f64>) -> (f64, f64) {
        objective.reset();
        let (lambda, ard) = objective.split(rho).expect("split");
        objective
            .term
            .solve_fixed_point(
                objective.target.view(),
                &lambda,
                &ard,
                objective.inner_tolerance,
                objective.trust_radius,
            )
            .expect("inner fixed point");
        let deviance = 2.0
            * objective
                .term
                .penalized_objective(objective.target.view(), &lambda, &ard)
                .expect("penalized objective");
        let residual = objective
            .term
            .raw_residual(objective.target.view())
            .expect("raw residual");
        let rss = residual.iter().map(|value| value * value).sum::<f64>();
        (deviance, rss)
    }

    /// Decisive oracle for the value↔gradient desync. The outer value carries the
    /// penalized objective `½·D_p` at unit dispersion, and the analytic gradient's
    /// energy channel is `½·energy[g]` with
    /// `energy[g] = Σ_{k∈g} λ_k β̂ᵀ S_k β̂ = penalty_energy_by_group`. Value/gradient
    /// consistency of that channel is EXACTLY the envelope identity
    /// `d D_p/dρ_g = energy[g]`.
    /// Central-differencing the production `D_p` (with a full clean inner re-solve
    /// at each ρ±h) must reproduce the production `energy[g]` — this is the FD
    /// oracle the SPEC allows in tests. The same test also confirms that the RAW
    /// residual sum of squares does NOT satisfy the identity (its derivative
    /// carries the implicit `H⁻¹` envelope term), so a revert to raw RSS is caught.
    #[test]
    fn support_penalized_deviance_derivative_equals_penalty_energy() {
        let mut objective = build_objective();
        // λ deliberately away from 1 in both groups so the raw-RSS derivative and
        // the penalized-deviance derivative are unmistakably different functions.
        let base = outer_point(&[0.35_f64.ln(), 2.8_f64.ln()], &UNIT_LOG_ARD);
        let groups = objective.layout.group_keys.len();

        // Production `energy[g]` at the base inner optimum.
        objective.reset();
        let (lambda_base, ard_base) = objective.split(&base).expect("split");
        objective
            .term
            .solve_fixed_point(
                objective.target.view(),
                &lambda_base,
                &ard_base,
                objective.inner_tolerance,
                objective.trust_radius,
            )
            .expect("base inner fixed point");
        let energy = objective.penalty_energy_by_group(&lambda_base);
        assert_eq!(energy.len(), groups);
        assert!(
            energy.iter().all(|value| value.is_finite() && *value > 0.0),
            "fixture must exercise strictly positive per-group penalty energy: {energy:?}"
        );

        let h = 1.0e-4;
        let energy_scale = energy
            .iter()
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        let mut max_raw_gap = 0.0_f64;
        for g in 0..groups {
            let mut plus = base.clone();
            let mut minus = base.clone();
            plus[g] += h;
            minus[g] -= h;
            let (dev_plus, rss_plus) = deviance_and_rss(&mut objective, &plus);
            let (dev_minus, rss_minus) = deviance_and_rss(&mut objective, &minus);
            let deviance_derivative = (dev_plus - dev_minus) / (2.0 * h);
            let raw_rss_derivative = (rss_plus - rss_minus) / (2.0 * h);

            // (1) Envelope identity: d D_p/dρ_g == energy[g] (value↔gradient match).
            let envelope_gap = (deviance_derivative - energy[g]).abs();
            assert!(
                envelope_gap <= 1.0e-6 * (1.0 + energy[g].abs()),
                "group {g}: penalized-deviance derivative {deviance_derivative:.9e} \
                 disagrees with penalty energy {:.9e} (gap {envelope_gap:.3e})",
                energy[g]
            );

            // (2) Raw RSS is a DIFFERENT function: its derivative must not be the
            // penalty energy, proving the raw-RSS gradient (the fixed defect) desyncs.
            max_raw_gap = max_raw_gap.max((raw_rss_derivative - energy[g]).abs());
        }
        assert!(
            max_raw_gap > 1.0e-2 * energy_scale.max(1.0e-3),
            "raw-RSS derivative must visibly differ from the penalty energy so the \
             desync is caught (max gap {max_raw_gap:.3e}, energy scale {energy_scale:.3e})"
        );
    }

    /// #2576: the criterion gives a number, and the same one when it is asked again.
    #[test]
    fn support_outer_evaluate_mints_a_finite_value_and_gradient() {
        let mut objective = build_objective();
        let rho = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &UNIT_LOG_ARD);
        let evaluation = objective
            .evaluate(&rho)
            .expect("the grouped-LAML criterion must evaluate on a CPU-only host");
        assert!(
            evaluation.cost.is_finite(),
            "criterion value must be finite, got {}",
            evaluation.cost
        );
        assert_eq!(evaluation.gradient.len(), objective.n_params());
        assert!(
            evaluation.gradient.iter().all(|value| value.is_finite()),
            "every outer gradient component must be finite, got {:?}",
            evaluation.gradient
        );
        assert!(
            evaluation.fixed_point.newton_displacement.max_abs() <= 1.0e-8,
            "the evaluation must be at a stationary inner state"
        );

        objective.last_evaluation = None;
        let again = objective.evaluate(&rho).expect("second evaluation");
        assert!(
            (again.cost - evaluation.cost).abs() <= 1.0e-12 * evaluation.cost.abs().max(1.0),
            "criterion moved between two evaluations at one ρ: {} vs {}",
            evaluation.cost,
            again.cost
        );
        for group in 0..evaluation.gradient.len() {
            let gap = (again.gradient[group] - evaluation.gradient[group]).abs();
            assert!(
                gap <= 1.0e-10 * evaluation.gradient[group].abs().max(1.0),
                "gradient {group} moved between two evaluations at one ρ: {} vs {}",
                evaluation.gradient[group],
                again.gradient[group]
            );
        }
    }

    /// The certificate reads `total − (fixed_beta + logdet_h + logdet_s)` as
    /// the IFT/KKT correction folded in after the envelope and charges its
    /// magnitude to the decrement band as error. This lane folds none in: its
    /// inexact inner mode is charged through `inner_residual`. The profile
    /// response is the log determinant's implicit move through the inner mode,
    /// `½ tr(H⁻¹ D_θH[θ̂_ρ])`, the mode-response half of `logdet_h`, so it must
    /// be published there. Filed in the `kkt` slot it widened every group's
    /// gradient band by a genuine gradient term, and on a railed group a real
    /// inward gradient read as within its band.
    ///
    /// The `total` is pinned against the refitted-value FD by #2634's oracle
    /// and the frozen half by `evidence_is_a_log_determinant_with_its_derivatives`,
    /// so the partition asserted here makes the mode-response channel exactly
    /// their difference.
    #[test]
    fn support_outer_gradient_parts_carry_the_profile_response_in_logdet_h() {
        let mut objective = build_objective();
        let rho = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &UNIT_LOG_ARD);
        let evaluation = objective.evaluate(&rho).expect("support LAML evaluation");
        assert_eq!(
            evaluation.gradient_parts.len(),
            evaluation.gradient.len(),
            "every outer coordinate, smoothing group and ARD log precision alike, \
             publishes its parts"
        );
        let mut any_mode_response = false;
        for part in &evaluation.gradient_parts {
            let envelope = part.fixed_beta + part.logdet_h + part.logdet_s;
            assert_eq!(
                (part.total - envelope).to_bits(),
                0.0_f64.to_bits(),
                "coordinate {}: no correction is folded in after the envelope, so the kkt \
                 residual must be exactly zero (total {}, envelope {})",
                part.index,
                part.total,
                envelope
            );
            assert_eq!(
                part.total.to_bits(),
                evaluation.gradient[part.index].to_bits(),
                "coordinate {}: the published total is the gradient the search descends",
                part.index
            );
            assert_eq!(
                (part.frozen_logdet_h + part.mode_response_logdet_h).to_bits(),
                part.logdet_h.to_bits(),
                "coordinate {}: logdet_h is its frozen and mode-response halves",
                part.index
            );
            any_mode_response |= part.mode_response_logdet_h != 0.0;
        }
        assert!(
            any_mode_response,
            "the fixture's inner mode moves with ρ, so some coordinate's log determinant \
             must carry a mode response: {:?}",
            evaluation.gradient_parts
        );
    }

    /// #2933 F27 — force the dense and the support-sparse route on ONE hard-TopK
    /// model at ONE fitted state and compare what each scores.
    ///
    /// The model is `N = 8`, `P = 2`, `K = 2` (so `K = P` and the dense lane admits
    /// it), top-1 support: a periodic circle atom on rows 0..4 and a linear plane on
    /// rows 4..8. The support route converges its inner fixed point. That state
    /// (routing, coordinates, decoders) is transferred into a dense `SaeManifoldTerm`
    /// and priced through the dense criterion's frozen lane (`inner_max_iter = 0`), so
    /// both values are evaluated at the same θ̂.
    ///
    /// Two positive controls show the transfer is exact and the support value is
    /// rebuilt from its production pieces: the dense `data_fit` equals ½·RSS of the
    /// support term, and the frozen support value equals `evaluate`'s cost. If the
    /// two routes were two factorizations of one scalar, the values and their
    /// explicit hypergradients at this state would agree. They must disagree by more
    /// than a floor, and the typed scores must refuse to compare. A perturbed endpoint
    /// the dense exact observed information refuses as a saddle, where the support value
    /// prices it, counts as disagreement. Any other refusal fails.
    #[test]
    fn dense_and_support_topk_routes_score_different_criteria_at_one_state_2933_f27() {
        let n = 8usize;
        let p = 2usize;
        let circle_decoder = array![[0.1, -0.2], [0.8, 0.3], [-0.5, 0.6], [0.2, 0.1], [-0.1, 0.25]];
        let plane_decoder = array![[0.4, -0.3], [1.2, 0.2], [-0.3, 0.9]];
        let circle_coords = [0.03, 0.10, -0.06, 0.14];
        let plane_coords = [[0.3, -0.1], [-0.2, 0.4], [0.1, 0.2], [-0.4, -0.3]];
        let circle_eval = PeriodicHarmonicEvaluator::new(5).expect("periodic");
        let plane_eval = EuclideanPatchEvaluator::new(2, 1).expect("patch");

        // Target: the seed decode plus a deterministic perturbation, so the
        // residual, the penalty energy and the dispersion are all genuine.
        let mut target = Array2::<f64>::zeros((n, p));
        for row in 0..n {
            let decoded = if row < 4 {
                let coord = Array2::from_shape_vec((1, 1), vec![circle_coords[row]]).expect("c");
                circle_eval.evaluate(coord.view()).expect("eval").0.dot(&circle_decoder)
            } else {
                let coord =
                    Array2::from_shape_vec((1, 2), plane_coords[row - 4].to_vec()).expect("c");
                plane_eval.evaluate(coord.view()).expect("eval").0.dot(&plane_decoder)
            };
            for column in 0..p {
                target[[row, column]] = decoded[[0, column]]
                    + 0.3 * ((1.7 * row as f64 + 0.9 * column as f64).sin());
            }
        }

        let atoms = vec![
            atom(
                "circle",
                SaeAtomBasisKind::Periodic,
                1,
                Arc::new(circle_eval.clone()),
                &[circle_coords[0]],
                circle_decoder.clone(),
            ),
            atom(
                "plane",
                SaeAtomBasisKind::Linear,
                2,
                Arc::new(plane_eval.clone()),
                &plane_coords[0],
                plane_decoder.clone(),
            ),
        ];
        let specs = vec![
            SaeAssignmentAtomSpec {
                latent_dim: 1,
                manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
                retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
            },
            SaeAssignmentAtomSpec::euclidean(2),
        ];
        let indices = (0..n).map(|row| vec![u32::from(row >= 4)]).collect::<Vec<_>>();
        let coords = (0..n)
            .map(|row| {
                if row < 4 {
                    vec![circle_coords[row]]
                } else {
                    plane_coords[row - 4].to_vec()
                }
            })
            .collect::<Vec<_>>();
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            n, 2, 1, specs, indices, coords,
        )
        .expect("state");
        let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
        let layout = SaeSupportSmoothingLayout::from_term(&term);
        assert_eq!(layout.group_keys.len(), 2, "one smoothing group per atom");
        let penalties = atom_penalties(&term).expect("spectrum");
        let ard_layout =
            SaeSupportArdLayout::from_term(&term, &unit_ard_precisions()).expect("ARD layout");
        let initial_term = term.clone();
        let mut objective = SaeSupportOuterObjective {
            term,
            initial_term,
            target: target.clone(),
            decoder_log_precision: 0.0,
            layout,
            penalties,
            ard_layout,
            inner_tolerance: 1.0e-9,
            trust_radius: 1.0,
            last_evaluation: None,
            state_revision: 0,
            uncached_evaluations: 0,
        };
        // Unit ARD precisions: the dense rho below carries log α = 0 on every axis.
        let rho = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &UNIT_LOG_ARD);
        let evaluation = objective.evaluate(&rho).expect("support route evaluates");
        assert!(
            evaluation.fixed_point.newton_displacement.max_abs() <= 1.0e-8,
            "the evaluation must be at a stationary inner state"
        );
        let components = evaluation.components;

        // Support value at the FROZEN state, rebuilt from production pieces.
        let support_frozen = |objective: &mut SaeSupportOuterObjective, rho: &Array1<f64>| {
            let (lambda, ard) = objective.split(rho).expect("split");
            let system = objective
                .term
                .assemble_arrow_schur(objective.target.view(), &lambda, &ard)
                .expect("assemble");
            let evidence = objective
                .term
                .evidence(&system, objective.target.view(), &lambda, &ard)
                .expect("evidence");
            let penalized_objective = objective
                .term
                .penalized_objective(objective.target.view(), &lambda, &ard)
                .expect("penalized objective");
            let ard_log_partition = objective
                .term
                .ard_log_partition_total(&ard)
                .expect("ARD log partition");
            SaeSupportCriterionComponents {
                penalized_objective,
                ard_log_partition,
                row_log_det: evidence.row_log_det,
                reduced_log_det: evidence.reduced_log_det,
                penalty_log_pdet: objective.penalty_log_pdet(&lambda),
                noise_log_normalizer: 0.0,
            }
            .value()
        };
        let support_rebuilt = support_frozen(&mut objective, &rho);

        // Transfer the converged state into the dense engine.
        let (lambda, _) = objective.split(&rho).expect("split");
        let support_term = &objective.term;
        let mut dense_atoms = Vec::with_capacity(2);
        let mut coord_blocks = Vec::with_capacity(2);
        let mut manifolds = Vec::with_capacity(2);
        let mut logits = Array2::<f64>::from_elem((n, 2), -6.0);
        for row in 0..n {
            logits[[row, support_term.assignment.support_indices(row)[0] as usize]] = 6.0;
        }
        for atom_idx in 0..2 {
            let d = support_term.atoms[atom_idx].latent_dim();
            let mut block = Array2::<f64>::zeros((n, d));
            for row in 0..n {
                if support_term.assignment.support_indices(row)[0] as usize == atom_idx {
                    for (axis, &value) in
                        support_term.assignment.coords_for_slot(row, 0).iter().enumerate()
                    {
                        block[[row, axis]] = value;
                    }
                }
            }
            let evaluator: Arc<dyn SaeBasisSecondJet> = if atom_idx == 0 {
                Arc::new(circle_eval.clone())
            } else {
                Arc::new(plane_eval.clone())
            };
            let (phi, jet) = evaluator.evaluate(block.view()).expect("dense basis");
            let m = phi.ncols();
            let kind = support_term.atoms[atom_idx].basis_kind().clone();
            manifolds.push(kind.latent_manifold(d));
            dense_atoms.push(
                SaeManifoldAtom::new_with_provided_function_gram(
                    support_term.atoms[atom_idx].name.clone(),
                    kind,
                    d,
                    phi,
                    jet,
                    support_term.atoms[atom_idx].decoder_coefficients().to_owned(),
                    Array2::eye(m),
                )
                .expect("dense atom")
                .with_basis_second_jet(evaluator),
            );
            coord_blocks.push(block);
        }
        let mode = AssignmentMode::top_k_support(1);
        let assignment =
            SaeAssignment::from_blocks_with_mode_and_manifolds(logits, coord_blocks, manifolds, mode)
                .expect("dense assignment");
        let dense_term = SaeManifoldTerm::new(dense_atoms, assignment).expect("dense term");
        let dense_rho_at = |log_lambda: &[f64]| {
            SaeManifoldRho::with_per_atom_smooth(
                0.0,
                log_lambda.to_vec(),
                vec![Array1::zeros(1), Array1::zeros(2)],
            )
            .for_assignment(&dense_term.assignment)
        };
        let log_lambda = lambda.iter().map(|value| value.ln()).collect::<Vec<_>>();
        let dense_frozen = |log_lambda: &[f64]| {
            let mut frozen = dense_term.clone();
            frozen
                .penalized_quasi_laplace_criterion_with_refine_policy(
                    target.view(),
                    &dense_rho_at(log_lambda),
                    None,
                    0,
                    1.0,
                    1.0e-6,
                    1.0e-6,
                    false,
                )
                .map_err(|error| format!("{error:?}"))
        };
        let dense_value = dense_frozen(&log_lambda);

        let rss = support_term
            .raw_residual(target.view())
            .expect("raw residual")
            .iter()
            .map(|value| value * value)
            .sum::<f64>();
        let smooth_energy = objective.penalty_energy_by_group(&lambda).iter().sum::<f64>();

        // Explicit fixed-state hypergradients of both values, per atom. The transferred
        // state is the support route's optimum, not the dense objective's, so the dense
        // frozen lane may refuse a perturbed endpoint. It refuses only where its exact
        // observed information classifies a saddle at that state
        // (`IndefiniteObservedInformation`), and the support value prices the same
        // endpoint: that is a disagreement between the two criteria too. Any other
        // refusal fails the test with its text.
        let h = 1.0e-4;
        let mut support_gradient = [0.0_f64; 2];
        let mut dense_gradient: [Option<f64>; 2] = [None; 2];
        let mut dense_saddle_refusals = [0usize; 2];
        for atom_idx in 0..2 {
            let group = objective.layout.atom_group[atom_idx];
            let mut plus = rho.clone();
            let mut minus = rho.clone();
            plus[group] += h;
            minus[group] -= h;
            support_gradient[atom_idx] = (support_frozen(&mut objective, &plus)
                - support_frozen(&mut objective, &minus))
                / (2.0 * h);
            let mut dense_plus = log_lambda.clone();
            let mut dense_minus = log_lambda.clone();
            dense_plus[atom_idx] += h;
            dense_minus[atom_idx] -= h;
            let endpoints = [dense_frozen(&dense_plus), dense_frozen(&dense_minus)];
            for endpoint in &endpoints {
                if let Err(error) = endpoint {
                    eprintln!(
                        "[#2933 F27] dense frozen lane refused at atom {atom_idx}, log λ ± {h:e}: \
                         {error}"
                    );
                    assert!(
                        error.contains("IndefiniteObservedInformation"),
                        "dense frozen lane refused a perturbed endpoint of atom {atom_idx} for a \
                         reason other than a saddle: {error}"
                    );
                    dense_saddle_refusals[atom_idx] += 1;
                }
            }
            if let [Ok((value_plus, _)), Ok((value_minus, _))] = &endpoints {
                dense_gradient[atom_idx] = Some((value_plus - value_minus) / (2.0 * h));
            }
        }

        eprintln!(
            "[#2933 F27] support: cost={:.12e} rebuilt={support_rebuilt:.12e} \
             penalized_objective={:.9e} ard_log_partition={:.9e} row_log_det={:.9e} \
             reduced_log_det={:.9e} penalty_log_pdet={:.9e} rss={rss:.9e} \
             smooth_energy={smooth_energy:.9e} explicit_gradient={support_gradient:?} \
             profiled_gradient={:?}",
            evaluation.cost,
            components.penalized_objective,
            components.ard_log_partition,
            components.row_log_det,
            components.reduced_log_det,
            components.penalty_log_pdet,
            evaluation.gradient,
        );
        match &dense_value {
            Ok((value, loss)) => eprintln!(
                "[#2933 F27] dense: V={value:.12e} loss.total={:.9e} data_fit={:.9e} \
                 smoothness={:.9e} ard={:.9e} complexity(V-loss)={:.9e} \
                 explicit_gradient={dense_gradient:?}",
                loss.total(),
                loss.data_fit,
                loss.smoothness,
                loss.ard,
                value - loss.total(),
            ),
            Err(error) => eprintln!("[#2933 F27] dense frozen lane refused: {error}"),
        }

        let (dense_value, dense_loss) = dense_value.expect("dense route prices the same state");
        // Positive controls: one state, and a support value rebuilt from its pieces.
        assert!(
            (dense_loss.data_fit - 0.5 * rss).abs() <= 1.0e-10 * (1.0 + rss),
            "state transfer is not exact: dense data_fit {:.12e} vs ½·RSS {:.12e}",
            dense_loss.data_fit,
            0.5 * rss
        );
        assert!(
            (support_rebuilt - evaluation.cost).abs() <= 1.0e-10 * (1.0 + evaluation.cost.abs()),
            "frozen support value {support_rebuilt:.12e} != evaluate cost {:.12e}",
            evaluation.cost
        );

        // Disagreement limbs: two criteria, not two factorizations of one.
        let value_gap = (dense_value - evaluation.cost).abs();
        assert!(
            value_gap > 1.0e-2 * (1.0 + dense_value.abs().max(evaluation.cost.abs())),
            "dense {dense_value:.12e} and support {:.12e} values agree at one state",
            evaluation.cost
        );
        // Per atom, the criteria disagree when the dense criterion prices both endpoints
        // and its explicit hypergradient departs from the support one by more than the
        // floor, or when it refuses an endpoint as a saddle the support value prices.
        let gradient_scale = support_gradient
            .iter()
            .chain(dense_gradient.iter().flatten())
            .fold(0.0_f64, |acc, value| acc.max(value.abs()));
        assert!(
            dense_gradient
                .iter()
                .flatten()
                .chain(support_gradient.iter())
                .all(|value| value.is_finite()),
            "explicit hypergradients must be finite where they evaluate: dense {dense_gradient:?} \
             support {support_gradient:?}"
        );
        let disagreeing_atoms = (0..2)
            .filter(|&atom_idx| match dense_gradient[atom_idx] {
                Some(dense) => {
                    (dense - support_gradient[atom_idx]).abs() > 1.0e-2 * (1.0 + gradient_scale)
                }
                None => dense_saddle_refusals[atom_idx] > 0,
            })
            .count();
        assert!(
            disagreeing_atoms > 0,
            "explicit hypergradients agree at one state: dense {dense_gradient:?} support \
             {support_gradient:?}, dense saddle refusals {dense_saddle_refusals:?}"
        );

        // Typed identity: the admission names two kinds, and their scores refuse.
        let dense_kind = crate::front_door::SaeFitLane::DenseCertification
            .criterion_kind()
            .expect("dense lane names its criterion");
        let support_kind = crate::front_door::SaeFitLane::CurvedStreaming
            .criterion_kind()
            .expect("support lane names its criterion");
        assert_ne!(dense_kind, support_kind);
        let dense_score = SaeCriterionScore::new(dense_kind, dense_value);
        let support_score = SaeCriterionScore::new(support_kind, evaluation.cost);
        assert!(dense_score.difference(&support_score).is_err());
    }

    /// #2933 F27 S1 — the support value prices the ARD prior's normalizer on every
    /// active slot, as the dense criterion's `loss.ard` does, and holds the
    /// dispersion at one.
    ///
    /// The fixture has one periodic slot (period 1) and one plane slot with two line
    /// axes. Expected normalizers:
    /// - periodic: a trapezoid quadrature of `∫₀¹ exp[−(α/κ²)(1 − cos κt)] dt`
    ///   (spectrally exact for a smooth periodic integrand), not the Bessel closed
    ///   form production evaluates, less the Laplace constant `½·log 2π`;
    /// - line axes: `½·log(2π/α)` from the Gaussian integral, less the same
    ///   constant, i.e. `−½·log α`.
    /// The precisions are chosen so neither normalizer is zero. The value must be
    /// assembled from the penalized objective at unit dispersion, that normalizer
    /// and the two log-determinants, with no profiled dispersion.
    #[test]
    fn support_value_prices_the_ard_partition_on_active_slots_2933_f27() {
        // The circle's precision is held at 1.7; the plane's two are outer coordinates.
        let mut objective = build_objective_at(&[vec![1.7], vec![1.0, 1.0]]);
        let rho = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &[3.0_f64.ln(), 1.5_f64.ln()]);
        let evaluation = objective.evaluate(&rho).expect("support value evaluates");
        let components = evaluation.components;
        for (got, want) in evaluation
            .ard_precisions
            .iter()
            .flatten()
            .zip([1.7, 3.0, 1.5])
        {
            assert!(
                (got - want).abs() <= 1.0e-14 * want,
                "the outer point's ARD precisions {:?} are not the held circle precision and exp \
                 of the plane's log coordinates",
                evaluation.ard_precisions
            );
        }

        let kappa = std::f64::consts::TAU;
        let nodes = 512usize;
        let integral = (0..nodes)
            .map(|node| {
                let t = node as f64 / nodes as f64;
                (-(1.7 / (kappa * kappa)) * (1.0 - (kappa * t).cos())).exp()
            })
            .sum::<f64>()
            / nodes as f64;
        let laplace = 0.5 * std::f64::consts::TAU.ln();
        let circle_slot = integral.ln() - laplace;
        let plane_slot = -0.5 * 3.0_f64.ln() - 0.5 * 1.5_f64.ln();
        let expected = circle_slot + plane_slot;
        let penalized_objective = objective
            .term
            .penalized_objective(
                objective.target.view(),
                &evaluation.lambda_smooth,
                &evaluation.ard_precisions,
            )
            .expect("penalized objective");
        eprintln!(
            "[#2933 F27 S1] ard_log_partition={:.12e} expected={expected:.12e} \
             penalized_objective={:.12e} reference={penalized_objective:.12e} \
             reduced_log_det={:.9e} penalty_log_pdet={:.9e} cost={:.12e}",
            components.ard_log_partition,
            components.penalized_objective,
            components.reduced_log_det,
            components.penalty_log_pdet,
            evaluation.cost,
        );
        assert!(
            expected.abs() > 1.0e-2,
            "the fixture must exercise a non-zero normalizer, got {expected:.3e}"
        );
        assert!(
            (components.ard_log_partition - expected).abs() <= 1.0e-10 * (1.0 + expected.abs()),
            "ARD normalizer {:.12e} != quadrature and Gaussian reference {expected:.12e}",
            components.ard_log_partition
        );
        assert!(
            (components.penalized_objective - penalized_objective).abs()
                <= 1.0e-12 * (1.0 + penalized_objective.abs()),
            "data term {:.12e} is not the penalized objective {penalized_objective:.12e} at unit \
             dispersion",
            components.penalized_objective
        );
        let assembled = penalized_objective
            + expected
            + 0.5
                * (components.row_log_det + components.reduced_log_det
                    - components.penalty_log_pdet);
        assert!(
            (evaluation.cost - assembled).abs() <= 1.0e-9 * (1.0 + assembled.abs()),
            "support value {:.12e} != ℓ_pen + Σ log Z_ard + ½(log|H_tt| + log|S| − log|λS|₊) \
             = {assembled:.12e}",
            evaluation.cost
        );
    }

    /// #2933 F27 S2 — the support value integrates each row's coordinate block,
    /// `½·Σ_i log|H_tt^(i)|`, as the dense criterion keeps it inside `½·log|A|` (#2668).
    ///
    /// Each row block is rebuilt from the atom's own basis evaluator at the converged
    /// state: `H_tt = J Jᵀ + D`, with `J_a = Σ_m ∂_aφ_m B_m` and `D` the prior majorizer
    /// diagonal. Its determinant is taken in closed form, for a 1×1 circle row and a
    /// 2×2 plane row. The rebuilt normalizer must be the value's `row_log_det`, it must
    /// be material, and the value must carry it. The refitted-value central difference
    /// (`profiled_support_outer_gradient_matches_refitted_value_fd_2634`) checks the
    /// matching implicit response in the gradient.
    #[test]
    fn support_value_integrates_the_row_coordinate_block_2933_f27() {
        let mut objective = build_objective();
        let rho = outer_point(&[0.4_f64.ln(), 2.2_f64.ln()], &UNIT_LOG_ARD);
        let evaluation = objective.evaluate(&rho).expect("support value evaluates");
        let components = evaluation.components;

        let evaluators: [Arc<dyn SaeBasisSecondJet>; 2] = [
            Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic")),
            Arc::new(EuclideanPatchEvaluator::new(2, 1).expect("patch")),
        ];
        let term = &objective.term;
        let mut expected = 0.0_f64;
        for row in 0..term.n_obs() {
            let atom = term.assignment.support_indices(row)[0] as usize;
            let coords = term.assignment.coords_for_slot(row, 0).to_vec();
            let d = coords.len();
            assert!(d == 1 || d == 2, "fixture rows hold one or two coordinates, got {d}");
            let point = Array2::from_shape_vec((1, d), coords.clone()).expect("coordinate row");
            let (_, jet) = evaluators[atom].evaluate(point.view()).expect("basis jet");
            let decoder = term.atoms[atom].decoder_coefficients();
            let periods = term.assignment.atom_axis_periods(atom);
            let jacobian = Array2::from_shape_fn((d, term.output_dim()), |(axis, output)| {
                (0..decoder.nrows())
                    .map(|basis| jet[[0, basis, axis]] * decoder[[basis, output]])
                    .sum::<f64>()
            });
            let mut block = jacobian.dot(&jacobian.t());
            for axis in 0..d {
                block[[axis, axis]] += ArdAxisPrior::eval(
                    evaluation.ard_precisions[atom][axis],
                    coords[axis],
                    periods[axis],
                )
                .psd_majorizer_hess();
            }
            let determinant = if d == 1 {
                block[[0, 0]]
            } else {
                block[[0, 0]] * block[[1, 1]] - block[[0, 1]] * block[[1, 0]]
            };
            assert!(determinant > 0.0, "row {row} block determinant {determinant:.3e}");
            expected += determinant.ln();
        }
        eprintln!(
            "[#2933 F27 S2] row_log_det={:.12e} rebuilt={expected:.12e} reduced_log_det={:.9e} \
             cost={:.12e}",
            components.row_log_det, components.reduced_log_det, evaluation.cost,
        );
        assert!(
            expected.abs() > 1.0e-2,
            "the fixture's row normalizer must be material, got {expected:.3e}"
        );
        assert!(
            (components.row_log_det - expected).abs() <= 1.0e-10 * (1.0 + expected.abs()),
            "row normalizer {:.12e} != rebuilt Σ_i log|J Jᵀ + D| {expected:.12e}",
            components.row_log_det
        );
        let assembled = components.penalized_objective
            + components.ard_log_partition
            + 0.5 * (expected + components.reduced_log_det - components.penalty_log_pdet);
        assert!(
            (evaluation.cost - assembled).abs() <= 1.0e-10 * (1.0 + assembled.abs()),
            "support value {:.12e} does not carry ½·Σ_i log|H_tt^(i)|: assembled {assembled:.12e}",
            evaluation.cost
        );
    }
}
