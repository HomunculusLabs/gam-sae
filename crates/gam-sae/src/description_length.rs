/// Bits to code one Gaussian scalar of variance `signal_var` to per-sample MSE
/// `delta2`: the Gaussian rate-distortion law
/// `½ max(log₂(signal_var / delta2), 0)`.
pub(crate) fn scalar_rate_bits(signal_var: f64, delta2: f64) -> f64 {
    if signal_var <= 0.0 {
        return 0.0;
    }
    if delta2 <= 0.0 {
        return f64::INFINITY;
    }
    (0.5 * (signal_var / delta2).log2()).max(0.0)
}

/// The spectra-only inputs to the #2233 birth proposal priority.
///
/// Every field is estimated at PROPOSAL time from quantities the structured
/// residual-factor fit (or a linear community's code cloud) already produced —
/// no candidate refit is run. See [`birth_proposal_priority`] for the heuristic
/// they feed.
#[derive(Clone, Copy, Debug)]
pub struct BirthMdlPrescreen {
    /// Activation rate `ρ̂ ∈ [0, 1]`: the fraction of tokens whose residual
    /// projects onto the birth decoder direction above that direction's
    /// idiosyncratic-noise floor.
    pub rho: f64,
    /// Ambient span `ŝ`: the participation ratio `(Σλ)²/Σλ²` of the residual
    /// factor-energy spectrum — the effective number of significant residual
    /// directions the manifold image occupies (circle ≈ 2, sphere ≈ 3, torus ≈ 4).
    pub span: f64,
    /// Intrinsic dimension `d` of the candidate topology matched to `span`.
    pub intrinsic_dim: usize,
    /// Basis size `m` of the candidate topology matched to `span` (the curved
    /// atom's dictionary width per output channel).
    pub basis_size: usize,
    /// Factor signal variance `λ̂` along the birth direction (its explained
    /// residual energy `‖Λ_:,j‖²`).
    pub signal_var: f64,
    /// Per-direction idiosyncratic-noise floor `δ` (`u_jᵀ D u_j`, the residual
    /// diagonal projected onto the unit birth direction).
    pub noise_floor: f64,
    /// Token count `N` (residual rows).
    pub n_tokens: f64,
    /// Output dimension `P` (residual channels) — the per-parameter multiplier of
    /// the dictionary surcharge.
    pub p_out: usize,
    /// Dictionary size `G` (current atom count) for the `log₂(G/L0)` support term.
    pub g_dict: usize,
    /// Mean active atoms per token `L0` (the support-budget denominator).
    pub l0: f64,
}

/// Why [`birth_proposal_priority`] has no finite priority for a candidate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BirthPriorityInconclusive {
    /// A field is non-finite or outside its domain: `rho ∉ [0, 1]`, or a negative
    /// span, signal variance, noise floor, token count or support size.
    InvalidInput,
    /// The candidate fires and its code term needs the Gaussian rate of a
    /// direction with positive signal and a zero noise floor, which is
    /// unbounded. Both arms' code lengths are then infinite and their difference
    /// is undefined, whatever the dimension coefficient multiplying it.
    UnboundedCodeRate,
}

/// The birth proposal priority: an ordering key, never a certificate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BirthProposalPriority {
    /// A finite heuristic net saving in bits; larger means propose earlier.
    Bits(f64),
    /// No finite priority exists for these inputs.
    Inconclusive(BirthPriorityInconclusive),
}

impl BirthProposalPriority {
    /// The finite heuristic bits, or `None` when the priority is inconclusive.
    pub fn bits(self) -> Option<f64> {
        match self {
            Self::Bits(bits) => Some(bits),
            Self::Inconclusive(_) => None,
        }
    }
}

/// The #2233 birth proposal priority: a spectra-only estimate of the net
/// description-length saving (bits) of a curved birth over the flat alternative
/// spanning the same residual directions,
///
/// ```text
///   priority = ρ̂·N·[ (ŝ−d−1)·½log₂(λ̂/δ) + (ŝ−1)·log₂(G/L0) ]
///              − (m−ŝ)·P·½log₂(N)
/// ```
///
/// with the Gaussian surrogate rate `scalar_rate_bits` `½max(log₂(λ̂/δ),0)` as
/// the code coefficient.
///
/// # A heuristic, not a theorem (#2933 F22)
///
/// Every term is an effective-dimension approximation, so the sign of the
/// priority certifies nothing about Eq. 4 or any other code:
///
/// * `ŝ` is a participation ratio — a non-integer effective dimension, not a
///   count of decoder columns, coded coordinates or active slots — so none of
///   `(ŝ−d−1)`, `(ŝ−1)` and `(m−ŝ)` is an exact difference of a scorer's code,
///   support or parameter message;
/// * `(ŝ−1)·log₂(G/L0)` prices freed active slots at a flat per-slot rate, not
///   the change in the support code a scorer actually charges;
/// * no candidate reconstruction is fitted or measured, and residual spectra
///   alone cannot establish the error a candidate basis achieves, so leaving a
///   term out does not make the estimate a one-sided bound.
///
/// A positive priority does not imply the birth lowers Eq. 4, and a negative one
/// does not imply it cannot. Consumers use it to ORDER proposals and must not
/// exclude a candidate on its sign; acceptance belongs to the separate
/// e-process gate in structure search.
///
/// # Degenerate inputs
///
/// Zero occupancy `ρ̂·N = 0` transmits nothing in either arm, so the code and
/// support terms are exactly zero; that product is simplified before any rate is
/// evaluated and the priority is the dictionary term alone. A firing candidate
/// whose code rate is unbounded returns
/// [`BirthPriorityInconclusive::UnboundedCodeRate`], and a non-finite or
/// out-of-domain field returns [`BirthPriorityInconclusive::InvalidInput`]. No
/// path returns NaN.
#[must_use]
pub fn birth_proposal_priority(p: &BirthMdlPrescreen) -> BirthProposalPriority {
    let nonnegative = |value: f64| value.is_finite() && value >= 0.0;
    if !((0.0..=1.0).contains(&p.rho)
        && nonnegative(p.span)
        && nonnegative(p.signal_var)
        && nonnegative(p.noise_floor)
        && nonnegative(p.n_tokens)
        && nonnegative(p.l0))
    {
        return BirthProposalPriority::Inconclusive(BirthPriorityInconclusive::InvalidInput);
    }
    let firings = p.rho * p.n_tokens;
    let saving = if firings == 0.0 {
        0.0
    } else {
        let code_rate = scalar_rate_bits(p.signal_var, p.noise_floor);
        if !code_rate.is_finite() {
            return BirthProposalPriority::Inconclusive(
                BirthPriorityInconclusive::UnboundedCodeRate,
            );
        }
        let code_bits = (p.span - p.intrinsic_dim as f64 - 1.0) * code_rate;
        let support_bits = if p.g_dict > 0 && p.l0 > 0.0 {
            (p.span - 1.0) * (p.g_dict as f64 / p.l0).log2()
        } else {
            0.0
        };
        firings * (code_bits + support_bits)
    };
    // `½log₂(N)` is non-negative only for N ≥ 2; a degenerate token count charges
    // no dictionary term. The term is signed: a charge when the curved basis is
    // wider than the effective span it replaces, a credit when it is narrower.
    let log2_n = if p.n_tokens >= 2.0 {
        p.n_tokens.log2()
    } else {
        0.0
    };
    let dictionary_delta = (p.basis_size as f64 - p.span) * p.p_out as f64 * 0.5 * log2_n;
    BirthProposalPriority::Bits(saving - dictionary_delta)
}

#[cfg(test)]
#[path = "description_length_tests.rs"]
mod description_length_tests;
