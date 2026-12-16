/// Direction of the claim statistic under the null.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Tail {
    Larger,
    Smaller,
}

impl Tail {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Larger => "larger",
            Self::Smaller => "smaller",
        }
    }
}

/// Marchenko–Pastur reconstruction-rank edge (#2262): the per-observation
/// reconstruction energy `R·(1+√(p/n_eff))²` that the production rank charge
/// uses to count a decoder direction in the hard reconstruction rank at
/// `(n_eff, p, R)` (`crate::manifold::construction::realised_rank_charge_dof`),
/// surfaced standalone so a caller can report the rank-charge diagnostic
/// alongside a shape verdict without needing a fitted decoder Gram. It is the
/// upper Marchenko–Pastur edge of the sample covariance of an `n_eff × p` matrix
/// of independent variance-`R` noise. A fitted, basis-projected, gated
/// reconstruction spectrum is not such a matrix, so this edge is a rank
/// diagnostic, not a calibrated false-rank boundary (the conditional noise-only
/// law is derived in `crate::manifold::rank_charge_stratum`), and not an information-theoretic
/// detection limit. The predictive 2-D shape race does not threshold on it: a
/// direction below this edge is omitted from the hard reconstruction-rank
/// count, but that fact neither negates nor overrides a shape verdict.
pub fn mp_reconstruction_rank_edge(n_eff: f64, p: f64, r_floor: f64) -> Result<f64, String> {
    if !n_eff.is_finite() || n_eff <= 0.0 {
        return Err(format!(
            "mp_reconstruction_rank_edge: n_eff must be finite and positive; got {n_eff}"
        ));
    }
    if !p.is_finite() || p < 0.0 {
        return Err(format!(
            "mp_reconstruction_rank_edge: p must be finite and non-negative; got {p}"
        ));
    }
    if !r_floor.is_finite() || r_floor < 0.0 {
        return Err(format!(
            "mp_reconstruction_rank_edge: r_floor must be finite and non-negative; got {r_floor}"
        ));
    }
    // Zero residual dispersion has an exactly zero edge. Handle it before the
    // aspect ratio so valid zero-noise inputs cannot manufacture `0 * inf =
    // NaN` when `p / n_eff` exceeds the representable range.
    if r_floor == 0.0 {
        return Ok(0.0);
    }
    let edge = r_floor * (1.0 + (p / n_eff).sqrt()).powi(2);
    if edge.is_finite() {
        return Ok(edge);
    }

    // The aspect ratio or its square can overflow even when multiplication by
    // a small, positive dispersion brings the final edge back into range. The
    // logarithmic reconstruction evaluates that same product without losing a
    // representable answer:
    //   log edge = log R + 2 log(1 + exp(½(log p - log n))).
    // Keep the direct path above so ordinary inputs retain their exact rounding.
    let log_sqrt_aspect = 0.5 * (p.ln() - n_eff.ln());
    let log_multiplier = if log_sqrt_aspect > 0.0 {
        log_sqrt_aspect + (-log_sqrt_aspect).exp().ln_1p()
    } else {
        log_sqrt_aspect.exp().ln_1p()
    };
    let log_edge = r_floor.ln() + 2.0 * log_multiplier;
    if !log_edge.is_finite() || log_edge > f64::MAX.ln() {
        return Err(format!(
            "mp_reconstruction_rank_edge: edge is not representable for n_eff={n_eff}, p={p}, r_floor={r_floor}"
        ));
    }
    let recovered_edge = log_edge.exp();
    if !recovered_edge.is_finite() || recovered_edge == 0.0 {
        return Err(format!(
            "mp_reconstruction_rank_edge: edge is not representable for n_eff={n_eff}, p={p}, r_floor={r_floor}"
        ));
    }
    Ok(recovered_edge)
}

/// One member of the standing null battery.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NullKind {
    /// Randomize each column's Fourier phases along token order, preserving its
    /// one-dimensional power spectrum while destroying coherent ordered shape.
    PhaseRandomized,
    /// Apply a Haar-like random orthogonal basis change. Coordinate-dependent
    /// claims should fail; basis-invariant claims should be unchanged.
    RandomRotation,
    /// Permute token rows, preserving the activation cloud and column marginals
    /// while destroying row-order structure.
    TokenShuffle,
    /// Permute every column independently. This preserves each one-dimensional
    /// empirical marginal exactly while destroying cross-column geometry such
    /// as an unordered circle or ring of clusters.
    PerDimensionShuffle,
    /// Draw independent Gaussian principal-component scores with the same mean
    /// and variance parameters in every supplied PC column. The finite random
    /// draw fluctuates around, rather than exactly preserving, that target
    /// eigenspectrum while destroying cyclic/non-Gaussian structure.
    MatchedSpectrumGaussian,
    /// Apply a seeded, mean-fixing orthogonal Hadamard transform to globally
    /// permuted rows. This preserves the empirical mean and full covariance
    /// while destroying rowwise nonlinear geometry in bounded memory.
    CovarianceExactHadamard,
    /// Use separately supplied random-weight activations from the same
    /// architecture, moment-matched to the observed matrix shape.
    ArchitectureMatchedRandomWeight,
}

impl NullKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::PhaseRandomized => "phase_randomized",
            Self::RandomRotation => "random_rotation",
            Self::TokenShuffle => "token_shuffle",
            Self::PerDimensionShuffle => "per_dimension_shuffle",
            Self::MatchedSpectrumGaussian => "matched_spectrum_gaussian",
            Self::CovarianceExactHadamard => "covariance_exact_hadamard",
            Self::ArchitectureMatchedRandomWeight => "architecture_matched_random_weight",
        }
    }
}

/// Null distribution summary for a single null kind.
#[derive(Clone, Debug, PartialEq)]
pub struct NullSummary {
    pub kind: NullKind,
    pub tail: Tail,
    pub observed: f64,
    pub n: usize,
    pub mean: f64,
    pub sd: f64,
    pub min: f64,
    pub q25: f64,
    pub median: f64,
    pub q75: f64,
    pub max: f64,
    pub z: f64,
    pub p_value: f64,
    pub monte_carlo_standard_error: f64,
    pub extreme_draws: usize,
    /// Statistic values in draw order. Keeping seed order (rather than sorting
    /// this ledger for quantiles) makes a persisted null artifact replayable.
    pub samples: Vec<f64>,
}

/// One ROC operating point at a fixed false-positive-rate threshold.
#[derive(Clone, Debug)]
pub struct SpikeInRocThreshold {
    pub false_positive_rate: f64,
    pub threshold: f64,
    pub true_positive_rate: f64,
}

/// ROC payload for one injected SNR.
#[derive(Clone, Debug)]
pub struct SpikeInRocPoint {
    pub snr: f64,
    pub trials: usize,
    pub mean_stat: f64,
    pub roc: Vec<SpikeInRocThreshold>,
}

/// Compact null-calibrated audit payload attached directly to emitted claims.
#[derive(Clone, Debug)]
pub struct ClaimNullCalibration {
    pub claim: String,
    pub observed_statistic: f64,
    pub null_pvalue: f64,
    pub null_z: f64,
    pub claimed_snr: f64,
    pub claimed_false_positive_rate: f64,
    pub spikein_power: f64,
    pub null_distribution: Vec<NullSummary>,
    pub spike_in_roc: Vec<SpikeInRocPoint>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mp_reconstruction_rank_edge_grows_with_ambient_dimension_and_dispersion() {
        let base = mp_reconstruction_rank_edge(50.0, 10.0, 1.0).unwrap();
        let wider = mp_reconstruction_rank_edge(50.0, 200.0, 1.0).unwrap();
        let noisier = mp_reconstruction_rank_edge(50.0, 10.0, 4.0).unwrap();
        assert!(
            wider > base,
            "a larger ambient dimension should raise the reconstruction-rank edge: base={base} wider={wider}"
        );
        assert!(
            noisier > base,
            "higher dispersion should raise the reconstruction-rank edge: base={base} noisier={noisier}"
        );
    }

    #[test]
    fn mp_reconstruction_rank_edge_rejects_invalid_inputs() {
        assert!(mp_reconstruction_rank_edge(0.0, 10.0, 1.0).is_err());
        assert!(mp_reconstruction_rank_edge(-1.0, 10.0, 1.0).is_err());
        assert!(mp_reconstruction_rank_edge(f64::INFINITY, 10.0, 1.0).is_err());
        assert!(mp_reconstruction_rank_edge(50.0, -1.0, 1.0).is_err());
        assert!(mp_reconstruction_rank_edge(50.0, 10.0, -1.0).is_err());
        assert!(mp_reconstruction_rank_edge(50.0, f64::NAN, 1.0).is_err());
        assert!(mp_reconstruction_rank_edge(50.0, 10.0, f64::INFINITY).is_err());
        assert!(mp_reconstruction_rank_edge(f64::MIN_POSITIVE, f64::MAX, 1.0).is_err());
        assert_eq!(
            mp_reconstruction_rank_edge(f64::MIN_POSITIVE, f64::MAX, 0.0).unwrap(),
            0.0
        );
    }

    #[test]
    fn mp_reconstruction_rank_edge_recovers_after_intermediate_overflow() {
        let n_eff = f64::MIN_POSITIVE;
        let p = f64::MAX;
        let r_floor = 0.25 * n_eff;
        let edge = mp_reconstruction_rank_edge(n_eff, p, r_floor).unwrap();
        let asymptotic = 0.25 * p;
        assert!(edge.is_finite() && edge > 0.0);
        assert!(
            ((edge - asymptotic) / asymptotic).abs() < 1.0e-12,
            "log-domain MP edge reconstruction drifted: edge={edge:e}, expected≈{asymptotic:e}"
        );
    }
}
