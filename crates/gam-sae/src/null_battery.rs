use ndarray::{Array1, Array2, ArrayView1, ArrayView2};
use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::StdRng;

use std::f64::consts::PI;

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

trait NativeControlScalar: Copy + Default + Send + Sync {
    fn widen(self) -> f64;
}

impl NativeControlScalar for f64 {
    fn widen(self) -> f64 {
        self
    }
}

impl NativeControlScalar for f32 {
    fn widen(self) -> f64 {
        f64::from(self)
    }
}

struct StableColumnLocation {
    origin: Array1<f64>,
    offset_scale: Array1<f64>,
    normalized_offset: Array1<f64>,
}

impl StableColumnLocation {
    fn centered_value(&self, value: f64, axis: usize) -> Result<f64, String> {
        let relative = value - self.origin[axis];
        let centered = (-self.normalized_offset[axis]).mul_add(self.offset_scale[axis], relative);
        if !centered.is_finite() {
            return Err(format!(
                "centered value is not representable on column {axis}"
            ));
        }
        Ok(centered)
    }

    fn compose_centered(&self, centered: f64, axis: usize) -> Result<f64, String> {
        if !centered.is_finite() {
            return Err(format!(
                "centered draw is non-finite on column {axis}: {centered}"
            ));
        }
        let composition_scale = self.offset_scale[axis].max(centered.abs());
        let value = if composition_scale == 0.0 {
            self.origin[axis]
        } else {
            let normalized_total = self.normalized_offset[axis]
                * (self.offset_scale[axis] / composition_scale)
                + centered / composition_scale;
            normalized_total.mul_add(composition_scale, self.origin[axis])
        };
        if !value.is_finite() {
            return Err(format!(
                "absolute value is not representable on column {axis}"
            ));
        }
        Ok(value)
    }
}

fn neumaier_add(sum: &mut f64, correction: &mut f64, term: f64) -> Result<(), String> {
    let next = *sum + term;
    if !next.is_finite() {
        return Err("compensated accumulation overflowed".to_string());
    }
    if (*sum).abs() >= term.abs() {
        *correction += (*sum - next) + term;
    } else {
        *correction += (term - next) + *sum;
    }
    *sum = next;
    if !(*correction).is_finite() {
        return Err("compensated accumulation correction overflowed".to_string());
    }
    Ok(())
}

/// Shared range-safe column location. When subtraction from the first row is
/// representable, a compensated residual-chart average preserves small
/// variations around a large translation. Otherwise a compensated convex
/// average in a max-absolute unit chart handles antipodal finite values without
/// ever forming their unrepresentable difference. Downstream centering fails
/// only when the physical-coordinate residual itself is not representable.
fn stable_column_location<T: NativeControlScalar>(
    data: ArrayView2<'_, T>,
) -> Result<StableColumnLocation, String> {
    if data.nrows() == 0 || data.ncols() == 0 {
        return Err("stable-column-location input must be nonempty".to_string());
    }
    if data.iter().any(|value| !(*value).widen().is_finite()) {
        return Err("stable-column-location input must be finite".to_string());
    }
    let count = data.nrows() as f64;
    let mut chart_origin = Array1::<f64>::zeros(data.ncols());
    let mut offset_scale = Array1::<f64>::zeros(data.ncols());
    let mut normalized_offset = Array1::<f64>::zeros(data.ncols());
    for axis in 0..data.ncols() {
        let origin = data[[0, axis]].widen();
        let relative_chart_is_representable = data
            .column(axis)
            .iter()
            .all(|&value| (value.widen() - origin).is_finite());
        let mut sum = 0.0_f64;
        let mut correction = 0.0_f64;
        if relative_chart_is_representable {
            let residual_scale = data
                .column(axis)
                .iter()
                .map(|&value| (value.widen() - origin).abs())
                .fold(0.0_f64, f64::max);
            if residual_scale == 0.0 {
                chart_origin[axis] = origin;
                continue;
            }
            for &value in data.column(axis).iter() {
                neumaier_add(
                    &mut sum,
                    &mut correction,
                    (value.widen() - origin) / residual_scale,
                )?;
            }
            let axis_normalized_offset = (sum + correction) / count;
            chart_origin[axis] = origin;
            offset_scale[axis] = residual_scale;
            normalized_offset[axis] = axis_normalized_offset;
        } else {
            let absolute_scale = data
                .column(axis)
                .iter()
                .map(|value| (*value).widen().abs())
                .fold(0.0_f64, f64::max);
            if absolute_scale == 0.0 {
                continue;
            }
            for &value in data.column(axis).iter() {
                neumaier_add(&mut sum, &mut correction, value.widen() / absolute_scale)?;
            }
            let axis_normalized_offset = (sum + correction) / count;
            offset_scale[axis] = absolute_scale;
            normalized_offset[axis] = axis_normalized_offset;
        }
    }
    Ok(StableColumnLocation {
        origin: chart_origin,
        offset_scale,
        normalized_offset,
    })
}

struct StablePopulationMoments {
    location: StableColumnLocation,
    covariance: Array2<f64>,
}

/// Range- and translation-stable two-pass population moments. Coordinates are
/// centered through the range-safe location above, preventing both antipodal-
/// range overflow and a large location from erasing the residual covariance.
fn stable_population_moments(data: ArrayView2<'_, f64>) -> Result<StablePopulationMoments, String> {
    let location = stable_column_location(data)?;
    let n = data.nrows();
    let p = data.ncols();
    let mut residual_scales = vec![0.0_f64; p];
    for row in 0..n {
        for axis in 0..p {
            residual_scales[axis] =
                residual_scales[axis].max(location.centered_value(data[[row, axis]], axis)?.abs());
        }
    }
    let mut covariance = Array2::<f64>::zeros((p, p));
    let mut covariance_correction = Array2::<f64>::zeros((p, p));
    let mut normalized_residuals = vec![0.0_f64; p];
    for row in 0..n {
        for axis in 0..p {
            normalized_residuals[axis] = if residual_scales[axis] > 0.0 {
                location.centered_value(data[[row, axis]], axis)? / residual_scales[axis]
            } else {
                0.0
            };
        }
        for left in 0..p {
            for right in 0..=left {
                neumaier_add(
                    &mut covariance[[left, right]],
                    &mut covariance_correction[[left, right]],
                    normalized_residuals[left] * normalized_residuals[right],
                )?;
            }
        }
    }
    for left in 0..p {
        for right in 0..=left {
            let normalized_covariance =
                (covariance[[left, right]] + covariance_correction[[left, right]]) / n as f64;
            let value = balanced_finite_product(
                normalized_covariance,
                residual_scales[left],
                residual_scales[right],
                "population covariance entry",
            )?;
            covariance[[left, right]] = value;
            covariance[[right, left]] = value;
        }
    }
    if covariance.iter().any(|value| !value.is_finite()) {
        return Err("stable mean/covariance accumulation overflowed".to_string());
    }
    Ok(StablePopulationMoments {
        location,
        covariance,
    })
}

/// Certify that a symmetric covariance eigenspectrum is positive semidefinite
/// up to the error its computation can have introduced. By Weyl's inequality a
/// PSD matrix perturbed by `E` has no eigenvalue below `−‖E‖₂`, and two
/// perturbations reach the spectrum: the entrywise rounding of the matrix
/// itself, bounded in Frobenius norm by `formation_band` (counted by the caller
/// at the site that builds the matrix), and the symmetric eigensolver's backward
/// error `p·ε·max|λ̂|`. A negative eigenvalue inside their sum is numerical
/// zero; one beyond it is material indefiniteness and must not be silently
/// projected into a different covariance.
fn certified_covariance_spectrum(
    eigenvalues: ArrayView1<'_, f64>,
    formation_band: f64,
) -> Result<Vec<f64>, String> {
    if !formation_band.is_finite() || formation_band < 0.0 {
        return Err(format!(
            "covariance formation band must be finite and non-negative; got {formation_band}"
        ));
    }
    let mut largest_magnitude = 0.0_f64;
    for (axis, &eigenvalue) in eigenvalues.iter().enumerate() {
        if !eigenvalue.is_finite() {
            return Err(format!(
                "covariance eigenvalue {axis} is non-finite: {eigenvalue}"
            ));
        }
        largest_magnitude = largest_magnitude.max(eigenvalue.abs());
    }
    let tolerance =
        eigenvalues.len() as f64 * f64::EPSILON * largest_magnitude + formation_band;
    let mut certified = Vec::with_capacity(eigenvalues.len());
    for (axis, &eigenvalue) in eigenvalues.iter().enumerate() {
        if eigenvalue < -tolerance {
            return Err(format!(
                "covariance is materially indefinite: eigenvalue {axis}={eigenvalue:.6e} is below the numerical PSD tolerance -{tolerance:.6e}"
            ));
        }
        certified.push(if eigenvalue < 0.0 { 0.0 } else { eigenvalue });
    }
    Ok(certified)
}

/// Gaussian null matched to the observed mean and full covariance.
///
/// The covariance square root is formed from the symmetric eigendecomposition,
/// not by adding a ridge: zero empirical eigenvalues stay exactly zero, so a
/// rank-deficient coordinate cloud produces a rank-deficient matched null
/// rather than a different full-rank distribution. A scale-relative backward-
/// error certificate distinguishes numerical negative zero from a materially
/// indefinite spectrum before any projection is allowed. The eigensystem is
/// evaluated after dividing by the largest covariance entry, so a finite
/// covariance remains admissible even when its trace or leading eigenvalue is
/// larger than `f64::MAX`; the square-root scale is restored only after the
/// decomposition.
pub fn covariance_matched_gaussian_null(
    data: ArrayView2<'_, f64>,
    seed: u64,
) -> Result<Array2<f64>, String> {
    use faer::Side;
    use gam_linalg::faer_ndarray::FaerEigh;

    validate_matrix(data, "covariance-matched Gaussian input")?;
    let n = data.nrows();
    let p = data.ncols();
    let StablePopulationMoments {
        location,
        covariance: mut normalized_covariance,
    } = stable_population_moments(data)?;
    let covariance_scale = normalized_covariance
        .iter()
        .fold(0.0_f64, |scale, &value| scale.max(value.abs()));
    if covariance_scale > 0.0 {
        normalized_covariance.mapv_inplace(|value| value / covariance_scale);
    }
    let normalized_trace = normalized_covariance.diag().sum();
    let (eigenvalues, eigenvectors) = normalized_covariance.eigh(Side::Lower).map_err(|error| {
        format!("covariance-matched Gaussian eigendecomposition failed: {error}")
    })?;
    // Each normalized entry is a compensated sum of products `x_l·x_r` of unit-
    // chart residuals (one rounding each), folded with its correction, divided
    // by `n`, restored through the two factors of `balanced_finite_product` and
    // divided by `covariance_scale`: six roundings on top of the compensated
    // sum's own. Rounding the residuals themselves perturbs no Gram structure.
    // The entry error is that band on `Σ|x_l x_r| ≤ √(C_ll C_rr)`, so its
    // Frobenius norm is the same band on the trace.
    let formation_band = gam_linalg::roundoff::compensated_band(6, normalized_trace);
    let eigenvalues = certified_covariance_spectrum(eigenvalues.view(), formation_band)?;
    let covariance_root_scale = covariance_scale.sqrt();

    let mut rng = StdRng::seed_from_u64(seed);
    let mut out = Array2::<f64>::zeros((n, p));
    let mut scaled_normal = vec![0.0_f64; p];
    for row in 0..n {
        for axis in 0..p {
            scaled_normal[axis] =
                eigenvalues[axis].sqrt() * covariance_root_scale * standard_normal(&mut rng);
        }
        for col in 0..p {
            let mut centered_draw = 0.0_f64;
            for axis in 0..p {
                centered_draw += eigenvectors[[col, axis]] * scaled_normal[axis];
            }
            let draw = location
                .compose_centered(centered_draw, col)
                .map_err(|error| {
                    format!(
                        "covariance-matched Gaussian draw failed at row {row}, column {col}: {error}"
                    )
                })?;
            out[[row, col]] = draw;
        }
    }
    Ok(out)
}

fn validate_matrix(data: ArrayView2<'_, f64>, name: &str) -> Result<(), String> {
    if data.nrows() == 0 || data.ncols() == 0 {
        return Err(format!("{name} matrix must be non-empty"));
    }
    for ((i, j), &value) in data.indexed_iter() {
        if !value.is_finite() {
            return Err(format!("{name}[{i},{j}] is not finite: {value}"));
        }
    }
    Ok(())
}

fn standard_normal(rng: &mut StdRng) -> f64 {
    // `1 − U[0, 1)` lies in `(0, 1]` exactly (Sterbenz for draws above one half),
    // so the logarithm is finite without flooring the draw.
    let u1: f64 = 1.0 - rng.random_range(0.0..1.0);
    let u2: f64 = rng.random_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos()
}

fn balanced_finite_product(first: f64, second: f64, third: f64, name: &str) -> Result<f64, String> {
    let factors = [first, second, third];
    if factors.iter().any(|value| !value.is_finite()) {
        return Err(format!("{name} factors must be finite; got {factors:?}"));
    }
    let negative = factors
        .iter()
        .filter(|value| value.is_sign_negative())
        .count()
        % 2
        == 1;
    let mut magnitudes = factors.map(f64::abs);
    magnitudes.sort_by(f64::total_cmp);
    let magnitude = (magnitudes[0] * magnitudes[2]) * magnitudes[1];
    if !magnitude.is_finite() {
        return Err(format!("{name} is not representable in float64"));
    }
    Ok(if negative { -magnitude } else { magnitude })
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

    #[test]
    fn stable_location_retains_fractional_ulp_offsets_and_composes_in_its_chart() {
        let translated = ndarray::array![[1.0e16], [1.0e16 + 2.0], [1.0e16 + 2.0]];
        let location = stable_column_location(translated.view()).unwrap();
        let residuals = translated
            .column(0)
            .iter()
            .map(|&value| location.centered_value(value, 0).unwrap())
            .collect::<Vec<_>>();
        assert!((residuals[0] + 4.0 / 3.0).abs() <= 4.0 * f64::EPSILON);
        assert!((residuals[1] - 2.0 / 3.0).abs() <= 4.0 * f64::EPSILON);
        assert!((residuals.iter().sum::<f64>()).abs() <= 8.0 * f64::EPSILON);
        let moments = stable_population_moments(translated.view()).unwrap();
        assert!((moments.covariance[[0, 0]] - 8.0 / 9.0).abs() <= 16.0 * f64::EPSILON);

        // A centered draw of -2 crosses to the adjacent representable value;
        // reconstruction through rounded `mean + draw` would lose the chart's
        // fractional offset and land one ULP too low.
        assert_eq!(location.compose_centered(-2.0 / 3.0, 0).unwrap(), 1.0e16);

        let subnormal = f64::from_bits(1);
        let tiny = ndarray::array![[subnormal], [2.0 * subnormal]];
        let tiny_location = stable_column_location(tiny.view()).unwrap();
        assert_eq!(tiny_location.compose_centered(0.0, 0).unwrap().to_bits(), 2);

        let root_subnormal = f64::from_bits(1).sqrt();
        let tiny_variation = ndarray::array![
            [root_subnormal],
            [-root_subnormal],
            [root_subnormal],
            [-root_subnormal],
        ];
        let tiny_moments = stable_population_moments(tiny_variation.view()).unwrap();
        assert!(
            tiny_moments.covariance[[0, 0]] > 0.0,
            "normalizing each residual by sqrt(n) would underflow every term even though the final covariance is representable"
        );
    }

    #[test]
    fn compensated_accumulation_retains_one_cancellation_residual() {
        let mut sum = 0.0;
        let mut correction = 0.0;
        for term in [1.0e16, 1.0, -1.0e16] {
            neumaier_add(&mut sum, &mut correction, term).unwrap();
        }
        assert_eq!(sum + correction, 1.0);
    }

    /// #2818 recovery: the full-covariance production null must preserve the
    /// original #2250 diagonal-PC contract without the deleted diagonal helper.
    #[test]
    fn matched_spectrum_gaussian_preserves_pc_scales_and_is_seeded_2250() {
        let rows = 8_192;
        let scores = Array2::from_shape_fn((rows, 3), |(row, column)| {
            let angle = 2.0 * PI * row as f64 / rows as f64;
            match column {
                0 => 2.0 + 3.0 * angle.cos(),
                1 => -1.0 + 1.5 * (2.0 * angle).sin(),
                2 => 0.25 + 0.4 * (3.0 * angle).cos(),
                _ => unreachable!("the fixture has exactly three principal coordinates"),
            }
        });
        let first = covariance_matched_gaussian_null(scores.view(), 72).expect("PC-matched null");
        let repeated = covariance_matched_gaussian_null(scores.view(), 72).expect("repeated null");
        let changed =
            covariance_matched_gaussian_null(scores.view(), 73).expect("changed-seed null");
        assert_eq!(first, repeated, "one seed must reproduce every draw");
        assert_ne!(first, changed, "the seed must affect the generated control");

        // The Fourier grid has these exact population moments. The oracle does
        // not reuse the generator's stable-moment or covariance factor code.
        let means = [2.0, -1.0, 0.25];
        let amplitudes = [3.0_f64, 1.5, 0.4];
        let mut maximum_mean_standard_errors = 0.0_f64;
        let mut maximum_relative_scale_error = 0.0_f64;
        for column in 0..3 {
            let mean = first.column(column).sum() / rows as f64;
            let variance = first
                .column(column)
                .iter()
                .map(|value| (value - mean) * (value - mean))
                .sum::<f64>()
                / rows as f64;
            let expected_sd = amplitudes[column] / 2.0_f64.sqrt();
            let mean_standard_errors =
                (mean - means[column]).abs() * (rows as f64).sqrt() / expected_sd;
            let relative_scale_error = (variance.sqrt() / expected_sd - 1.0).abs();
            maximum_mean_standard_errors = maximum_mean_standard_errors.max(mean_standard_errors);
            maximum_relative_scale_error = maximum_relative_scale_error.max(relative_scale_error);
            assert!(
                mean_standard_errors <= 4.0,
                "PC {column}: mean error={mean_standard_errors} SE"
            );
            assert!(
                relative_scale_error < 0.05,
                "PC {column}: relative scale error={relative_scale_error}"
            );
        }
        eprintln!(
            "#2250 PC null: max_mean_error={maximum_mean_standard_errors:.6e} SE max_relative_scale_error={maximum_relative_scale_error:.6e}"
        );
    }

    #[test]
    fn covariance_matched_gaussian_preserves_full_second_moment_2262() {
        let rows = 16_384;
        let mut observed = Array2::<f64>::zeros((rows, 3));
        for row in 0..rows {
            let t = 2.0 * PI * row as f64 / rows as f64;
            observed[[row, 0]] = 1.0 + 2.0 * t.cos();
            observed[[row, 1]] = -2.0 + 0.8 * t.cos() + 1.2 * t.sin();
            observed[[row, 2]] = 0.5 - 0.6 * t.cos() + 0.3 * t.sin();
        }
        let draw = covariance_matched_gaussian_null(observed.view(), 2262)
            .expect("covariance-matched Gaussian null");
        let repeated = covariance_matched_gaussian_null(observed.view(), 2262)
            .expect("covariance-matched Gaussian null");
        assert_eq!(draw, repeated, "seeded Gaussian null must be reproducible");

        let empirical_covariance =
            |data: ArrayView2<'_, f64>| stable_population_moments(data).unwrap().covariance;
        let target = empirical_covariance(observed.view());
        let realized = empirical_covariance(draw.view());
        for a in 0..observed.ncols() {
            for b in 0..observed.ncols() {
                let scale = target[[a, a]].sqrt() * target[[b, b]].sqrt();
                assert!(
                    (realized[[a, b]] - target[[a, b]]).abs() < 0.04 * scale,
                    "covariance ({a},{b}) mismatch: target={} realized={} scale={scale}",
                    target[[a, b]],
                    realized[[a, b]],
                );
            }
        }
    }

    #[test]
    fn covariance_matched_moments_obey_translation_rotation_and_scale_laws() {
        let rows = 4_096usize;
        let mut base = Array2::<f64>::zeros((rows, 3));
        for row in 0..rows {
            let phase = std::f64::consts::TAU * row as f64 / rows as f64;
            base[[row, 0]] = 2.0 * phase.cos() + 0.2 * (3.0 * phase).sin();
            base[[row, 1]] = 0.7 * phase.sin() + 0.4 * base[[row, 0]];
            base[[row, 2]] = 0.3 * (2.0 * phase).cos() - 0.2 * base[[row, 1]];
        }
        let reference = stable_population_moments(base.view()).unwrap();

        let translation = [1.0e12, -2.0e12, 0.5e12];
        let mut translated = base.clone();
        for mut row in translated.rows_mut() {
            for axis in 0..3 {
                row[axis] += translation[axis];
            }
        }
        let shifted = stable_population_moments(translated.view()).unwrap();
        for axis in 0..3 {
            let reference_mean = reference.location.compose_centered(0.0, axis).unwrap();
            let shifted_mean = shifted.location.compose_centered(0.0, axis).unwrap();
            assert!(
                (shifted_mean - translation[axis] - reference_mean).abs() < 3.0e-4,
                "translation destabilized mean axis {axis}: reference={reference_mean} shifted={shifted_mean}"
            );
        }
        for left in 0..3 {
            for right in 0..3 {
                assert!(
                    (shifted.covariance[[left, right]] - reference.covariance[[left, right]]).abs()
                        < 3.0e-4,
                    "translation changed covariance ({left},{right})"
                );
            }
        }

        let scale = 1.0e-7_f64;
        let scaled = base.mapv(|value| scale * value);
        let scaled_moments = stable_population_moments(scaled.view()).unwrap();
        let covariance_scale = reference
            .covariance
            .iter()
            .map(|value| value.abs())
            .fold(0.0_f64, f64::max);
        for left in 0..3 {
            for right in 0..3 {
                let expected = scale * scale * reference.covariance[[left, right]];
                let error = (scaled_moments.covariance[[left, right]] - expected).abs();
                assert!(error < 2.0e-13 * scale * scale * covariance_scale);
            }
        }

        let angle = 0.713_f64;
        let (sin_angle, cos_angle) = angle.sin_cos();
        let rotation = ndarray::array![
            [cos_angle, -sin_angle, 0.0],
            [sin_angle, cos_angle, 0.0],
            [0.0, 0.0, 1.0]
        ];
        let rotated = base.dot(&rotation.t());
        let rotated_moments = stable_population_moments(rotated.view()).unwrap();
        let expected_rotated = rotation.dot(&reference.covariance).dot(&rotation.t());
        for left in 0..3 {
            for right in 0..3 {
                assert!(
                    (rotated_moments.covariance[[left, right]] - expected_rotated[[left, right]])
                        .abs()
                        < 2.0e-12,
                    "orthogonal covariance law failed at ({left},{right})"
                );
            }
        }
    }

    #[test]
    fn covariance_psd_certificate_rejects_material_negative_spectrum() {
        let dimension = 3usize;
        let largest = 2.0_f64;
        // The zero band charges only the eigensolver's backward error; the
        // nonzero band sits far above it, so each arm fails if its term is lost.
        for formation_band in [0.0_f64, 1.0e-10] {
            let tolerance = dimension as f64 * f64::EPSILON * largest + formation_band;
            let roundoff = ndarray::array![-0.5 * tolerance, 1.0, largest];
            let certified =
                certified_covariance_spectrum(roundoff.view(), formation_band).unwrap();
            assert_eq!(certified[0], 0.0);
            assert_eq!(certified[1..], [1.0, largest]);

            let indefinite = ndarray::array![-2.0 * tolerance, 1.0, largest];
            let error = certified_covariance_spectrum(indefinite.view(), formation_band)
                .expect_err("material indefiniteness must not be silently projected");
            assert!(error.contains("materially indefinite"), "{error}");

            let scale_squared = 1.0e-18_f64;
            let scaled = roundoff.mapv(|value| scale_squared * value);
            let scaled_certified =
                certified_covariance_spectrum(scaled.view(), scale_squared * formation_band)
                    .unwrap();
            for axis in 0..dimension {
                assert_eq!(
                    scaled_certified[axis],
                    scale_squared * certified[axis],
                    "PSD certificate must commute with covariance scaling"
                );
            }
        }
    }

}
