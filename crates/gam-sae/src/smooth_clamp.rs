//! A smooth stand-in for `prefactor · max(x, 0)` that stays exactly proportional to the prefactor.
//!
//! A curvature that has to be positive semidefinite before it enters a Cholesky factor is written as `P·x`, with a
//! nonnegative prefactor `P` and a signed factor `x` without units, `|x| ≤ 1`. The hard clamp `P·max(x, 0)` has a kink at
//! `x = 0`. Here only `x` is smoothed, never `P·x`: so the result is proportional to `P`, and where `P` carries the `e^ρ`
//! of an outer coordinate, its derivative in `ρ` is the clamp itself.

use gam_linalg::utils::SPECTRAL_DEFLATION_REL_FLOOR;

/// The temperature `τ₀` of the softplus `τ₀·ln(1 + e^{x/τ₀})`. It is derived, not tuned: the softplus is off by at most
/// `τ₀·ln 2`, at `x = 0`, and that is set equal to the relative curvature below which directions are deflated anyway.
const TEMPERATURE: f64 = SPECTRAL_DEFLATION_REL_FLOOR / std::f64::consts::LN_2;

/// The smooth `prefactor · max(x, 0)`, for `prefactor ≥ 0`.
///
/// Computed as `max(x, 0) + τ₀·ln(1 + e^{−|x|/τ₀})`. Beyond `|x| ≈ 745·τ₀ ≈ 1e-5` the exponential underflows, and the
/// result is the hard clamp to the bit, with a true zero on the negative side.
#[inline]
#[must_use]
pub(crate) fn smooth_psd_clamp(prefactor: f64, x: f64) -> f64 {
    prefactor * (x.max(0.0) + TEMPERATURE * (-(x.abs()) / TEMPERATURE).exp().ln_1p())
}

/// The derivative of [`smooth_psd_clamp`] in `x` for a prefactor of one: the logistic of `x/τ₀`.
#[inline]
#[must_use]
pub(crate) fn smooth_psd_clamp_slope(x: f64) -> f64 {
    let z = x / TEMPERATURE;
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let e = z.exp();
        e / (1.0 + e)
    }
}
