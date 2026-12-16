//! How small a KL divergence measured from stored logits can be before rounding alone explains it.

/// Floating-point format of the logits a KL was measured from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogitFormat {
    Float16,
    BFloat16,
    Float32,
    Float64,
}

impl LogitFormat {
    /// Fraction bits `f`: values in `[2^e, 2^(e+1))` are spaced `2^(e − f)` apart.
    pub const fn fraction_bits(self) -> i32 {
        match self {
            Self::Float16 => 10,
            Self::BFloat16 => 7,
            Self::Float32 => 23,
            Self::Float64 => 52,
        }
    }

    /// Exponent of the smallest normal value. Below it the spacing stays at the
    /// subnormal spacing.
    pub const fn min_normal_exponent(self) -> i32 {
        match self {
            Self::Float16 => -14,
            Self::BFloat16 | Self::Float32 => -126,
            Self::Float64 => -1022,
        }
    }

    /// `ulp_F(m)`: the spacing of this format's representable values at magnitude
    /// `m`. It is `2^(e − f)` for `|m| ∈ [2^e, 2^(e+1))`, and the subnormal spacing
    /// below the smallest normal value. It is built from bits, so it is exact.
    pub fn spacing_at(self, magnitude: f64) -> f64 {
        let exponent = if magnitude.is_normal() {
            ((magnitude.to_bits() >> 52) & 0x7ff) as i32 - 1023
        } else {
            self.min_normal_exponent()
        };
        let power = exponent.max(self.min_normal_exponent()) - self.fraction_bits();
        if power >= -1022 {
            f64::from_bits(((power + 1023) as u64) << 52)
        } else {
            f64::from_bits(1_u64 << (power + 1074))
        }
    }
}

impl std::str::FromStr for LogitFormat {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "float16" => Ok(Self::Float16),
            "bfloat16" => Ok(Self::BFloat16),
            "float32" => Ok(Self::Float32),
            "float64" => Ok(Self::Float64),
            other => Err(format!(
                "logit format must be float16, bfloat16, float32 or float64; got {other:?}"
            )),
        }
    }
}

/// First-order bound on the float64 evaluation error of a KL:
/// `log_softmax` of both logit vectors, `exp` of the clean one, and one sum of
/// `p_v·(log p_v − log q_v)` over `V` logits.
///
/// With `ε = 2⁻⁵²`, `M` the largest `|logit|` and `Δ` the largest `|patched − clean|`:
/// - log-sum-exp (shift by the max, `V` exponentials, one sum, one `ln`, one add):
///   `λ = ε(V + 3M + 2 ln V)`;
/// - each log-probability: `η = λ + ε(2M + ln V)`;
/// - the probabilities, differences, products and the `V`-term sum add
///   `Σ_v p_v[2η + |d_v|(η + 3ε)] + (V − 1)ε·Σ_v p_v|d_v|`, where `d_v` is the
///   log-probability difference and `Σ_v p_v|d_v| ≤ 2Δ`, because log-sum-exp is
///   1-Lipschitz in the max norm.
///
/// Total: `E₆₄ = 2η + 2Δ(η + (V + 2)ε)`.
fn evaluation_band(
    vocab_size: usize,
    logit_max_abs: f64,
    logit_max_abs_change: f64,
) -> f64 {
    let epsilon = f64::EPSILON;
    let vocab = vocab_size as f64;
    let ln_vocab = vocab.ln();
    let log_sum_exp_error = epsilon * (vocab + 3.0 * logit_max_abs + 2.0 * ln_vocab);
    let log_probability_error = log_sum_exp_error + epsilon * (2.0 * logit_max_abs + ln_vocab);
    2.0 * log_probability_error
        + 2.0 * logit_max_abs_change * (log_probability_error + (vocab + 2.0) * epsilon)
}

/// The KL, in nats, that a measurement cannot tell apart from its own arithmetic:
/// `B = ½·ulp_F(M)² + E₆₄`, for logits stored as `F` whose largest magnitude is
/// `M = max_abs` and that moved by at most `max_change`.
///
/// Rounding in format `F` moves each logit difference by at most `u = ulp_F(M)`.
/// For the logit difference `δ`, `KL(p‖q) = log E_p[e^δ] − E_p[δ]`, and Hoeffding's
/// lemma with every `δ_v ∈ [−u, u]` gives `KL ≤ u²/2`. `E₆₄` bounds the float64
/// evaluation of the KL. The band covers the way from logits to KL, not an edit that
/// was rounded away inside the forward pass.
pub fn kl_rounding_band(format: LogitFormat, vocab_size: usize, max_abs: f64, max_change: f64) -> f64 {
    let spacing = format.spacing_at(max_abs);
    0.5 * spacing * spacing + evaluation_band(vocab_size, max_abs, max_change)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A float64 KL: `log_softmax` of both vectors, `exp` of the
    /// clean one, one sum.
    fn float64_kl(clean: &[f64], patched: &[f64]) -> f64 {
        let log_softmax = |logits: &[f64]| {
            let shift = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let log_sum_exp = shift
                + logits
                    .iter()
                    .map(|&logit| (logit - shift).exp())
                    .sum::<f64>()
                    .ln();
            logits
                .iter()
                .map(|&logit| logit - log_sum_exp)
                .collect::<Vec<f64>>()
        };
        log_softmax(clean)
            .iter()
            .zip(log_softmax(patched))
            .map(|(&log_p, log_q)| log_p.exp() * (log_p - log_q))
            .sum()
    }

    #[test]
    fn one_spacing_of_logit_rounding_stays_within_the_band_and_a_real_change_exceeds_it() {
        let vocab = 64;
        let clean: Vec<f64> = (0..vocab)
            .map(|v| f64::from((10.0 * (v as f64).sin()) as f32))
            .collect();
        let max_abs = clean.iter().fold(0.0_f64, |largest, &x| largest.max(x.abs()));
        assert!((8.0..16.0).contains(&max_abs), "max_abs={max_abs}");
        assert_eq!(LogitFormat::Float32.spacing_at(max_abs), 2.0_f64.powi(-20));
        let band_of = |patched: &[f64]| {
            let extent = clean
                .iter()
                .chain(patched)
                .fold(0.0_f64, |largest, &x| largest.max(x.abs()));
            let change = clean
                .iter()
                .zip(patched)
                .fold(0.0_f64, |largest, (&a, &b)| largest.max((b - a).abs()));
            kl_rounding_band(LogitFormat::Float32, vocab, extent, change)
        };

        // Worst-case rounding: every logit moved by one f32 spacing, in
        // alternating directions.
        let rounded: Vec<f64> = clean
            .iter()
            .enumerate()
            .map(|(v, &x)| {
                let x32 = x as f32;
                f64::from(if v % 2 == 0 { x32.next_up() } else { x32.next_down() })
            })
            .collect();
        let rounding_kl = float64_kl(&clean, &rounded);
        let rounding_band = band_of(&rounded);
        assert!(
            rounding_kl <= rounding_band,
            "one-spacing rounding KL {rounding_kl} exceeds its band {rounding_band}"
        );

        // Positive control: a real change of 40 spacings on the largest logit
        // exceeds the band, so the band does not swallow real responses.
        let top = (0..vocab).fold(0, |best, v| if clean[v] > clean[best] { v } else { best });
        let mut changed = clean.clone();
        changed[top] += 40.0 * 2.0_f64.powi(-20);
        let real_kl = float64_kl(&clean, &changed);
        let real_band = band_of(&changed);
        assert!(
            real_kl > real_band,
            "a 40-spacing change KL {real_kl} is inside its band {real_band}"
        );
    }

    #[test]
    fn logit_formats_parse_by_torch_name_and_space_values_exactly() {
        assert_eq!("bfloat16".parse::<LogitFormat>(), Ok(LogitFormat::BFloat16));
        assert!("int8".parse::<LogitFormat>().is_err());
        assert_eq!(LogitFormat::BFloat16.spacing_at(30.0), 0.125);
        assert_eq!(LogitFormat::Float16.spacing_at(30.0), 2.0_f64.powi(-6));
        assert_eq!(LogitFormat::Float64.spacing_at(1.0), f64::EPSILON);
        assert_eq!(
            LogitFormat::Float32.spacing_at(0.0),
            f64::from(f32::from_bits(1))
        );
    }
}
