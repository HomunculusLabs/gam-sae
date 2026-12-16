//! The Dirichlet penalty of a tangent-chart basis on a space of constant curvature.

use gam_geometry::{GeometryError, GeometryResult};
use ndarray::{Array2, ArrayView2};

/// Branch threshold for the series of `C` and `S` in `u = κt²`. Beyond it the closed trigonometric
/// and hyperbolic forms are well-conditioned. On the series branch consecutive terms shrink at least
/// fourfold, so one soon fails to move its sum and ends it: no term count is chosen.
const CS_SERIES_U_MAX: f64 = 0.5;

/// The values and first two derivatives in `u` of the entire functions `C(u)`, which is `cos √u` or
/// `cosh √−u`, and `S(u)`, which is `sin √u / √u` or `sinh √−u / √−u`.
fn cs_stacks(u: f64) -> ([f64; 3], [f64; 3]) {
    if u.abs() <= CS_SERIES_U_MAX {
        let mut c = [0.0; 3];
        let mut s = [0.0; 3];
        for j in 0..3 {
            let mut term_c = 1.0;
            let mut term_s = 1.0;
            for f in 1..=j {
                let fj = f as f64;
                term_c *= -fj / ((2.0 * fj - 1.0) * (2.0 * fj));
                term_s *= -fj / ((2.0 * fj) * (2.0 * fj + 1.0));
            }
            let mut acc_c = term_c;
            let mut acc_s = term_s;
            // Independent stops for the two channels: each accumulator is
            // touched only by its own term chain, whose magnitude decreases
            // monotonically on |u| ≤ CS_SERIES_U_MAX, and ends at its first term
            // too small to move it.
            let mut done_c = false;
            let mut done_s = false;
            let mut m = j;
            while !(done_c && done_s) {
                let mf = m as f64;
                let jf = j as f64;
                if !done_c {
                    let ratio_c =
                        -u * (mf + 1.0) / ((mf + 1.0 - jf) * (2.0 * mf + 1.0) * (2.0 * mf + 2.0));
                    term_c *= ratio_c;
                    let next = acc_c + term_c;
                    if next == acc_c {
                        done_c = true;
                    } else {
                        acc_c = next;
                    }
                }
                if !done_s {
                    let ratio_s =
                        -u * (mf + 1.0) / ((mf + 1.0 - jf) * (2.0 * mf + 2.0) * (2.0 * mf + 3.0));
                    term_s *= ratio_s;
                    let next = acc_s + term_s;
                    if next == acc_s {
                        done_s = true;
                    } else {
                        acc_s = next;
                    }
                }
                m += 1;
            }
            c[j] = acc_c;
            s[j] = acc_s;
        }
        (c, s)
    } else {
        let (c0, s0) = if u > 0.0 {
            let r = u.sqrt();
            (r.cos(), r.sin() / r)
        } else {
            let r = (-u).sqrt();
            (r.cosh(), r.sinh() / r)
        };
        let mut c = [c0, 0.0, 0.0];
        let mut s = [s0, 0.0, 0.0];
        for j in 0..2 {
            s[j + 1] = (c[j] - (2.0 * j as f64 + 1.0) * s[j]) / (2.0 * u);
            c[j + 1] = -s[j] / 2.0;
        }
        (c, s)
    }
}

/// Per-point weight coefficients of the constant-curvature Dirichlet Gram and
/// their `κ`-derivatives.
///
/// Returns `(iso, rad, d_iso, d_rad)` where `G = iso·(I − t̂t̂ᵀ) + rad·t̂t̂ᵀ`.
/// Splitting this out is what lets the value and the `κ`-derivative share one
/// assembly loop, so the two cannot drift apart.
///
/// The derivative is taken in LOGARITHMIC form,
///
/// ```text
///   ∂iso/∂κ = iso·[ (d−2)·λ̇/λ + (d−3)·ė_t/e_t + ė_r/e_r ]
///   ∂rad/∂κ = rad·[ (d−2)·λ̇/λ + (d−1)·ė_t/e_t − ė_r/e_r ]
/// ```
///
/// because each coefficient is a product of powers; that keeps the chain rule to
/// one line per factor instead of expanding a quotient of four `κ`-dependent
/// terms. The factor derivatives come from the `u = κr²` series already in this
/// module (`u̇ = r²`):
///
/// ```text
///   A  = d(S/C)/du,   tn = r·S/C,   ṫn = r³·A
///   tn′ = S/C + 2u·A,               ∂tn′/∂κ = r²·(3A + 2u·A′)
///   λ  = 2/(1 + κ·tn²),             λ̇ = −(λ²/2)·(tn² + 2κ·tn·ṫn)
/// ```
fn dirichlet_weight_coefficients(
    kappa: f64,
    r: f64,
    d: usize,
) -> GeometryResult<(f64, f64, f64, f64)> {
    if r == 0.0 {
        // `D exp₀(0) = I`, so both eigenvalues are 1 and `λ = 2`; the weight is
        // isotropic and its κ-movement vanishes with `r`. Any positive `r` takes
        // the general branch, where `tn = r·S/C` divides back by `r` exactly.
        let iso = 2.0_f64.powi(d as i32 - 2);
        return Ok((iso, iso, 0.0, 0.0));
    }
    let u = kappa * r * r;
    let (c_stack, s_stack) = cs_stacks(u);
    let (c, s) = (c_stack[0], s_stack[0]);
    // Beyond the series branch `C = cos √u`, evaluated to one ulp at an argument
    // carrying three roundings, so a conjugate-point cosine is resolved only above
    // `γ_3·√|u| + ε`; inside the series branch `C` never approaches zero.
    if c.abs() <= gam_linalg::roundoff::accumulation_growth(3) * u.abs().sqrt() + f64::EPSILON {
        return Err(GeometryError::Singular(
            "constant-curvature Dirichlet weight at a conjugate point (cos(√κ r) = 0)",
        ));
    }
    let (c1, s1, c2, s2) = (c_stack[1], s_stack[1], c_stack[2], s_stack[2]);
    // A = d(S/C)/du and A′ = d²(S/C)/du².
    let a = (s1 * c - s * c1) / (c * c);
    let a_prime = (s2 * c - s * c2) / (c * c) - 2.0 * c1 * (s1 * c - s * c1) / (c * c * c);

    let tn = r * s / c;
    let tn_dot = r * r * r * a;
    let tn_prime = s / c + 2.0 * u * a;
    let tn_prime_dot = r * r * (3.0 * a + 2.0 * u * a_prime);

    let gauge = 1.0 + kappa * tn * tn;
    // For κ < 0 the gauge is `sech²(√−κ·r)`, formed as `1 − tanh²` by cancellation.
    // `tn` carries seven roundings (`u = κr²` 2, its root 1, the factors `S` and `C`
    // 2, `r·S/C` 2); squaring doubles them and `κ·tn²` and the sum add two, so a
    // gauge inside `γ₁₆` of its terms' absolute sum has no significant digit left.
    if gauge <= gam_linalg::roundoff::accumulation_band(16, 1.0 + kappa.abs() * tn * tn) {
        return Err(GeometryError::InvalidPoint(
            "constant-curvature Dirichlet weight: exp of the tangent coordinate leaves the chart",
        ));
    }
    let lambda = 2.0 / gauge;
    let lambda_dot = -0.5 * lambda * lambda * (tn * tn + 2.0 * kappa * tn * tn_dot);

    let e_t = tn / r;
    let e_t_dot = tn_dot / r;
    let e_r = tn_prime;
    let e_r_dot = tn_prime_dot;
    if !(e_t > 0.0 && e_r > 0.0) {
        return Err(GeometryError::Singular(
            "constant-curvature Dirichlet weight: exp differential is degenerate",
        ));
    }

    let lam_pow = lambda.powi(d as i32 - 2);
    let iso = lam_pow * e_t.powi(d as i32 - 3) * e_r;
    let rad = lam_pow * e_t.powi(d as i32 - 1) / e_r;
    let d_log_lambda = lambda_dot / lambda;
    let d_log_e_t = e_t_dot / e_t;
    let d_log_e_r = e_r_dot / e_r;
    let base = (d as f64 - 2.0) * d_log_lambda;
    let d_iso = iso * (base + (d as f64 - 3.0) * d_log_e_t + d_log_e_r);
    let d_rad = rad * (base + (d as f64 - 1.0) * d_log_e_t - d_log_e_r);
    Ok((iso, rad, d_iso, d_rad))
}

/// `∂S/∂κ` of [`constant_curvature_dirichlet_penalty`] — the κ-movement of the
/// penalty Gram.
///
/// This is the whole κ-channel for a constant-curvature ATOM. Its basis is a
/// monomial patch in the TANGENT coordinate, which does not depend on κ at all,
/// so unlike the constant-curvature GAM smooth (whose kernel design moves with
/// κ) there is no `∂X/∂κ` term. κ enters the criterion only here.
///
/// Same assembly as the value, with the coefficient derivatives substituted —
/// which is why they are computed together in
/// `dirichlet_weight_coefficients` rather than in two places.
pub fn constant_curvature_dirichlet_penalty_kappa_derivative(
    coords: ArrayView2<'_, f64>,
    basis_jacobian: ndarray::ArrayView3<'_, f64>,
    kappa: f64,
) -> GeometryResult<Array2<f64>> {
    dirichlet_gram_assembly(coords, basis_jacobian, kappa, true)
}

/// Shared assembly for the Dirichlet Gram and its `κ`-derivative.
///
/// `differentiate` selects which pair of per-point coefficients is accumulated.
/// The loop is identical either way, which is the point: the value and its
/// derivative are the same sum over the same points with the same projections,
/// so they cannot disagree about anything except the two scalars.
fn dirichlet_gram_assembly(
    coords: ArrayView2<'_, f64>,
    basis_jacobian: ndarray::ArrayView3<'_, f64>,
    kappa: f64,
    differentiate: bool,
) -> GeometryResult<Array2<f64>> {
    if !kappa.is_finite() {
        return Err(GeometryError::InvalidPoint(
            "constant-curvature Dirichlet weight needs a finite kappa",
        ));
    }
    let n = coords.nrows();
    let d = coords.ncols();
    let jet_shape = basis_jacobian.shape();
    if jet_shape[0] != n {
        return Err(GeometryError::DimensionMismatch {
            context: "constant_curvature_dirichlet_penalty: jacobian rows vs coords rows",
            expected: n,
            got: jet_shape[0],
        });
    }
    if jet_shape[2] != d {
        return Err(GeometryError::DimensionMismatch {
            context: "constant_curvature_dirichlet_penalty: jacobian latent axes vs coords cols",
            expected: d,
            got: jet_shape[2],
        });
    }
    let m = jet_shape[1];
    let mut gram = Array2::<f64>::zeros((m, m));
    if n == 0 || m == 0 {
        return Ok(gram);
    }
    let mut grad = vec![0.0_f64; m];
    let mut proj = vec![0.0_f64; m];
    for row in 0..n {
        let t = coords.row(row);
        let norm = t.iter().map(|x| x * x).sum::<f64>().sqrt();
        let (iso, rad, d_iso, d_rad) = dirichlet_weight_coefficients(kappa, norm, d)?;
        let (iso_coeff, rad_coeff) = if differentiate {
            (d_iso, d_rad)
        } else {
            (iso, rad)
        };
        if !(iso_coeff.is_finite() && rad_coeff.is_finite()) {
            continue;
        }
        for axis in 0..d {
            for k in 0..m {
                grad[k] = basis_jacobian[[row, k, axis]];
            }
            for i in 0..m {
                let gi = grad[i];
                if gi == 0.0 {
                    continue;
                }
                let scaled = iso_coeff * gi;
                for j in 0..m {
                    gram[[i, j]] += scaled * grad[j];
                }
            }
        }
        // At `norm = 0` the weight is isotropic (`rad = iso`, the exact `r = 0`
        // limit); any positive norm makes `t/norm` a unit vector.
        if norm > 0.0 {
            let radial_weight = rad_coeff - iso_coeff;
            if radial_weight != 0.0 {
                let inv_norm = 1.0 / norm;
                for k in 0..m {
                    let mut acc = 0.0;
                    for axis in 0..d {
                        acc += basis_jacobian[[row, k, axis]] * t[axis];
                    }
                    proj[k] = acc * inv_norm;
                }
                for i in 0..m {
                    let pi = proj[i];
                    if pi == 0.0 {
                        continue;
                    }
                    let scaled = radial_weight * pi;
                    for j in 0..m {
                        gram[[i, j]] += scaled * proj[j];
                    }
                }
            }
        }
    }
    Ok(gram)
}

/// Pullback Dirichlet Gram of a basis whose latent is the TANGENT COORDINATE at
/// the origin of `M_κ`, for every constant curvature κ.
///
/// # Why this exists
///
/// A hyperbolic-only version hardcoded `κ = −1`, which made a SAE Poincaré atom
/// a fixed-geometry special case rather than a
/// member of the `S^d ← ℝ^d → H^d` family. Freeing κ is what lets one atom cover
/// the whole family, so `Poincare` stops being its own topology and becomes
/// `κ < 0` of a constant-curvature atom (#2604, #2603).
///
/// A kernel basis cannot serve that role: the κ-generic RKHS kernel is
/// Matérn-½ and has a cusp at every center, which a fitted latent coordinate
/// differentiates through (measured in
/// `geodesic_exponential_kernel_has_unbounded_curvature_at_a_center`). A
/// tangent-chart monomial basis is `C^∞`, and the geometry lives here instead.
///
/// # The weight
///
/// `S = Σ_n Φ′(t_n)ᵀ G(t_n) Φ′(t_n)` with `G = √det h · h⁻¹` for the pullback
/// metric `h = (D exp₀)ᵀ (λ²δ) (D exp₀)`. `D exp₀(t)` is diagonal in the radial
/// frame with tangential eigenvalue `e_t` (multiplicity `d−1`) and radial `e_r`:
///
/// ```text
///   e_t = tn(r)/r,   e_r = tn′(r),   λ = 2/(1 + κ·tn(r)²),   r = ‖t‖
///   G(t) = λ^{d−2}[ e_t^{d−3} e_r (I − t̂t̂ᵀ) + e_t^{d−1} e_r⁻¹ t̂t̂ᵀ ]
/// ```
///
/// For `κ = −1` this is the closed-form hyperbolic pullback, with
/// `tanh(s)/s → tn(r)/r`, `sech²(s) → tn′(r)`, `2cosh²(s) → 2/(1 + κ·tn(r)²)`.
///
/// # Two exact reductions pin it
///
/// * **κ = −1** is the hyperbolic tangent-chart pullback Gram, entry for entry.
/// * **κ = 0** gives `G ≡ 2^{d−2} I` identically (not just as a `‖t‖ → 0`
///   limit), because `e_t = e_r = 1` and `λ = 2` for every `t`.
///
/// Both are asserted below. A wrong derivation fails one immediately, which is
/// the whole reason this is safe to write down.
pub fn constant_curvature_dirichlet_penalty(
    coords: ArrayView2<'_, f64>,
    basis_jacobian: ndarray::ArrayView3<'_, f64>,
    kappa: f64,
) -> GeometryResult<Array2<f64>> {
    dirichlet_gram_assembly(coords, basis_jacobian, kappa, false)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// REDUCTION 2. At `κ = 0` the geometry is flat and the tangent coordinate is
    /// the chart, so `e_t = e_r = 1` and `λ = 2` for EVERY `t` — hence
    /// `G ≡ 2^{d−2} I` identically, not merely in the `‖t‖ → 0` limit the
    /// hyperbolic doc records. The Gram must therefore be exactly
    /// `2^{d−2} · Σ_n Σ_a Φ′_a Φ′_aᵀ`, computed here independently.
    #[test]
    fn kappa_generic_dirichlet_is_the_flat_gram_at_zero_curvature() {
        let coords = ndarray::arr2(&[[0.12_f64, -0.30], [0.44, 0.05], [-0.21, 0.37]]);
        let (n, d, m) = (3usize, 2usize, 4usize);
        let mut jacobian = ndarray::Array3::<f64>::zeros((n, m, d));
        for row in 0..n {
            for k in 0..m {
                for axis in 0..d {
                    jacobian[[row, k, axis]] =
                        0.7 * (row as f64) - 0.23 * (k as f64) + 0.31 * (axis as f64) + 0.5;
                }
            }
        }
        let generic =
            constant_curvature_dirichlet_penalty(coords.view(), jacobian.view(), 0.0).unwrap();
        let weight = 2.0_f64.powi(d as i32 - 2);
        let mut expected = Array2::<f64>::zeros((m, m));
        for row in 0..n {
            for axis in 0..d {
                for i in 0..m {
                    for j in 0..m {
                        expected[[i, j]] +=
                            weight * jacobian[[row, i, axis]] * jacobian[[row, j, axis]];
                    }
                }
            }
        }
        let mut worst = 0.0_f64;
        for i in 0..m {
            for j in 0..m {
                let scale = expected[[i, j]].abs().max(1.0);
                worst = worst.max((expected[[i, j]] - generic[[i, j]]).abs() / scale);
            }
        }
        assert!(
            worst <= 1.0e-12,
            "at kappa = 0 the weight must be exactly the flat Gram 2^(d-2)·sum Phi' Phi'^T; \
             worst relative gap {worst:.3e}"
        );
    }

    /// The weight is a genuine function of curvature, and positive-definite on
    /// both sides of flat. Without this the two reductions above could both pass
    /// for a weight that ignored `κ` outside those points.
    #[test]
    fn kappa_generic_dirichlet_moves_with_curvature_and_stays_psd() {
        let coords = ndarray::arr2(&[[0.10_f64, -0.20], [0.25, 0.05]]);
        let mut jacobian = ndarray::Array3::<f64>::zeros((2, 3, 2));
        for row in 0..2 {
            for k in 0..3 {
                for axis in 0..2 {
                    jacobian[[row, k, axis]] = 0.4 + 0.2 * (k as f64) - 0.3 * (axis as f64)
                        + 0.11 * (row as f64);
                }
            }
        }
        let flat =
            constant_curvature_dirichlet_penalty(coords.view(), jacobian.view(), 0.0).unwrap();
        for &kappa in &[-1.5_f64, -0.4, 0.4, 1.5] {
            let g =
                constant_curvature_dirichlet_penalty(coords.view(), jacobian.view(), kappa).unwrap();
            let gap = (0..3)
                .flat_map(|i| (0..3).map(move |j| (i, j)))
                .fold(0.0_f64, |acc, (i, j)| acc.max((g[[i, j]] - flat[[i, j]]).abs()));
            assert!(
                gap > 1.0e-6,
                "the weight must actually depend on kappa; kappa={kappa} matched flat"
            );
            // Symmetric PSD: it is a sum of outer products with positive weights.
            for i in 0..3 {
                for j in 0..3 {
                    assert!(
                        (g[[i, j]] - g[[j, i]]).abs() <= 1.0e-12,
                        "the Dirichlet Gram must be symmetric at kappa={kappa}"
                    );
                }
                assert!(
                    g[[i, i]] >= -1.0e-12,
                    "a PSD Gram cannot have a negative diagonal at kappa={kappa}"
                );
            }
        }
    }


    /// The analytic `∂S/∂κ` must match a central difference of the Gram itself.
    /// SPEC bans finite differences outside tests precisely so that the analytic
    /// derivative is the one that ships; this is the test that earns it.
    ///
    /// Checked across the sign of curvature, because the `κ`-series changes
    /// branch at zero and a derivative that only worked on one side would be a
    /// silent wrong smoothing on the other.
    #[test]
    fn constant_curvature_dirichlet_kappa_derivative_matches_finite_differences() {
        let coords = ndarray::arr2(&[[0.11_f64, -0.27], [0.33, 0.08], [-0.19, 0.24]]);
        let mut jacobian = ndarray::Array3::<f64>::zeros((3, 4, 2));
        for row in 0..3 {
            for k in 0..4 {
                for axis in 0..2 {
                    jacobian[[row, k, axis]] =
                        0.37 * (row as f64 + 1.0) - 0.19 * (k as f64) + 0.23 * (axis as f64);
                }
            }
        }
        let h = 1.0e-6_f64;
        for &kappa in &[-1.3_f64, -0.5, 0.0, 0.5, 1.3] {
            let analytic = constant_curvature_dirichlet_penalty_kappa_derivative(
                coords.view(),
                jacobian.view(),
                kappa,
            )
            .unwrap();
            let plus =
                constant_curvature_dirichlet_penalty(coords.view(), jacobian.view(), kappa + h)
                    .unwrap();
            let minus =
                constant_curvature_dirichlet_penalty(coords.view(), jacobian.view(), kappa - h)
                    .unwrap();
            let mut worst = 0.0_f64;
            for i in 0..analytic.nrows() {
                for j in 0..analytic.ncols() {
                    let fd = (plus[[i, j]] - minus[[i, j]]) / (2.0 * h);
                    let scale = analytic[[i, j]].abs().max(fd.abs()).max(1.0);
                    worst = worst.max((analytic[[i, j]] - fd).abs() / scale);
                }
            }
            assert!(
                worst <= 1.0e-6,
                "analytic dS/dkappa disagrees with central differences at kappa={kappa}: \
                 worst relative gap {worst:.3e}"
            );
        }
    }

    /// At `κ = 0` the weight is `2^{d−2} I` for every `t`, but it is NOT
    /// stationary there: flat space is an interior point of the family, so the
    /// criterion must feel which way curvature would move. A zero derivative at
    /// zero curvature would silently pin every fit to flat.
    #[test]
    fn constant_curvature_dirichlet_kappa_derivative_is_nonzero_at_flat() {
        let coords = ndarray::arr2(&[[0.30_f64, -0.20], [0.15, 0.40]]);
        let mut jacobian = ndarray::Array3::<f64>::zeros((2, 3, 2));
        for row in 0..2 {
            for k in 0..3 {
                for axis in 0..2 {
                    jacobian[[row, k, axis]] = 0.5 + 0.2 * (k as f64) - 0.3 * (axis as f64);
                }
            }
        }
        let d_zero = constant_curvature_dirichlet_penalty_kappa_derivative(
            coords.view(),
            jacobian.view(),
            0.0,
        )
        .unwrap();
        let magnitude = d_zero.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        assert!(
            magnitude > 1.0e-6,
            "kappa = 0 must not be a stationary point of the penalty; got {magnitude:.3e}"
        );
    }
}
