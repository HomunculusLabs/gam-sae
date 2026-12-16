use super::*;

#[derive(Debug, Clone)]
pub(crate) struct SaeArrowVector {
    pub t: Array1<f64>,
    pub beta: Array1<f64>,
}

/// #2712 — the matrix-free sibling of
/// [`DeflatedArrowSolver::selected_inverse_row_blocks`]: row `i`'s own
/// `(H⁻¹)_tt` (`q×q`) and `(H⁻¹)_tβ` (`q×K`) blocks of the bordered arrow,
/// reconstructed from a shared reduced-Schur probe bundle `(z_l, S⁻¹ z_l)`
/// instead of a materialized `K×K` `S⁻¹`. Single source of truth for the three
/// from-probes selected-inverse channels
/// (`logdet_theta_adjoint_from_probes`, `ard_log_precision_hessian_trace_from_probes`,
/// `assignment_log_strength_hessian_trace_from_probes`), which previously each
/// carried their own copy of this reconstruction.
///
/// With `A_i = cache.undamped_factor(i)`, `B_i = H_tβ^(i)`, `G_i = A_i⁻¹ B_i`,
/// and the Rademacher probe identity `E[z zᵀ] = I` (EXACT at the full-basis
/// probe set `z_j = √k·e_j`):
///
/// ```text
///   (H⁻¹)_tt[i] = A_i⁻¹ + G_i S⁻¹ G_iᵀ ,  (G_i S⁻¹ G_iᵀ)[a,b] ≈ (1/m)Σ_l w_l[a] s_l[b]
///   (H⁻¹)_tβ[i] = −G_i S⁻¹             ,  (G_i S⁻¹)[a,c]      ≈ (1/m)Σ_l w_l[a] (S⁻¹z_l)[c]
/// ```
///
/// with `w_l = A_i⁻¹ B_i z_l` and `s_l = A_i⁻¹ B_i (S⁻¹ z_l)`. The `t–t` outer
/// product is symmetrized, which is a no-op at full-basis probes and removes the
/// asymmetry a finite Rademacher set would otherwise introduce into a block the
/// callers contract as symmetric. Its DIAGONAL is unchanged by the
/// symmetrization (`½(w[a]s[a] + s[a]w[a]) = w[a]s[a]`), so diagonal-only
/// consumers get bit-identical values.
///
/// # These blocks are the DEFLATED selected inverse (#2712)
///
/// `cache.undamped_factor(i)` is the Cholesky of the SPECTRALLY CONDITIONED
/// `Φ(H_tt^(i))` — the block that pinned `λ̃ = 1` on every direction recorded in
/// `cache.deflated_row_directions[i]` — not of the raw `H_tt^(i)`, and the
/// reduced Schur `S` behind the bundle is that same conditioned arrow's Schur
/// complement. So `A_i⁻¹ + G_i S⁻¹ G_iᵀ` is the DEFLATED per-row inverse block,
/// exactly the object [`DeflatedArrowSolver::selected_inverse_row_blocks`]
/// returns from the dense route and exactly the object the Daleckii–Krein
/// deflation correction `tr(inv_vv·(D − DΦ[D]))` must be contracted against.
///
/// The from-probes channels used to hard-refuse deflated rows on the stated
/// grounds that "the plain-`S⁻¹` bundle cannot reconstruct the DEFLATED block".
/// That was a misreading of which operand was missing: the block is
/// reconstructed here, and what the probe routes actually lacked was the
/// correction TERM, whose remaining operands (`cache.deflated_row_directions`,
/// `cache.deflation_row_spectra`, and the raw per-row derivative `D` each
/// channel already assembles locally) never involved `S⁻¹` at all.
///
/// `want_tbeta = false` skips the `q×K` `t–β` block — the only part of the
/// reconstruction that costs `O(q·K)` per row — for the trace channels that
/// contract the `t–t` block alone.
///
/// # Edge cases the deflated regime raises, and why they are handled
///
/// * **Stochastic probes (`m < k`).** The reconstruction is then a Hutchinson
///   ESTIMATE, but the Daleckii–Krein correction
///   `Σ_{a,b} W[a,b]·M[a,b]·(1 − F[a,b])`, `W = Uᵀ inv_vv U`, is LINEAR in
///   `inv_vv` — exactly like the `Σ inv_vv[b,a]·dh` contraction it corrects. An
///   unbiased block gives an unbiased correction, so deflation introduces no new
///   approximation class beyond the one the route already accepts.
/// * **Extreme magnitudes.** A KEPT near-null eigendirection makes `inv_vv`
///   legitimately enormous (measured `1.7e7` against a `6e-8` kept eigenvalue on
///   the #2712 fixture). Those entries do NOT amplify the correction: `1 − F` is
///   identically zero on kept×kept pairs, so the huge `W[a,a]` terms drop out and
///   only pairs touching a deflated index survive, each weighted by the
///   deflated direction's own unit stiffness.
/// * **Degenerate / near-degenerate raw eigenvalues.** Handled once, upstream, in
///   `row_deflation_frechet_coefficients`' `eigen_gap_threshold` branch, which
///   both routes call — this reconstruction never re-derives the branch.
/// * **Non-deflating solver paths.** `deflated_row_directions` is empty on the
///   streaming / cross-row-CG / device paths by construction, so the correction
///   is skipped there exactly as before.
pub(crate) fn row_selected_inverse_from_probes(
    cache: &ArrowFactorCache,
    row: usize,
    probes: &[Array1<f64>],
    sinv_probes: &[Array1<f64>],
    want_tbeta: bool,
    context: &str,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    let q = cache.row_dims[row];
    let k = cache.k;
    let factor = cache.undamped_factor(row);

    // A_i⁻¹ (q×q) via the row-local undamped Cholesky.
    let mut inv_vv = Array2::<f64>::zeros((q, q));
    let mut unit = Array1::<f64>::zeros(q);
    for j in 0..q {
        unit.fill(0.0);
        unit[j] = 1.0;
        let col = cholesky_solve_vector(factor, unit.view());
        for r in 0..q {
            inv_vv[[r, j]] = col[r];
        }
    }

    let border_cols = if want_tbeta { k } else { 0 };
    let mut inv_vbeta = Array2::<f64>::zeros((q, border_cols));
    let m = probes.len();
    // A borderless arrow (`k == 0`) is block diagonal: the row block inverse IS
    // `A_i⁻¹` and there is no bundle to fold.
    if k == 0 || m == 0 {
        return Ok((inv_vv, inv_vbeta));
    }
    let inv_m = 1.0 / m as f64;
    let mut b_tmp = Array1::<f64>::zeros(q);
    for l in 0..m {
        b_tmp.fill(0.0);
        if !cache.apply_htbeta_row(row, probes[l].view(), &mut b_tmp) {
            return Err(format!("{context}: H_tβ^({row}) probe apply failed"));
        }
        let w = cholesky_solve_vector(factor, b_tmp.view());
        b_tmp.fill(0.0);
        if !cache.apply_htbeta_row(row, sinv_probes[l].view(), &mut b_tmp) {
            return Err(format!("{context}: H_tβ^({row}) solve apply failed"));
        }
        let s = cholesky_solve_vector(factor, b_tmp.view());
        for a in 0..q {
            for b in 0..q {
                inv_vv[[a, b]] += 0.5 * inv_m * (w[a] * s[b] + s[a] * w[b]);
            }
        }
        if want_tbeta {
            for a in 0..q {
                inv_vbeta.row_mut(a).scaled_add(-inv_m * w[a], &sinv_probes[l]);
            }
        }
    }
    Ok((inv_vv, inv_vbeta))
}

#[cfg(test)]
mod selected_inverse_row_blocks_oracle_tests {
    //! #932 FRONT C oracle: the row-local Takahashi selected-inverse blocks
    //! ([`DeflatedArrowSolver::selected_inverse_row_blocks`] / [`beta_inv`])
    //! MUST reproduce the per-row full-system `solve` loop they replace, to
    //! ≤1e-9, on the plain bordered arrow. This is the gate the logdet /
    //! α-trace consumers rely on when they take the fast path.
    use crate::manifold::tests_dense_solver_oracles::DeflatedArrowSolver;
    use super::*;
    use gam_solve::arrow_schur::{
        ArrowFactorSlab, ArrowHtbetaCache, ArrowPcgDiagnostics, ArrowSolverMode,
        ArrowUndampedFactors,
    };
    use ndarray::array;
    use std::sync::Arc;

    /// A plain bordered-arrow cache with a NONZERO `H_tβ` coupling and a PD
    /// dense Schur factor, so the β-Schur back-substitution genuinely exercises
    /// the `G S⁻¹ Gᵀ` / `−G S⁻¹` terms (not just the block-diagonal `A⁻¹`). The
    /// stored factors are lower-Cholesky factors `L` (the represented block is
    /// `L Lᵀ`); the row-local identity holds for any PD `A`/`S` and any `B`.
    fn coupled_arrow_cache() -> ArrowFactorCache {
        let htt = ArrowFactorSlab::from_blocks(vec![
            array![[1.3_f64, 0.0], [0.4, 1.1]],
            array![[0.9_f64]],
        ]);
        let schur = array![[1.2_f64, 0.0], [0.25, 0.95]];
        ArrowFactorCache {
            htt_factors: htt,
            htt_factors_undamped: ArrowUndampedFactors::SameAsDamped,
            schur_factor: Some(schur),
            schur_factor_is_undamped: true,
            beta_schur_conditioning: None,
            joint_hessian_log_det: None,
            solver_mode: ArrowSolverMode::Direct,
            ridge_t: 0.0,
            ridge_beta: 0.0,
            htbeta: ArrowHtbetaCache::Dense {
                blocks: Arc::from(
                    vec![array![[0.5_f64, -0.2], [0.1, 0.4]], array![[0.3_f64, 0.7]]]
                        .into_boxed_slice(),
                ),
                estimated_bytes: 0,
            },
            d: 2,
            row_dims: Arc::from(vec![2usize, 1usize].into_boxed_slice()),
            row_offsets: Arc::from(vec![0usize, 2usize, 3usize].into_boxed_slice()),
            k: 2,
            manifold_mode_fingerprint: 0,
            row_hessian_fingerprint: 0,
            pcg_diagnostics: ArrowPcgDiagnostics::default(),
            gauge_deflated_directions: 0,
            deflated_row_directions: Arc::from(Vec::new()),
            deflation_row_spectra: Arc::from(Vec::new()),
            beta_gauge_quotient: None,
        }
    }

    /// #2900 — with gauges installed, `latent_inverse_diagonal` reads the latent
    /// diagonal of `(H + s·GGᵀ)⁻¹` in closed form. It must equal the per-coordinate
    /// `solve(e_idx)` route it replaced. The control requires the gauge correction to
    /// move the diagonal off the plain `H⁻¹` diagonal, so the closed form's correction
    /// term is exercised.
    #[test]
    fn woodbury_latent_diagonal_matches_per_coordinate_solves_2900() {
        let cache = coupled_arrow_cache();
        let total_t = cache.delta_t_len();
        let norm = 3.0_f64.sqrt().recip();
        let gauges = vec![
            array![1.0_f64, 1.0, 0.0, 1.0, 0.0].mapv(|v| v * norm),
            array![1.0_f64, -1.0, 1.0, 0.0, 0.0].mapv(|v| v * norm),
        ];
        let solver = DeflatedArrowSolver::from_orthonormal_gauges(&cache, gauges, 0.7)
            .expect("gauge Woodbury solver");
        assert!(!solver.plain_selected_inverse_available());
        let closed_form = solver.latent_inverse_diagonal().expect("closed-form diagonal");
        let plain = cache
            .latent_block_inverse_diagonal()
            .expect("plain selected-inverse diagonal");
        assert_eq!(closed_form.len(), total_t);
        let rhs_beta = Array1::<f64>::zeros(cache.k);
        let mut largest_correction = 0.0_f64;
        for idx in 0..total_t {
            let mut rhs_t = Array1::<f64>::zeros(total_t);
            rhs_t[idx] = 1.0;
            let solved = solver
                .solve(rhs_t.view(), rhs_beta.view())
                .expect("per-coordinate Woodbury solve");
            let expected = solved.t[idx];
            assert!(
                (closed_form[idx] - expected).abs() <= 1.0e-12 * expected.abs(),
                "coordinate {idx}: closed form {:.15e} vs per-coordinate solve {expected:.15e}",
                closed_form[idx]
            );
            largest_correction = largest_correction.max((expected - plain[idx]).abs() / expected.abs());
        }
        assert!(
            largest_correction > 1.0e-2,
            "the gauge stiffening must move the latent diagonal off the plain inverse; \
             largest relative correction {largest_correction:.3e}"
        );
    }

    #[test]
    fn row_local_blocks_match_per_row_solve() {
        let cache = coupled_arrow_cache();
        let solver = DeflatedArrowSolver::plain(&cache);
        assert!(
            solver.plain_selected_inverse_available(),
            "plain cache must take the fast selected-inverse path"
        );
        let total_t = cache.delta_t_len();
        let k = cache.k;

        // β-block `(H⁻¹)_ββ = S⁻¹`: beta_inv() vs the per-column unit-β solve.
        let beta_inv = solver.beta_inv().expect("beta_inv");
        let rhs_t_zero = Array1::<f64>::zeros(total_t);
        for col in 0..k {
            let mut rhs_beta = Array1::<f64>::zeros(k);
            rhs_beta[col] = 1.0;
            let solved = solver
                .solve(rhs_t_zero.view(), rhs_beta.view())
                .expect("β solve");
            for r in 0..k {
                assert!(
                    (beta_inv[[r, col]] - solved.beta[r]).abs() <= 1e-9,
                    "beta_inv[{r},{col}] {} != solve {}",
                    beta_inv[[r, col]],
                    solved.beta[r]
                );
            }
        }

        // Per-row `(H⁻¹)_tt` (q×q) and `(H⁻¹)_tβ` (q×K) blocks.
        let rhs_beta_zero = Array1::<f64>::zeros(k);
        for row in 0..cache.n_rows() {
            let q = cache.row_dims[row];
            let base = cache.row_offsets[row];
            let (inv_vv, inv_vbeta) = solver
                .selected_inverse_row_blocks(row, &beta_inv)
                .expect("row blocks");
            for col in 0..q {
                let mut rhs_t = Array1::<f64>::zeros(total_t);
                rhs_t[base + col] = 1.0;
                let solved = solver
                    .solve(rhs_t.view(), rhs_beta_zero.view())
                    .expect("t solve");
                for r in 0..q {
                    assert!(
                        (inv_vv[[r, col]] - solved.t[base + r]).abs() <= 1e-9,
                        "inv_vv[{r},{col}] {} != solve {}",
                        inv_vv[[r, col]],
                        solved.t[base + r]
                    );
                }
                for b in 0..k {
                    assert!(
                        (inv_vbeta[[col, b]] - solved.beta[b]).abs() <= 1e-9,
                        "inv_vbeta[{col},{b}] {} != solve {}",
                        inv_vbeta[[col, b]],
                        solved.beta[b]
                    );
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) fn flatten_arrow_parts(
    t: ArrayView1<'_, f64>,
    beta: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let mut out = Array1::<f64>::zeros(t.len() + beta.len());
    for i in 0..t.len() {
        out[i] = t[i];
    }
    for i in 0..beta.len() {
        out[t.len() + i] = beta[i];
    }
    out
}

pub(crate) fn apply_cached_arrow_hessian(
    cache: &ArrowFactorCache,
    v_t: ArrayView1<'_, f64>,
    v_beta: ArrayView1<'_, f64>,
) -> Result<SaeArrowVector, String> {
    let total_t = cache.delta_t_len();
    if v_t.len() != total_t || v_beta.len() != cache.k {
        return Err(format!(
            "apply_cached_arrow_hessian: vector shapes (t={}, beta={}) != cache shapes \
             (t={total_t}, beta={})",
            v_t.len(),
            v_beta.len(),
            cache.k
        ));
    }

    let mut out_t = Array1::<f64>::zeros(total_t);
    let mut out_beta = Array1::<f64>::zeros(cache.k);
    for row in 0..cache.n_rows() {
        let di = cache.row_dims[row];
        let base = cache.row_offsets[row];
        let row_v = v_t.slice(s![base..base + di]);
        let factor = cache.undamped_factor(row);
        let av = cholesky_factor_apply(factor, row_v);
        for j in 0..di {
            out_t[base + j] += av[j];
        }
        if cache.k > 0 {
            let mut b_vbeta = Array1::<f64>::zeros(di);
            if !cache.apply_htbeta_row(row, v_beta, &mut b_vbeta) {
                return Err(format!(
                    "apply_cached_arrow_hessian: H_tβ^({row}) apply failed"
                ));
            }
            for j in 0..di {
                out_t[base + j] += b_vbeta[j];
            }
            if !cache.apply_htbeta_row_transpose(row, row_v, &mut out_beta, None) {
                return Err(format!(
                    "apply_cached_arrow_hessian: H_βt^({row}) apply failed"
                ));
            }
        }
    }

    if cache.k > 0 {
        let Some(schur_factor) = cache.schur_factor.as_ref() else {
            return Err(
                "apply_cached_arrow_hessian: dense Schur factor is required for gauge probing"
                    .to_string(),
            );
        };
        if !cache.schur_factor_is_undamped {
            return Err(
                "apply_cached_arrow_hessian: Schur factor was not built from the undamped evidence row factors"
                    .to_string(),
            );
        }
        let schur_v = cholesky_factor_apply(schur_factor.view(), v_beta);
        for i in 0..cache.k {
            out_beta[i] += schur_v[i];
        }
        for row in 0..cache.n_rows() {
            let di = cache.row_dims[row];
            let mut b_vbeta = Array1::<f64>::zeros(di);
            if !cache.apply_htbeta_row(row, v_beta, &mut b_vbeta) {
                return Err(format!(
                    "apply_cached_arrow_hessian: H_tβ^({row}) Schur correction apply failed"
                ));
            }
            let a_inv_b_vbeta = cholesky_solve_vector(cache.undamped_factor(row), b_vbeta.view());
            if !cache.apply_htbeta_row_transpose(row, a_inv_b_vbeta.view(), &mut out_beta, None) {
                return Err(format!(
                    "apply_cached_arrow_hessian: H_βt^({row}) Schur correction apply failed"
                ));
            }
        }
    }

    Ok(SaeArrowVector {
        t: out_t,
        beta: out_beta,
    })
}

/// `‖Φ‖_F` of the operator [`apply_cached_arrow_hessian`] applies, read off its entries
/// (#2267), with the border optionally pulled back by `lift`: `diag(I, liftᵀ)·Φ·diag(I, lift)`.
///
/// ```text
///   Φ = [ T    C    ]     T = ⊕ᵢ LᵢLᵢᵀ,   Φ_ββ = L_S L_Sᵀ + Σᵢ GᵢᵀGᵢ,   Gᵢ = Lᵢ⁻¹Cᵢ
///       [ Cᵀ   Φ_ββ ]
///   ‖Φ‖_F² = Σᵢ ‖LᵢLᵢᵀ‖_F² + 2 Σᵢ ‖Cᵢ‖_F² + ‖Φ_ββ‖_F²
/// ```
///
/// `T` is block diagonal, the cross block `Cᵢ = H_tβ^(i)` sits on both sides of the diagonal,
/// and `Φ_ββ` is the reduced Schur complement plus the restoration `Σᵢ H_βt^(i) Tᵢ⁻¹ H_tβ^(i)`
/// the apply adds back. A lift replaces `Cᵢ` by `Cᵢ·lift` and `Φ_ββ` by `liftᵀ·Φ_ββ·lift`. The
/// cross block is read through the transpose accessor the apply uses, so both name one
/// operator. This costs `O(n·q·k² + k³)`; the `dim` unit applies it replaces cost
/// `O(dim·(n·q·k + k²))`.
pub(crate) fn cached_arrow_hessian_frobenius(
    cache: &ArrowFactorCache,
    lift: Option<&Array2<f64>>,
) -> Result<f64, String> {
    let k = cache.k;
    if let Some(lift) = lift {
        if lift.nrows() != k {
            return Err(format!(
                "cached_arrow_hessian_frobenius: lift has {} rows for a border of {k}",
                lift.nrows()
            ));
        }
    }
    let mut norm_sq = 0.0_f64;
    let mut restoration = Array2::<f64>::zeros((k, k));
    for row in 0..cache.n_rows() {
        let q = cache.row_dims[row];
        let factor = cache.undamped_factor(row);
        // `LLᵀ` from the lower triangle; each strict off-diagonal entry occurs twice.
        for i in 0..q {
            for j in 0..=i {
                let mut entry = 0.0_f64;
                for m in 0..=j {
                    entry += factor[[i, m]] * factor[[j, m]];
                }
                norm_sq += if i == j { entry * entry } else { 2.0 * entry * entry };
            }
        }
        if k == 0 {
            continue;
        }
        // `Cᵢ` row by row: row `c` of `H_tβ^(i)` is `H_βt^(i)·e_c`.
        let mut cross = Array2::<f64>::zeros((q, k));
        let mut unit = Array1::<f64>::zeros(q);
        for c in 0..q {
            unit[c] = 1.0;
            let mut read = Array1::<f64>::zeros(k);
            if !cache.apply_htbeta_row_transpose(row, unit.view(), &mut read, None) {
                return Err(format!(
                    "cached_arrow_hessian_frobenius: H_βt^({row}) apply failed"
                ));
            }
            cross.row_mut(c).assign(&read);
            unit[c] = 0.0;
        }
        norm_sq += 2.0
            * match lift {
                None => cross.iter().map(|value| value * value).sum::<f64>(),
                Some(lift) => cross.dot(lift).iter().map(|value| value * value).sum::<f64>(),
            };
        let mut whitened = Array2::<f64>::zeros((q, k));
        for a in 0..k {
            whitened.column_mut(a).assign(
                &gam_linalg::triangular::forward_substitution_lower_vector(factor, cross.column(a)),
            );
        }
        ndarray::linalg::general_mat_mul(1.0, &whitened.t(), &whitened, 1.0, &mut restoration);
    }
    if k == 0 {
        return Ok(norm_sq.sqrt());
    }
    let Some(schur_factor) = cache.schur_factor.as_ref() else {
        return Err(
            "cached_arrow_hessian_frobenius: dense Schur factor is required".to_string(),
        );
    };
    if !cache.schur_factor_is_undamped {
        return Err(
            "cached_arrow_hessian_frobenius: Schur factor was not built from the undamped evidence \
             row factors"
                .to_string(),
        );
    }
    let mut border = restoration;
    for a in 0..k {
        for b in 0..=a {
            let mut entry = 0.0_f64;
            for m in 0..=b {
                entry += schur_factor[[a, m]] * schur_factor[[b, m]];
            }
            border[[a, b]] += entry;
            if a != b {
                border[[b, a]] += entry;
            }
        }
    }
    norm_sq += match lift {
        None => border.iter().map(|value| value * value).sum::<f64>(),
        Some(lift) => lift
            .t()
            .dot(&border)
            .dot(lift)
            .iter()
            .map(|value| value * value)
            .sum::<f64>(),
    };
    Ok(norm_sq.sqrt())
}

/// Apply the RAW majorizer represented by an evidence cache.
///
/// [`apply_cached_arrow_hessian`] deliberately applies the operator installed in
/// the cache.  On a spectrally-conditioned row that is `Phi(B_raw)`, because the
/// undamped factor contains the unit pins / positive floor needed by the evidence
/// solve.  The exact observed information, however, is the objective Hessian
/// `A_raw = B_raw + delta_C`; adding `delta_C` to `Phi(B_raw)` changes the
/// statistical operator and makes the result depend on whether the dense or arrow
/// route was selected (#2515).
///
/// `RowDeflationSpectrum` retains the complete raw and conditioned eigenspectrum,
/// so the raw row action is recovered exactly by adding
/// `U diag(lambda_raw - lambda_conditioned) U^T v`.  Gauge-only pins have no raw
/// spectrum and remain pinned: they are structural quotient directions, not a
/// numerical conditioning of the objective.  The border block reconstructed by
/// [`apply_cached_arrow_hessian`] is already the raw shared block: its Schur term
/// and the `H_bt Phi(B_tt)^-1 H_tb` restoration use the same conditioned row
/// factor and cancel algebraically.  Only the row-local `t` result therefore needs
/// correction.
pub(crate) fn apply_raw_cached_arrow_hessian(
    cache: &ArrowFactorCache,
    v_t: ArrayView1<'_, f64>,
    v_beta: ArrayView1<'_, f64>,
) -> Result<SaeArrowVector, String> {
    let mut out = apply_cached_arrow_hessian(cache, v_t, v_beta)?;
    add_raw_row_deflation_correction(cache, v_t, out.t.view_mut(), "apply_raw_cached_arrow_hessian")?;
    Ok(out)
}

/// The `Phi(B_raw) -> B_raw` row-local correction, on its own.
///
/// `out_t += Σ_rows U diag(lambda_raw - lambda_conditioned) U^T v_row`, i.e. the
/// second half of [`apply_raw_cached_arrow_hessian`]. Gauge-only pins carry no
/// raw spectrum and are skipped: they are structural quotient directions, not a
/// numerical conditioning of the objective.
///
/// #2828 item 2 — this is a free function because it has TWO callers that used
/// to disagree. `apply_raw_cached_arrow_hessian` needs `cache.schur_factor`, a
/// dense `K x K` Cholesky the wide-border path never builds, so the matrix-free
/// exact-stationarity solve reaches its `B` through
/// `matrix_free_arrow_operator_apply` instead — which applies the CONDITIONED row
/// factor and so was building `Phi(B_raw) + delta_C`, the operator this file's
/// own doc names as the mistake. The border half of both applies is already raw
/// (its Schur term and the `H_bt Phi(B_tt)^-1 H_tb` restoration share one
/// conditioned factor and cancel algebraically), so applying this to the `t`
/// block is the whole of the difference.
pub(crate) fn add_raw_row_deflation_correction(
    cache: &ArrowFactorCache,
    v_t: ArrayView1<'_, f64>,
    mut out_t: ndarray::ArrayViewMut1<'_, f64>,
    context: &str,
) -> Result<(), String> {
    let total_t = cache.delta_t_len();
    if v_t.len() != total_t || out_t.len() != total_t {
        return Err(format!(
            "{context}: raw-deflation correction shapes (v={}, out={}) != cache t dimension \
             {total_t}",
            v_t.len(),
            out_t.len(),
        ));
    }
    for row in 0..cache.n_rows() {
        let Some(spectrum) = cache
            .deflation_row_spectra
            .get(row)
            .and_then(Option::as_ref)
        else {
            continue;
        };
        let q = cache.row_dims[row];
        if spectrum.evecs.dim() != (q, q)
            || spectrum.raw_evals.len() != q
            || spectrum.cond_evals.len() != q
        {
            return Err(format!(
                "{context}: row {row} has dimension {q}, but its \
                 spectral carrier is {:?} with {} raw and {} conditioned eigenvalues",
                spectrum.evecs.dim(),
                spectrum.raw_evals.len(),
                spectrum.cond_evals.len(),
            ));
        }
        let base = cache.row_offsets[row];
        let row_v = v_t.slice(s![base..base + q]);
        let coefficients = spectrum.evecs.t().dot(&row_v);
        let correction_coefficients = Array1::from_iter(
            (0..q).map(|axis| {
                (spectrum.raw_evals[axis] - spectrum.cond_evals[axis])
                    * coefficients[axis]
            }),
        );
        let correction = spectrum.evecs.dot(&correction_coefficients);
        out_t
            .slice_mut(s![base..base + q])
            .scaled_add(1.0, &correction);
    }
    Ok(())
}

pub(crate) fn cholesky_factor_apply(
    factor: ArrayView2<'_, f64>,
    vector: ArrayView1<'_, f64>,
) -> Array1<f64> {
    let n = factor.nrows();
    // `factor` is a lower-triangular Cholesky factor `L` stored row-major; the
    // represented action is `out = L (Lᵀ v)`.
    //
    // Phase 1 — `lt_v = Lᵀ v`. The natural inner-product form reads
    // `factor[[col, row]]` down a COLUMN (stride `n`), which thrashes cache for
    // the K×K Schur factor (K up to 32 000). Instead iterate over ROWS `j` of
    // `L` — contiguous in memory — and scatter `L[j, 0..=j]·v[j]` into `lt_v`,
    // touching each `L` row once in row-major order (summation order preserved
    // ⇒ bit-identical).
    let mut lt_v = Array1::<f64>::zeros(n);
    for j in 0..n {
        let vj = vector[j];
        if vj == 0.0 {
            continue;
        }
        for (i, &lji) in factor.row(j).iter().enumerate().take(j + 1) {
            lt_v[i] += lji * vj;
        }
    }
    // Phase 2 — `out = L lt_v`. Already contiguous row-major (`L[row, 0..=row]`).
    let mut out = Array1::<f64>::zeros(n);
    for row in 0..n {
        let mut acc = 0.0_f64;
        for (col, &lrc) in factor.row(row).iter().enumerate().take(row + 1) {
            acc += lrc * lt_v[col];
        }
        out[row] = acc;
    }
    out
}

/// The local coordinates a row jet differentiates against.
///
/// #2330 — OPEN QUESTION, recorded here because the measurement is unambiguous even
/// though the attribution is not. The ordered Beta--Bernoulli concentration `α` is a free
/// parameter whenever `learnable_alpha` is set and no override pins it (see
/// `SaeAssignment::effective_alpha_is_learnable`), and it has no variant here. Note
/// that `α` varies with `ρ`, so its absence from this INNER-`θ` basis may well be
/// deliberate — the open question is whether the θ-adjoint under a learnable `α` is
/// then being assembled against a gate the basis cannot see vary.
/// Every derivative assembly keyed on this enum skips `α` — the `dz` / `d2z`
/// loops in `construction_row_jet_logdet_channels.rs` open with
/// `let SaeLocalRowVar::Logit { .. } = *var else { continue; }`, and the border-channel
/// match falls through to `_ => 0.0`. The result is not an inaccurate `∂/∂α`; it is an
/// identically zero one, in a direction the outer optimizer is free to move.
///
/// Measured: with `learnable_alpha`, `fd = -1.428192e0` against `analytic = 5.500943e-3`,
/// relative error FROZEN at `5.904e-1` across a 10x reduction in `h` (a missing term, not
/// a precision limit), while the coordinate channel in the same dump converges
/// quadratically. The same fixture WITHOUT the learnable concentration passes.
///
/// Adding a variant is the real repair, but this enum is indexed positionally by several
/// assemblies (`vars.iter().enumerate()`), so widening it requires auditing each consumer.
#[derive(Debug, Clone, Copy)]
pub(crate) enum SaeLocalRowVar {
    Logit { atom: usize },
    Coord { atom: usize, axis: usize },
}

#[derive(Debug, Clone)]
pub(crate) struct SaeBorderChannel {
    pub(crate) atom: usize,
    pub(crate) basis_col: usize,
    pub(crate) index: usize,
    pub(crate) output: Vec<f64>,
}

#[derive(Debug, Clone)]
pub(crate) struct SaeRowJets {
    pub(crate) vars: Vec<SaeLocalRowVar>,
    pub(crate) channels: crate::row_jet_program::SaeScheduledRowJets,
}

impl SaeRowJets {
    #[inline]
    pub(crate) fn first(&self, primary: usize) -> &[f64] {
        self.channels.first(primary)
    }

    #[inline]
    pub(crate) fn second(&self, a: usize, b: usize) -> &[f64] {
        self.channels.second(a, b)
    }

    #[inline]
    pub(crate) fn beta(&self, border: usize) -> &[f64] {
        self.channels.beta(border)
    }

    #[inline]
    pub(crate) fn beta_deriv(&self, primary: usize, border: usize) -> &[f64] {
        self.channels.beta_deriv(primary, border)
    }

    #[inline]
    pub(crate) fn beta_l_deriv(&self, primary: usize, border: usize) -> &[f64] {
        self.channels.beta_l_deriv(primary, border)
    }
}

pub(crate) fn sae_dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

/// Euclidean inner product `⟨a, b⟩` over the concatenated `(t, β)` blocks of two
/// arrow vectors.
pub(crate) fn sae_inner(a: &SaeArrowVector, b: &SaeArrowVector) -> f64 {
    sae_dot(a.t.as_slice().unwrap_or(&[]), b.t.as_slice().unwrap_or(&[]))
        + sae_dot(
            a.beta.as_slice().unwrap_or(&[]),
            b.beta.as_slice().unwrap_or(&[]),
        )
}

/// Euclidean norm `‖a‖` over the concatenated `(t, β)` blocks of an arrow vector.
#[cfg(test)]
pub(crate) fn sae_norm(a: &SaeArrowVector) -> f64 {
    sae_inner(a, a).max(0.0).sqrt()
}
