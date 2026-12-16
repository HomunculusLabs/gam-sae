//! # Automatic dictionary-size (`K`) selection from the EV-vs-`K` frontier (#1026).
//!
//! The manifold-SAE fit takes a dictionary size `K` (the atom count). Today `K`
//! is user-specified; this module turns the **EV-vs-`K` frontier** measured by
//! the OLMo research battery (`tests/sae/olmo_research_battery.py`, the #1026
//! data) into a principled automatic choice.
//!
//! ## Why a knee/MDL criterion (and not REML) here
//!
//! `K` is a **discrete structure** choice — like the topology race in
//! [`gam_solve::structure_search`] picks between manifold topologies, not a
//! continuous smoothing parameter. The REML-always / no-GCV-BIC policy governs
//! *fitting* (the continuous `ρ`/`λ` smoothing tier); discrete structure
//! selection legitimately uses a knee/penalized-fit criterion. So the dictionary
//! size is selected by either:
//!
//! * an **elbow / kneedle** criterion — pick the `K` at the saturation knee of
//!   the explained-variance curve, where the marginal EV gain per added atom
//!   first drops below a principled fraction of the early (steep-regime) slope,
//!   or equivalently the point of maximum curvature of the normalized curve. It
//!   is declared and reported as a curve-shape heuristic over the sampled
//!   frontier, and claims no code length; or
//! * the **measured MDL stop** — the first `K` whose marginal EV gain per atom
//!   no longer pays that atom's measured storage. Every quantity in the rule is
//!   read off the fit, so the stop is a property of the model and the data, not
//!   of which sizes happened to be swept.
//!
//! ## Why there is no `EV(K) − γ·(K / K_max)` rule (#4556)
//!
//! There used to be a third mode that maximized `EV(K) − γ · (K / K_max)` and
//! called itself description length. Its size charge was divided by `K_max`,
//! the LARGEST CANDIDATE EVALUATED, so the charge a model paid depended on the
//! company it was swept against: with `γ = 0.1`, `K = 10` at `EV = 0.80` beats
//! `K = 20` at `EV = 0.84` while the sweep stops at 20 (0.750 vs 0.740), and
//! loses to it once a dominated `K = 1000` is also evaluated (0.799 vs 0.838).
//! A description length is a property of the model and the message, so no term
//! in it may be a function of the candidate set; a rule that moves when a
//! dominated candidate is added is a candidate-set heuristic wearing the name.
//! The charge is not re-derived here: [`KSelectionMode::MeasuredMdl`] already
//! prices an atom at its MEASURED storage `d_eff,atom · ln n_eff` nats, which
//! is candidate-set free, and that rule replaces it.
//!
//! ## The manifold-vs-linear advantage
//!
//! The frontier carries *two* curves: the manifold-SAE EV-vs-`K` and a
//! linear-SAE baseline EV-vs-`K`. [`ManifoldVsLinearAdvantage`] quantifies the
//! parameter-efficiency win: manifold reaches a target EV at `K_m` atoms vs
//! linear at `K_l`, and the compression factor is the DECODER-PARAMETER ratio
//! `K_l·p_l / K_m·p_m > 1`, NOT the atom ratio `K_l / K_m`. A manifold atom
//! stores more scalars than a linear atom (a `d`-chart with an `M`-wide basis
//! over `p` channels costs `M·p`, a linear atom `p`), so counting atoms would
//! over-credit the manifold; the parameter ratio is the honest win.
//!
//! ## Degenerate curves
//!
//! Real frontiers are not always knee-shaped. The selector classifies the
//! curve and reports the verdict through [`KSelectionFlag`] so callers can act
//! on it rather than silently trusting a spurious knee:
//!
//! * **`Knee`** — a clear saturation knee was found.
//! * **`NoKnee`** — the curve keeps climbing (still steep at `K_max`): the
//!   selector returns the largest `K`, flagged, because more atoms would still
//!   help.
//! * **`Linear`** — EV grows ~linearly in `K` with no curvature: no knee
//!   exists; the largest `K` is returned, flagged.
//! * **`Flat`** — EV is already saturated at the smallest `K`: the smallest
//!   `K` is returned, flagged.

use ndarray::ArrayView2;

/// Explained variance (R²) of `fitted` against `x`, total-SS normalized and
/// column-mean centered. Shared definition with the linear-dictionary lane so
/// the manifold and linear EV-vs-`K` curves are on the same scale.
pub fn explained_variance(x: ArrayView2<'_, f64>, fitted: ArrayView2<'_, f64>) -> f64 {
    assert_eq!(
        x.dim(),
        fitted.dim(),
        "explained_variance: x {:?} != fitted {:?}",
        x.dim(),
        fitted.dim()
    );
    let n = x.nrows();
    if n == 0 || x.ncols() == 0 {
        return 0.0;
    }
    let mut rss = 0.0;
    for row in 0..n {
        for col in 0..x.ncols() {
            let r = x[[row, col]] - fitted[[row, col]];
            rss += r * r;
        }
    }
    let means = x
        .mean_axis(ndarray::Axis(0))
        .expect("non-empty input has means");
    let mut tss = 0.0;
    let mut energy = 0.0;
    for row in 0..n {
        for col in 0..x.ncols() {
            let value = x[[row, col]];
            let c = value - means[col];
            tss += c * c;
            energy += value * value;
        }
    }
    explained_variance_within_band(rss, tss, centered_tss_rounding_band(n, energy))
}

/// Rounding residue of a column-centered total sum of squares over `rows` rows
/// with uncentered energy `Σx²`. A column mean is resolved to `γ_{rows+1}·max|x|`,
/// so constant columns leave squared deviations summing to at most
/// `γ_{rows+1}²·Σx²`: a total sum of squares inside it carries no variance.
pub(crate) fn centered_tss_rounding_band(rows: usize, energy: f64) -> f64 {
    gam_linalg::roundoff::accumulation_growth(rows + 1).powi(2) * energy
}

/// `1 − RSS/TSS` of the dictionary lanes, with `band` the rounding residue of the
/// TSS computation. Data whose TSS sits inside it carry no variance to explain: a
/// reconstruction inside the same band reproduces them (EV 1), any other
/// reconstruction explains nothing (EV 0).
pub(crate) fn explained_variance_within_band(rss: f64, tss: f64, band: f64) -> f64 {
    if tss <= band {
        if rss <= band { 1.0 } else { 0.0 }
    } else {
        1.0 - rss / tss
    }
}

#[cfg(test)]
mod k_selection_tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn explained_variance_matches_perfect_and_mean_baselines() {
        let x = array![[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]];
        // Perfect reconstruction => EV 1.
        let ev_perfect = explained_variance(x.view(), x.view());
        assert!((ev_perfect - 1.0).abs() < 1e-12);
        // Mean-only reconstruction => EV 0.
        let means = x.mean_axis(ndarray::Axis(0)).expect("means");
        let mean_fit = array![
            [means[0], means[1]],
            [means[0], means[1]],
            [means[0], means[1]]
        ];
        let ev_mean = explained_variance(x.view(), mean_fit.view());
        assert!(
            ev_mean.abs() < 1e-12,
            "mean baseline EV should be 0, got {ev_mean}"
        );
    }

}
