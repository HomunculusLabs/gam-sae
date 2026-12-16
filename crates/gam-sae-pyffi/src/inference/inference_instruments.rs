//! Python boundary for the landed inference instruments that previously had no
//! user-facing caller: the anytime-valid structure-discovery e-process / e-BH
//! certificate (issue #984) and the Lawley likelihood-ratio Bartlett correction
//! (issue #939).
//!
//! Design discipline:
//! * **#984 is safe-by-construction.** The predictability contract that makes
//!   the e-process a supermartingale under H0 (the alternative dictionary must
//!   be fit on data strictly *before* the shard whose null sup is being
//!   evaluated) is enforced by the *shape* of [`PyAtomBirthGate::absorb_shard`]:
//!   the gate only ever consumes the two pre-computed per-shard log-likelihoods
//!   `(alternative_prefit, null_sup)` — it can never see, and so can never
//!   peek at, the current shard's refit. The class never refits anything; the
//!   caller hands in the previous dictionary's likelihood and the gate folds it
//!   in. This is the explicit research instrument the SAE structure search and
//!   any user-level atom-existence test route through.
//! * **#939 is an explicit LR instrument, not an auto-magic Wald rewrite.** The
//!   Lawley factor `c = E[W]/d` corrects the *likelihood-ratio* statistic; the
//!   summary-table smooth term test reports a *Wald* χ², a different statistic.
//!   Silently dividing a Wald statistic by an LR Bartlett factor would be
//!   unprincipled, so the correction is exposed as a clean explicit call that
//!   takes the tested block's design, family/η, optional penalty, reference
//!   d.f., and the observed LR statistic, and returns the factor plus the
//!   corrected statistic and p-value. (See #939 follow-up issue for why the
//!   summary path cannot auto-apply it without a per-term LR refit.)

use ndarray::{Array1, Array2, ArrayView2};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use gam::inference::structure_evidence::{
    AtomBirthGate, CandidateProbe, ClaimKind, GateVerdict, ProbePlan, StructureCertificate,
    e_benjamini_hochberg, e_bh_claim_verdicts,
    expected_resolution_budget as core_expected_resolution_budget,
    log_e_from_p_calibrator, plan_probe_for_contested_claim as core_plan_probe_for_contested_claim,
    select_probe_by_expected_evidence as core_select_probe_by_expected_evidence,
    split_likelihood_log_e_value,
};
use gam_sae::inference::atom_shape_race::{
    AtomShapeRaceVerdict, matched_control_verdicts, run_atom_shape_race,
    shape_reconstruction_rank_edge, validate_control_mean_l0,
};

use crate::py_value_error;

// ───────────────────────────────────────────────────────────────────────────
// #984 — anytime-valid structure discovery
// ───────────────────────────────────────────────────────────────────────────

/// An anytime-valid atom-birth gate (issue #984): a universal-inference
/// (split-likelihood-ratio) e-process deciding "does atom K+1 exist?" in the
/// boundary/Davies regime where the χ² gate is broken. Resumable across corpus
/// shards and immune to optional stopping (Ville's inequality).
///
/// Predictability is enforced by construction: [`absorb_shard`] takes only the
/// two pre-computed per-shard log-likelihoods, so the gate never has the
/// opportunity to peek at the current shard's refit. The caller's contract is
/// that `alternative_prefit_loglik` is the (K+1)-atom dictionary fit on shards
/// **before** this one, evaluated on this shard, and `null_sup_loglik` is the
/// honest K-atom null refit on this shard.
#[pyclass(name = "AtomBirthGate", module = "gam_sae._rust")]
pub(crate) struct PyAtomBirthGate {
    gate: AtomBirthGate,
}

#[pymethods]
impl PyAtomBirthGate {
    /// Open a gate at significance level `alpha` (in `(0, 1)`); the level is
    /// fixed at construction so the verdict can never be α-shopped after seeing
    /// the evidence.
    #[new]
    fn new(alpha: f64) -> PyResult<Self> {
        let gate = AtomBirthGate::new(alpha).map_err(py_value_error)?;
        Ok(Self { gate })
    }

    /// The level the certificate is claimed at.
    #[getter]
    fn alpha(&self) -> f64 {
        self.gate.alpha()
    }

    /// Absorb one shard's split-likelihood ratio. `alternative_prefit_loglik`
    /// is the eval-fold log-likelihood of this shard under the alternative
    /// dictionary fit on PRIOR shards only; `null_sup_loglik` is the honest
    /// constrained null sup (the K-atom refit) on this shard. The per-shard
    /// log e-value `alternative_prefit_loglik − null_sup_loglik` is folded into
    /// the running e-process.
    fn absorb_shard(&mut self, alternative_prefit_loglik: f64, null_sup_loglik: f64) {
        self.gate
            .absorb_shard(alternative_prefit_loglik, null_sup_loglik);
    }

    /// `True` once the running supremum of the e-process has crossed `1/alpha`
    /// — the atom is proven to exist with type-I error ≤ α, permanently (the
    /// crossing is irreversible under Ville).
    fn certified(&self) -> bool {
        matches!(self.gate.verdict(), GateVerdict::Certified { .. })
    }

    /// The realized time-to-certification: the shard count at which the running
    /// supremum first crossed `1/alpha`, or `None` if it never has. This is the
    /// first-passage time the design budget predicts; it is recorded SEPARATELY
    /// from the absorbed-shard count, which keeps growing past the crossing
    /// (absorption does not stop, so the dictionary-level e-BH certificate can
    /// clear its higher multiplicity bar).
    #[getter]
    fn certified_at_step(&self) -> Option<usize> {
        self.gate.certified_at_step()
    }

    /// The current verdict: `{"verdict": "certified"|"contested", "log_e",
    /// "e_value", "alpha"}`. A contested gate has not *disproven* the atom —
    /// it has failed to prove it; its `log_e` is the value the dictionary-level
    /// e-BH certificate consumes.
    fn verdict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        let (label, log_e) = match self.gate.verdict() {
            GateVerdict::Certified { log_e } => ("certified", log_e),
            GateVerdict::Contested { log_e } => ("contested", log_e),
        };
        out.set_item("verdict", label)?;
        out.set_item("log_e", log_e)?;
        out.set_item("e_value", log_e.exp())?;
        out.set_item("alpha", self.gate.alpha())?;
        Ok(out)
    }

    /// The current log e-value — hand this (one per claimed atom) to
    /// [`e_bh_dictionary_certificate`] for the FDR-controlled dictionary list.
    fn log_e_value(&self) -> f64 {
        match self.gate.verdict() {
            GateVerdict::Certified { log_e } | GateVerdict::Contested { log_e } => log_e,
        }
    }
}

/// One universal-inference (split-likelihood-ratio) log e-value:
/// `log E = ℓ_alt(D₀) − sup_{H0} ℓ(D₀)`, finite-sample valid with NO regularity
/// conditions (issue #984). `log_lik_alternative_on_eval` is the eval-fold
/// log-likelihood under the alternative fit on the estimation fold;
/// `log_lik_null_sup_on_eval` is the supremum of the eval-fold log-likelihood
/// over the null model class. `E_{H0}[exp(log E)] ≤ 1` exactly.
#[pyfunction]
pub(crate) fn split_likelihood_log_e(
    log_lik_alternative_on_eval: f64,
    log_lik_null_sup_on_eval: f64,
) -> PyResult<f64> {
    split_likelihood_log_e_value(log_lik_alternative_on_eval, log_lik_null_sup_on_eval)
        .map_err(|error| py_value_error(error.to_string()))
}

/// e-BH dictionary certificate (Wang–Ramdas, issue #984): FDR control over the
/// claimed structures (one log e-value per claimed atom/edge) under ARBITRARY
/// dependence — exactly the regime p-value BH cannot legally handle (atoms
/// sharing every token violate PRDS). Returns the sorted indices of the
/// CONFIRMED claims with FDR ≤ `alpha`.
#[pyfunction]
pub(crate) fn e_bh_dictionary_certificate(
    log_e_values: Vec<f64>,
    alpha: f64,
) -> PyResult<Vec<usize>> {
    e_benjamini_hochberg(&log_e_values, alpha).map_err(|error| py_value_error(error.to_string()))
}

/// Calibrate a p-value into a (conservative, valid) log e-value via the
/// `e = 1/p̂` calibrator family lower bound (issue #984): lets a p-value-only
/// claim join the e-BH dictionary certificate. `p_value` must be in `(0, 1]`.
#[pyfunction]
pub(crate) fn log_e_from_p_value(p_value: f64) -> PyResult<f64> {
    log_e_from_p_calibrator(p_value).map_err(py_value_error)
}

/// Human-readable label for one structural claim (issue #2091 — the claim-label
/// rendering that used to live in the Python facade's `_structure_claim_label`).
fn structure_claim_label(kind: &ClaimKind) -> String {
    match kind {
        ClaimKind::AtomExists { atom } => format!("atom {atom} exists"),
        ClaimKind::BindingEdge { a, b } => format!("atoms {a}-{b} bound"),
        ClaimKind::GeometryKind { atom, kind } => format!("atom {atom} geometry={kind}"),
        ClaimKind::Custom { label } => label.clone(),
    }
}

/// Materialize the anytime-valid structure-discovery certificate report from a
/// serialized [`StructureCertificate`] (issue #2091 / #1058).
///
/// Owns the whole accessor computation the `ManifoldSAE` facade used to do in
/// numpy/Python (SPEC thin-wrapper rule 8): re-run the rank/multiplicity-aware
/// e-BH confirmation at `alpha` (defaulting to the level the fit certified at)
/// over the stored per-claim log e-values, and for each claim emit the label,
/// e-value, confirmed flag, and the anytime-valid `evidence_remaining_nats`
/// budget `max(0, ln(m / (alpha·k)) − log_e)` measured against the SAME
/// descending-log_e rank `k` (out of `m` claims) the e-BH rule uses. Returns the
/// report as a JSON string (`{"alpha", "fdr_level", "n_confirmed", "claims":
/// [...]}`) for the facade to `json.loads`; this is a runtime accessor, never
/// serialized to the model artifact, so only value-equivalence is contracted.
#[pyfunction(signature = (certificate_json, alpha=None))]
pub(crate) fn sae_structure_certificate_report(
    certificate_json: &str,
    alpha: Option<f64>,
) -> PyResult<String> {
    let cert: StructureCertificate = serde_json::from_str(certificate_json)
        .map_err(|err| py_value_error(format!("invalid structure certificate json: {err}")))?;
    let level = alpha.unwrap_or(cert.alpha);
    let entries = &cert.entries;
    let log_e: Vec<f64> = entries.iter().map(|entry| entry.log_e).collect();
    // The rank/threshold arithmetic is owned by the rule's own crate
    // (`e_bh_claim_verdicts`, beside `e_benjamini_hochberg`), so this report
    // cannot drift from the rule it reports on. Alpha validation happens
    // there too.
    let verdicts =
        e_bh_claim_verdicts(&log_e, level).map_err(|error| py_value_error(error.to_string()))?;
    let n_confirmed = verdicts.iter().filter(|verdict| verdict.confirmed).count();
    let claims: Vec<serde_json::Value> = entries
        .iter()
        .zip(&verdicts)
        .enumerate()
        .map(|(i, (entry, verdict))| {
            let le = entry.log_e;
            serde_json::json!({
                "claim_index": i,
                "claim": structure_claim_label(&entry.kind),
                "kind": serde_json::to_value(&entry.kind)
                    .unwrap_or(serde_json::Value::Null),
                "e_value": le.exp(),
                "log_e": le,
                "steps": entry.steps,
                "confirmed": verdict.confirmed,
                "evidence_remaining_nats": verdict.evidence_remaining_nats,
            })
        })
        .collect();
    let payload = serde_json::json!({
        "alpha": level,
        "fdr_level": level,
        "n_confirmed": n_confirmed,
        "claims": claims,
    });
    serde_json::to_string(&payload)
        .map_err(|err| py_value_error(format!("failed to serialize certificate report: {err}")))
}

// ───────────────────────────────────────────────────────────────────────────
// #1109 — KL-optimal steering-probe design
// ───────────────────────────────────────────────────────────────────────────

fn candidate_probes_from_arrays(
    function_name: &str,
    delta: ArrayView2<'_, f64>,
    predicted_mean_null: ArrayView2<'_, f64>,
    predicted_mean_alt: ArrayView2<'_, f64>,
    fisher: ArrayView2<'_, f64>,
) -> PyResult<(Vec<CandidateProbe>, Array2<f64>)> {
    let (n_probes, p_out) = delta.dim();
    if p_out == 0 {
        return Err(py_value_error(format!(
            "{function_name}: candidate arrays must have at least one output column"
        )));
    }
    if predicted_mean_null.dim() != (n_probes, p_out) {
        return Err(py_value_error(format!(
            "{function_name}: predicted_mean_null shape {:?} must match delta shape {:?}",
            predicted_mean_null.dim(),
            delta.dim()
        )));
    }
    if predicted_mean_alt.dim() != (n_probes, p_out) {
        return Err(py_value_error(format!(
            "{function_name}: predicted_mean_alt shape {:?} must match delta shape {:?}",
            predicted_mean_alt.dim(),
            delta.dim()
        )));
    }
    if fisher.dim() != (p_out, p_out) {
        return Err(py_value_error(format!(
            "{function_name}: fisher must be square ({p_out}, {p_out}) for output dimension {p_out}; got {:?}",
            fisher.dim()
        )));
    }
    for (label, finite) in [
        ("delta", delta.iter().all(|v| v.is_finite())),
        (
            "predicted_mean_null",
            predicted_mean_null.iter().all(|v| v.is_finite()),
        ),
        (
            "predicted_mean_alt",
            predicted_mean_alt.iter().all(|v| v.is_finite()),
        ),
        ("fisher", fisher.iter().all(|v| v.is_finite())),
    ] {
        if !finite {
            return Err(py_value_error(format!(
                "{function_name}: {label} contains non-finite values"
            )));
        }
    }

    let mut probes = Vec::with_capacity(n_probes);
    for idx in 0..n_probes {
        probes.push(CandidateProbe {
            delta: delta.row(idx).to_owned(),
            predicted_mean_null: predicted_mean_null.row(idx).to_owned(),
            predicted_mean_alt: predicted_mean_alt.row(idx).to_owned(),
        });
    }
    Ok((probes, fisher.to_owned()))
}

fn probe_plan_to_pydict<'py>(
    py: Python<'py>,
    plan: ProbePlan,
    probes: &[CandidateProbe],
) -> PyResult<Bound<'py, PyDict>> {
    let probe = &probes[plan.probe];
    let response_diff = &probe.predicted_mean_alt - &probe.predicted_mean_null;
    let out = PyDict::new(py);
    out.set_item("probe", plan.probe)?;
    out.set_item("expected_log_growth", plan.expected_log_growth)?;
    out.set_item("budget_from_scratch", plan.budget_from_scratch)?;
    out.set_item("budget_remaining", plan.budget_remaining)?;
    out.set_item("delta", probe.delta.to_vec())?;
    out.set_item("predicted_mean_null", probe.predicted_mean_null.to_vec())?;
    out.set_item("predicted_mean_alt", probe.predicted_mean_alt.to_vec())?;
    out.set_item("predicted_mean_diff", response_diff.to_vec())?;
    Ok(out)
}

/// Select the steering-probe candidate whose two structural hypotheses disagree
/// most in the output-Fisher metric (issue #1109). Inputs are row-aligned
/// candidate arrays: `delta[i]` is the steering displacement, and
/// `predicted_mean_null[i]` / `predicted_mean_alt[i]` are the two hypotheses'
/// predicted output-mean responses to that same probe. The selected score is
/// `0.5 * (mu_alt - mu_null)^T fisher (mu_alt - mu_null)` in nats per
/// observation. Returns `None` when no candidate discriminates.
#[pyfunction]
pub(crate) fn select_probe_by_expected_evidence<'py>(
    py: Python<'py>,
    delta: numpy::PyReadonlyArray2<'py, f64>,
    predicted_mean_null: numpy::PyReadonlyArray2<'py, f64>,
    predicted_mean_alt: numpy::PyReadonlyArray2<'py, f64>,
    fisher: numpy::PyReadonlyArray2<'py, f64>,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let (probes, fisher) = candidate_probes_from_arrays(
        "select_probe_by_expected_evidence",
        delta.as_array(),
        predicted_mean_null.as_array(),
        predicted_mean_alt.as_array(),
        fisher.as_array(),
    )?;
    let Some((idx, expected_log_growth)) =
        core_select_probe_by_expected_evidence(&probes, &fisher).map_err(py_value_error)?
    else {
        return Ok(None);
    };
    let probe = &probes[idx];
    let response_diff = &probe.predicted_mean_alt - &probe.predicted_mean_null;
    let out = PyDict::new(py);
    out.set_item("probe", idx)?;
    out.set_item("expected_log_growth", expected_log_growth)?;
    out.set_item("delta", probe.delta.to_vec())?;
    out.set_item("predicted_mean_null", probe.predicted_mean_null.to_vec())?;
    out.set_item("predicted_mean_alt", probe.predicted_mean_alt.to_vec())?;
    out.set_item("predicted_mean_diff", response_diff.to_vec())?;
    Ok(Some(out))
}

/// Expected observations needed for a probe with per-observation expected
/// evidence growth `growth_nats_per_obs` to cross the Ville threshold `1/alpha`.
/// Raises `ValueError` for a level outside (0, 1) or a NaN growth rate;
/// returns `None` for non-positive growth.
#[pyfunction]
pub(crate) fn expected_resolution_budget(
    alpha: f64,
    growth_nats_per_obs: f64,
) -> PyResult<Option<f64>> {
    core_expected_resolution_budget(alpha, growth_nats_per_obs).map_err(py_value_error)
}

/// Plan the next steering probe for a contested structural claim (issue #1109):
/// choose the KL-optimal candidate, report its expected evidence growth, and
/// discount the remaining observation budget by the claim's current log
/// e-evidence. Returns `None` when no candidate discriminates.
#[pyfunction]
#[pyo3(signature = (
    delta,
    predicted_mean_null,
    predicted_mean_alt,
    fisher,
    alpha,
    current_log_e = 0.0
))]
pub(crate) fn plan_probe_for_contested_claim<'py>(
    py: Python<'py>,
    delta: numpy::PyReadonlyArray2<'py, f64>,
    predicted_mean_null: numpy::PyReadonlyArray2<'py, f64>,
    predicted_mean_alt: numpy::PyReadonlyArray2<'py, f64>,
    fisher: numpy::PyReadonlyArray2<'py, f64>,
    alpha: f64,
    current_log_e: f64,
) -> PyResult<Option<Bound<'py, PyDict>>> {
    let (probes, fisher) = candidate_probes_from_arrays(
        "plan_probe_for_contested_claim",
        delta.as_array(),
        predicted_mean_null.as_array(),
        predicted_mean_alt.as_array(),
        fisher.as_array(),
    )?;
    let Some(plan) = core_plan_probe_for_contested_claim(&probes, &fisher, alpha, current_log_e)
        .map_err(py_value_error)?
    else {
        return Ok(None);
    };
    probe_plan_to_pydict(py, plan, &probes).map(Some)
}

#[cfg(test)]
mod structure_evidence_tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn split_lr_log_e_is_the_likelihood_difference() {
        // log E = ℓ_alt − sup ℓ_null; a calibrated null (alt = null sup) is 0.
        assert!((split_likelihood_log_e(-10.0, -10.0).unwrap()).abs() < 1e-15);
        assert!((split_likelihood_log_e(-8.0, -10.0).unwrap() - 2.0).abs() < 1e-15);
    }

    #[test]
    fn e_bh_confirms_strong_evidence_and_drops_weak() {
        // One overwhelming claim (log e huge) clears the e-BH threshold; a
        // cluster of near-1 e-values (log e ≈ 0) does not.
        let logs = vec![20.0_f64.ln() * 5.0, 0.01, -0.2, 0.0];
        let confirmed = e_bh_dictionary_certificate(logs, 0.05).unwrap();
        assert_eq!(confirmed, vec![0]);
    }

    #[test]
    fn gate_certifies_only_after_evidence_crosses_one_over_alpha() {
        // alpha = 0.05 ⟹ threshold log(1/alpha) ≈ 2.996. Two shards each with
        // log e = 2.0 compound to 4.0 > 2.996 ⟹ certified.
        let mut gate = PyAtomBirthGate::new(0.05).expect("gate");
        assert!(!gate.certified());
        gate.absorb_shard(-8.0, -10.0); // log e = 2.0
        assert!(!gate.certified());
        gate.absorb_shard(-8.0, -10.0); // cumulative 4.0
        assert!(gate.certified());
        assert!((gate.log_e_value() - 4.0).abs() < 1e-12);
    }

    /// #2262 structureless-null control: this frozen isotropic-Gaussian fixture
    /// contains no ring or cluster structure, so neither independently seeded
    /// matched control may promote the circular model. This exercises the same
    /// `matched_control_verdicts` path `adjudicate_atom_shape` calls without
    /// recomputing the expected aggregate from production's returned flags.
    #[test]
    fn matched_controls_do_not_promote_circle_on_seeded_isotropic_noise_2262() {
        use rand::SeedableRng;
        use rand::rngs::StdRng;
        use rand_distr::{Distribution, Normal};

        let n = 300usize;
        let mut rng = StdRng::seed_from_u64(2262);
        let normal = Normal::new(0.0, 1.0).unwrap();
        let mut coords = Array2::<f64>::zeros((n, 2));
        for row in 0..n {
            coords[[row, 0]] = normal.sample(&mut rng);
            coords[[row, 1]] = normal.sample(&mut rng);
        }

        let (shuffle_verdict, gaussian_verdict, control_circular_win_fraction) =
            matched_control_verdicts(
                coords.view(),
                5,
                2262,
                Some(80.0), // plausible healthy-dictionary mean L0
            )
            .expect("matched controls must run cleanly on pure noise, not error out");

        assert!(
            shuffle_verdict.mixture_reporting_k >= 2 && gaussian_verdict.mixture_reporting_k >= 2,
            "the free-mixture candidate must not duplicate the k=1 Euclidean Gaussian"
        );

        assert!(
            !shuffle_verdict.circle_wins,
            "the per-dimension-shuffle null must not promote a circle on the frozen isotropic-noise fixture"
        );
        assert!(
            !gaussian_verdict.circle_wins,
            "the covariance-matched Gaussian null must not promote a circle on the frozen isotropic-noise fixture"
        );
        assert_eq!(
            control_circular_win_fraction.to_bits(),
            0.0_f64.to_bits(),
            "two independently structureless controls must produce an exact zero circular-win fraction"
        );

        // mean_l0 is mandatory: omitting it must be a clean error, not a panic
        // or a silent floor.
        let err = matched_control_verdicts(coords.view(), 5, 2262, None)
            .expect_err("mean_l0 must be required for matched controls");
        assert!(err.contains("mean_l0"), "error should name mean_l0: {err}");
    }
}

fn atom_shape_verdict_dict<'py>(
    py: Python<'py>,
    verdict: &AtomShapeRaceVerdict,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("winner_class", &verdict.winner_class)?;
    out.set_item("reporting_winner", &verdict.reporting_winner)?;
    out.set_item("candidate_names", &verdict.candidate_names)?;
    out.set_item("stacking_weights", &verdict.stacking_weights)?;
    out.set_item("bic", &verdict.bic)?;
    out.set_item("mixture_reporting_k", verdict.mixture_reporting_k)?;
    out.set_item(
        "ring_clusters_reporting_k",
        verdict.ring_clusters_reporting_k,
    )?;
    out.set_item("mixture_fold_selected_k", &verdict.mixture_fold_selected_k)?;
    out.set_item(
        "ring_clusters_fold_selected_k",
        &verdict.ring_clusters_fold_selected_k,
    )?;
    out.set_item(
        "mixture_fold_k_histogram",
        &verdict.mixture_fold_k_histogram,
    )?;
    out.set_item(
        "ring_clusters_fold_k_histogram",
        &verdict.ring_clusters_fold_k_histogram,
    )?;
    out.set_item("circular_stacking_weight", verdict.circular_stacking_weight)?;
    out.set_item(
        "noncircular_stacking_weight",
        verdict.noncircular_stacking_weight,
    )?;
    out.set_item("circular_margin", verdict.circular_margin)?;
    out.set_item("circle_wins", verdict.circle_wins)?;
    out.set_item("is_cross_class", verdict.is_cross_class)?;
    out.set_item("headline", verdict.headline)?;
    Ok(out)
}

/// Generate one seeded structureless control for a topology census (#2262).
///
/// Call this at the entry of the pipeline being audited, then rerun the same
/// SAE training, co-activation grouping, projection, and adjudication steps.
/// Returning one control per call lets callers release it before generating the
/// other control instead of materializing two corpus-sized copies at once.
#[pyfunction]
#[pyo3(signature = (data, kind, seed = 11))]
pub(crate) fn shape_matched_control<'py>(
    py: Python<'py>,
    data: numpy::PyReadonlyArray2<'py, f64>,
    kind: &str,
    seed: u64,
) -> PyResult<Bound<'py, numpy::PyArray2<f64>>> {
    use gam_sae::null_battery::{
        covariance_exact_hadamard_null, per_dimension_shuffle_null,
    };
    use numpy::IntoPyArray;

    let data = data.as_array();
    let control = match kind {
        "per_dimension_shuffle" => per_dimension_shuffle_null(data, seed),
        "covariance_exact_hadamard" => covariance_exact_hadamard_null(data, seed),
        other => Err(format!(
            "shape_matched_control: kind must be per_dimension_shuffle or covariance_exact_hadamard; got {other:?}"
        )),
    }
    .map_err(py_value_error)?;
    Ok(control.into_pyarray(py))
}

/// Float32-preserving structureless control for full-pipeline censuses.
///
/// Unlike [`shape_matched_control`], this entry point never widens the full
/// `n × p` input or output matrix. The covariance-exact branch transforms
/// independent power-of-two row-block/column-band tiles in at most
/// `min(8, worker_threads)` bounded float64 workspaces. Their total size never
/// exceeds that many `B × p` matrices, with `B <= 1024`, or the 128-MiB active
/// budget. Column banding keeps each tile at most 32 MiB. It never forms a
/// `p × p` covariance or eigendecomposition.
#[pyfunction]
#[pyo3(signature = (data, kind, seed = 11))]
pub(crate) fn shape_matched_control_f32<'py>(
    py: Python<'py>,
    data: numpy::PyReadonlyArray2<'py, f32>,
    kind: &str,
    seed: u64,
) -> PyResult<Bound<'py, numpy::PyArray2<f32>>> {
    use gam_sae::null_battery::{
        covariance_exact_hadamard_null_f32, per_dimension_shuffle_null_f32,
    };
    use numpy::IntoPyArray;

    let data = data.as_array();
    let control = match kind {
        "per_dimension_shuffle" => per_dimension_shuffle_null_f32(data, seed),
        "covariance_exact_hadamard" => covariance_exact_hadamard_null_f32(data, seed),
        other => Err(format!(
            "shape_matched_control_f32: kind must be per_dimension_shuffle or covariance_exact_hadamard; got {other:?}"
        )),
    }
    .map_err(py_value_error)?;
    Ok(control.into_pyarray(py))
}

/// Row order of label-shuffle draw `draw` over `n_rows` labels, seeded only by
/// `(seed, draw)`.
#[pyfunction]
pub(crate) fn label_shuffle_permutation<'py>(
    py: Python<'py>,
    n_rows: usize,
    seed: u64,
    draw: u64,
) -> Bound<'py, numpy::PyArray1<u64>> {
    use numpy::IntoPyArray;

    gam_sae::null_battery::label_shuffle_permutation(n_rows, seed, draw)
        .into_iter()
        .map(|row| row as u64)
        .collect::<Array1<u64>>()
        .into_pyarray(py)
}

/// Plus-one-corrected larger-tail randomization p-value of `observed` against
/// `null_statistics`, with ties counted against the observation. Returns
/// `(exceedance_count, p_value)`.
#[pyfunction]
pub(crate) fn randomization_p_value(
    observed: f64,
    null_statistics: numpy::PyReadonlyArray1<'_, f64>,
) -> PyResult<(usize, f64)> {
    use gam_sae::null_battery::{Tail, empirical_p_value};

    let samples = null_statistics.as_array().to_vec();
    empirical_p_value(observed, &samples, Tail::Larger)
        .map(|calibration| (calibration.extreme_draws, calibration.p_value))
        .map_err(py_value_error)
}

/// Adjudicate the representational SHAPE of a recovered atom's intrinsic 2-D
/// coordinates (issue #977 / #907 / #2262): race a smooth S¹ ring against a
/// Euclidean Gaussian, the best free k-cluster mixture, and a constrained
/// ring-of-clusters mixture whose centers share one fitted circle. The headline
/// is held-out predictive stacking through the exact production race machinery.
/// `winner_class` is the fixed class whose outer-fold predictive column receives
/// the largest stacking weight (`circle`, `euclidean`, `mixture`, or
/// `ring_clusters`). `reporting_winner` attaches the all-data reporting order to
/// a mixture-class winner (for example `ring_clusters_k7`); that reporting fit
/// is never used to score an outer evaluation fold.
///
/// Every outer training fold selects its own free-mixture and ring-cluster order
/// using only that fold's training rows before scoring its evaluation rows.
/// `mixture_fold_selected_k` / `ring_clusters_fold_selected_k` expose those
/// leakage-free choices in fold order, and the corresponding `*_fold_k_histogram`
/// mappings summarize them. `mixture_reporting_k` and
/// `ring_clusters_reporting_k` are separate all-data fits for interpretation and
/// final deployment. The result also returns per-class stacking weights and
/// full-data BIC/2 corroborating scores. Aggregating the smooth-circle and ring-cluster weights
/// makes `circle_wins` invariant to an arbitrary split of predictive mass inside
/// the circular class; `circular_margin` is circular minus non-circular mass.
///
/// `coords` is the `(n, 2)` intrinsic-coordinate matrix (e.g. `fit.coords[0]`
/// from `sae_manifold_fit`). `folds`/`seed` control the deterministic CV folding
/// of the held-out density table and must satisfy `2 <= folds <= n`. Thus the
/// default `folds = 5` requires `n >= 5`; with an explicit smaller fold count,
/// the shape models require `n >= 4` and at least three rows in every outer
/// training fold. Each cluster class walks its order up from its minimum (two
/// free clusters, three ring clusters) until the BIC is bracketed; no ladder of
/// orders is raced (SPEC rule 18, #2902). By default, the identical race also runs on an independent per-dimension
/// shuffle and a covariance-matched Gaussian of these supplied coordinates;
/// `mean_l0` is then required and is emitted beside this adjudicator-input
/// two-control circular-win fraction. That `{0, 1/2, 1}` value is descriptive,
/// not a false-positive-rate estimate. To audit artifacts introduced by earlier
/// SAE/grouping/PCA stages, generate each control at the pipeline entry with
/// [`shape_matched_control`] and rerun every stage. Non-dictionary callers can
/// explicitly disable `matched_controls` and receive no control-rate claim.
///
/// #2262 reconstruction-rank diagnostic: when `n_eff`, `ambient_p`, and
/// `dispersion_r` are all supplied (the atom's occupancy-weighted effective
/// sample size, the ambient output width used by rank pricing, and the residual
/// dispersion `R`), the returned dict also carries `reconstruction_rank_edge` — the
/// Marchenko–Pastur edge `R·(1+√(ambient_p/n_eff))²` that the production rank
/// charge uses for its hard reconstruction-rank count (see
/// [`gam_sae::null_battery::mp_reconstruction_rank_edge`]). This is a
/// rank-charge diagnostic, not an information-theoretic limit: the predictive
/// 2-D shape race does not consume it, and a below-edge direction does not
/// negate or override the returned shape verdict. Omit all three to leave
/// `reconstruction_rank_edge` as `None`; supplying only a subset is an error.
#[pyfunction]
#[pyo3(
    signature = (coords, folds = 5, seed = 11, mean_l0 = None, matched_controls = true, n_eff = None, ambient_p = None, dispersion_r = None)
)]
pub(crate) fn adjudicate_atom_shape<'py>(
    py: Python<'py>,
    coords: numpy::PyReadonlyArray2<'py, f64>,
    folds: usize,
    seed: u64,
    mean_l0: Option<f64>,
    matched_controls: bool,
    n_eff: Option<f64>,
    ambient_p: Option<f64>,
    dispersion_r: Option<f64>,
) -> PyResult<Bound<'py, PyDict>> {
    let coords_view = coords.as_array();
    // Reject malformed optional contracts before any reporting fit or CV race.
    // These diagnostics cannot alter the model fit, so spending a full race
    // before discovering a missing field is both slow and misleading.
    if matched_controls || mean_l0.is_some() {
        validate_control_mean_l0(mean_l0).map_err(py_value_error)?;
    }
    let reconstruction_rank_edge =
        shape_reconstruction_rank_edge(n_eff, ambient_p, dispersion_r).map_err(py_value_error)?;
    let observed = run_atom_shape_race(coords_view, folds, seed).map_err(py_value_error)?;
    let out = atom_shape_verdict_dict(py, &observed)?;
    out.set_item("dictionary_mean_l0", mean_l0)?;

    out.set_item("reconstruction_rank_edge", reconstruction_rank_edge)?;

    if matched_controls {
        let (shuffle_verdict, gaussian_verdict, control_circular_win_fraction) =
            matched_control_verdicts(coords_view, folds, seed, mean_l0)
                .map_err(py_value_error)?;
        let controls = PyDict::new(py);
        controls.set_item(
            "per_dimension_shuffle",
            atom_shape_verdict_dict(py, &shuffle_verdict)?,
        )?;
        controls.set_item(
            "covariance_matched_gaussian",
            atom_shape_verdict_dict(py, &gaussian_verdict)?,
        )?;
        out.set_item("matched_controls", controls)?;
        out.set_item(
            "control_circular_win_fraction",
            control_circular_win_fraction,
        )?;
    } else {
        out.set_item("matched_controls", py.None())?;
        out.set_item("control_circular_win_fraction", py.None())?;
    }
    Ok(out)
}

/// Register the inference-instrument `#[pyfunction]`s and classes on the
/// extension module. Kept here (rather than inline in `lib.rs`) so the wiring
/// is one line at the call site.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PyAtomBirthGate>()?;
    module.add_function(wrap_pyfunction!(split_likelihood_log_e, module)?)?;
    module.add_function(wrap_pyfunction!(e_bh_dictionary_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(log_e_from_p_value, module)?)?;
    module.add_function(wrap_pyfunction!(sae_structure_certificate_report, module)?)?;
    module.add_function(wrap_pyfunction!(select_probe_by_expected_evidence, module)?)?;
    module.add_function(wrap_pyfunction!(expected_resolution_budget, module)?)?;
    module.add_function(wrap_pyfunction!(plan_probe_for_contested_claim, module)?)?;
    module.add_function(wrap_pyfunction!(shape_matched_control, module)?)?;
    module.add_function(wrap_pyfunction!(shape_matched_control_f32, module)?)?;
    module.add_function(wrap_pyfunction!(label_shuffle_permutation, module)?)?;
    module.add_function(wrap_pyfunction!(randomization_p_value, module)?)?;
    module.add_function(wrap_pyfunction!(adjudicate_atom_shape, module)?)?;
    Ok(())
}
