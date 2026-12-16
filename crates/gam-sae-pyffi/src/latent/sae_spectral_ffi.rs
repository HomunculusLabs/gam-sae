// Bindings for contract composition, holonomy, coupling, retention, readout and dose diagnostics.

/// `(name, domain_radius, defect, lipschitz)` tuples as the engine's contract chain.
fn contract_chain_from_tuples(
    chain: Vec<(String, f64, f64, f64)>,
) -> Vec<gam_sae::inference::contracts::Contract> {
    chain
        .into_iter()
        .map(|(name, domain_radius, defect, lipschitz)| {
            gam_sae::inference::contracts::Contract {
                name,
                domain_radius,
                defect,
                lipschitz,
            }
        })
        .collect()
}

fn composed_contract_pydict<'py>(
    py: Python<'py>,
    report: &gam_sae::inference::contracts::ComposedContract,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("total_defect", report.total_defect)?;
    out.set_item("per_stage_contribution", report.per_stage_contribution.as_slice())?;
    out.set_item("domain_ok", report.domain_ok)?;
    Ok(out)
}

/// Compose a chain of component contracts into one end-to-end shadowing bound.
/// Each contract is `(name, domain_radius, defect, lipschitz)`; returns the
/// total defect, its per-stage additive contributions, and the drift-only
/// domain-feasibility flag.
#[pyfunction(signature = (chain,))]
fn compose_contracts(py: Python<'_>, chain: Vec<(String, f64, f64, f64)>) -> PyResult<Py<PyDict>> {
    let report = gam_sae::inference::contracts::compose_contracts(
        &contract_chain_from_tuples(chain),
    );
    Ok(composed_contract_pydict(py, &report)?.unbind())
}

/// Check a contract chain's shadowing bound over a whole ball of inputs, not only
/// at the nominal input (#2951 P14). Each contract is `(name, domain_radius,
/// defect, lipschitz)`; `nominal_offsets[k]` is stage `k + 1`'s declared distance
/// from the nominal trajectory to its certificate's center. Returns the composed
/// bound, every stage's entry requirement with its rounding band, and whether
/// every stage is contained. Invalid inputs are refused by the engine.
#[pyfunction(signature = (chain, initial_radius, nominal_offsets))]
fn whole_set_containment(
    py: Python<'_>,
    chain: Vec<(String, f64, f64, f64)>,
    initial_radius: f64,
    nominal_offsets: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let report = gam_sae::inference::contracts::whole_set_containment(
        &contract_chain_from_tuples(chain),
        initial_radius,
        &nominal_offsets,
    )
    .map_err(py_value_error)?;
    let stages = PyList::empty(py);
    for stage in &report.stages {
        let entry = PyDict::new(py);
        entry.set_item("nominal_spread", stage.nominal_spread)?;
        entry.set_item("drift", stage.drift)?;
        entry.set_item("nominal_offset", stage.nominal_offset)?;
        entry.set_item("required_radius", stage.required_radius)?;
        entry.set_item("rounding_band", stage.rounding_band)?;
        entry.set_item("contained", stage.contained)?;
        stages.append(entry)?;
    }
    let out = PyDict::new(py);
    out.set_item("composed", composed_contract_pydict(py, &report.composed)?)?;
    out.set_item("initial_radius", report.initial_radius)?;
    out.set_item("stages", stages)?;
    out.set_item("contained", report.contained)?;
    Ok(out.unbind())
}

/// Compose a closed loop of circle isometries and report the net `O(2)` element.
/// `edges` are `(sign, angle)` (`sign = +1` rotation, `−1` reflection); `defects`
/// are the per-edge sup-norm angular gaps in radians (a circle transport report's
/// `max_angle_gap`, not its `defect`), whose sum is the derived trivial-verdict
/// tolerance. Returns the net sign/angle and the measure-don't-latch triviality
/// verdict. Raises `ValueError` unless there is one finite non-negative defect
/// per edge, every sign is ±1 and every angle is finite.
#[pyfunction(signature = (edges, defects))]
fn loop_holonomy(py: Python<'_>, edges: Vec<(i8, f64)>, defects: Vec<f64>) -> PyResult<Py<PyDict>> {
    let report = gam_sae::inference::contracts::loop_holonomy(&edges, &defects)
        .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("loop_len", report.loop_len)?;
    out.set_item("net_sign", report.net_sign)?;
    out.set_item("net_angle", report.net_angle)?;
    out.set_item("is_trivial", report.is_trivial)?;
    out.set_item("angle_tolerance", report.angle_tolerance)?;
    Ok(out.unbind())
}

/// Per-row influence contributions for the conditional coactivation probability
/// `P(gate_j active | gate_i active)` over the selected sample. `active_i` /
/// `active_j` are the two gate activity streams; `rows` selects the sampled row
/// indices and `likelihood_weights` their honesty weights. Closed form — the
/// engine computes every number, the FFI only marshals arrays/dict. Returns the
/// weighted conditional probability, gate-i active mass, the per-row influence
/// values `psi`, and the normalized weights.
#[pyfunction(signature = (active_i, active_j, rows, likelihood_weights))]
fn conditional_coactivation_influence(
    py: Python<'_>,
    active_i: Vec<bool>,
    active_j: Vec<bool>,
    rows: Vec<usize>,
    likelihood_weights: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let report = detach_py_result(py, "conditional_coactivation_influence", move || {
        gam_sae::coactivation_conditionality::conditional_coactivation_influence_values(
            &active_i,
            &active_j,
            &rows,
            &likelihood_weights,
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("conditional_probability", report.conditional_probability)?;
    out.set_item("active_mass_i", report.active_mass_i)?;
    out.set_item("psi", report.psi)?;
    out.set_item("normalized_weights", report.normalized_weights)?;
    Ok(out.unbind())
}

/// Weighted-Pearson coupling influence and its KL-robustness certificate over
/// the selected sample. Computes the closed-form influence values
/// `psi_i = g̃_i·h̃_i − (rho/2)(g̃_i² + h̃_i²)`, the pooled coupling `rho`, the
/// influence variance / mean-abs, the robustness radius `epsilon*`, and the
/// first-order worst-case coupling after an arbitrary KL-`epsilon` shift.
#[pyfunction(signature = (gate_i, gate_j, rows, likelihood_weights, epsilon = 0.0))]
fn coupling_robustness_certificate(
    py: Python<'_>,
    gate_i: Vec<f64>,
    gate_j: Vec<f64>,
    rows: Vec<usize>,
    likelihood_weights: Vec<f64>,
    epsilon: f64,
) -> PyResult<Py<PyDict>> {
    let (influence, certificate, worst_case) =
        detach_py_result(py, "coupling_robustness_certificate", move || {
            let influence =
                gam_sae::coactivation_conditionality::coupling_influence_values(
                    &gate_i,
                    &gate_j,
                    &rows,
                    &likelihood_weights,
                )?;
            let certificate = influence.certificate();
            let worst_case = certificate.worst_case_coupling(epsilon)?;
            Ok((influence, certificate, worst_case))
        })?;
    let out = PyDict::new(py);
    out.set_item("rho", influence.rho)?;
    out.set_item("psi", influence.psi)?;
    out.set_item("normalized_weights", influence.normalized_weights)?;
    out.set_item("influence_variance", certificate.influence_variance)?;
    out.set_item("influence_mean_abs", certificate.influence_mean_abs)?;
    out.set_item(
        "robustness_radius_epsilon",
        certificate.robustness_radius_epsilon,
    )?;
    out.set_item("epsilon", epsilon)?;
    out.set_item("worst_case_coupling", worst_case)?;
    Ok(out.unbind())
}

/// Effect-weighted atom retention ledger. `variance[a]` is the optional
/// reconstruction charge evidence `(delta_deviance_nats, charge_nats)` for atom
/// `a` (the list length is the atom count); `firings` are streamed
/// `(atom, fisher_quadratic_kl_nats)` ablated-firing contributions that build the
/// Fisher local-KL effect ledger through the real streaming accumulator.
/// Retention is an OR of the variance margin (`delta_deviance − charge`) and the
/// Fisher-effect margin (`total_fisher_quadratic_kl_nats − threshold_nats`: the
/// atom's summed local-KL over its one-degree BIC price `0.5·ln(max(n_firings, 2))`;
/// BIC is an additive evidence price, so the total, not the mean, pays it).
/// Returns per-atom `{atom, variance, effect, retained_by_variance,
/// retained_by_effect, retained}` under `atoms`.
#[pyfunction(signature = (variance, firings))]
fn effect_weighted_retention(
    py: Python<'_>,
    variance: Vec<Option<(f64, f64)>>,
    firings: Vec<(usize, f64)>,
) -> PyResult<Py<PyDict>> {
    let evidence = detach_py_result(py, "effect_weighted_retention", move || {
        let atom_count = variance.len();
        let variance_evidence: Vec<Option<gam_sae::effect_weight::VarianceChargeEvidence>> =
            variance
                .iter()
                .map(|entry| {
                    entry.map(|(delta_deviance, charge)| {
                        gam_sae::effect_weight::VarianceChargeEvidence {
                            delta_deviance,
                            charge,
                        }
                    })
                })
                .collect();
        let mut accumulator =
            gam_sae::effect_weight::StreamingFisherEffectAccumulator::new(atom_count);
        for (atom, fisher_quadratic_kl_nats) in &firings {
            accumulator.accumulate_firing_local_kl(*atom, *fisher_quadratic_kl_nats)?;
        }
        let effect = accumulator.finish();
        gam_sae::effect_weight::effect_weighted_retention(&variance_evidence, &effect)
    })?;
    let atoms = pyo3::types::PyList::empty(py);
    for ev in &evidence {
        let d = PyDict::new(py);
        d.set_item("atom", ev.atom)?;
        d.set_item("retained_by_variance", ev.retained_by_variance)?;
        d.set_item("retained_by_effect", ev.retained_by_effect)?;
        d.set_item("retained", ev.retained)?;
        match ev.variance {
            Some(v) => {
                let vd = PyDict::new(py);
                vd.set_item("delta_deviance", v.delta_deviance)?;
                vd.set_item("charge", v.charge)?;
                vd.set_item("margin", v.margin())?;
                d.set_item("variance", vd)?;
            }
            None => d.set_item("variance", py.None())?,
        }
        match ev.effect {
            Some(e) => {
                let ed = PyDict::new(py);
                ed.set_item("atom", e.atom)?;
                ed.set_item(
                    "mean_fisher_quadratic_kl_nats",
                    e.mean_fisher_quadratic_kl_nats,
                )?;
                ed.set_item(
                    "total_fisher_quadratic_kl_nats",
                    e.total_fisher_quadratic_kl_nats,
                )?;
                ed.set_item(
                    "max_fisher_quadratic_kl_nats",
                    e.max_fisher_quadratic_kl_nats,
                )?;
                ed.set_item("n_firings", e.n_firings)?;
                ed.set_item("threshold_nats", e.threshold_nats)?;
                ed.set_item("margin", e.margin())?;
                d.set_item("effect", ed)?;
            }
            None => d.set_item("effect", py.None())?,
        }
        atoms.append(d)?;
    }
    let out = PyDict::new(py);
    out.set_item("atoms", atoms)?;
    Ok(out.unbind())
}

/// Score chart-coordinate interpretability against cyclic ground-truth labels.
///
/// `observations` are `(recovered_turns, label_turns, weight)` triples: the
/// recovered chart coordinate and the ground-truth cyclic label, both in turns
/// (values are wrapped modulo one), plus a non-negative posterior/evidence weight
/// per row. `null_observation_draws` contains complete ledgers produced by the
/// closed `null_protocol`; the declared draw count must match the artifact. The
/// scorer is fail-closed: neither provenance nor null draws are optional.
#[pyfunction(signature = (observations, null_observation_draws, null_protocol, readout, null_seed, expected_draws, significance_level))]
fn chart_interp_score(
    py: Python<'_>,
    observations: Vec<(f64, f64, f64)>,
    null_observation_draws: Vec<Vec<(f64, f64, f64)>>,
    null_protocol: String,
    readout: String,
    null_seed: u64,
    expected_draws: usize,
    significance_level: f64,
) -> PyResult<Py<PyDict>> {
    let report = detach_py_result(py, "chart_interp_score", move || {
        let rows: Vec<gam_sae::saebench_metrics::ChartInterpObservation> = observations
            .iter()
            .map(|&(recovered_turns, label_turns, weight)| {
                gam_sae::saebench_metrics::ChartInterpObservation {
                    recovered_turns,
                    label_turns,
                    weight,
                }
            })
            .collect();
        let null_draws: Vec<Vec<gam_sae::saebench_metrics::ChartInterpObservation>> =
            null_observation_draws
                .iter()
                .map(|draw| {
                    draw.iter()
                        .map(|&(recovered_turns, label_turns, weight)| {
                            gam_sae::saebench_metrics::ChartInterpObservation {
                                recovered_turns,
                                label_turns,
                                weight,
                            }
                        })
                        .collect()
                })
                .collect();
        let protocol =
            gam_sae::saebench_metrics::ChartInterpNullProtocol::parse(&null_protocol)?;
        let readout = gam_sae::saebench_metrics::ChartInterpReadout::parse(&readout)?;
        let calibration = gam_sae::saebench_metrics::ChartInterpNullCalibration::new(
            protocol,
            readout,
            null_seed,
            expected_draws,
            null_draws,
        )?;
        gam_sae::saebench_metrics::chart_interp_score(
            &rows,
            &calibration,
            significance_level,
        )
    })?;
    let observed = PyDict::new(py);
    observed.set_item("circular_correlation", report.observed.circular_correlation)?;
    observed.set_item(
        "signed_circular_correlation",
        report.observed.signed_circular_correlation,
    )?;
    observed.set_item("effective_weight", report.observed.effective_weight)?;

    let null = &report.calibration.null_distribution;
    let calibration = PyDict::new(py);
    calibration.set_item("statistic", report.calibration.statistic.as_str())?;
    calibration.set_item("protocol", report.calibration.protocol.as_str())?;
    calibration.set_item("readout", report.calibration.readout.as_str())?;
    calibration.set_item("null_kind", report.calibration.null_kind.as_str())?;
    calibration.set_item("draw_policy", report.calibration.draw_policy.as_str())?;
    calibration.set_item("seed", report.calibration.seed)?;
    calibration.set_item("tail", null.tail.as_str())?;
    calibration.set_item("draws", null.n)?;
    calibration.set_item("observed_statistic", null.observed)?;
    calibration.set_item("mean", null.mean)?;
    calibration.set_item("sd", null.sd)?;
    calibration.set_item("min", null.min)?;
    calibration.set_item("q25", null.q25)?;
    calibration.set_item("median", null.median)?;
    calibration.set_item("q75", null.q75)?;
    calibration.set_item("max", null.max)?;
    calibration.set_item("z", null.z)?;
    calibration.set_item("p_value", null.p_value)?;
    calibration.set_item(
        "monte_carlo_standard_error",
        null.monte_carlo_standard_error,
    )?;
    calibration.set_item("extreme_draws", null.extreme_draws)?;
    calibration.set_item("null_statistics", &null.samples)?;

    let out = PyDict::new(py);
    out.set_item("statistic", report.statistic.as_str())?;
    out.set_item("observed", observed)?;
    out.set_item("calibration", calibration)?;
    out.set_item("significance_level", report.significance_level)?;
    out.set_item("verdict", report.verdict.as_str())?;
    Ok(out.unbind())
}

/// Fit the output-Fisher dose-response calibration ledger.
///
/// `observations` are `(arc_length, predicted_nats, measured_nats, weight)`
/// rows along a steered arc: the unit-speed path coordinate, the local
/// output-Fisher prediction in nats, the measured KL/behaviour change in nats,
/// and a non-negative weight. Returns `{slope_through_origin, r2_through_origin,
/// mean_measured_nats_per_arc_squared, cv_measured_nats_per_arc_squared,
/// effective_weight}` from
/// the audited [`saebench_metrics::dose_response_calibration`] — the #1942
/// dose-response calibration figure (through-origin slope + weighted R², plus
/// the unit-speed constancy kill-test via the nats-per-arc coefficient of
/// variation).
#[pyfunction(signature = (observations,))]
fn dose_response_calibration(
    py: Python<'_>,
    observations: Vec<(f64, f64, f64, f64)>,
) -> PyResult<Py<PyDict>> {
    let report = detach_py_result(py, "dose_response_calibration", move || {
        let rows: Vec<gam_sae::saebench_metrics::DoseResponseObservation> = observations
            .iter()
            .map(|&(arc_length, predicted_nats, measured_nats, weight)| {
                gam_sae::saebench_metrics::DoseResponseObservation {
                    arc_length,
                    predicted_nats,
                    measured_nats,
                    weight,
                }
            })
            .collect();
        gam_sae::saebench_metrics::dose_response_calibration(&rows)
    })?;
    let out = PyDict::new(py);
    out.set_item("slope_through_origin", report.slope_through_origin)?;
    out.set_item("r2_through_origin", report.r2_through_origin)?;
    out.set_item(
        "mean_measured_nats_per_arc_squared",
        report.mean_measured_nats_per_arc_squared,
    )?;
    out.set_item(
        "cv_measured_nats_per_arc_squared",
        report.cv_measured_nats_per_arc_squared,
    )?;
    out.set_item("effective_weight", report.effective_weight)?;
    Ok(out.unbind())
}

/// Invert a row-Hessian precision block into a per-coordinate posterior.
///
/// `mean` is the posterior mean coordinate the fit/encoder supplies and
/// `precision_row_major` is the row-major `d x d` precision (inverse-covariance)
/// block that the arrow solve already factors for that chart coordinate.
/// Returns `{mean, covariance_diag, covariance_trace, precision_weight}` from
/// the audited [`saebench_metrics::coordinate_posterior_from_precision`]: the
/// per-token coordinate posterior uncertainty that weights both #1942
/// manifold-native metrics and tightens the steering validity radius.
#[pyfunction(signature = (mean, precision_row_major))]
fn coordinate_posterior_from_precision(
    py: Python<'_>,
    mean: Vec<f64>,
    precision_row_major: Vec<f64>,
) -> PyResult<Py<PyDict>> {
    let posterior = detach_py_result(py, "coordinate_posterior_from_precision", move || {
        gam_sae::saebench_metrics::coordinate_posterior_from_precision(
            &mean,
            &precision_row_major,
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("mean", posterior.mean)?;
    out.set_item("covariance_diag", posterior.covariance_diag)?;
    out.set_item("covariance_trace", posterior.covariance_trace)?;
    out.set_item("precision_weight", posterior.precision_weight)?;
    Ok(out.unbind())
}

#[cfg(test)]
mod ffi_completeness_tests {
    use super::*;

    #[test]
    fn conditional_coactivation_influence_surfaces_conditional_probability() {
        crate::test_support::attach(|py| {
            // Rows 0,1 fire gate i; only row 0 also fires gate j. With equal
            // weights, P(j|i) = joint_mass / active_mass_i = (1/3)/(2/3) = 0.5.
            let out = conditional_coactivation_influence(
                py,
                vec![true, true, false],
                vec![true, false, false],
                vec![0, 1, 2],
                vec![1.0, 1.0, 1.0],
            )
            .expect("conditional coactivation influence");
            let d = out.bind(py);
            let cp: f64 = d
                .get_item("conditional_probability")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((cp - 0.5).abs() < 1e-12, "conditional_probability = {cp}");
            let mass: f64 = d
                .get_item("active_mass_i")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((mass - 2.0 / 3.0).abs() < 1e-12, "active_mass_i = {mass}");
            let psi: Vec<f64> = d.get_item("psi").unwrap().unwrap().extract().unwrap();
            assert_eq!(psi.len(), 3);
        });
    }

    #[test]
    fn coupling_robustness_certificate_surfaces_worst_case_coupling() {
        crate::test_support::attach(|py| {
            // Perfectly correlated gate streams -> rho = 1; at epsilon = 0 the
            // worst-case coupling equals rho (no distribution shift budget).
            let out = coupling_robustness_certificate(
                py,
                vec![0.0, 1.0, 0.0, 1.0],
                vec![0.0, 1.0, 0.0, 1.0],
                vec![0, 1, 2, 3],
                vec![1.0, 1.0, 1.0, 1.0],
                0.0,
            )
            .expect("coupling robustness certificate");
            let d = out.bind(py);
            let rho: f64 = d.get_item("rho").unwrap().unwrap().extract().unwrap();
            assert!((rho - 1.0).abs() < 1e-9, "rho = {rho}");
            let wc: f64 = d
                .get_item("worst_case_coupling")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((wc - rho).abs() < 1e-12, "worst_case_coupling = {wc}");
            assert!(d.get_item("influence_variance").unwrap().is_some());
            assert!(d.get_item("robustness_radius_epsilon").unwrap().is_some());
        });
    }

    #[test]
    fn effect_weighted_retention_ors_variance_and_effect_margins() {
        crate::test_support::attach(|py| {
            // Atom 0: variance margin 2.0-0.5>0 and two firings of local-KL 1.0
            // clear the BIC price -> retained. Atom 1: no variance, one firing of
            // 0.01 below the price -> not retained.
            let out = effect_weighted_retention(
                py,
                vec![Some((2.0, 0.5)), None],
                vec![(0, 1.0), (0, 1.0), (1, 0.01)],
            )
            .expect("effect weighted retention");
            let d = out.bind(py);
            let atoms_any = d.get_item("atoms").unwrap().unwrap();
            let atoms = atoms_any.cast::<pyo3::types::PyList>().unwrap();
            assert_eq!(atoms.len(), 2);
            let a0 = atoms.get_item(0).unwrap();
            let a0 = a0.cast::<PyDict>().unwrap();
            let r0: bool = a0.get_item("retained").unwrap().unwrap().extract().unwrap();
            assert!(r0, "atom 0 should be retained");
            let rv0: bool = a0
                .get_item("retained_by_variance")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(rv0, "atom 0 retained by variance");
            let a1 = atoms.get_item(1).unwrap();
            let a1 = a1.cast::<PyDict>().unwrap();
            let r1: bool = a1.get_item("retained").unwrap().unwrap().extract().unwrap();
            assert!(!r1, "atom 1 should not be retained");
            assert!(a1.get_item("variance").unwrap().unwrap().is_none());
            // The returned margin is the total local-KL over the BIC price, and
            // the total it is computed from is on the boundary.
            for (atom, total, n) in [(&a0, 2.0_f64, 2_usize), (&a1, 0.01, 1)] {
                let e_any = atom.get_item("effect").unwrap().unwrap();
                let e = e_any.cast::<PyDict>().unwrap();
                let get =
                    |k: &str| -> f64 { e.get_item(k).unwrap().unwrap().extract().unwrap() };
                let n_firings: usize = e
                    .get_item("n_firings")
                    .unwrap()
                    .unwrap()
                    .extract()
                    .unwrap();
                assert_eq!(n_firings, n);
                assert_eq!(get("total_fisher_quadratic_kl_nats"), total);
                assert_eq!(get("margin"), total - get("threshold_nats"));
            }
        });
    }

    #[test]
    fn chart_interp_score_quotients_orientation_over_the_ffi_boundary() {
        crate::test_support::attach(|py| {
            // Recovered coordinate runs backwards relative to the cyclic label;
            // the orientation-quotiented score still locks phase, and the signed
            // score records the reversal.
            let observations = vec![
                (0.99, 0.01, 1.0),
                (0.24, 0.76, 1.0),
                (0.49, 0.51, 1.0),
                (0.74, 0.26, 1.0),
            ];
            // Eight matched-spectrum surrogate ledgers. Passing `observations`
            // as its own null -- what this test used to do -- is the ONLY
            // one-draw null that scores at all: `sd == 0` at `n == 1`, so the
            // z-score is defined only on the `observed_residual == 0` escape,
            // i.e. exactly when the "null" is the observation (#2699). The
            // labels and weights are held fixed because the scorer requires the
            // identical labeled ledger; only the recovered coordinate is
            // phase-randomized.
            let mut surrogate_state = 17u64;
            let null_draws: Vec<Vec<(f64, f64, f64)>> = (0..8)
                .map(|_| {
                    observations
                        .iter()
                        .map(|&(_, label_turns, weight)| {
                            surrogate_state = surrogate_state
                                .wrapping_mul(6364136223846793005)
                                .wrapping_add(1442695040888963407);
                            let recovered =
                                (surrogate_state >> 11) as f64 / (1u64 << 53) as f64;
                            (recovered, label_turns, weight)
                        })
                        .collect()
                })
                .collect();
            let out = chart_interp_score(
                py,
                observations.clone(),
                null_draws,
                "matched_spectrum_gaussian_v1".to_string(),
                "fitted_chart_coordinate_v1".to_string(),
                17,
                8,
                0.05,
            )
            .expect("chart interp score");
            let d = out.bind(py);
            let observed = d
                .get_item("observed")
                .unwrap()
                .unwrap()
                .cast_into::<PyDict>()
                .unwrap();
            let cc: f64 = observed
                .get_item("circular_correlation")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(cc > 0.99, "circular_correlation = {cc}");
            let signed: f64 = observed
                .get_item("signed_circular_correlation")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(signed < 0.0, "signed_circular_correlation = {signed}");
            let calibration = d
                .get_item("calibration")
                .unwrap()
                .unwrap()
                .cast_into::<PyDict>()
                .unwrap();
            let protocol: String = calibration
                .get_item("protocol")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(protocol, "matched_spectrum_gaussian_v1");
            let readout: String = calibration
                .get_item("readout")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(readout, "fitted_chart_coordinate_v1");
            let seed: u64 = calibration
                .get_item("seed")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(seed, 17);
            let samples: Vec<f64> = calibration
                .get_item("null_statistics")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(samples.len(), 8);
            let sd: f64 = calibration.get_item("sd").unwrap().unwrap().extract().unwrap();
            assert!(
                sd > 0.0,
                "the null ensemble must have a spread before any verdict means anything: sd = {sd}"
            );
            let verdict: String = d.get_item("verdict").unwrap().unwrap().extract().unwrap();
            // Eight draws floor the plus-one p-value at 1/9 = 0.111 > 0.05, so
            // `null_compatible` here is arithmetic, not evidence about this
            // ledger -- the evidential arm lives in the gam-sae fixture, which
            // uses enough draws for 0.05 to be reachable.
            assert_eq!(verdict, "null_compatible");
        });
    }

    #[test]
    fn dose_response_calibration_reports_slope_and_unit_speed_constancy() {
        crate::test_support::attach(|py| {
            let out = dose_response_calibration(
                py,
                vec![
                    (1.0, 0.5, 1.0, 1.0),
                    (2.0, 2.0, 4.0, 1.0),
                    (3.0, 4.5, 9.0, 1.0),
                ],
            )
            .expect("dose response calibration");
            let d = out.bind(py);
            let slope: f64 = d
                .get_item("slope_through_origin")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((slope - 2.0).abs() < 1e-9, "slope = {slope}");
            let cv: f64 = d
                .get_item("cv_measured_nats_per_arc_squared")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!(cv < 1e-9, "unit-speed cv = {cv}");
        });
    }

    #[test]
    fn coordinate_posterior_inverts_precision_block_over_the_ffi_boundary() {
        crate::test_support::attach(|py| {
            let out =
                coordinate_posterior_from_precision(py, vec![0.25, 0.75], vec![4.0, 1.0, 1.0, 3.0])
                    .expect("coordinate posterior");
            let d = out.bind(py);
            let diag: Vec<f64> = d
                .get_item("covariance_diag")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((diag[0] - 3.0 / 11.0).abs() < 1e-9, "diag0 = {}", diag[0]);
            assert!((diag[1] - 4.0 / 11.0).abs() < 1e-9, "diag1 = {}", diag[1]);
            let pw: f64 = d
                .get_item("precision_weight")
                .unwrap()
                .unwrap()
                .extract()
                .unwrap();
            assert!((pw - 11.0 / 7.0).abs() < 1e-9, "precision_weight = {pw}");
        });
    }
}
