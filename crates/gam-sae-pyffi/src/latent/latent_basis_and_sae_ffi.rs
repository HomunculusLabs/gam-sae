/// Honestly surface the SAE manifold loss score under `primary_key` (#1231).
///
/// The score is `−(data_fit + assignment_sparsity + smoothness + ard)` — the
/// NEGATIVE penalized loss of the four loss components — NOT a REML / marginal
/// likelihood: it omits the Hessian log-determinant, the Occam log-λ term, any
/// extra analytic penalties and the co-training fold,
/// and hybrid-collapse effects. `primary_key` must therefore be an honest name
/// (`"penalized_loss_score"` on the in-sample fit, `"oos_penalized_loss"` on the
/// fixed-decoder OOS path). The full component breakdown is written under
/// `"penalized_loss_breakdown"` so a consumer can see exactly what the score is
/// (and is not).
fn sae_set_penalized_loss_items(
    out: &Bound<'_, PyDict>,
    loss: &gam_sae::manifold::SaeManifoldLoss,
    primary_key: &str,
) -> PyResult<()> {
    let b = loss.breakdown();
    out.set_item(primary_key, b.penalized_loss_score)?;
    let breakdown = PyDict::new(out.py());
    breakdown.set_item("penalized_loss_score", b.penalized_loss_score)?;
    breakdown.set_item("total_penalized_loss", b.total_penalized_loss)?;
    breakdown.set_item("data_fit", b.data_fit)?;
    breakdown.set_item("assignment_sparsity", b.assignment_sparsity)?;
    breakdown.set_item("smoothness", b.smoothness)?;
    breakdown.set_item("ard", b.ard)?;
    breakdown.set_item(
        "criterion_gauge_deflated_directions",
        b.criterion_gauge_deflated_directions,
    )?;
    // Honesty markers: this score is only the inner penalized loss; the custom
    // quasi-Laplace pieces are deliberately absent. Surfaced as `None` so a
    // consumer cannot mistake the penalized loss for the outer criterion.
    for missing in [
        "logdet_factor",
        "occam_log_lambda",
        "extra_penalty_energy",
        "amortization_consistency",
        "collapse_penalty",
    ] {
        breakdown.set_item(missing, out.py().None())?;
    }
    breakdown.set_item("is_reml", false)?;
    out.set_item("penalized_loss_breakdown", breakdown)?;
    Ok(())
}

/// Canonicalize every Python-facing assignment token through the Rust-owned
/// schema shared with the public facade and distilled encoder.
fn canonicalize_assignment_kind(kind: &str) -> Result<String, String> {
    crate::manifold::manifold_sae_coercion::canonical_assignment_kind(kind).map(str::to_string)
}

// The OOS assignment-logit seeders moved to the library
// (`gam_sae::manifold::oos_logit_seed`, methods on `SaeManifoldTerm`) so the CLI
// and Rust callers seed identically to python — issue #2236. The binding calls
// `term.seed_oos_softmax_logits_from_projection_residuals(..)` /
// `term.seed_oos_ordered_beta_bernoulli_logits_from_projected_decoder_lsq(..)` directly.

/// Parse the Python `gumbel_schedule` dict through the single Rust schedule
/// descriptor parser shared with the analytic penalty registry's
/// `temperature_schedule`, so the SAE surface, `gumbel_schedule_tau` and the
/// penalty descriptors accept and refuse exactly the same schedules.
fn gumbel_temperature_schedule_from_pydict(
    schedule: Option<&Bound<'_, PyDict>>,
) -> Result<Option<GumbelTemperatureSchedule>, String> {
    let Some(schedule) = schedule else {
        return Ok(None);
    };
    let raw = crate::manifold::manifold_sae_coercion::py_any_to_json_value(schedule.as_any())
        .map_err(|err| format!("gumbel_schedule: {err}"))?;
    gam::families::fit_orchestration::descriptors::gumbel_temperature_schedule_from_json(
        &raw,
        "gumbel_schedule",
    )
    .map(Some)
}

fn structured_residual_pass_diagnostics_dict<'py>(
    py: Python<'py>,
    diagnostics: &[gam_sae::manifold::StructuredResidualPassDiagnostic],
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for d in diagnostics {
        let item = PyDict::new(py);
        item.set_item("pass", d.pass)?;
        item.set_item("gamma", d.gamma)?;
        item.set_item("factor_rank", d.factor_rank)?;
        item.set_item(
            "log_evidence",
            d.log_evidence,
        )?;
        item.set_item("factor_energy", d.factor_energy)?;
        item.set_item("diagonal_mean", d.diagonal_mean)?;
        item.set_item("dispersion_before", d.dispersion_before)?;
        item.set_item("dispersion_after", d.dispersion_after)?;
        item.set_item(
            "log_lambda_smooth_before",
            d.log_lambda_smooth_before.clone(),
        )?;
        item.set_item("log_lambda_smooth_after", d.log_lambda_smooth_after.clone())?;
        out.append(item)?;
    }
    Ok(out)
}

fn sae_manifold_fit_inner<'py>(
    py: Python<'py>,
    z_view: ArrayView2<'_, f64>,
    geometry_plans: &[SaeAtomGeometryPlan],
    basis_values: ArrayView3<'_, f64>,
    basis_jacobian: ArrayView4<'_, f64>,
    decoder_coefficients: ArrayView3<'_, f64>,
    smooth_penalties: ArrayView3<'_, f64>,
    initial_logits: ArrayView2<'_, f64>,
    initial_coords: ArrayView3<'_, f64>,
    alpha: f64,
    tau: f64,
    learnable_alpha: bool,
    assignment_kind: String,
    sparsity_strength: f64,
    smoothness: f64,
    max_iter: usize,
    learning_rate: f64,
    ridge_ext_coord: f64,
    ridge_beta: f64,
    gumbel_schedule: Option<&Bound<'py, PyDict>>,
    analytic_penalties: Option<String>,
    top_k: Option<usize>,
    threshold_gate_threshold: f64,
    seed_refine_routing: bool,
    // WP-D output-Fisher shard (#980). Magic-by-default: the *presence* of
    // `fisher_u` activates `RowMetric::OutputFisher` — there is no flag. `fisher_u`
    // is `(n_obs, p_out, rank)` row-major (`U[n, i, k]`), exactly the harvest
    // shard's `U`; `fisher_mass_residual` is the per-row truncation diagnostic
    // `trace(G_n) − Σ_{k≤r} λ_k` that rides into the report so a too-small rank is
    // visible, not silent. Absent ⇒ the bit-identical Euclidean / isotropic path.
    fisher_u: Option<ArrayView3<'_, f64>>,
    fisher_mass_residual: Option<ArrayView1<'_, f64>>,
    // Harvest provenance (#980): which output-Fisher `RowMetric` to install when
    // `fisher_u` is present — same-position `"output_fisher"` (default) or
    // forward-looking `"output_fisher_downstream"`. Gauge/lens consume either
    // unchanged.
    fisher_provenance: Option<&str>,
    // Required factor operator status; never reconstructed from rank or trace.
    fisher_factor_kind: Option<&str>,
    // Per-row design-honesty reconstruction weights (#977). When present, the
    // length-`n_obs` `√w` reweighting installed via `set_row_loss_weights`
    // scales every per-row reconstruction loss before the inner joint fit and
    // outer ρ selection. Uniform / absent ⇒ the bit-identical unweighted path.
    row_loss_weights: Option<ArrayView1<'_, f64>>,
    // Per-fit separation barrier. `None` selects the native data-derived default.
    separation_barrier_strength_override: Option<f64>,
    gpu_policy: gam::gpu::GpuPolicy,
    promote_from_residual: bool,
    // Explicit composable stages (#2267). The public default is the direct fit;
    // structure search and each structured-residual likelihood refit are opt-in.
    run_structure_search: bool,
    structured_residual_passes: usize,
) -> PyResult<Py<PyDict>> {
    let analytic_penalties: Option<serde_json::Value> = match analytic_penalties {
        Some(s) => Some(serde_json::from_str(&s).map_err(serde_json_error_to_pyerr)?),
        None => None,
    };
    let (n_obs, p_out) = z_view.dim();
    let max_atom_dim = geometry_plans
        .iter()
        .map(SaeAtomGeometryPlan::latent_dim)
        .max()
        .ok_or_else(|| py_value_error("sae_manifold_fit: geometry_plans is empty".to_string()))?;
    // Registry descriptor parsing remains boundary marshalling because the JSON
    // descriptor builder lives above gam-sae. Every seed decision after this
    // point is owned by the typed gam-sae entry.
    let total_basis = geometry_plans
        .iter()
        .map(SaeAtomGeometryPlan::basis_size)
        .try_fold(0usize, |total, width| {
            total
                .checked_add(width?)
                .ok_or_else(|| "sae_manifold_fit: total basis width overflowed".to_string())
        })
        .map_err(py_value_error)?;
    let mut latent_blocks = serde_json::Map::new();
    latent_blocks.insert(
        "t".into(),
        serde_json::json!({"name": "t", "n": n_obs, "d": max_atom_dim}),
    );
    latent_blocks.insert(
        "beta".into(),
        serde_json::json!({"name": "beta", "n": p_out, "d": total_basis}),
    );
    let latent_payload = serde_json::Value::Object(latent_blocks);
    let registry = build_analytic_penalty_registry_from_json(
        Some(&latent_payload),
        analytic_penalties.as_ref(),
    )
    .map_err(py_value_error)?;

    let assignment = SaeFitAssignmentKind::from_tag(&assignment_kind).map_err(py_value_error)?;
    let temperature_schedule =
        gumbel_temperature_schedule_from_pydict(gumbel_schedule).map_err(py_value_error)?;
    let fisher_metric = match fisher_u {
        Some(factors) => Some(
            SaeFisherRowMetricRequest::from_tag(
                factors,
                n_obs,
                p_out,
                fisher_provenance,
                fisher_factor_kind,
                fisher_mass_residual.as_ref().map(|mass| mass.view()),
            )
            .map_err(py_value_error)?,
        ),
        None => None,
    };
    let seed = build_sae_fit_seed(SaeFitSeedRequest {
        target: z_view,
        geometry_plans,
        basis_values,
        basis_jacobian,
        decoder_coefficients,
        smooth_penalties,
        initial_logits,
        initial_coords,
        alpha,
        tau,
        learnable_alpha,
        assignment_kind: assignment,
        sparsity_strength,
        smoothness,
        max_iter,
        learning_rate,
        ridge_ext_coord,
        ridge_beta,
        top_k,
        threshold: threshold_gate_threshold,
        seed_refine_routing,
        fit_config: gam_sae::manifold::SaeFitConfig {
            separation_barrier_strength_override,
            gpu_policy,
        },
        temperature_schedule,
        fisher_metric,
        row_loss_weights,
        registry: &registry,
    })
    .map_err(py_value_error)?;
    let SaeFitSeedReport {
        base_term,
        initial_rho: init_rho,
        isometry_pin_active,
        metric_provenance,
    } = seed;

    // The typed gam-sae seed entry above owns construction and validation. Every
    // fit, structured-residual pass, evidence-guarded structure move,
    // certificate and diagnostic below belongs to gam-sae's
    // single typed orchestration entry (#2236).
    let cancel_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let request = gam_sae::manifold::SaeFitRequest {
        reconstruction_optimism_folds: None,
        base_term,
        target: z_view.to_owned(),
        registry,
        initial_rho: init_rho,
        max_iter,
        learning_rate,
        ridge_ext_coord,
        ridge_beta,
        alpha,
        isometry_pin_active,
        metric_provenance,
        promote_from_residual,
        run_structure_search,
        run_outer_rho_search: true,
        structured_residual_passes,
        cancel: Some(std::sync::Arc::clone(&cancel_flag)),
    };
    let report = run_sae_fit_interruptible(py, "gam-sae-fit", &cancel_flag, move || {
        gam_sae::manifold::run_sae_manifold_fit(request)
    })?
    .map_err(|err| sae_fit_error_to_pyerr(py, err))?;
    let report = match report {
        gam_sae::manifold::SaeFitOutcome::Manifold(report) => report,
        gam_sae::manifold::SaeFitOutcome::Null(report) => {
            let out = PyDict::new(py);
            out.set_item("model_kind", "tier0_null")?;
            out.set_item("training_mean", report.training_mean.into_pyarray(py))?;
            out.set_item("fitted", report.fitted.into_pyarray(py))?;
            out.set_item("residual_sum_squares", report.residual_sum_squares)?;
            out.set_item("reconstruction_r2", report.reconstruction_r2)?;
            out.set_item("metric_provenance", report.metric_provenance)?;
            out.set_item(
                "vanished_atoms",
                report.vanished_atoms.iter().collect::<Vec<_>>(),
            )?;
            out.set_item("chosen_k", 0usize)?;
            return Ok(out.unbind());
        }
    };
    let out = PyDict::new(py);
    sae_fit_report_into_dict(
        py,
        &out,
        report,
        p_out,
        assignment_kind,
        top_k,
        fisher_mass_residual,
    )?;
    Ok(out.unbind())
}

/// Serialize a completed [`gam_sae::manifold::SaeFitReport`] into the
/// shared result-dict shape the python `ManifoldSAE.from_payload` boundary reads.
///
/// Both producers of a fitted SAE payload write through this one function:
/// `sae_manifold_fit_inner` (a fresh fit) and `sae_manifold_certify_external`
/// (an externally supplied dictionary re-certified in place). It is the pyffi
/// counterpart of gam-sae's `finalize_sae_fit_report` (#2266), which unified the
/// same two entries one layer down where the report is built rather than
/// marshalled.
///
/// Keys are inserted into `out` in the historical order, so a caller with its
/// own *leading* keys (certification's `status` / `is_fit`) sets them before
/// calling rather than after. `p_out` is the ambient output width the
/// rank-reduced decoder covariance is lifted into, `assignment_prior` the
/// canonical assignment tag the fit ran under, and `fisher_mass_residual` the
/// per-row output-Fisher truncation diagnostic, present only when a shard
/// carried one.
fn sae_fit_report_into_dict<'py>(
    py: Python<'py>,
    out: &Bound<'py, PyDict>,
    report: gam_sae::manifold::SaeFitReport,
    p_out: usize,
    assignment_prior: String,
    top_k: Option<usize>,
    fisher_mass_residual: Option<ArrayView1<'_, f64>>,
) -> PyResult<()> {
    let gam_sae::manifold::SaeFitReport {
        term,
        rho,
        loss,
        penalized_quasi_laplace_criterion,
        assignments,
        fitted,
        active_mask,
        reconstruction_r2,
        reconstruction_optimism_reference,
        outer_termination,
        shape_uncertainty,
        metric_provenance,
        structured_residual_diagnostics,
        trust_diagnostics,
        fit_diagnostics,
        amortized_encoder_consistency,
        certificate_ledger,
        structure_search_json,
        structure_certificate_json,
        migration,
        reported_log_alpha,
        chart_degeneracy,
    } = report;

    // #977 variable-K boundary: structure search may grow or shrink the seed
    // dictionary, so every per-atom payload vector is re-derived from the
    // returned term rather than the caller's now-stale seed metadata.
    let k_atoms = term.k_atoms();
    let atom_basis: Vec<String> = term
        .atoms
        .iter()
        .map(|atom| sae_atom_basis_kind_name(atom.basis_kind()))
        .collect();
    let atom_dim: Vec<usize> = term.atoms.iter().map(|atom| atom.latent_dim()).collect();
    let log_ard_py = PyList::empty(py);
    for atom_log_ard in &rho.log_ard {
        log_ard_py.append(atom_log_ard.clone().into_pyarray(py))?;
    }
    // #2015/#2271 — Tier-0 input STANDARDIZATION divides every fit input
    // column by its centered RMS `σ_c`, so the term's decoder (and every
    // quantity the decoder feeds — its covariance, the closed-form shape
    // bands) lives in that standardized frame, not the physical output
    // units the persisted artifact promises (`decoder_coefficients` doc:
    // "the atom's fitted radial scale... persisted predictions read this
    // decoder directly"). This is the ONE crossing from the internal fit
    // frame to the persisted/exposed frame (feeds both the live in-memory
    // `ManifoldSAE` and its save/load payload, since they share the same
    // struct), so lifting here — multiplying every per-channel quantity by
    // `σ_c` — makes decoder_B, decoder_covariance, and the shape bands
    // physical everywhere downstream, OOS included, with no separate
    // `tier0_scale` persisted field required (unlike the additive `μ`,
    // which is a whole-model constant applied once outside any atom).
    let tier0_scale = term.tier0_scale().cloned();
    let atoms_py = PyList::empty(py);
    for atom_idx in 0..k_atoms {
        let atom = &term.atoms[atom_idx];
        let atom_dict = PyDict::new(py);
        let mut decoder_physical = atom.full_width_decoder();
        if let Some(sigma) = tier0_scale.as_ref() {
            for mut row in decoder_physical.rows_mut() {
                row *= sigma;
            }
        }
        atom_dict.set_item(
            // Expand the fit-internal rank-reduced frame before crossing the
            // Python boundary. All consumers receive the physical `M × p` decoder.
            "decoder_B",
            decoder_physical.into_pyarray(py),
        )?;
        atom_dict.set_item("basis_kind", atom_basis[atom_idx].clone())?;
        atom_dict.set_item("basis_centers", py.None())?;
        atom_dict.set_item(
            "on_atom_coords_t",
            term.assignment.coords[atom_idx]
                .as_matrix()
                .into_pyarray(py),
        )?;
        // #2081 — the honest arc-length coordinate `u_arc = s(t_i)/L` alongside
        // the raw (gauge-arbitrary) `on_atom_coords_t`. Pulled from the
        // coordinate-fidelity certificate the fit diagnostics just built, so it
        // reflects the FINAL reported chart regardless of whether the mutating
        // canonicalization committed. `None` for atoms without a d=1 chart or a
        // degenerate chart (verdict `degenerate`) — a coordinate consumer must
        // then read the certificate `verdict` and refuse rather than substitute
        // the raw `t` as if it were an angle.
        match fit_diagnostics
            .coordinate_fidelity
            .get(atom_idx)
            .and_then(|entry| entry.as_ref())
            .and_then(|fid| fid.coords_u_arc.as_ref())
        {
            Some(u_arc) => {
                atom_dict.set_item("on_atom_coords_u_arc", u_arc.clone().into_pyarray(py))?
            }
            None => atom_dict.set_item("on_atom_coords_u_arc", py.None())?,
        }
        atom_dict.set_item(
            "assignments_z",
            assignments.column(atom_idx).to_owned().into_pyarray(py),
        )?;
        atom_dict.set_item("active_dim", atom_dim[atom_idx])?;
        // Posterior shape uncertainty for this atom: φ-scaled decoder
        // covariance Cov(β_k) and the closed-form ambient band (coords / mean /
        // per-channel sd) along the atom's on-atom coordinates.
        //
        // Exact joint bands are present when the execution plan exposes their
        // Schur factor. Streaming-unavailable bands remain absent; no alternate
        // per-atom covariance is substituted.
        if let Some(unc) = shape_uncertainty.atoms.get(atom_idx) {
            // Omitted (not set) when the framed atoms' dense covariances do not fit
            // the memory governor's single-materialization cap — the python reader
            // treats the key as optional and the band quantities below remain exact.
            if let Some(cov) = &unc.decoder_covariance {
                // #2135 — the emitted decoder is the FULL-width `M × p` block, so
                // its covariance must live in the same `M`-frame. For a #1117
                // rank-reduced atom the assembled covariance is the reduced
                // `(r·p)²`; lift it by the `(Q ⊗ I_p)` congruence to the exact
                // `(M·p)²` posterior of `Q B̃`. Identity clone for un-reduced atoms.
                let mut cov_full = atom
                    .lift_reduced_decoder_covariance(cov, p_out)
                    .map_err(py_value_error)?;
                // #2015/#2271 — same physical-frame lift as `decoder_B`. The flat
                // layout is basis-major (`b*p_out + c`), so channel `c`'s
                // congruence factor `σ_c` hits every entry whose row OR column
                // index falls in channel `c`; `(D ⊗ I)ᵀ Cov (D ⊗ I)` with
                // `D = diag(σ)` reduces to `Cov[i,j] *= σ_{i mod p} * σ_{j mod p}`.
                if let Some(sigma) = tier0_scale.as_ref() {
                    let m_p = cov_full.nrows();
                    for i in 0..m_p {
                        let si = sigma[i % p_out];
                        for j in 0..m_p {
                            cov_full[[i, j]] *= si * sigma[j % p_out];
                        }
                    }
                }
                atom_dict.set_item("decoder_covariance", cov_full.into_pyarray(py))?;
            }
            match (&unc.band_coords, &unc.band_mean, &unc.band_sd) {
                (Some(coords), Some(mean), Some(sd)) => {
                    // #2933 F41 — the row-sandwich band accompanies every
                    // model-based band; it is a covariance of the same decoder, so
                    // the physical-frame lift scales it by the same `σ_c`.
                    let robust = unc.band_sd_robust.as_ref().map_err(|reason| {
                        py_value_error(format!(
                            "atom {atom_idx} has a joint shape band but no robust band: {reason:?}"
                        ))
                    })?;
                    atom_dict.set_item("shape_band_coords", coords.clone().into_pyarray(py))?;
                    let mut band_mean = mean.clone();
                    let mut band_sd = sd.clone();
                    let mut band_sd_robust = robust.clone();
                    if let Some(sigma) = tier0_scale.as_ref() {
                        for mut row in band_mean.rows_mut() {
                            row *= sigma;
                        }
                        for mut row in band_sd.rows_mut() {
                            row *= sigma;
                        }
                        for mut row in band_sd_robust.rows_mut() {
                            row *= sigma;
                        }
                    }
                    atom_dict.set_item("shape_band_mean", band_mean.into_pyarray(py))?;
                    atom_dict.set_item("shape_band_sd", band_sd.into_pyarray(py))?;
                    atom_dict.set_item("shape_band_sd_robust", band_sd_robust.into_pyarray(py))?;
                }
                (None, None, None) => {}
                _ => {
                    return Err(py_value_error(format!(
                        "atom {atom_idx} has a partial shape-uncertainty band"
                    )));
                }
            }
        }
        atoms_py.append(atom_dict)?;
    }

    out.set_item("atoms", atoms_py)?;
    out.set_item("assignments_z", assignments.into_pyarray(py))?;
    out.set_item("logits", term.assignment.logits.clone().into_pyarray(py))?;
    out.set_item("atom_active_mask", active_mask)?;
    out.set_item("fitted", fitted.into_pyarray(py))?;
    out.set_item("reconstruction_r2", reconstruction_r2)?;
    // #2691 — the CHART's own health, per atom and axis, measured in the axis's
    // own manifold and never through the reconstruction. A caller that wants to
    // know whether the returned coordinate is a coordinate reads this; it must
    // not read `reconstruction_r2`, which orders these states wrongly (#2691
    // measured a fully collapsed chart at a HIGHER explained variance than a
    // partially collapsed one).
    {
        // Read the CARRIED report, not a recomputation off `term`: the dict must
        // publish the value this fit actually produced, and a field the struct
        // carries but no consumer reads is dead by construction (#2280).
        let chart = chart_degeneracy;
        let block = PyDict::new(py);
        block.set_item(
            "atom",
            chart.axes.iter().map(|axis| axis.atom).collect::<Vec<_>>(),
        )?;
        block.set_item(
            "axis",
            chart.axes.iter().map(|axis| axis.axis).collect::<Vec<_>>(),
        )?;
        block.set_item(
            "period",
            chart
                .axes
                .iter()
                .map(|axis| axis.period)
                .collect::<Vec<_>>(),
        )?;
        block.set_item(
            "dispersion",
            chart
                .axes
                .iter()
                .map(|axis| axis.dispersion)
                .collect::<Vec<_>>(),
        )?;
        block.set_item(
            "floor",
            chart.axes.iter().map(|axis| axis.floor).collect::<Vec<_>>(),
        )?;
        block.set_item(
            "resolved_points",
            chart
                .axes
                .iter()
                .map(|axis| axis.resolved_points)
                .collect::<Vec<_>>(),
        )?;
        block.set_item(
            "degenerate",
            chart
                .axes
                .iter()
                .map(|axis| axis.degenerate())
                .collect::<Vec<_>>(),
        )?;
        block.set_item("atoms_without_a_chart", chart.atoms_without_a_chart())?;
        block.set_item(
            "measure",
            "periodic axis: circular variance 1 - |mean exp(i*2*pi*t/P)|;              euclidean axis: standard deviation. Floor = the dispersion rows              that are the same point up to f64 representation would show.",
        )?;
        out.set_item("chart_degeneracy", block)?;
    }
    // The optimism reference travels as its own dict so the three numbers stay
    // together: a `cross_fit` without the `naive` it is compared against, or an
    // `optimism` without the fold count behind it, is not interpretable.
    // Absent (not null-filled) when the caller did not ask for it.
    if let Some(reference) = reconstruction_optimism_reference {
        let block = PyDict::new(py);
        block.set_item("naive", reference.naive)?;
        block.set_item("cross_fit", reference.cross_fit)?;
        block.set_item("optimism", reference.optimism)?;
        block.set_item("per_fold", reference.per_fold)?;
        // Names what was cross-fitted. This is the matched-dimension LINEAR
        // comparator, not the SAE itself, and a consumer that reports it as the
        // SAE's own optimism is reading it wrong.
        block.set_item("comparator", "matched_dimension_linear_subspace")?;
        out.set_item("reconstruction_optimism_reference", block)?;
    }
    // #2023 Increment 5 — the Tier-0 shared mean the ONE fit entry peeled off the
    // raw target, now carried on the fitted artifact (`p`-vector μ) so a Python
    // consumer reconstructing from the per-atom `decoder_B` (which fit the DE-MEANED
    // target `Z − μ`) can add it back and be self-contained; `fitted` above already
    // includes it. `None` when the target was already centered upstream and no mean
    // was installed.
    match term.tier0_mean() {
        Some(mean) => out.set_item("tier0_mean", mean.clone().into_pyarray(py))?,
        None => out.set_item("tier0_mean", py.None())?,
    }
    // Tier-0 per-column scale σ (input standardization): the fit ran on
    // `(Z − μ)/σ`, so a Python consumer reconstructing from the per-atom
    // `decoder_B` must lift back `μ + σ ⊙ x̂`; `fitted` above already includes
    // it. `None` on the unstandardized path (behavior/crosscoder fits,
    // caller-centered targets).
    match term.tier0_scale() {
        Some(scale) => out.set_item("tier0_scale", scale.clone().into_pyarray(py))?,
        None => out.set_item("tier0_scale", py.None())?,
    }
    // #2235 — outer-search accounting for the CONVERGED fit (the only kind
    // that exists: non-convergence raises a typed error before a fit is
    // minted — the forcing-function contract, see SPEC).
    {
        let termination = PyDict::new(py);
        // #2235/#2241 — which certificate concluded the outer search; the wire
        // names are owned by the Rust enums (SaeOuterVerdict/OuterConvergedVia
        // as_str) — the binding marshals, it does not map.
        termination.set_item("verdict", outer_termination.verdict.as_str())?;
        termination.set_item("evals", outer_termination.evals)?;
        termination.set_item(
            "evals_since_improvement",
            outer_termination.evals_since_improvement,
        )?;
        termination.set_item("wall_seconds", outer_termination.wall.as_secs_f64())?;
        out.set_item("termination", termination)?;
    }
    // Distinct scalars with distinct semantics: the ordinary penalized loss and
    // the terminal penalized quasi-Laplace criterion are never conflated.
    sae_set_penalized_loss_items(out, &loss, "penalized_loss_score")?;
    out.set_item(
        "penalized_quasi_laplace_criterion",
        penalized_quasi_laplace_criterion,
    )?;
    out.set_item("log_alpha", reported_log_alpha)?;
    // Persist the terminal native smoothing coordinates verbatim.
    out.set_item("log_lambda_smooth", rho.log_lambda_smooth.clone())?;
    // #2132 — the terminal REML-selected sparsity strength, alongside the
    // per-atom `log_lambda_smooth` / `log_ard` above. The OOS fixed-decoder
    // encode (`sae_manifold_predict_oos`) must optimize the SAME penalized
    // objective the training state converged under; without this key Python
    // could only feed the INITIAL `sparsity_strength` back in, so the OOS
    // Newton solve descended a different objective and walked the warm-started
    // trained optimum away from itself (the cold re-encode collapse).
    out.set_item("log_lambda_sparse", rho.log_lambda_sparse)?;
    out.set_item("log_ard", log_ard_py)?;
    out.set_item("assignment_prior", assignment_prior)?;
    out.set_item(
        "solver_plan",
        sae_streaming_plan_to_pydict(
            py,
            term.streaming_plan()
                .map_err(pyo3::exceptions::PyRuntimeError::new_err)?,
        )?,
    )?;
    out.set_item(
        "diagnostics",
        sae_trust_diagnostics_dict(py, &trust_diagnostics)?,
    )?;
    // Raw output-frame reconstruction noise variance per scalar observation. The
    // decoder covariances above are scaled by the likelihood-frame dispersion,
    // which under a whitening metric is dimensionless and differs from this.
    out.set_item(
        "dispersion",
        shape_uncertainty.dispersion.raw_output_noise_variance,
    )?;
    // #2933 F33 — which operator the decoder covariances invert, or why every
    // per-atom band above is absent. The wire names are owned by the Rust enum.
    out.set_item(
        "shape_covariance_operator",
        shape_uncertainty.operator.as_str(),
    )?;
    // #2900 — why the learned frames are held fixed (`None` unless they are). The
    // integrated covariance is admitted on host memory, so a result names its
    // conditioning and the reason instead of silently reporting the smaller one.
    out.set_item(
        "shape_covariance_frame_conditioning_reason",
        shape_uncertainty.operator.frame_conditioning_reason(),
    )?;
    // Provenance of the per-row inner product the fit installed (#980). Object 4
    // reads this to certify which metric the gauge pulled back through:
    // "Euclidean" (no shard, bit-identical isotropic path) or "OutputFisher"
    // (a WP-D shard was supplied and `RowMetric::OutputFisher` was installed).
    out.set_item("metric_provenance", metric_provenance)?;
    out.set_item(
        "structured_residual_diagnostics",
        structured_residual_pass_diagnostics_dict(py, &structured_residual_diagnostics)?,
    )?;
    // Truncation diagnostic: per-row output-Fisher mass `trace(G_n) − Σ_{k≤r} λ_k`
    // that fell off the captured rank-r subspace. Surfaced so a too-small rank is
    // visible, not silent. Present only when a Fisher shard with a mass_residual
    // was supplied.
    if let Some(mr) = fisher_mass_residual {
        out.set_item("fisher_mass_residual", mr.to_owned().into_pyarray(py))?;
    }
    // Additive post-fit diagnostics (#980): the two-score per-atom lens and the
    // residual-gauge certificate. Both are read through the same single metric;
    // coupling is `None` (NaN array entries) under a Euclidean / no-harvest
    // provenance, and the gauge is then certified under Euclidean provenance.
    out.set_item(
        "atom_two_lens",
        sae_atom_two_lens_dict(py, &fit_diagnostics.atom_two_lens)?,
    )?;
    out.set_item(
        "residual_gauge",
        sae_residual_gauge_dict(py, &fit_diagnostics.residual_gauge)?,
    )?;
    // #1026 — the load-bearing curved-vs-linear hybrid-split verdict: per d=1
    // atom, whether its fitted curved image beats its straight (linear
    // special-case) secant on the common rank-aware quasi-Laplace scale. Present
    // whenever the post-fit pass adjudicated at least one eligible atom; absent
    // for dictionaries with no eligible d=1 atom (nothing to split).
    if let Some(report) = term.hybrid_split_report() {
        out.set_item("hybrid_split", sae_hybrid_split_dict(py, report)?)?;
    }
    let cotrain = PyDict::new(py);
    cotrain.set_item(
        "recon_consistency",
        amortized_encoder_consistency.recon_consistency,
    )?;
    cotrain.set_item(
        "unconverged_fraction",
        amortized_encoder_consistency.unconverged_fraction,
    )?;
    cotrain.set_item("n_unconverged", amortized_encoder_consistency.n_unconverged)?;
    cotrain.set_item("n_encodes", amortized_encoder_consistency.n_encodes)?;
    out.set_item("cotrain", cotrain)?;
    if let Some(report) = &fit_diagnostics.incoherence_report {
        out.set_item("curvature_report", sae_curvature_report_dict(py, report)?)?;
        out.set_item(
            "incoherence_report",
            sae_incoherence_report_dict(py, report)?,
        )?;
    }
    // #1097 — per-atom Riesz-debiased smooth-functional inference
    // (peak-vs-mode contrast, on-fit decoder-variation norm, data-averaged value;
    // each a plug-in + one-step-debiased POINT estimate with the removed penalty
    // bias — #1115 dropped the coverage-claiming SE/CI). One entry per fitted
    // atom.
    out.set_item(
        "atom_inference",
        sae_atom_inference_list(py, &fit_diagnostics.atom_inference)?,
    )?;
    // #2081 — per-atom chart coordinate-fidelity certificate: the circular
    // coordinate-uniformity statistic (Watson U² + closed-form p-value) against
    // the atom's invariant measure, and the arc-length (unit-speed) defect of the
    // chart parameterization. Always present (one entry per atom); reconstruction
    // EV does not certify coordinate quality.
    out.set_item(
        "coordinate_fidelity",
        sae_coordinate_fidelity_dict(py, &fit_diagnostics.coordinate_fidelity)?,
    )?;
    // #2518 item 2 — per-atom decoded-image embeddedness certificate. The one
    // global statement in this block: everything else here is local or
    // reparameterization-shaped and cannot see a decoder that wraps its ambient
    // image twice.
    out.set_item(
        "decoder_embeddedness",
        sae_decoder_embeddedness_dict(py, &fit_diagnostics.decoder_embeddedness)?,
    )?;
    out.set_item(
        "topology_persistence",
        topology_persistence_ffi::sae_topology_persistence_dict(
            py,
            &fit_diagnostics.topology_persistence,
        )?,
    )?;
    out.set_item(
        "certificates",
        certificate_ledger_dict(py, &certificate_ledger)?,
    )?;
    let geometry_plans = sae_fitted_atom_plans(&term)
        .map_err(py_value_error)?
        .into_iter()
        .map(|plan| plan.into_geometry())
        .collect::<Vec<_>>();
    let geometry_value = serde_json::to_value(geometry_plans)
        .map_err(|error| py_value_error(format!("failed to serialize geometry plans: {error}")))?;
    out.set_item("geometry_plans", json_value_to_py(py, &geometry_value)?)?;

    // Contract keys the python `ManifoldSAE.from_payload` boundary reads
    // unconditionally (tightened in 23db2c80a, which rejected stale payload
    // shapes python-side without adding the producer side): the fitted atom
    // count, and whether OOS encode projects each row onto its single
    // top-mass atom (true exactly for `top_k == 1`, mirroring the fit-time
    // assignment-support projection the payload's `fitted` was computed with).
    out.set_item("chosen_k", k_atoms)?;
    out.set_item("oos_projection_top1", top_k == Some(1))?;
    // #997 — the evidence-guarded structure-search honesty surface: the per-round
    // SearchLedger (every harvested move in canonical order with its e-gate
    // verdict) plus the joint fit's collapse events, serialized as JSON. Present
    // whenever the structure search genuinely ran; the value is the
    // certificate of which dictionary moves the held-out data does and does not
    // support — an all-contested ledger is the common, conservative outcome.
    // #2023 acceptance: every co-collapse event the fit recorded, on the default
    // fit and not only inside a structure-search ledger. A `Terminal` event is a
    // death; a `Reseeded` event re-seeds an existing atom, and the reseed names its
    // source (graph harmonics or worst-reconstructed rows) in the log.
    let collapse_events = serde_json::to_value(term.collapse_events()).map_err(|error| {
        py_value_error(format!("failed to serialize collapse events: {error}"))
    })?;
    out.set_item("collapse_events", json_value_to_py(py, &collapse_events)?)?;
    // #2023 criterion 3: the fit's migration account on every fit, the nursery's
    // promotions and the structure search's moves.
    out.set_item("migration", json_value_to_py(py, &migration.to_json())?)?;
    match structure_search_json {
        Some(json) => out.set_item("structure_search", json)?,
        None => out.set_item("structure_search", py.None())?,
    }
    match structure_certificate_json {
        Some(json) => out.set_item("structure_certificate", json)?,
        None => out.set_item("structure_certificate", py.None())?,
    }
    Ok(())
}

/// Build the result-dict entry for the honest SAE trust diagnostics (#1005).
fn sae_trust_diagnostics_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::manifold::SaeTrustDiagnostics,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let atoms = PyList::empty(py);
    for atom in &report.atoms {
        let atom_dict = PyDict::new(py);
        atom_dict.set_item("trust_score", atom.trust_score)?;
        atom_dict.set_item("sigma_min_tangent", atom.sigma_min_tangent)?;
        atom_dict.set_item("sigma_max_tangent", atom.sigma_max_tangent)?;
        atom_dict.set_item("tangent_condition_score", atom.tangent_condition_score)?;
        atom_dict.set_item("coverage", atom.coverage)?;
        atom_dict.set_item("activation_frequency", atom.activation_frequency)?;
        atom_dict.set_item("untyped", atom.untyped)?;
        atom_dict.set_item("active_token_count", atom.active_token_count)?;
        atoms.append(atom_dict)?;
    }
    d.set_item(
        "atom_trust",
        Array1::from_vec(report.atom_trust.clone()).into_pyarray(py),
    )?;
    d.set_item("atoms", atoms)?;
    Ok(d)
}

/// Build the result-dict entry for the two-score per-atom lens
/// ([`gam_sae::inference::atom_lens::AtomTwoLensReport`]). Per-atom presence /
/// coupling / discrepancy arrays plus the coupling provenance string. Optional
/// native values remain Python ``None`` when the behavioral axis is unavailable.
fn sae_atom_two_lens_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::inference::atom_lens::AtomTwoLensReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let names = PyList::empty(py);
    let mut presence = Vec::with_capacity(report.atoms.len());
    let mut presence_norm = Vec::with_capacity(report.atoms.len());
    let mut coupling = Vec::with_capacity(report.atoms.len());
    let mut coupling_norm = Vec::with_capacity(report.atoms.len());
    let mut discrepancy = Vec::with_capacity(report.atoms.len());
    for atom in &report.atoms {
        names.append(atom.name.clone())?;
        presence.push(atom.presence);
        presence_norm.push(atom.presence_normalized);
        coupling.push(atom.coupling);
        coupling_norm.push(atom.coupling_normalized);
        discrepancy.push(atom.discrepancy);
    }
    d.set_item("names", names)?;
    d.set_item("presence", Array1::from_vec(presence).into_pyarray(py))?;
    d.set_item(
        "presence_normalized",
        Array1::from_vec(presence_norm).into_pyarray(py),
    )?;
    d.set_item("coupling", coupling)?;
    d.set_item("coupling_normalized", coupling_norm)?;
    d.set_item("discrepancy", discrepancy)?;
    d.set_item("coupling_available", report.coupling_available())?;
    d.set_item(
        "coupling_provenance",
        report.coupling_provenance.map(|p| format!("{p:?}")),
    )?;
    Ok(d)
}

/// Render a single [`gam::inference::certificates::EvidenceValue`] to a Python
/// object (scalar / int / bool / str / list-of-float).
fn certificate_evidence_value<'py>(
    py: Python<'py>,
    value: &gam::inference::certificates::EvidenceValue,
) -> PyResult<pyo3::Bound<'py, pyo3::PyAny>> {
    use gam::inference::certificates::EvidenceValue;
    Ok(match value {
        EvidenceValue::Scalar(v) => (*v).into_bound_py_any(py)?,
        EvidenceValue::Integer(v) => (*v).into_bound_py_any(py)?,
        EvidenceValue::Flag(v) => (*v).into_bound_py_any(py)?,
        EvidenceValue::Text(v) => v.as_str().into_bound_py_any(py)?,
        EvidenceValue::Vector(v) => v.clone().into_bound_py_any(py)?,
    })
}

/// Render a [`gam::inference::certificates::CertificateLedger`] as ONE coherent
/// `certificates` payload block (task #16): a dict keyed by claim id, each entry
/// `{claim, verdict, certified, evidence{...}}`, plus a top-level `overall`
/// conservative roll-up verdict (the weakest member). This is the program's
/// single inspectable cross-certificate verdict artifact. Detailed feature
/// reports remain separate because their rich per-atom payloads are not aliases
/// of this generic claim/evidence schema.
fn certificate_ledger_dict<'py>(
    py: Python<'py>,
    ledger: &gam::inference::certificates::CertificateLedger,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    // The conservative roll-up: weakest verdict across every recorded claim
    // (Unavailable on an empty ledger). One number answering "did everything
    // this fit could certify, certify?" — never stronger than its weakest claim.
    let overall = ledger.overall();
    out.set_item("overall", overall.label())?;
    out.set_item("overall_certified", overall.is_certified())?;
    let claims = PyDict::new(py);
    for entry in ledger.entries() {
        let claim_dict = PyDict::new(py);
        claim_dict.set_item("claim", &entry.claim.statement)?;
        claim_dict.set_item("verdict", entry.verdict.label())?;
        claim_dict.set_item("certified", entry.verdict.is_certified())?;
        let evidence = PyDict::new(py);
        for (key, value) in &entry.evidence {
            evidence.set_item(*key, certificate_evidence_value(py, value)?)?;
        }
        claim_dict.set_item("evidence", evidence)?;
        claims.set_item(entry.claim.id, claim_dict)?;
    }
    out.set_item("claims", claims)?;
    Ok(out)
}

/// Build the result-dict entry for the #1026 hybrid curved-vs-linear split
/// ([`gam_sae::hybrid_split::SaeHybridSplitReport`]). One per-atom
/// verdict (curved vs linear, the evidence margin, the fitted turning Θ that
/// decided it) plus the dictionary-level aggregates the EV-vs-Θ frontier reports
/// against. Honest by construction: a curved atom that does not beat its straight
/// secant on evidence is reported as collapsed to the linear tail.
fn sae_hybrid_split_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::hybrid_split::SaeHybridSplitReport,
) -> PyResult<Bound<'py, PyDict>> {
    use gam::solver::evidence::HybridAtomParam;
    let d = PyDict::new(py);
    d.set_item("curved_atom_count", report.selection.curved_atom_count)?;
    d.set_item("linear_atom_count", report.selection.linear_atom_count())?;
    d.set_item(
        "total_negative_log_evidence",
        report.selection.total_negative_log_evidence,
    )?;
    d.set_item("total_parameters", report.selection.total_parameters)?;
    d.set_item("is_pure_linear", report.selection.is_pure_linear())?;
    d.set_item("is_pure_curved", report.selection.is_pure_curved())?;
    d.set_item(
        "envelope_note",
        "chart_efficiency_eta = EV_curved / EV_lin(top-M). Eta near 1 means \
         the K=1 chart is at the top-M \
         linear information ceiling; much below 1 means convergence headroom. \
         Curvature-is-identifiability is a claim about sparse sums of charts \
         over strata, so K=1 on the raw stream is the wrong test; compare \
         curved vs linear at matched parameter count within strata, as in the \
         wall-closure experiment.",
    )?;
    let atoms = PyList::empty(py);
    for verdict in &report.verdicts {
        let a = PyDict::new(py);
        a.set_item("atom", &verdict.atom_name)?;
        a.set_item("kept_curved", verdict.kept_curved)?;
        let param = match verdict.choice.param {
            HybridAtomParam::Linear => "linear".to_string(),
            HybridAtomParam::Curved { latent_dim } => format!("curved(d={latent_dim})"),
        };
        a.set_item("parameterization", param)?;
        a.set_item(
            "negative_log_evidence",
            verdict.choice.negative_log_evidence,
        )?;
        a.set_item("num_parameters", verdict.choice.num_parameters)?;
        a.set_item(
            "curved_evidence_margin",
            verdict.choice.curved_evidence_margin,
        )?;
        match verdict.choice.curved_turning {
            Some(theta) => a.set_item("fitted_turning", theta)?,
            None => a.set_item("fitted_turning", py.None())?,
        }
        // Per-atom IN-SAMPLE leave-one-atom-out explained-variance contribution
        // `ΔEV_k = EV(full) − EV(full∖{k})` — the EV axis of the #1026 (Θ, ΔEV)
        // frontier. Computed during fit on the TRAINING reconstruction target
        // (`per_atom_loao_explained_variance(target, rho)` in
        // `compute_hybrid_split_report`), so it is an in-sample LOAO ΔEV, NOT a
        // held-out generalization number (#1226).
        match verdict.train_loao_delta_ev {
            Some(dev) => a.set_item("train_loao_delta_ev", dev)?,
            None => a.set_item("train_loao_delta_ev", py.None())?,
        }
        match verdict.curved_ev {
            Some(ev) => a.set_item("curved_ev", ev)?,
            None => a.set_item("curved_ev", py.None())?,
        }
        match verdict.topm_linear_ev {
            Some(ev) => a.set_item("topm_linear_ev", ev)?,
            None => a.set_item("topm_linear_ev", py.None())?,
        }
        match verdict.curved_vs_envelope_ratio {
            Some(ratio) => a.set_item("curved_vs_envelope_ratio", ratio)?,
            None => a.set_item("curved_vs_envelope_ratio", py.None())?,
        }
        match verdict.chart_efficiency_eta {
            Some(eta) => a.set_item("chart_efficiency_eta", eta)?,
            None => a.set_item("chart_efficiency_eta", py.None())?,
        }
        // #1228 — the fitted straight sub-model `b₀ + (t − t̄)·b₁` for a slot the
        // verdict collapsed to LINEAR. Serialized so a held-out reconstruction
        // (`sae_manifold_predict_oos`) can decode this slot by the SAME straight
        // image the training reconstruction used, instead of the original curved
        // decoder — otherwise train and OOS EV would score different models.
        // `None` for slots that kept the curved parameterization.
        match verdict.linear_image.as_ref() {
            Some(img) => {
                let li = PyDict::new(py);
                li.set_item("atom_idx", img.atom_idx)?;
                li.set_item("t_bar", img.t_bar)?;
                li.set_item("b0", img.b0.clone().into_pyarray(py))?;
                li.set_item("b1", img.b1.clone().into_pyarray(py))?;
                // #1777 — the collapse-rescue projection direction `v` (length p,
                // unit norm), present iff this is a collapse-rescued image. Serialized
                // so a held-out (OOS) term can recompute any row's coordinate as
                // `u_i = <y_i - Σ_{j≠k} f_j(x_i), v>` — the SAME math the train
                // per-row codes were built with — making a rescued atom reconstruct
                // identically train vs held-out. `None` for the ordinary straight
                // image (decoded at the atom's own coordinate).
                match img.v.as_ref() {
                    Some(v) => li.set_item("v", v.clone().into_pyarray(py))?,
                    None => li.set_item("v", py.None())?,
                }
                a.set_item("linear_image", li)?;
            }
            None => a.set_item("linear_image", py.None())?,
        }
        atoms.append(a)?;
    }
    d.set_item("atoms", atoms)?;
    Ok(d)
}

/// Serialize one SAE atom decoder-functional POINT summary (#1097, narrowed
/// under #1115): the plug-in value, the one-step penalty-debiased value, and the
/// removed penalty bias. Deliberately carries NO standard error and NO
/// confidence interval — the conditional-on-generated-regressors variance
/// channel is unmodelled, so any SE would under-cover.
fn sae_atom_functional_estimate_dict<'py>(
    py: Python<'py>,
    estimate: &gam_sae::identifiability::AtomFunctionalEstimate,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("theta_plugin", estimate.theta_plugin)?;
    d.set_item("theta_onestep", estimate.theta_onestep)?;
    d.set_item("penalty_bias", estimate.penalty_bias)?;
    Ok(d)
}

/// Build the result-dict list of per-atom post-PIRLS inference reports (#1097
/// penalty-debiased functional point summaries). One entry per fitted atom;
/// `functionals` is `None` (Python `None`) for atoms whose inner-decoder smooth
/// was not harvestable.
fn sae_atom_inference_list<'py>(
    py: Python<'py>,
    reports: &[gam_sae::identifiability::AtomInferenceReport],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for report in reports {
        let a = PyDict::new(py);
        a.set_item("atom_index", report.atom_index)?;
        a.set_item("atom_name", &report.atom_name)?;
        match &report.functionals {
            Some(f) => {
                let fd = PyDict::new(py);
                match &f.peak_contrast {
                    Some(r) => {
                        fd.set_item("peak_contrast", sae_atom_functional_estimate_dict(py, r)?)?
                    }
                    None => fd.set_item("peak_contrast", py.None())?,
                }
                match &f.decoder_variation_norm {
                    Some(r) => fd.set_item(
                        "decoder_variation_norm",
                        sae_atom_functional_estimate_dict(py, r)?,
                    )?,
                    None => fd.set_item("decoder_variation_norm", py.None())?,
                }
                match &f.average_value {
                    Some(r) => {
                        fd.set_item("average_value", sae_atom_functional_estimate_dict(py, r)?)?
                    }
                    None => fd.set_item("average_value", py.None())?,
                }
                a.set_item("functionals", fd)?;
            }
            None => a.set_item("functionals", py.None())?,
        }
        list.append(a)?;
    }
    Ok(list)
}

/// Build the result-dict entry for the residual-gauge certificate
/// ([`gam_sae::identifiability::ResidualGaugeReport`]). Group signature +
/// per-generator pinned/unpinned verdicts + the metric provenance the
/// certificate was computed in.
fn sae_residual_gauge_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::identifiability::ResidualGaugeReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("group_signature", report.group_signature())?;
    d.set_item(
        "metric_provenance",
        format!("{:?}", report.metric_provenance),
    )?;
    d.set_item("pinning_rank", report.pinning_rank)?;
    // #2757 — never ship the rank without its support: over the whole parameter
    // space, or over the enumerated generator span when the curvature was
    // streamed rather than materialized.
    d.set_item("pinning_rank_support", report.pinning_rank_support.label())?;
    d.set_item("residual_gauge_dim", report.residual_gauge_dim)?;
    d.set_item("diffeomorphism_unpinned", report.diffeomorphism_unpinned)?;
    d.set_item(
        "sym_f_trivial_under_output_fisher",
        report.sym_f_trivial_under_output_fisher,
    )?;
    d.set_item("summary", report.summary.clone())?;
    let generators = PyList::empty(py);
    for g in &report.generators {
        let gd = PyDict::new(py);
        gd.set_item("family", format!("{:?}", g.family))?;
        gd.set_item("description", g.description.clone())?;
        gd.set_item("unpinned", g.unpinned)?;
        gd.set_item("generator_norm", g.generator_norm)?;
        gd.set_item("pinned_energy_fraction", g.pinned_energy_fraction)?;
        gd.set_item("lowering_error_scale", g.lowering_error_scale)?;
        generators.append(gd)?;
    }
    d.set_item("generators", generators)?;
    Ok(d)
}

/// Build the per-atom SAE curvature report (#1099, rescoped under #1115). Each
/// `kappa_hat` is the fitted empirical second-fundamental-form sup-norm bound
/// already computed for the curved-dictionary incoherence report
/// (`DictionaryIncoherenceReport::per_atom_kappa_hat`). It is a descriptive plug-in geometry summary, not an
/// estimand with a profiled criterion: a sup-norm curvature BOUND has no
/// confidence interval, and the delta-method SE that #1099 first shipped was
/// conditioned on the generated latent coordinates as if known (omitting the
/// generated-regressor channel) and under-covered, so #1115 removed it. The
/// schema therefore carries the point bound only — no SE/CI/flatness fields.
fn sae_curvature_report_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::manifold::DictionaryIncoherenceReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "note",
        "SAE per-atom kappa_hat is the fitted empirical second-fundamental-form \
         sup-norm bound (a descriptive plug-in geometry summary); null means the \
         bound is unbounded because the fitted tangent frame is unresolved. It is not an \
         estimand with a confidence interval: a curvature bound has no profiled \
         criterion, so no SE/CI is reported.",
    )?;
    let atoms = PyList::empty(py);
    for (atom_idx, &kappa_hat) in report.per_atom_kappa_hat.iter().enumerate() {
        let a = PyDict::new(py);
        a.set_item("atom", atom_idx)?;
        a.set_item("kappa_hat", kappa_hat)?;
        atoms.append(a)?;
    }
    d.set_item("atoms", atoms)?;
    Ok(d)
}

/// #2081 — build the result-dict entry for the per-atom coordinate-fidelity
/// certificate: the circular coordinate-uniformity statistic (Watson U² +
/// closed-form asymptotic p-value) against the atom's invariant measure, and the
/// arc-length (unit-speed) defect of the chart parameterization. One per-atom
/// entry in atom order; atoms without a `d = 1` circle/interval chart carry a
/// null `topology`.
fn sae_coordinate_fidelity_dict<'py>(
    py: Python<'py>,
    fidelity: &[Option<gam_sae::manifold::AtomCoordinateFidelity>],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "note",
        "SAE per-atom coordinate-fidelity certificate (#2081). `uniformity_statistic` \
         is Watson's U² of the fitted d=1 coordinate against the atom's uniform \
         invariant measure (rotation/reflection invariant); `uniformity_p_value` is its \
         closed-form asymptotic null p-value for circles (small => coordinates flagged \
         non-uniform), and null for intervals whose endpoints were estimated from the \
         same sample. Undefined measurements are represented by null, never NaN. \
         `arclength_defect` is the speed coefficient-of-variation of the decoded curve on \
         a uniform latent grid (0 => arc-length / unit-speed chart; positive => the \
         parameterization squishes arc length, which reconstruction EV cannot see). \
         `verdict` is the certified reading rule: `arclength_honest` (read the raw \
         `on_atom_coords_t`), `recoverable_via_arclength` (read `coords_u_arc` instead — \
         the raw chart squishes arc length but the honest coordinate is recoverable), or \
         `degenerate` (the chart collapses; refuse — no faithful coordinate exists). \
         `certified` is `verdict != degenerate`. `coords_u_arc` is the honest arc-length \
         coordinate s(t_i)/L in [0,1) for every fitted row (a pure read, computed \
         regardless of whether the decoder-mutating canonicalization committed); \
         `raw_arclength_defect_{rms,max}` is the (circular) raw-vs-`u_arc` distance at the \
         data rows after best O(2) gauge alignment; `min_speed_over_mean` / \
         `max_speed_over_mean` / `log_speed_rms` summarize the decoder-speed profile. \
         Entries with null `topology` carry no d=1 chart.",
    )?;
    let atoms = PyList::empty(py);
    for (atom_idx, entry) in fidelity.iter().enumerate() {
        let a = PyDict::new(py);
        a.set_item("atom", atom_idx)?;
        match entry {
            Some(fid) => {
                a.set_item("topology", fid.topology)?;
                a.set_item("uniformity_statistic", fid.uniformity_statistic)?;
                a.set_item("uniformity_p_value", fid.uniformity_p_value)?;
                a.set_item("arclength_defect", fid.arclength_defect)?;
                a.set_item("n_coords", fid.n_coords)?;
                a.set_item("verdict", fid.verdict.label())?;
                a.set_item("certified", fid.certified)?;
                match &fid.coords_u_arc {
                    Some(u) => a.set_item("coords_u_arc", u.clone().into_pyarray(py))?,
                    None => a.set_item("coords_u_arc", py.None())?,
                }
                a.set_item("raw_arclength_defect_rms", fid.raw_arclength_defect_rms)?;
                a.set_item("raw_arclength_defect_max", fid.raw_arclength_defect_max)?;
                a.set_item("min_speed_over_mean", fid.min_speed_over_mean)?;
                a.set_item("max_speed_over_mean", fid.max_speed_over_mean)?;
                a.set_item("log_speed_rms", fid.log_speed_rms)?;
                // F2 two-part split: chart honesty vs occupancy law.
                a.set_item("chart_honest", fid.chart_honest)?;
                a.set_item("occupancy", fid.occupancy)?;
                a.set_item("occupancy_anchors", fid.occupancy_anchors)?;
                a.set_item("occupancy_d_eff", fid.occupancy_d_eff)?;
            }
            None => {
                a.set_item("topology", py.None())?;
            }
        }
        atoms.append(a)?;
    }
    d.set_item("atoms", atoms)?;
    Ok(d)
}

/// Build the result-dict entry for the per-atom decoded-image embeddedness
/// certificate (#2518 item 2).
fn sae_decoder_embeddedness_dict<'py>(
    py: Python<'py>,
    embeddedness: &[Option<gam_sae::manifold::AtomEmbeddednessCertificate>],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item(
        "note",
        "SAE per-atom decoded-image embeddedness certificate (#2518). For a d=1 periodic \
         atom the decoder is a trig polynomial m(t), and m is an EMBEDDING iff the \
         separation G(c, x) = ||m(u+s) - m(u)||^2 / (4 sin^2(pi s)) — written in the \
         centered coordinate c = u + s/2 and x = cos(pi s), where it is a polynomial of \
         degree H-1 in x and a trig polynomial of degree H in c — is strictly positive on \
         the whole domain. Its x = +/-1 edge is exactly the immersion condition \
         ||m'||^2/4pi^2, so injectivity and immersion are certified by one bound. \
         `certified_min` = `grid_min` - `grid_correction` is a RIGOROUS lower bound on G \
         everywhere (the correction is the closed-form inter-node modulus of continuity \
         from the decoder coefficients, not a Bernstein sup-norm charge), and `embedded` \
         is `certified_min > 0`. The certificate is ONE-SIDED: `embedded=true` proves the \
         image is embedded, while `embedded=false` proves nothing — it means the grid plus \
         its correction could not separate G from zero. `relative_margin` is \
         `certified_min` divided by the closed-form sup bound on G, so it is invariant \
         under rescaling the decoder (and hence under the atom amplitude). This is the \
         only GLOBAL per-atom certificate: a decoder that traverses its image twice has \
         an honest arc-length chart, zero isometry defect and exact reconstruction, yet \
         every encode fiber has two points. Entries with null `harmonics` are atoms \
         outside the d=1 periodic family, which this algebra does not cover.",
    )?;
    let atoms = PyList::empty(py);
    for (atom_idx, entry) in embeddedness.iter().enumerate() {
        let a = PyDict::new(py);
        a.set_item("atom", atom_idx)?;
        match entry {
            Some(cert) => {
                a.set_item("harmonics", cert.harmonics)?;
                a.set_item("grid_min", cert.grid_min)?;
                a.set_item("grid_correction", cert.grid_correction)?;
                a.set_item("certified_min", cert.certified_min)?;
                a.set_item("scale", cert.scale)?;
                a.set_item("relative_margin", cert.relative_margin)?;
                a.set_item("embedded", cert.embedded)?;
                a.set_item("center_nodes", cert.center_nodes)?;
                a.set_item("separation_nodes", cert.separation_nodes)?;
            }
            None => {
                a.set_item("harmonics", py.None())?;
            }
        }
        atoms.append(a)?;
    }
    d.set_item("atoms", atoms)?;
    Ok(d)
}

/// Build the result-dict entry for the curved-dictionary incoherence/curvature
/// measurements (#1008). This is a measurement payload only; no verdict is
/// derived from it.
fn sae_incoherence_report_dict<'py>(
    py: Python<'py>,
    report: &gam_sae::manifold::DictionaryIncoherenceReport,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mu_hat", report.mu_hat)?;
    let per_atom_kappa_hat = PyList::empty(py);
    for &kappa_hat in &report.per_atom_kappa_hat {
        per_atom_kappa_hat.append(kappa_hat)?;
    }
    d.set_item("per_atom_kappa_hat", per_atom_kappa_hat)?;
    d.set_item(
        "per_atom_mean_activity",
        Array1::from_vec(report.per_atom_mean_activity.clone()).into_pyarray(py),
    )?;
    d.set_item(
        "per_atom_peak_activity",
        Array1::from_vec(report.per_atom_peak_activity.clone()).into_pyarray(py),
    )?;
    d.set_item("mean_activity_floor", report.mean_activity_floor)?;
    d.set_item("peak_activity_floor", report.peak_activity_floor)?;
    d.set_item("snr_proxy", report.snr_proxy)?;
    d.set_item("dispersion", report.dispersion)?;
    d.set_item("note", report.note.clone())?;
    Ok(d)
}

///
/// The full-batch arrow-Schur path retains, for all `n_obs` rows, the basis
/// `(N × M_total)`, the basis jacobian `(N × M_total × d_max)`, and the gating
/// logits `(N × K)`. The dominant per-row working set is therefore
/// `w = (M_total · (1 + d_max) + K) · 8` bytes. When `n_obs · w` exceeds the
/// in-core budget — the GPU memory budget when a device is present, else a
/// conservative host-RAM working-set fraction — the fit streams in row chunks.
///
/// The chunk size keeps one chunk's per-row working set inside a cache/budget
/// window: on GPU, a modest fraction of the device memory budget; on CPU, a
/// multiple of the L2-cache estimate so a chunk's basis stays hot. The chunk is
/// clamped to `[1, n_obs]` and to at least a small floor so the per-chunk
/// reduced-Schur amortizes its `O(M² p + K³_reduced)` overhead.
///
/// The matrix-free route is admitted on what it keeps resident for every row
/// (#4262): the per-row cross block `row_dim × row_cross_width` plus the
/// per-row `H_tt`, gradient and factor blocks. `row_dim` is the widest row
/// the assignment allocates (`K − 1 + Σ d_k` for softmax, `K + Σ d_k` for the
/// ordered Beta–Bernoulli and threshold gates, the `k` widest charts under
/// TopK). `row_cross_width` is the per-row cross width; it defaults to the
/// unframed Kronecker Jacobian width `p = border_dim / total_basis`, which is
/// exact for the unframed border `border_dim = total_basis · p`.
///
/// Exposed to Python as a read-only diagnostic so callers (and the LLM-scale
/// streaming demo) can inspect the exact dispatch decision and chunk size the
/// fit will follow for a given shape without running it. The only
/// execution-policy input is `gpu`; all memory thresholds and chunk sizes
/// remain derived from the problem shape and selected runtime.
#[pyfunction(signature = (
    n_obs,
    total_basis,
    k_atoms,
    d_max,
    row_dim,
    border_dim = None,
    row_cross_width = None,
    gpu = "auto"
))]
fn sae_streaming_plan(
    py: Python<'_>,
    n_obs: usize,
    total_basis: usize,
    k_atoms: usize,
    d_max: usize,
    row_dim: usize,
    border_dim: Option<usize>,
    row_cross_width: Option<usize>,
    gpu: &str,
) -> PyResult<Py<PyDict>> {
    let border_dim = border_dim.unwrap_or(total_basis);
    let row_cross_width = row_cross_width.unwrap_or(border_dim / total_basis.max(1));
    let gpu_policy = gam::gpu::GpuPolicy::parse(gpu).ok_or_else(|| {
        py_value_error(format!(
            "sae_streaming_plan gpu must be 'auto', 'off', or 'required'; got {gpu:?}"
        ))
    })?;
    let plan = gam_sae::manifold::sae_streaming_plan_for_shape(
        n_obs,
        total_basis,
        k_atoms,
        d_max,
        row_dim,
        row_cross_width,
        border_dim,
        gpu_policy,
    )
    .map_err(pyo3::exceptions::PyRuntimeError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("streaming", plan.streaming)?;
    out.set_item("chunk_size", plan.chunk_size)?;
    out.set_item(
        "estimated_full_batch_bytes",
        plan.estimated_full_batch_bytes,
    )?;
    out.set_item(
        "estimated_dense_schur_bytes",
        plan.estimated_dense_schur_bytes,
    )?;
    out.set_item("estimated_row_cross_bytes", plan.estimated_row_cross_bytes)?;
    out.set_item(
        "estimated_direct_peak_bytes",
        plan.estimated_direct_peak_bytes,
    )?;
    out.set_item(
        "estimated_matrix_free_peak_bytes",
        plan.estimated_matrix_free_peak_bytes,
    )?;
    // #2724 - the dense exact-A route's own ledger, kept inspectable
    // alongside the full-batch one it was silently omitted from.
    out.set_item(
        "estimated_exact_stationarity_dim",
        plan.estimated_exact_stationarity_dim,
    )?;
    out.set_item(
        "estimated_exact_stationarity_bytes",
        plan.estimated_exact_stationarity_bytes,
    )?;
    out.set_item("in_core_budget_bytes", plan.in_core_budget_bytes)?;
    out.set_item("process_available_bytes", plan.process_available_bytes)?;
    out.set_item("direct_admitted", plan.direct_admitted)?;
    out.set_item(
        "exact_stationarity_admitted",
        plan.exact_stationarity_admitted,
    )?;
    out.set_item("matrix_free_admitted", plan.matrix_free_admitted)?;
    out.set_item(
        "route",
        if plan.direct_admitted {
            "direct"
        } else if plan.matrix_free_admitted {
            "matrix_free_streaming"
        } else {
            "refuse"
        },
    )?;
    Ok(out.unbind())
}

fn sae_streaming_plan_to_pydict<'py>(
    py: Python<'py>,
    plan: gam_sae::manifold::SaeStreamingPlan,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("streaming", plan.streaming)?;
    out.set_item("chunk_size", plan.chunk_size)?;
    out.set_item(
        "estimated_full_batch_bytes",
        plan.estimated_full_batch_bytes,
    )?;
    out.set_item(
        "estimated_dense_schur_bytes",
        plan.estimated_dense_schur_bytes,
    )?;
    out.set_item("estimated_row_cross_bytes", plan.estimated_row_cross_bytes)?;
    out.set_item(
        "estimated_direct_peak_bytes",
        plan.estimated_direct_peak_bytes,
    )?;
    out.set_item(
        "estimated_matrix_free_peak_bytes",
        plan.estimated_matrix_free_peak_bytes,
    )?;
    // #2724 - the dense exact-A route's own ledger, kept inspectable
    // alongside the full-batch one it was silently omitted from.
    out.set_item(
        "estimated_exact_stationarity_dim",
        plan.estimated_exact_stationarity_dim,
    )?;
    out.set_item(
        "estimated_exact_stationarity_bytes",
        plan.estimated_exact_stationarity_bytes,
    )?;
    out.set_item("in_core_budget_bytes", plan.in_core_budget_bytes)?;
    out.set_item("process_available_bytes", plan.process_available_bytes)?;
    out.set_item("direct_admitted", plan.direct_admitted)?;
    out.set_item(
        "exact_stationarity_admitted",
        plan.exact_stationarity_admitted,
    )?;
    out.set_item("matrix_free_admitted", plan.matrix_free_admitted)?;
    out.set_item(
        "route",
        if plan.direct_admitted {
            "direct"
        } else if plan.matrix_free_admitted {
            "matrix_free_streaming"
        } else {
            "refuse"
        },
    )?;
    Ok(out)
}

/// Parse a chart-topology name into the engine enum. `"circle"` charts carry
/// radian coordinates mod 2π; `"interval"` charts derive their bounds from
/// the observed coordinate range (magic by default — no extra knobs).
fn parse_chart_topology(
    name: &str,
    coords: ndarray::ArrayView1<'_, f64>,
) -> PyResult<gam_sae::inference::layer_transport::ChartTopology> {
    use gam_sae::inference::layer_transport::ChartTopology;
    match name {
        "circle" => Ok(ChartTopology::Circle),
        "interval" => {
            let lo = coords.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = coords.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if !(lo.is_finite() && hi.is_finite()) || hi <= lo {
                return Err(PyValueError::new_err(format!(
                    "interval chart needs a non-degenerate finite coordinate range, got [{lo}, {hi}]"
                )));
            }
            Ok(ChartTopology::Interval { lo, hi })
        }
        other => Err(PyValueError::new_err(format!(
            "unknown chart topology {other:?}; expected \"circle\" or \"interval\""
        ))),
    }
}

fn layer_transport_report_to_pydict<'py>(
    py: Python<'py>,
    report: &gam_sae::inference::layer_transport::LayerTransportReport,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("layer_from", report.layer_from)?;
    out.set_item("layer_to", report.layer_to)?;
    out.set_item("topology_from", report.topology_from.name())?;
    out.set_item("topology_to", report.topology_to.name())?;
    out.set_item("pairs", pair_law_name(report.pair_law))?;
    out.set_item("topology_preserved", report.topology_preserved)?;
    out.set_item("degree", report.degree)?;
    out.set_item("degree_concentration", report.degree_concentration)?;
    out.set_item("rotation_offset", report.rotation_offset)?;
    out.set_item("isometry_defect", report.isometry_defect)?;
    out.set_item("isometry_defect_se", report.isometry_defect_se)?;
    out.set_item(
        "min_directional_derivative",
        report.min_directional_derivative,
    )?;
    out.set_item("transport_edf", report.transport_edf)?;
    out.set_item("smoothing_lambda", report.smoothing_lambda)?;
    out.set_item("noise_variance", report.noise_variance)?;
    out.set_item("residual_rms", report.residual_rms)?;
    out.set_item("n_obs", report.n_obs)?;
    out.set_item("composition_defect", report.composition_defect)?;
    out.set_item(
        "composition_max_studentized",
        report.composition_max_studentized,
    )?;
    out.set_item("composition_p_value", report.composition_p_value)?;
    out.set_item(
        "composition_gauge_reflected",
        report.composition_gauge_reflected,
    )?;
    Ok(out)
}

/// Parse the declared law of transport pairs: `"stochastic"` pairs scatter
/// about the map (estimated chart coordinates), `"deterministic"` pairs are one
/// function of the source coordinate (a held executed transport, a noise-free
/// synthetic map).
fn parse_pair_law(pairs: &str) -> PyResult<gam_sae::inference::layer_transport::PairLaw> {
    use gam_sae::inference::layer_transport::PairLaw;
    match pairs {
        "stochastic" => Ok(PairLaw::Stochastic),
        "deterministic" => Ok(PairLaw::Deterministic),
        other => Err(PyValueError::new_err(format!(
            "pairs must be \"stochastic\" or \"deterministic\", got {other:?}"
        ))),
    }
}

fn pair_law_name(pair_law: gam_sae::inference::layer_transport::PairLaw) -> &'static str {
    use gam_sae::inference::layer_transport::PairLaw;
    match pair_law {
        PairLaw::Stochastic => "stochastic",
        PairLaw::Deterministic => "deterministic",
    }
}

/// Fit one inter-layer concept transport map `t_to = h(t_from)` (issue #1013)
/// under the declared pair law — the REML smooth of stochastic pairs, the
/// minimum-curvature interpolant of deterministic ones — and return the evidence payload:
/// winding degree (circle→circle), topology-preservation verdict, the
/// data-density-weighted isometry defect with its delta-method SE, EDF, and
/// the selected smoothing level. See
/// `gam_sae::inference::layer_transport` for the estimator and gauge discipline.
#[pyfunction(signature = (coords_from, coords_to, topology_from = "circle", topology_to = "circle", layer_from = 0, layer_to = 1, pairs = "stochastic"))]
fn layer_transport_fit(
    py: Python<'_>,
    coords_from: PyReadonlyArray1<'_, f64>,
    coords_to: PyReadonlyArray1<'_, f64>,
    topology_from: &str,
    topology_to: &str,
    layer_from: usize,
    layer_to: usize,
    pairs: &str,
) -> PyResult<Py<PyDict>> {
    let pair_law = parse_pair_law(pairs)?;
    let from = coords_from.as_array();
    let to = coords_to.as_array();
    let topo_from = parse_chart_topology(topology_from, from)?;
    let topo_to = parse_chart_topology(topology_to, to)?;
    let report = gam_sae::inference::layer_transport::fit_layer_transport(
        layer_from, layer_to, from, to, topo_from, topo_to, pair_law,
    )
    .map_err(PyValueError::new_err)?;
    Ok(layer_transport_report_to_pydict(py, &report)?.unbind())
}

/// A fitted inter-chart transport map `h: t_from ↦ t_to`, exposed as a live,
/// **invertible** object. Where [`layer_transport_fit`] returns only the
/// evidence dict, this carries the map itself: callers can `eval`,
/// `derivative`, `eval_with_variance`, and `invert` it — the transport algebra
/// needed to form `g_B ∘ g_A⁻¹` from two fitted transports. Construct with
/// [`fit_transport`]; the summary properties mirror the dict keys.
#[pyclass(module = "gam_sae._rust", name = "FittedTransport")]
pub struct PyFittedTransport {
    inner: gam_sae::inference::layer_transport::FittedTransport,
}

#[pymethods]
impl PyFittedTransport {
    /// Evaluate `h(t)` (wrapped to `[0, 2π)` on circle targets).
    fn eval<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let out = self
            .inner
            .eval(t.as_array())
            .map_err(PyValueError::new_err)?;
        Ok(out.into_pyarray(py).unbind())
    }

    /// Evaluate the chart-coordinate derivative `h′(t)`.
    fn derivative<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let out = self
            .inner
            .derivative(t.as_array())
            .map_err(PyValueError::new_err)?;
        Ok(out.into_pyarray(py).unbind())
    }

    /// Evaluate `h(t)` and its pointwise delta-method variance as `(values,
    /// variances)`.
    fn eval_with_variance<'py>(
        &self,
        py: Python<'py>,
        t: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray1<f64>>)> {
        let (values, variances) = self
            .inner
            .eval_with_variance(t.as_array())
            .map_err(PyValueError::new_err)?;
        Ok((
            values.into_pyarray(py).unbind(),
            variances.into_pyarray(py).unbind(),
        ))
    }

    /// Invert: for each target coordinate `y`, the source coordinate `t` with
    /// `eval([t]) == y`. Requires a topology-preserving (fold-free) map and
    /// rejects out-of-image interval targets.
    fn invert<'py>(
        &self,
        py: Python<'py>,
        y: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Py<PyArray1<f64>>> {
        let out = self
            .inner
            .invert(y.as_array())
            .map_err(PyValueError::new_err)?;
        Ok(out.into_pyarray(py).unbind())
    }

    /// The full evidence payload — same keys as [`layer_transport_fit`]'s dict.
    #[pyo3(signature = (layer_from = 0, layer_to = 1))]
    fn report(&self, py: Python<'_>, layer_from: usize, layer_to: usize) -> PyResult<Py<PyDict>> {
        let report = self.inner.report(layer_from, layer_to);
        Ok(layer_transport_report_to_pydict(py, &report)?.unbind())
    }

    #[getter]
    fn topology_from(&self) -> &'static str {
        self.inner.topology_from.name()
    }
    #[getter]
    fn topology_to(&self) -> &'static str {
        self.inner.topology_to.name()
    }
    #[getter]
    fn topology_preserved(&self) -> bool {
        self.inner.topology_preserved
    }
    #[getter]
    fn degree(&self) -> Option<i32> {
        self.inner.degree
    }
    #[getter]
    fn isometry_defect(&self) -> f64 {
        self.inner.isometry_defect
    }
}

/// Fit an inter-chart transport map `t_to = h(t_from)` and return it as a live,
/// invertible [`PyFittedTransport`] (rather than the summary dict that
/// [`layer_transport_fit`] returns). `coords_from[i]` and `coords_to[i]`
/// coordinatize the same observation in the source and target charts;
/// topologies are `"circle"` or `"interval"`; `pairs` is `"stochastic"` or
/// `"deterministic"`.
#[pyfunction(signature = (coords_from, coords_to, topology_from = "circle", topology_to = "circle", pairs = "stochastic"))]
fn fit_transport(
    coords_from: PyReadonlyArray1<'_, f64>,
    coords_to: PyReadonlyArray1<'_, f64>,
    topology_from: &str,
    topology_to: &str,
    pairs: &str,
) -> PyResult<PyFittedTransport> {
    let pair_law = parse_pair_law(pairs)?;
    let from = coords_from.as_array();
    let to = coords_to.as_array();
    let topo_from = parse_chart_topology(topology_from, from)?;
    let topo_to = parse_chart_topology(topology_to, to)?;
    let inner = gam_sae::inference::layer_transport::fit_transport_map(
        from, to, topo_from, topo_to, pair_law,
    )
    .map_err(PyValueError::new_err)?;
    Ok(PyFittedTransport { inner })
}

/// Fit a whole ladder of layer charts: every adjacent transport map plus
/// every two-hop map with the composition-law test
/// `h_{l→l+2} ≟ h_{l+1→l+2} ∘ h_{l→l+1}` attached (issue #1013). `coords` is
/// a list of equal-length 1-D coordinate arrays (one per layer, same rows);
/// `topology` applies to every chart; `layers` are optional labels
/// (defaulting to `0..len`); `pairs` declares every pair's law. Returns
/// `{"adjacent": [...], "two_hop": [...]}`.
#[pyfunction(signature = (coords, topology = "circle", layers = None, pairs = "stochastic"))]
fn layer_transport_ladder(
    py: Python<'_>,
    coords: &Bound<'_, PyList>,
    topology: &str,
    layers: Option<Vec<usize>>,
    pairs: &str,
) -> PyResult<Py<PyDict>> {
    let pair_law = parse_pair_law(pairs)?;
    use gam_sae::inference::layer_transport::transport_ladder;
    let mut coord_vecs: Vec<ndarray::Array1<f64>> = Vec::with_capacity(coords.len());
    for item in coords.iter() {
        let arr: PyReadonlyArray1<'_, f64> = item.extract()?;
        coord_vecs.push(arr.as_array().to_owned());
    }
    let layer_labels: Vec<usize> = match layers {
        Some(labels) => {
            if labels.len() != coord_vecs.len() {
                return Err(PyValueError::new_err(format!(
                    "layers has {} entries for {} coordinate arrays",
                    labels.len(),
                    coord_vecs.len()
                )));
            }
            labels
        }
        None => (0..coord_vecs.len()).collect(),
    };
    let mut topologies = Vec::with_capacity(coord_vecs.len());
    for coord in &coord_vecs {
        topologies.push(parse_chart_topology(topology, coord.view())?);
    }
    let ladder =
        transport_ladder(&layer_labels, &coord_vecs, &topologies, pair_law)
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    let adjacent = PyList::empty(py);
    for report in &ladder.adjacent {
        adjacent.append(layer_transport_report_to_pydict(py, report)?)?;
    }
    let two_hop = PyList::empty(py);
    for report in &ladder.two_hop {
        two_hop.append(layer_transport_report_to_pydict(py, report)?)?;
    }
    out.set_item("adjacent", adjacent)?;
    out.set_item("two_hop", two_hop)?;
    Ok(out.unbind())
}

/// Pulled-back chart-to-chart transfer operators `A_kj` for a frozen model
/// component (the D2 "equation of motion" for a fitted atom across layers).
///
/// The torch lane owns the ambient component JVP `J_F(x)·v`; this entry point
/// owns the chart-frame algebra and density aggregation
/// `A_kj(x) = (J_kᵀ J_k)⁻¹ J_kᵀ J_F(x) J_j(x)`, per token, then the
/// density-weighted mean/variance across tokens.
///
/// `output_chart_jets` is `[n_tokens, ambient, d_out]` — the output atom's
/// decoder frame `J_k(x)` (for a fitted circle, the 2-D plane frame) at each
/// token. `ambient_jvps` is `[n_tokens, ambient, d_in]` — the model Jacobian
/// already applied to the input atom's decoder frame, `J_F(x)·J_j(x)`. Optional
/// non-negative `weights` `[n_tokens]` supply the empirical token density.
///
/// Returns `{"mean": [d_out, d_in], "variance": [d_out, d_in], "effective_n":
/// f, "token_operators": [n_tokens, d_out, d_in]}`. `mean` is the transfer
/// operator; `variance` is the density-weighted token spread (the band);
/// `effective_n` is Kish's effective sample size under the weights.
#[pyfunction(signature = (output_chart_jets, ambient_jvps, weights = None))]
fn chart_transfer_operator<'py>(
    py: Python<'py>,
    output_chart_jets: PyReadonlyArray3<'py, f64>,
    ambient_jvps: PyReadonlyArray3<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Py<PyDict>> {
    let jets = output_chart_jets.as_array();
    let jvps = ambient_jvps.as_array();
    let weights_arr = weights.as_ref().map(|w| w.as_array());
    let report = gam_sae::chart_transfer::aggregate_pulled_back_operators(
        jets,
        jvps,
        weights_arr.as_ref().map(|w| w.view()),
    )
    .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    // For square 2x2 operators, the circle-atom readout: the density-weighted
    // circular mean of the per-token SO(2) polar angles with its SE (the
    // rotation band), plus the mean operator's own polar angle. `None` when the
    // operators are not 2x2 or any token reflects/collapses the chart — the
    // caller must then report the orientation flip rather than an angle.
    if report.token_operators.dim().1 == 2 && report.token_operators.dim().2 == 2 {
        match gam_sae::chart_transfer::rotation_angle_band(
            report.token_operators.view(),
            weights_arr.as_ref().map(|w| w.view()),
        ) {
            Ok((mean_angle, se)) => {
                out.set_item("rotation_angle_mean", mean_angle)?;
                out.set_item("rotation_angle_se", se)?;
            }
            Err(_) => {
                out.set_item("rotation_angle_mean", py.None())?;
                out.set_item("rotation_angle_se", py.None())?;
            }
        }
        match gam_sae::chart_transfer::so2_polar_angle(report.mean.view()) {
            Ok(angle) => out.set_item("rotation_angle_of_mean", angle)?,
            Err(_) => out.set_item("rotation_angle_of_mean", py.None())?,
        }
    } else {
        out.set_item("rotation_angle_mean", py.None())?;
        out.set_item("rotation_angle_se", py.None())?;
        out.set_item("rotation_angle_of_mean", py.None())?;
    }
    out.set_item("mean", report.mean.into_pyarray(py))?;
    out.set_item("variance", report.variance.into_pyarray(py))?;
    out.set_item("effective_n", report.effective_n)?;
    out.set_item("token_operators", report.token_operators.into_pyarray(py))?;
    Ok(out.unbind())
}

/// Transport / Lie-equivariance certificate for one square transfer operator
/// `A` (the D2 classifier: near-isometry ⇒ the layer *carries* the atom;
/// rotation/rescale ⇒ the layer *computes* on it).
///
/// `transport_defect = ‖AᵀA − I‖_F` (zero ⇒ isometric transport). The circle's
/// infinitesimal-rotation generator `G = [[0,−1],[1,0]]` supplies the
/// equivariance test: `equivariance_defect = ‖A·G_in − G_out·A‖_F` (zero ⇒ `A`
/// commutes with the rotation action, so the cyclic structure is preserved).
/// `input_generator` / `output_generator` are the `[d, d]` generators of the
/// input and output charts. Returns `{"transport_defect": f,
/// "equivariance_defect": f, "rotation_angle": f | None}` (the SO(2)
/// polar-factor angle of `A`; `None` unless `A` is 2x2 with det > 0).
#[pyfunction(signature = (operator, input_generator, output_generator))]
fn certify_chart_transfer(
    py: Python<'_>,
    operator: PyReadonlyArray2<'_, f64>,
    input_generator: PyReadonlyArray2<'_, f64>,
    output_generator: PyReadonlyArray2<'_, f64>,
) -> PyResult<Py<PyDict>> {
    let cert = gam_sae::chart_transfer::certify_square_transfer(
        operator.as_array(),
        input_generator.as_array(),
        output_generator.as_array(),
    )
    .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("transport_defect", cert.transport_defect)?;
    out.set_item("equivariance_defect", cert.equivariance_defect)?;
    // The certified operator's SO(2) polar angle (2x2, det > 0 only): the
    // "rotates by Z radians" readout next to the defects. `None` for other
    // dimensions or an orientation-flipping operator.
    match gam_sae::chart_transfer::so2_polar_angle(operator.as_array()) {
        Ok(angle) => out.set_item("rotation_angle", angle)?,
        Err(_) => out.set_item("rotation_angle", py.None())?,
    }
    Ok(out.unbind())
}

/// Cross-checkpoint descriptive atom-trajectory dynamics (issue #1102).
///
/// `decoder_grid` is `[n_checkpoints, n_atoms, n_grid, ambient_dim]`: every
/// atom's decoder curve sampled on the shared `latent_grid` at every checkpoint.
/// `checkpoint_ids` / `atom_names` label the checkpoint and atom axes (lengths
/// must match the corresponding grid axes). For each atom this walks consecutive
/// checkpoints and records the descriptive decoder change of each step: the
/// displacement vector at the central latent-grid node, its L2 norm, and the
/// grid RMS / max L2 change. The shared grid fixes the chart correspondence;
/// no transport is estimated from it.
///
/// Returns `{"trajectories": [{atom_name, descriptive_step_changes:[...]}]}`.
/// `descriptive_step_changes` are plain
/// measured decoder changes — NO e-values, NO penalty-debiased Riesz contrasts,
/// and NO coverage claim: the anytime-valid change e-process and the Riesz
/// contrast estimator were removed because a bare decoder grid does not supply
/// the inputs a coverage-valid change certificate requires. See
/// `gam_sae::inference::checkpoint_dynamics`.
#[pyfunction(signature = (decoder_grid, checkpoint_ids, atom_names, latent_grid))]
fn sae_checkpoint_dynamics(
    py: Python<'_>,
    decoder_grid: PyReadonlyArray4<'_, f64>,
    checkpoint_ids: Vec<String>,
    atom_names: Vec<String>,
    latent_grid: PyReadonlyArray1<'_, f64>,
) -> PyResult<Py<PyDict>> {
    use gam_sae::inference::checkpoint_dynamics::{CheckpointDynamicsInput, checkpoint_atom_dynamics};
    let grid = decoder_grid.as_array();
    let lat = latent_grid.as_array();
    let input = CheckpointDynamicsInput {
        decoder_grid: grid,
        checkpoint_ids: &checkpoint_ids,
        atom_names: &atom_names,
        latent_grid: lat,
    };
    let trajectories = checkpoint_atom_dynamics(&input).map_err(PyValueError::new_err)?;

    let out = PyDict::new(py);
    let traj_list = PyList::empty(py);
    for traj in &trajectories {
        let t = PyDict::new(py);
        t.set_item("atom_name", &traj.atom_name)?;
        // Descriptive per-step decoder changes: measured displacement only, with
        // no e-values, debiased contrasts, or coverage claim (the change
        // estimator a bare decoder grid cannot support was removed).
        let steps = PyList::empty(py);
        for change in &traj.descriptive_step_changes {
            let c = PyDict::new(py);
            c.set_item("checkpoint_from", &change.checkpoint_from)?;
            c.set_item("checkpoint_to", &change.checkpoint_to)?;
            c.set_item("latent_coordinate", change.latent_coordinate)?;
            c.set_item(
                "displacement_at_mode",
                change.displacement_at_mode.clone().into_pyarray(py),
            )?;
            c.set_item("l2_at_mode", change.l2_at_mode)?;
            c.set_item("grid_rms_l2", change.grid_rms_l2)?;
            c.set_item("grid_max_l2", change.grid_max_l2)?;
            steps.append(c)?;
        }
        t.set_item("descriptive_step_changes", steps)?;
        traj_list.append(t)?;
    }
    out.set_item("trajectories", traj_list)?;
    Ok(out.unbind())
}

/// Rust-owned Rung-3 calibration design.  Python receives prepared fit and
/// prediction frames from this object and returns only the fitted linear
/// predictors; split/floor/screening/log/gauge/diagnostic math never crosses
/// the FFI boundary.
#[pyclass(module = "gam_sae._rust", name = "_InterventionCalibrationPlan")]
struct PyInterventionCalibrationPlan {
    inner: gam_sae::inference::intervention_shard::InterventionCalibrationPlan,
}

fn intervention_atom_labels(atoms: &[i64]) -> Vec<String> {
    atoms.iter().map(i64::to_string).collect()
}

#[pymethods]
impl PyInterventionCalibrationPlan {
    #[getter]
    fn formula(&self) -> &'static str {
        gam_sae::inference::intervention_shard::CHART_CALIBRATION_FORMULA
    }

    fn constraints(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            gam_sae::inference::intervention_shard::CHART_CALIBRATION_SMOOTH_TERM,
            gam_sae::inference::intervention_shard::CHART_CALIBRATION_SMOOTH_CONSTRAINT,
        )?;
        Ok(out.unbind())
    }

    fn fit_frame(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item("log_nu", self.inner.train_log_nu.clone())?;
        out.set_item("log_nu_hat", self.inner.train_log_nu_hat.clone())?;
        out.set_item("atom", intervention_atom_labels(&self.inner.train_atom))?;
        Ok(out.unbind())
    }

    fn reference_frame(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item(
            "log_nu_hat",
            vec![self.inner.reference_log_nu_hat; self.inner.measurable_atoms.len()],
        )?;
        out.set_item(
            "atom",
            intervention_atom_labels(&self.inner.measurable_atoms),
        )?;
        Ok(out.unbind())
    }

    fn eval_frame(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let out = PyDict::new(py);
        out.set_item("log_nu_hat", self.inner.eval_log_nu_hat.clone())?;
        out.set_item("atom", intervention_atom_labels(&self.inner.eval_atom))?;
        Ok(out.unbind())
    }

    #[getter]
    fn n_eval(&self) -> usize {
        self.inner.eval_log_nu.len()
    }

    fn finish(
        &self,
        py: Python<'_>,
        reference_eta: Vec<f64>,
        eval_eta: Vec<f64>,
    ) -> PyResult<Py<PyDict>> {
        let result = self
            .inner
            .finish(&reference_eta, &eval_eta)
            .map_err(|err| py_value_error(err.to_string()))?;
        let respeed = PyDict::new(py);
        for (atom, value) in result.respeed {
            respeed.set_item(atom, value)?;
        }
        let out = PyDict::new(py);
        out.set_item("respeed", respeed)?;
        out.set_item("below_measurement_floor", result.below_measurement_floor)?;
        out.set_item("no_training_intervention", result.no_training_intervention)?;
        out.set_item("control_quantile_nats", result.control_quantile_nats)?;
        out.set_item(
            "measurement_band_nats_max",
            result.measurement_band_nats_max,
        )?;
        out.set_item("heldout_rmse_lognats", result.heldout_rmse_lognats)?;
        out.set_item("n_train", result.n_train)?;
        out.set_item("n_eval", result.n_eval)?;
        Ok(out.unbind())
    }
}

/// Validate a complete intervention shard and prepare the single Rust-owned
/// Rung-3 calibration design.  `prediction` is deliberately a closed choice;
/// requesting Rung 2 without a Rung-2 channel is a typed core error.
#[pyfunction]
fn intervention_calibration_plan<'py>(
    row_id: PyReadonlyArray1<'py, i64>,
    atom: PyReadonlyArray1<'py, i64>,
    dose: PyReadonlyArray2<'py, f64>,
    nu_hat_1: PyReadonlyArray1<'py, f64>,
    nu_hat_2: Option<PyReadonlyArray1<'py, f64>>,
    nu_measured: PyReadonlyArray1<'py, f64>,
    logit_max_abs: PyReadonlyArray1<'py, f64>,
    logit_max_abs_change: PyReadonlyArray1<'py, f64>,
    group: PyReadonlyArray1<'py, i64>,
    is_control: PyReadonlyArray1<'py, bool>,
    layer: i64,
    seed: u64,
    logit_format: &str,
    vocab_size: usize,
    prediction: &str,
    split_seed: u64,
    floor_quantile: f64,
) -> PyResult<PyInterventionCalibrationPlan> {
    use gam_sae::inference::intervention_shard::{
        InterventionCalibrationSpec, InterventionShard, LogitFormat, PredictedNats,
        prepare_intervention_calibration,
    };

    let logit_format = logit_format
        .parse::<LogitFormat>()
        .map_err(|message: String| py_value_error(message))?;

    let prediction = match prediction {
        "rung1" => PredictedNats::Rung1,
        "rung2" => PredictedNats::Rung2,
        other => {
            return Err(py_value_error(format!(
                "intervention calibration prediction must be 'rung1' or 'rung2'; got {other:?}"
            )));
        }
    };
    let dose_view = dose.as_array();
    let shard = InterventionShard {
        row_id: row_id.as_array().iter().copied().collect(),
        atom: atom.as_array().iter().copied().collect(),
        dose: dose_view.iter().copied().collect(),
        d_dose: dose_view.ncols(),
        nu_hat_1: nu_hat_1.as_array().iter().copied().collect(),
        nu_hat_2: nu_hat_2.map(|values| values.as_array().iter().copied().collect()),
        nu_measured: nu_measured.as_array().iter().copied().collect(),
        logit_max_abs: logit_max_abs.as_array().iter().copied().collect(),
        logit_max_abs_change: logit_max_abs_change.as_array().iter().copied().collect(),
        group: group.as_array().iter().copied().collect(),
        is_control: is_control.as_array().iter().copied().collect(),
        layer,
        seed,
        logit_format,
        vocab_size,
    };
    let spec = InterventionCalibrationSpec {
        prediction,
        split_seed,
        floor_quantile,
    };
    let inner = prepare_intervention_calibration(&shard, spec)
        .map_err(|err| py_value_error(err.to_string()))?;
    Ok(PyInterventionCalibrationPlan { inner })
}

/// What one KL measurement resolves, in nats, from the one Rust owner
/// (`kl_measurement_floor`, gh#2263): the float64 evaluation band `E₆₄`, the
/// measurement band `B`, and the floor `max(B, control_nats)` a measured KL must
/// exceed to resolve a dose. The logits are of `logit_format` over `vocab_size`
/// entries, with largest `|logit|` `logit_max_abs` over the clean and patched vectors
/// and largest `|patched − clean|` `logit_max_abs_change`.
#[pyfunction]
fn kl_measurement_floor(
    py: Python<'_>,
    logit_format: &str,
    vocab_size: usize,
    logit_max_abs: f64,
    logit_max_abs_change: f64,
    control_nats: f64,
) -> PyResult<Py<PyDict>> {
    use gam_sae::inference::intervention_shard::{
        LogitFormat, kl_measurement_floor as measurement_floor,
    };

    let format = logit_format
        .parse::<LogitFormat>()
        .map_err(|message: String| py_value_error(message))?;
    if vocab_size == 0 {
        return Err(py_value_error(
            "kl_measurement_floor: vocab_size must be positive".to_string(),
        ));
    }
    for (name, value) in [
        ("logit_max_abs", logit_max_abs),
        ("logit_max_abs_change", logit_max_abs_change),
    ] {
        if !(value.is_finite() && value >= 0.0) {
            return Err(py_value_error(format!(
                "kl_measurement_floor: {name} must be finite and non-negative; got {value}"
            )));
        }
    }
    if logit_max_abs_change > 2.0 * logit_max_abs {
        return Err(py_value_error(format!(
            "kl_measurement_floor: a logit change of {logit_max_abs_change} exceeds twice the \
             largest |logit| {logit_max_abs}"
        )));
    }
    if !control_nats.is_finite() {
        return Err(py_value_error(format!(
            "kl_measurement_floor: control_nats must be finite; got {control_nats}"
        )));
    }
    let floor = measurement_floor(
        format,
        vocab_size,
        logit_max_abs,
        logit_max_abs_change,
        control_nats,
    );
    let out = PyDict::new(py);
    out.set_item("evaluation_band_nats", floor.evaluation_band_nats)?;
    out.set_item("measurement_band_nats", floor.measurement_band_nats)?;
    out.set_item("floor_nats", floor.floor_nats)?;
    Ok(out.unbind())
}
