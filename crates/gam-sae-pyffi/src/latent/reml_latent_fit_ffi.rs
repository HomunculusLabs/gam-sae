/// Preserve the core SAE fit error taxonomy at the Python boundary.
///
/// In particular, a completed-but-nonstationary outer search is not an input
/// error: it is a typed REML convergence failure whose full `OuterResult`
/// remains the resume/evidence payload.  Keep that distinction instead of
/// flattening `SaeFitError` through `Display` into `GamfitError`.
fn sae_fit_error_to_pyerr(py: Python<'_>, err: gam_sae::manifold::SaeFitError) -> PyErr {
    use gam_sae::manifold::SaeFitError;

    let message = err.to_string();
    match err {
        SaeFitError::InvalidRequest(_) | SaeFitError::Fit(_) => py_value_error(message),
        // #2691 — a chart that collapsed to one point of its own manifold is a
        // typed refusal, not a poorly scoring fit. Surface the per-axis evidence
        // on the exception so a caller can see WHICH axis went and by how much
        // without re-deriving it from a returned object it will never get.
        SaeFitError::DegenerateChart {
            ref atoms,
            ref report,
            ..
        } => {
            let atoms = atoms.clone();
            let dispersions: Vec<f64> =
                report.axes.iter().map(|axis| axis.dispersion).collect();
            let floors: Vec<f64> = report.axes.iter().map(|axis| axis.floor).collect();
            let resolved: Vec<usize> =
                report.axes.iter().map(|axis| axis.resolved_points).collect();
            let exc = py_value_error(message);
            let bound = exc.value(py);
            let attach: PyResult<()> = (|| {
                bound.setattr("degenerate_chart", true)?;
                bound.setattr("collapsed_atoms", atoms)?;
                bound.setattr("chart_axis_dispersion", dispersions)?;
                bound.setattr("chart_axis_floor", floors)?;
                bound.setattr("chart_axis_resolved_points", resolved)?;
                Ok(())
            })();
            if let Err(attach_err) = attach {
                attach_err.write_unraisable(py, Some(&bound));
            }
            exc
        }
        SaeFitError::OuterRun { stage, source } => {
            let exc = estimation_error_to_pyerr(source);
            let bound = exc.value(py);
            if let Err(attach_err) = bound.setattr("stage", stage.to_string()) {
                attach_err.write_unraisable(py, Some(&bound));
            }
            exc
        }
        SaeFitError::OuterDidNotConverge {
            stage,
            result,
            certification_refusal,
        } => {
            let exc = RemlConvergenceError::new_err(message);
            let bound = exc.value(py);
            let attach_result: PyResult<()> = (|| {
                bound.setattr("stage", stage.to_string())?;
                bound.setattr("converged", false)?;
                bound.setattr("certification_refusal", certification_refusal.as_deref())?;
                bound.setattr("rho_checkpoint", result.rho.clone().into_pyarray(py))?;
                bound.setattr("final_value", result.final_value)?;
                bound.setattr("iterations", result.iterations)?;
                match result.final_grad_norm {
                    Some(value) => bound.setattr("final_grad_norm", value)?,
                    None => bound.setattr("final_grad_norm", py.None())?,
                }
                match result.final_gradient() {
                    Some(value) => {
                        bound.setattr("final_gradient", value.clone().into_pyarray(py))?
                    }
                    None => bound.setattr("final_gradient", py.None())?,
                }
                match result.final_hessian.as_ref() {
                    Some(value) => {
                        bound.setattr("final_hessian", value.clone().into_pyarray(py))?
                    }
                    None => bound.setattr("final_hessian", py.None())?,
                }
                bound.setattr("plan", result.plan_used.to_string())?;
                bound.setattr(
                    "operator_stop_reason",
                    result
                        .operator_stop_reason
                        .as_ref()
                        .map(|reason| format!("{reason:?}")),
                )?;
                match result.operator_trust_radius {
                    Some(value) => bound.setattr("operator_trust_radius", value)?,
                    None => bound.setattr("operator_trust_radius", py.None())?,
                }
                bound.setattr(
                    "criterion_certificate",
                    result
                        .criterion_certificate
                        .as_ref()
                        .map(|certificate| format!("{certificate:?}")),
                )?;
                Ok(())
            })();
            if let Err(attach_err) = attach_result {
                attach_err.write_unraisable(py, Some(&bound));
            }
            exc
        }
    }
}

fn json_value_to_py(py: Python<'_>, value: &serde_json::Value) -> PyResult<PyObject> {
    match value {
        serde_json::Value::Null => Ok(py.None()),
        serde_json::Value::Bool(value) => value.into_py_any(py),
        serde_json::Value::Number(value) => {
            if let Some(value) = value.as_i64() {
                return value.into_py_any(py);
            }
            if let Some(value) = value.as_u64() {
                return value.into_py_any(py);
            }
            let value = value
                .as_f64()
                .ok_or_else(|| py_value_error("JSON number is not representable".to_string()))?;
            value.into_py_any(py)
        }
        serde_json::Value::String(value) => value.as_str().into_py_any(py),
        serde_json::Value::Array(values) => {
            let out = PyList::empty(py);
            for value in values {
                let py_value = json_value_to_py(py, value)?;
                out.append(py_value.bind(py))?;
            }
            Ok(out.unbind().into_any())
        }
        serde_json::Value::Object(values) => {
            let out = PyDict::new(py);
            for (key, value) in values {
                let py_value = json_value_to_py(py, value)?;
                out.set_item(key, py_value.bind(py))?;
            }
            Ok(out.unbind().into_any())
        }
    }
}

// ------------------------------------------------------------------
// Poincaré ball / Lorentz model primitives.
// ------------------------------------------------------------------

#[pyfunction]
fn poincare_mobius_add<'py>(
    py: Python<'py>,
    u: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let u_owned = u.as_array().to_owned();
    let v_owned = v.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_mobius_add", move || {
        poincare_mobius_add_impl(u_owned.view(), v_owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

// #1388/#2138 — SAE joint-fit worker driver (used by `sae_manifold_fit_inner` in
// the sibling `latent_basis_and_sae_ffi.rs` fragment; both are `include!`d into
// the same crate module, so this item is visible there).

/// Run an owned SAE fit closure on the process worker pool with the GIL RELEASED
/// (#2138), so a multi-minute Rust solve no longer holds the interpreter lock for
/// its whole duration. The calling thread waits on the result slot in short
/// GIL-dropped windows and, between them, reacquires the GIL to run any pending
/// Python signal handler ([`Python::check_signals`]): a `KeyboardInterrupt` /
/// `signal.alarm` RAISES here mid-solve instead of only after the fit returns. On
/// interrupt `cancel` is set — the fit objective shares it and bails out of its
/// next outer eval so the detached worker stops — then the worker is abandoned;
/// it owns every input (`'static`) and drops on its own thread. `f` MUST NOT
/// touch a Python object.
fn run_sae_fit_interruptible<T, F>(
    py: Python<'_>,
    thread_name: &str,
    cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    f: F,
) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce() -> T + Send + 'static,
{
    // Sync result slot: an mpsc `Receiver` is `!Sync` (so `&Receiver` is `!Ungil`
    // and cannot cross `detach`); `Arc<(Mutex, Condvar)>` is `Send + Sync`.
    // Poison is recovered, never panicked.
    let slot: std::sync::Arc<(std::sync::Mutex<Option<T>>, std::sync::Condvar)> =
        std::sync::Arc::new((std::sync::Mutex::new(None), std::sync::Condvar::new()));
    let worker_slot = std::sync::Arc::clone(&slot);
    // The spawned thread only hands `f` to the pool and parks: the fit itself
    // runs on a pool worker, whose stack (`gam::parallel::WORKER_STACK_SIZE`)
    // holds the outer-ρ per-row jet loop's multi-megabyte `Tower4<16>` frames.
    std::thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let out = gam_runtime::parallel::install(f);
            let (lock, cvar) = &*worker_slot;
            let mut guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            *guard = Some(out);
            cvar.notify_all();
        })
        .map_err(|err| {
            py_value_error(format!("sae_manifold_fit: spawn fit worker thread: {err}"))
        })?;
    let (lock, cvar) = &*slot;
    loop {
        // Wait up to 50 ms with the GIL released, then reacquire it to service
        // signals. The guard never escapes the closure, so the GIL is never
        // reacquired while the mutex is held.
        let taken = py.detach(|| {
            let guard = lock.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut guard = cvar
                .wait_timeout(guard, std::time::Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .0;
            guard.take()
        });
        if let Some(value) = taken {
            return Ok(value);
        }
        // On interrupt request cooperative cancellation so the abandoned worker's
        // next outer eval bails, then propagate the Python error.
        if let Err(err) = py.check_signals() {
            cancel.store(true, std::sync::atomic::Ordering::Relaxed);
            return Err(err);
        }
    }
}
