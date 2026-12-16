/// Smooth threshold activation value and exact gradients.
///
/// Returns `(value, dphi_dz, dphi_dtau)`, all shaped like `z` `(N, F)`, where
/// `value = z · σ((z − τ)/ε)` and the returned derivatives are those of
/// that same scalar. `tau` holds the per-column effective thresholds.
#[pyfunction(signature = (z, tau, smoothing_eps))]
fn smooth_threshold_gate_value_grad<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    tau: PyReadonlyArray1<'py, f64>,
    smoothing_eps: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    if !(smoothing_eps.is_finite() && smoothing_eps > 0.0) {
        return Err(py_value_error(format!(
            "smooth_threshold_gate_value_grad: smoothing_eps must be finite and positive; got {smoothing_eps}"
        )));
    }
    let z_view = z.as_array();
    let tau_view = tau.as_array();
    let (n_rows, n_cols) = z_view.dim();
    if tau_view.len() != n_cols {
        return Err(py_value_error(format!(
            "smooth_threshold_gate_value_grad: tau length {} does not match z columns {n_cols}",
            tau_view.len()
        )));
    }
    let mut value = Array2::<f64>::zeros((n_rows, n_cols));
    let mut dphi_dz = Array2::<f64>::zeros((n_rows, n_cols));
    let mut dphi_dtau = Array2::<f64>::zeros((n_rows, n_cols));
    for r in 0..n_rows {
        for c in 0..n_cols {
            let (v, dz, dt) = gam::terms::analytic_penalties::smooth_threshold_gate_value_grad(
                z_view[[r, c]],
                tau_view[c],
                smoothing_eps,
            );
            value[[r, c]] = v;
            dphi_dz[[r, c]] = dz;
            dphi_dtau[[r, c]] = dt;
        }
    }
    Ok((
        value.into_pyarray(py).unbind(),
        dphi_dz.into_pyarray(py).unbind(),
        dphi_dtau.into_pyarray(py).unbind(),
    ))
}

/// Temperature `τ` of the Rust [`GumbelTemperatureSchedule`] at iteration
/// `iter`, so torch's sparsity-layer annealing queries the single Rust schedule
/// instead of duplicating the decay arithmetic in Python. `schedule` is the
/// same descriptor dict the SAE composition surface accepts (keys: `tau_start`,
/// `tau_min`, `decay`, and `rate`/`steps` as required by the decay).
#[pyfunction(signature = (schedule, iter))]
fn gumbel_schedule_tau(schedule: &Bound<'_, PyDict>, iter: usize) -> PyResult<f64> {
    let parsed = gumbel_temperature_schedule_from_pydict(Some(schedule))
        .map_err(py_value_error)?
        .ok_or_else(|| {
            py_value_error("gumbel_schedule_tau requires a schedule descriptor".to_string())
        })?;
    Ok(parsed.current_tau(iter))
}

/// Take one batched metric-correct Riemannian gradient step.
///
/// `euclidean_grad` is an ambient Euclidean differential, not a tangent step.
/// The geometry implementation raises it through the manifold metric before
/// scaling and retracting, so affine-invariant SPD and canonical Stiefel
/// geometry use their actual Riesz representatives.
#[pyfunction(signature = (manifold_json, points, euclidean_grad, learning_rate))]
fn riemannian_gradient_step<'py>(
    py: Python<'py>,
    manifold_json: &str,
    points: PyReadonlyArray2<'py, f64>,
    euclidean_grad: PyReadonlyArray2<'py, f64>,
    learning_rate: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let value: serde_json::Value = serde_json::from_str(manifold_json)
        .map_err(|err| py_value_error(format!("invalid manifold json: {err}")))?;
    let kind = gam::geometry::ManifoldSpec::from_descriptor(&value).map_err(py_value_error)?;
    let manifold = kind
        .build()
        .map_err(|err| py_value_error(err.to_string()))?;
    let p = points.as_array();
    let e = euclidean_grad.as_array();
    if p.dim() != e.dim() {
        return Err(py_value_error(format!(
            "points shape {:?} does not match euclidean_grad shape {:?}",
            p.dim(),
            e.dim()
        )));
    }
    if p.ncols() != manifold.ambient_dim() {
        return Err(py_value_error(format!(
            "points width {} does not match manifold ambient_dim {}",
            p.ncols(),
            manifold.ambient_dim()
        )));
    }
    let mut out = Array2::<f64>::zeros(p.dim());
    for row in 0..p.nrows() {
        let next = manifold
            .riemannian_gradient_step(p.row(row), e.row(row), learning_rate)
            .map_err(|err| py_value_error(err.to_string()))?;
        out.row_mut(row).assign(&next);
    }
    Ok(out.into_pyarray(py).unbind())
}

/// Dense `(N, K)` periodic cyclic B-spline derivative of the requested
/// `order`, on the closed parameter circle `domain = (left, right)` with
/// `num_basis` cyclic control points.
///
/// `order == 0` returns the periodic value basis (the partition of unity).
/// `1 <= order <= degree` squeezes the exact closed-form `(N, K, 1)` jet from
/// `periodic_bspline_derivative_nd`; at `order == 1` that is the jet
/// `basis_with_jet` and the latent periodic-curve fits rely on, so the dense
/// matrix and the modelling path agree to machine precision. Because the value
/// basis is a partition of unity, each derivative row sums to ~0. The core
/// refuses `order > degree`.
fn periodic_bspline_derivative_dense(
    t: ArrayView1<'_, f64>,
    domain: (f64, f64),
    degree: usize,
    num_basis: usize,
    order: usize,
) -> Result<Array2<f64>, String> {
    if order == 0 {
        return periodic_bspline_basis_dense_via_spec(t, domain, degree, num_basis);
    }
    let coords = column_array(t);
    let jet = periodic_bspline_derivative_nd(coords.view(), domain, degree, num_basis, order)
        .map_err(|err| format!("failed to evaluate periodic B-spline derivative: {err}"))?;
    Ok(jet.index_axis_move(Axis(2), 0))
}

fn bspline_basis_impl(
    t: ArrayView1<'_, f64>,
    knots: ArrayView1<'_, f64>,
    degree: usize,
    periodic: bool,
) -> Result<Array2<f64>, String> {
    validate_vector("t", t)?;
    validate_vector("knots", knots)?;
    if periodic {
        let (left, right, num_basis) = periodic_knot_domain(knots)?;
        periodic_bspline_basis_dense_via_spec(t, (left, right), degree, num_basis)
    } else {
        let (basis, _) = create_basis::<Dense>(
            t,
            gam::terms::basis::KnotSource::Provided(knots),
            degree,
            BasisOptions::value(),
        )
        .map_err(|err| format!("failed to evaluate B-spline basis: {err}"))?;
        Ok((*basis).clone())
    }
}

fn bspline_basis_derivative_impl(
    t: ArrayView1<'_, f64>,
    knots: ArrayView1<'_, f64>,
    degree: usize,
    order: usize,
    periodic: bool,
) -> Result<Array2<f64>, String> {
    validate_vector("t", t)?;
    validate_vector("knots", knots)?;
    if periodic {
        let (left, right, num_basis) = periodic_knot_domain(knots)?;
        return periodic_bspline_derivative_dense(t, (left, right), degree, num_basis, order);
    }
    let options = match order {
        0 => BasisOptions::value(),
        1 => BasisOptions::first_derivative(),
        2 => BasisOptions::second_derivative(),
        _ => {
            return Err(format!(
                "B-spline derivative supports orders 0, 1, and 2; got order={order}"
            ));
        }
    };
    let (basis, _) = create_basis::<Dense>(
        t,
        gam::terms::basis::KnotSource::Provided(knots),
        degree,
        options,
    )
    .map_err(|err| format!("failed to evaluate B-spline derivative: {err}"))?;
    Ok((*basis).clone())
}

fn smoothness_penalty_impl(
    knots: ArrayView1<'_, f64>,
    degree: usize,
    order: usize,
) -> Result<(Array2<f64>, Array2<f64>), String> {
    validate_vector("knots", knots)?;
    if knots.len() <= degree + 1 {
        return Err(format!(
            "knot vector is too short for degree={degree}: got {} knots",
            knots.len()
        ));
    }
    let penalty = bspline_derivative_penalty_matrix(knots, degree, order)
        .map_err(|err| format!("failed to build smoothness penalty: {err}"))?;
    let (null_basis, _) = gam::linalg::faer_ndarray::rrqr_nullspace_basis(&penalty)
        .map_err(|err| format!("failed to build penalty null basis: {err}"))?;
    Ok((penalty, null_basis))
}

fn validate_vector(name: &str, values: ArrayView1<'_, f64>) -> Result<(), String> {
    if values.is_empty() {
        return Err(format!("{name} cannot be empty"));
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(format!("{name} must contain only finite values"));
    }
    Ok::<(), _>(())
}

/// Read an explicit periodic knot vector as the uniform cyclic lattice the
/// periodic evaluator builds: `len - 1` equal intervals of
/// `[knots[0], knots[last]]`, one cyclic control per interval.
///
/// The cyclic B-spline core is uniform-only, so the interior grid points are
/// not free parameters: they are REQUIRED to be that lattice, and a vector that
/// is not — non-uniform spacing, or a clamped open vector with its repeated
/// endpoints — is refused. It used to be reduced to its first point, last
/// point and length, so any two arrays agreeing on those three numbers built
/// the same basis whatever their interior said, and a clamped open vector's
/// `2·(degree + 1)` boundary copies were counted as `2·degree + 1` extra
/// cyclic controls.
fn periodic_knot_domain(knots: ArrayView1<'_, f64>) -> Result<(f64, f64, usize), String> {
    if knots.len() < 2 {
        return Err("periodic knots must contain at least start and end".to_string());
    }
    let left = knots[0];
    let right = knots[knots.len() - 1];
    if left >= right {
        return Err(format!(
            "periodic knot domain must be increasing; got [{left}, {right}]"
        ));
    }
    let num_basis = knots.len() - 1;
    let span = right - left;
    let spacing = span / num_basis as f64;
    let tolerance = 1e-8 * span.max(left.abs()).max(right.abs());
    for (j, &knot) in knots.iter().enumerate() {
        let lattice = left + j as f64 * spacing;
        if (knot - lattice).abs() > tolerance {
            return Err(format!(
                "periodic B-spline knots must be a strictly increasing, uniformly spaced grid \
                 (the cyclic basis places one control per equal interval of [{left}, {right}]); \
                 knots[{j}] = {knot} but the uniform lattice has {lattice} there. A clamped \
                 open knot vector with repeated endpoints is not a periodic grid; pass \
                 linspace(origin, origin + period, num_basis + 1) instead"
            ));
        }
    }
    Ok((left, right, num_basis))
}

fn column_array(values: ArrayView1<'_, f64>) -> Array2<f64> {
    values.to_owned().insert_axis(Axis(1))
}

/// Round-trip a `ManifoldSAE.to_dict()` JSON payload through the Rust-owned
/// serde schema (`ManifoldSaePayload`, issue #2091) and return the re-serialized
/// payload. The v3 boundary is exact: all fields are required, runtime
/// diagnostics are persisted, and unknown/deprecated keys are rejected.
#[pyfunction(signature = (payload_json))]
fn sae_manifold_payload_roundtrip(payload_json: &str) -> PyResult<String> {
    crate::manifold::manifold_sae_payload::roundtrip_json(payload_json).map_err(py_value_error)
}

// --- Rust-owned #[pyclass] ManifoldSAE (issue #2091) ----------------------
//
// The Rust-owned model handle. It wraps the serde `ManifoldSaePayload` and
// exposes the flat attribute surface consumers read (dense arrays, config
// scalars, diagnostic/certificate report blocks, and per-atom objects) via
// `#[getter]`s. Serialization, OOS encoding/reconstruction, steering, Fisher
// attachment, and native fit construction all terminate on this class; there
// is no Python model adapter or alternate payload schema.

/// Build a numpy `(N,)` array from a flat `Vec<f64>`.
fn manifold_sae_vec1<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyArray1<f64>> {
    Array1::from(v.to_vec()).into_pyarray(py)
}

/// Build a numpy `(R, C)` array from nested `Vec`s, rejecting a ragged payload.
fn manifold_sae_vec2<'py>(py: Python<'py>, v: &[Vec<f64>]) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let rows = v.len();
    let cols = v.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(rows * cols);
    for row in v {
        if row.len() != cols {
            return Err(py_value_error(
                "ManifoldSaeCore: ragged 2-D array in payload".to_string(),
            ));
        }
        flat.extend_from_slice(row);
    }
    Array2::from_shape_vec((rows, cols), flat)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| py_value_error(e.to_string()))
}

/// Build a numpy `(D0, D1, D2)` array from triply-nested `Vec`s.
fn manifold_sae_vec3<'py>(
    py: Python<'py>,
    v: &[Vec<Vec<f64>>],
) -> PyResult<Bound<'py, PyArray3<f64>>> {
    let d0 = v.len();
    let d1 = v.first().map_or(0, Vec::len);
    let d2 = v.first().and_then(|m| m.first()).map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(d0 * d1 * d2);
    for mat in v {
        if mat.len() != d1 {
            return Err(py_value_error(
                "ManifoldSaeCore: ragged 3-D array in payload".to_string(),
            ));
        }
        for row in mat {
            if row.len() != d2 {
                return Err(py_value_error(
                    "ManifoldSaeCore: ragged 3-D array in payload".to_string(),
                ));
            }
            flat.extend_from_slice(row);
        }
    }
    Array3::from_shape_vec((d0, d1, d2), flat)
        .map(|a| a.into_pyarray(py))
        .map_err(|e| py_value_error(e.to_string()))
}

/// A Python list of per-atom `(R_k, C)` numpy arrays (e.g. `coords`,
/// `decoder_blocks`).
fn manifold_sae_list2<'py>(
    py: Python<'py>,
    mats: &[Vec<Vec<f64>>],
) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for m in mats {
        list.append(manifold_sae_vec2(py, m)?)?;
    }
    Ok(list)
}

/// A report/certificate block: the stored dict, or Python `None`.
fn manifold_sae_report(py: Python<'_>, value: &Option<serde_json::Value>) -> PyResult<PyObject> {
    match value {
        None => Ok(py.None()),
        Some(v) => json_value_to_py(py, v),
    }
}

/// Rebuild the dense `(M_k·p, M_k·p)` decoder covariance the atom surface exposes
/// from the compact per-channel factor `(p, M_k, M_k)` stored on disk (#2091):
/// block-diagonal across channels, `cov[b1·p + c, b2·p + c] = factor[c][b1][b2]`.
/// This is the same reassembly as `decoder_cov_from_channel_factors`, so
/// `atom.decoder_covariance` reproduces the shape band exactly (cross-channel
/// entries, which no band reads, are zero).
fn manifold_sae_dense_cov<'py>(
    py: Python<'py>,
    factors: &[Vec<Vec<f64>>],
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let p = factors.len();
    let m = factors.first().map_or(0, Vec::len);
    let side = m * p;
    let mut cov = Array2::<f64>::zeros((side, side));
    for (c, block) in factors.iter().enumerate() {
        if block.len() != m {
            return Err(py_value_error(
                "AtomCore.decoder_covariance: ragged per-channel factor".to_string(),
            ));
        }
        for (b1, row) in block.iter().enumerate() {
            if row.len() != m {
                return Err(py_value_error(
                    "AtomCore.decoder_covariance: non-square per-channel block".to_string(),
                ));
            }
            for (b2, &value) in row.iter().enumerate() {
                cov[[b1 * p + c, b2 * p + c]] = value;
            }
        }
    }
    Ok(cov.into_pyarray(py))
}

/// Build an owned `(R, C)` ndarray from nested `Vec`s (for feeding Rust-owned
/// model state into the shared steering/OOS rebuild without a numpy round-trip).
fn manifold_sae_owned2(v: &[Vec<f64>]) -> PyResult<Array2<f64>> {
    let rows = v.len();
    let cols = v.first().map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(rows * cols);
    for row in v {
        if row.len() != cols {
            return Err(py_value_error(
                "ManifoldSaeCore: ragged 2-D state array".to_string(),
            ));
        }
        flat.extend_from_slice(row);
    }
    Array2::from_shape_vec((rows, cols), flat).map_err(|e| py_value_error(e.to_string()))
}

/// Sparsity summary stats for an `(n_rows, K)` assignment matrix returned by
/// `sae_manifold_fit*`. Returns `(avg_active_atoms, mean_assignment_mass)` where
/// "active" is a transmitted gate
/// (`description_length::gate_is_transmitted`), the support the native
/// description length prices, so the reported L0 and the priced support agree.
fn manifold_assignment_summary_from_array(
    assignments: ArrayView2<'_, f64>,
) -> Result<(f64, f64), String> {
    let (n_rows, k) = assignments.dim();
    if n_rows == 0 || k == 0 {
        return Err("assignment summary requires a non-empty matrix".to_string());
    }
    let n_entries = n_rows
        .checked_mul(k)
        .ok_or_else(|| "assignment summary shape is too large".to_string())?;
    let mut active_total = 0_usize;
    let mut mass_total = 0.0_f64;
    for &assignment in assignments.iter() {
        if !assignment.is_finite() {
            return Err("assignment summary contains a non-finite value".to_string());
        }
        mass_total += assignment;
        if !mass_total.is_finite() {
            return Err("assignment summary mass overflowed".to_string());
        }
        if gam_sae::description_length::gate_is_transmitted(assignment) {
            active_total += 1;
        }
    }
    Ok((
        active_total as f64 / n_rows as f64,
        mass_total / n_entries as f64,
    ))
}

/// Build an owned `(D0, D1, D2)` ndarray from triply-nested `Vec`s.
fn manifold_sae_owned3(v: &[Vec<Vec<f64>>]) -> PyResult<Array3<f64>> {
    let d0 = v.len();
    let d1 = v.first().map_or(0, Vec::len);
    let d2 = v.first().and_then(|m| m.first()).map_or(0, Vec::len);
    let mut flat = Vec::with_capacity(d0 * d1 * d2);
    for mat in v {
        if mat.len() != d1 {
            return Err(py_value_error(
                "ManifoldSaeCore: ragged 3-D state array".to_string(),
            ));
        }
        for row in mat {
            if row.len() != d2 {
                return Err(py_value_error(
                    "ManifoldSaeCore: ragged 3-D state array".to_string(),
                ));
            }
            flat.extend_from_slice(row);
        }
    }
    Array3::from_shape_vec((d0, d1, d2), flat).map_err(|e| py_value_error(e.to_string()))
}

/// Build the packed row metric owned by a fitted model and validate the
/// serialized Fisher fields as one coherent state.  This runs exactly once at
/// construction/load time (and once for each explicit `attach_fisher` call),
/// never from `steer`.
fn manifold_sae_resident_fisher_metric(
    payload: &crate::manifold::manifold_sae_payload::ManifoldSaePayload,
) -> PyResult<Option<gam::inference::row_metric::RowMetric>> {
    let n_rows = payload.fitted.len();
    let p_out = payload.fitted.first().map_or(0, Vec::len);
    match &payload.fisher_factors {
        None => {
            if payload.fisher_provenance.is_some()
                || payload.fisher_factor_kind.is_some()
                || payload.fisher_mass_residual.is_some()
            {
                return Err(py_value_error(
                    "ManifoldSAE: Fisher provenance, factor status, and residual mass require retained fisher_factors"
                        .to_string(),
                ));
            }
            match payload.metric_provenance.as_str() {
                // A structured-residual fit uses its estimated whitening metric
                // while fitting, but the artifact retains no output-behavior
                // shard. Steering is therefore geometry-only after load, just as
                // it is for Euclidean fits; the persisted provenance remains an
                // honest account of the metric used to fit the dictionary.
                "Euclidean" | "WhitenedStructured" => Ok(None),
                provenance => Err(py_value_error(format!(
                    "ManifoldSAE: metric provenance {provenance:?} requires retained fisher_factors"
                ))),
            }
        }
        Some(factors) => {
            let provenance = payload.fisher_provenance.as_deref().ok_or_else(|| {
                py_value_error(
                    "ManifoldSAE: fisher_provenance is required when fisher_factors are present"
                        .to_string(),
                )
            })?;
            let factor_kind = payload.fisher_factor_kind.as_deref().ok_or_else(|| {
                py_value_error(
                    "ManifoldSAE: fisher_factor_kind is required when fisher_factors are present"
                        .to_string(),
                )
            })?;
            let factors = manifold_sae_owned3(factors)?;
            let mass = payload
                .fisher_mass_residual
                .as_ref()
                .map(|values| Array1::from(values.clone()));
            let request = SaeFisherRowMetricRequest::from_tag(
                factors.view(),
                n_rows,
                p_out,
                Some(provenance),
                Some(factor_kind),
                mass.as_ref().map(|values| values.view()),
            )
            .map_err(py_value_error)?;
            let metric = build_sae_fisher_row_metric(request).map_err(py_value_error)?;
            let label = gam_sae::manifold::metric_provenance_label(metric.provenance());
            if payload.metric_provenance != label {
                return Err(py_value_error(format!(
                    "ManifoldSAE: metric_provenance {:?} disagrees with Fisher metric {:?}",
                    payload.metric_provenance, label
                )));
            }
            Ok(Some(metric))
        }
    }
}

/// Parse a JSON array of numbers into an owned `Array1` (for the hybrid-split
/// linear-image `b0`/`b1`/`v` vectors read from the stored payload).
fn manifold_sae_json_vec1(value: Option<&serde_json::Value>) -> PyResult<Array1<f64>> {
    let arr = value.and_then(|v| v.as_array()).ok_or_else(|| {
        py_value_error("hybrid_split linear_image b0/b1/v must be a JSON array".to_string())
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for x in arr {
        out.push(x.as_f64().ok_or_else(|| {
            py_value_error("hybrid_split linear_image array has a non-numeric entry".to_string())
        })?);
    }
    Ok(Array1::from(out))
}

/// Rust port of `ManifoldSAE._hybrid_linear_images_for_oos` (#1228/#2091): read
/// the trained dictionary's hybrid-collapsed straight sub-models out of the
/// stored `hybrid_split` block as `(atom_idx, t_bar, b0, b1, v)` tuples for the
/// OOS reconstruction. Mirrors the Python exactly — an entry without a
/// `linear_image` is skipped, `v` is `None` for an ordinary straight image and
/// `Some` for a collapse-rescued slot, and an empty result maps to `None` (all
/// -curved OOS reconstruction).
fn manifold_sae_hybrid_linear_images(
    hybrid_split: &Option<serde_json::Value>,
) -> PyResult<Option<Vec<(usize, f64, Array1<f64>, Array1<f64>, Option<Array1<f64>>)>>> {
    let Some(hs) = hybrid_split else {
        return Ok(None);
    };
    let Some(atoms) = hs.get("atoms").and_then(|a| a.as_array()) else {
        return Ok(None);
    };
    let mut images = Vec::new();
    for entry in atoms {
        let linear_image = entry.get("linear_image");
        let Some(li) = linear_image else {
            continue;
        };
        // Mirror the Python `if not li: continue` — skip a null / empty
        // `linear_image` (an all-curved slot carries no straight image).
        let is_empty_container = li.as_object().map(|o| o.is_empty()).unwrap_or(false)
            || li.as_array().map(|a| a.is_empty()).unwrap_or(false);
        if li.is_null() || is_empty_container {
            continue;
        }
        let atom_idx = li.get("atom_idx").and_then(|v| v.as_f64()).ok_or_else(|| {
            py_value_error("hybrid_split linear_image missing atom_idx".to_string())
        })? as usize;
        let t_bar = li
            .get("t_bar")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| py_value_error("hybrid_split linear_image missing t_bar".to_string()))?;
        let b0 = manifold_sae_json_vec1(li.get("b0"))?;
        let b1 = manifold_sae_json_vec1(li.get("b1"))?;
        let v = match li.get("v") {
            None => None,
            Some(x) if x.is_null() => None,
            Some(x) => Some(manifold_sae_json_vec1(Some(x))?),
        };
        images.push((atom_idx, t_bar, b0, b1, v));
    }
    Ok(if images.is_empty() {
        None
    } else {
        Some(images)
    })
}

/// A single fitted atom's object surface (#2091). Mirrors the attributes
/// `SaeManifoldAtomFit` exposed (`atom.basis`, `atom.decoder_coefficients()`,
/// `atom.decoder_covariance` reconstructed dense, the shape band, …) so
/// `ManifoldSaeCore.atoms` stays a list of objects consumers read by attribute,
/// not a list of dicts. Additive: the Python dataclass remains the live facade.
#[pyclass(module = "gam_sae._rust", name = "AtomCore")]
pub(crate) struct AtomCore {
    inner: crate::manifold::manifold_sae_payload::AtomPayload,
    basis: String,
}

#[pymethods]
impl AtomCore {
    #[getter]
    fn basis(&self) -> String {
        self.basis.clone()
    }
    #[getter]
    fn decoder_coefficients<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        manifold_sae_vec2(py, &self.inner.decoder_coefficients)
    }
    #[getter]
    fn assignments<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        manifold_sae_vec1(py, &self.inner.assignments)
    }
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        manifold_sae_vec2(py, &self.inner.coords)
    }
    #[getter]
    fn coords_u_arc<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .coords_u_arc
            .as_ref()
            .map(|v| manifold_sae_vec1(py, v))
    }
    #[getter]
    fn active_dim(&self) -> i64 {
        self.inner.active_dim
    }
    /// The DENSE `(M_k·p, M_k·p)` posterior covariance (or `None`), rebuilt from
    /// the compact per-channel factor stored on disk.
    #[getter]
    fn decoder_covariance<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.decoder_covariance_channel_factors {
            None => Ok(None),
            Some(factors) => Ok(Some(manifold_sae_dense_cov(py, factors)?)),
        }
    }
    #[getter]
    fn shape_band_coords<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.shape_band_coords {
            None => Ok(None),
            Some(v) => Ok(Some(manifold_sae_vec2(py, v)?)),
        }
    }
    #[getter]
    fn shape_band_mean<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.shape_band_mean {
            None => Ok(None),
            Some(v) => Ok(Some(manifold_sae_vec2(py, v)?)),
        }
    }
    #[getter]
    fn shape_band_sd<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.shape_band_sd {
            None => Ok(None),
            Some(v) => Ok(Some(manifold_sae_vec2(py, v)?)),
        }
    }
    #[getter]
    fn shape_band_sd_robust<'py>(
        &self,
        py: Python<'py>,
    ) -> PyResult<Option<Bound<'py, PyArray2<f64>>>> {
        match &self.inner.shape_band_sd_robust {
            None => Ok(None),
            Some(v) => Ok(Some(manifold_sae_vec2(py, v)?)),
        }
    }
    #[getter]
    fn functional_evidence(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.functional_evidence)
    }
}

/// Rust-owned fitted `ManifoldSAE` model handle (#2091).  The Python-visible
/// type is the public model itself; there is no wrapper/adapter class.
#[pyclass(module = "gam_sae._rust", name = "ManifoldSAE")]
pub(crate) struct ManifoldSaeCore {
    inner: crate::manifold::manifold_sae_payload::ManifoldSaePayload,
    /// Packed, validated Fisher row metric. `RowMetric` keeps its factor matrix
    /// behind `Arc`, so cloning it into a steering request is O(1).
    fisher_metric: Option<gam::inference::row_metric::RowMetric>,
    /// Observable contract counter: construction/attach increments this once;
    /// repeated `steer` calls leave it unchanged.
    fisher_metric_build_count: usize,
}

impl ManifoldSaeCore {
    pub(crate) fn from_payload(
        inner: crate::manifold::manifold_sae_payload::ManifoldSaePayload,
    ) -> PyResult<Self> {
        let fisher_metric = manifold_sae_resident_fisher_metric(&inner)?;
        let fisher_metric_build_count = usize::from(fisher_metric.is_some());
        Ok(Self {
            inner,
            fisher_metric,
            fisher_metric_build_count,
        })
    }

    fn basis_kind_names(&self) -> Vec<String> {
        self.inner
            .geometry_plans
            .iter()
            .map(|plan| sae_atom_basis_kind_name(plan.kind()))
            .collect()
    }

    fn atom_topology_names(&self) -> PyResult<Vec<String>> {
        gam_sae::atom_schema::topologies_for_bases(&self.basis_kind_names())
            .map_err(py_value_error)
    }

    fn atom_topology_name(&self) -> PyResult<String> {
        gam_sae::atom_schema::topology_for_bases(&self.basis_kind_names())
            .map_err(py_value_error)?
            .ok_or_else(|| {
                py_value_error("ManifoldSAE geometry_plans must be non-empty".to_string())
            })
    }

    fn description_length_report(
        &self,
        x: ndarray::ArrayView2<'_, f64>,
        l_param_bits: Option<f64>,
    ) -> PyResult<Option<gam_sae::description_length::ManifoldFitDl>> {
        if self.inner.atoms.is_empty() || self.inner.fitted.is_empty() {
            return Ok(None);
        }
        if l_param_bits.is_some_and(|value| !value.is_finite() || value < 0.0) {
            return Err(py_value_error(
                "ManifoldSAE.description_length: l_param_bits must be finite and non-negative"
                    .to_string(),
            ));
        }
        let assignments = manifold_sae_owned2(&self.inner.assignments)?;
        let fitted = manifold_sae_owned2(&self.inner.fitted)?;
        let coords = self
            .inner
            .coords
            .iter()
            .map(|block| manifold_sae_owned2(block))
            .collect::<PyResult<Vec<_>>>()?;
        let coord_views = coords.iter().map(|block| block.view()).collect::<Vec<_>>();
        let decoders = self
            .inner
            .decoder_blocks
            .iter()
            .map(|block| manifold_sae_owned2(block))
            .collect::<PyResult<Vec<_>>>()?;
        let decoder_views = decoders.iter().map(|block| block.view()).collect::<Vec<_>>();
        // A declared precision prices every stored scalar at that width. Without
        // one, the decoder is quantized against its own effect on the output.
        let dictionary = match l_param_bits {
            Some(bits_per_scalar) => {
                let n_params = self
                    .inner
                    .decoder_blocks
                    .iter()
                    .try_fold(0_usize, |total, block| {
                        let block_size = block
                            .iter()
                            .try_fold(0_usize, |rows, row| rows.checked_add(row.len()))?;
                        total.checked_add(block_size)
                    })
                    .ok_or_else(|| {
                        py_value_error("ManifoldSAE decoder parameter count overflowed".to_string())
                    })?;
                gam_sae::description_length::DictionaryCode::DeclaredPrecision {
                    n_params,
                    bits_per_scalar,
                }
            }
            None => {
                let output_side_scalars = self.inner.training_mean.len()
                    + self.inner.tier0_scale.as_ref().map_or(0, Vec::len);
                gam_sae::description_length::persisted_decoder_dictionary_code(
                    &self.inner.geometry_plans,
                    &decoder_views,
                    &coord_views,
                    assignments.view(),
                    self.inner
                        .tier0_scale
                        .as_deref()
                        .map(ndarray::ArrayView1::from),
                    output_side_scalars,
                )
                .map_err(py_value_error)?
            }
        };
        gam_sae::description_length::native_manifold_description_length(
            gam_sae::description_length::NativeDescriptionLengthRequest {
                assignments: assignments.view(),
                gate_model: gam_sae::native_code_source::NativeGateModel::from_assignment_tag(
                    &self.inner.assignment,
                )
                .map_err(py_value_error)?,
                geometry_plans: &self.inner.geometry_plans,
                decoder_blocks: &decoder_views,
                coords: &coord_views,
                tier0_scale: self
                    .inner
                    .tier0_scale
                    .as_deref()
                    .map(ndarray::ArrayView1::from),
                target: x,
                fitted: fitted.view(),
                dictionary: &dictionary,
            },
        )
        .map(Some)
        .map_err(py_value_error)
    }

    /// Build the OOS argument bundle from this handle's state and run the
    /// frozen-decoder Newton solve, returning the full payload dict
    /// (`assignments_z`, `on_atom_coords_t`, `logits`, `fitted`). The Rust-owned
    /// counterpart of `ManifoldSAE._oos_payload`: it threads the trained geometry,
    /// terminal ρ* (`selected_log_*`), learnable-α flag, and hybrid-collapsed
    /// straight sub-models exactly as the Python does, so the returned arrays are
    /// bitwise-identical to the dataclass OOS path. No warm start is supplied
    /// (`initial_logits`/`initial_coords` are `None`), matching a bare
    /// `reconstruct`/`encode` call. The coordinate ridge takes the same `1e-6`
    /// default the `sae_manifold_predict_oos` pyfunction applies when Python
    /// omits it; there is no decoder ridge in a frozen-decoder solve.
    fn oos_payload_dict<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Py<PyDict>> {
        let inner = &self.inner;
        let decoder_owned: Vec<Array2<f64>> = inner
            .decoder_blocks
            .iter()
            .map(|b| manifold_sae_owned2(b))
            .collect::<PyResult<_>>()?;
        let hybrid = manifold_sae_hybrid_linear_images(&inner.hybrid_split)?;
        let top_k = inner
            .top_k
            .map(|support| {
                usize::try_from(support).map_err(|_| {
                    py_value_error(format!(
                        "ManifoldSAE: saved top_k must be positive; got {support}"
                    ))
                })
            })
            .transpose()?;
        let decoder_views: Vec<ndarray::ArrayView2<'_, f64>> =
            decoder_owned.iter().map(|a| a.view()).collect();
        let request = sae_oos_request_from_arrays(
            x_new.as_array(),
            &inner.geometry_plans,
            &decoder_views,
            inner.alpha,
            inner.tau,
            inner.assignment.clone(),
            // Coordinate ridge: Python `_oos_payload` omits it, so the
            // `sae_manifold_predict_oos` pyfunction supplies this `1e-6` default.
            1.0e-6,
            None,
            None,
            inner.threshold_gate_threshold,
            top_k,
            hybrid,
            inner.selected_log_lambda_sparse,
            inner.selected_log_lambda_smooth.clone(),
            inner.selected_log_ard.clone(),
            inner.learnable_alpha,
        )
        .map_err(py_value_error)?;
        let report =
            gam_sae::manifold::run_sae_manifold_oos(request).map_err(py_value_error)?;
        sae_oos_report_to_pydict(py, report)
    }
}

#[pymethods]
impl ManifoldSaeCore {
    /// Construct from a `ManifoldSAE.to_dict()` payload dict. The dict is
    /// serialized (it is already JSON-able — lists, not numpy) and validated
    /// through the strict `ManifoldSaePayload::from_json` schema.
    #[new]
    fn new(py: Python<'_>, payload: &Bound<'_, PyDict>) -> PyResult<Self> {
        Self::from_dict(py, payload)
    }

    #[staticmethod]
    fn from_dict(py: Python<'_>, payload: &Bound<'_, PyDict>) -> PyResult<Self> {
        let json_mod = py.import("json")?;
        let dumped = json_mod.getattr("dumps")?.call1((payload,))?;
        let json_str: String = dumped.extract()?;
        let inner = crate::manifold::manifold_sae_payload::ManifoldSaePayload::from_json(&json_str)
            .map_err(py_value_error)?;
        Self::from_payload(inner)
    }

    #[staticmethod]
    fn from_json(py: Python<'_>, payload_json: &str) -> PyResult<Py<ManifoldSaeCore>> {
        let inner =
            crate::manifold::manifold_sae_payload::ManifoldSaePayload::from_json(payload_json)
                .map_err(py_value_error)?;
        Py::new(py, Self::from_payload(inner)?)
    }

    #[staticmethod]
    fn load(py: Python<'_>, path: std::path::PathBuf) -> PyResult<Py<ManifoldSaeCore>> {
        // The one saved-model reader every surface shares (gam#3054): a
        // filesystem refusal raises the `OSError` subclass its kind names, with
        // the path in its message.
        let payload_json = gam_model_api::saved_model::read_saved_model_file(&path)
            .map_err(crate::saved_document_error_to_pyerr)?;
        Self::from_json(py, &payload_json)
    }

    /// Re-serialize the complete v6 artifact as a Python dict.
    fn to_dict(&self, py: Python<'_>) -> PyResult<PyObject> {
        let json_str = self.inner.to_json().map_err(py_value_error)?;
        let value: serde_json::Value =
            serde_json::from_str(&json_str).map_err(|e| py_value_error(e.to_string()))?;
        json_value_to_py(py, &value)
    }

    /// The canonical JSON payload string (what `save()` writes).
    fn to_json(&self) -> PyResult<String> {
        self.inner.to_json().map_err(py_value_error)
    }

    fn save(&self, path: std::path::PathBuf) -> PyResult<()> {
        let payload = self.inner.to_json().map_err(py_value_error)?;
        // The one saved-model writer every surface shares (gam#3054): atomic,
        // so a failed save leaves the previous file whole, and durable on Unix
        // before it returns. A filesystem refusal raises the `OSError` subclass
        // its kind names, with the path in its message.
        gam_model_api::saved_model::write_saved_model(&path, payload.as_bytes())
            .map_err(crate::saved_document_error_to_pyerr)
    }

    fn __repr__(&self) -> PyResult<String> {
        let n_rows = self.inner.fitted.len();
        let p_out = self.inner.fitted.first().map_or(0, Vec::len);
        Ok(format!(
            "ManifoldSAE(K={}, n={}, p={}, topology={:?}, assignment={:?}, r2={:.3})",
            self.inner.atoms.len(),
            n_rows,
            p_out,
            self.atom_topology_name()?,
            self.inner.assignment,
            self.inner.reconstruction_r2,
        ))
    }

    /// Fit-level code length from the native manifold-SAE description-length
    /// kernel, priced at the distortion the fit delivers on `x`, the `(N, P)`
    /// rows it was fitted to (#3435). Every other input is read from this
    /// immutable fitted artifact.
    #[pyo3(signature = (x, *, l_param_bits=None))]
    fn description_length<'py>(
        &self,
        py: Python<'py>,
        x: PyReadonlyArray2<'py, f64>,
        l_param_bits: Option<f64>,
    ) -> PyResult<Option<PyObject>> {
        self.description_length_report(x.as_array(), l_param_bits)?
            .as_ref()
            .map(|report| manifold_description_length_to_pydict(py, report))
            .transpose()
    }

    /// Compact fitted-model report assembled from persisted native fields and
    /// the same Rust assignment-summary kernel used by the standalone FFI
    /// functions. The description length is priced at the distortion the fit
    /// delivers on its data, which the artifact does not store, so it is
    /// reported by [`Self::description_length`] alone.
    fn summary(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let assignments = manifold_sae_owned2(&self.inner.assignments)?;
        let (avg_active_atoms, mean_assignment_mass) =
            manifold_assignment_summary_from_array(assignments.view())
                .map_err(py_value_error)?;
        let atom_dims = self
            .inner
            .geometry_plans
            .iter()
            .map(SaeAtomGeometryPlan::latent_dim)
            .collect::<Vec<_>>();
        let common_dim = atom_dims
            .first()
            .copied()
            .filter(|first| atom_dims.iter().all(|dimension| dimension == first));
        let atom_topologies = self.atom_topology_names()?;
        let atom_topology = self.atom_topology_name()?;

        let active_dims = self
            .inner
            .atoms
            .iter()
            .map(|atom| atom.active_dim)
            .collect::<Vec<_>>();
        let atom_functionals = PyList::empty(py);
        for atom in &self.inner.atoms {
            atom_functionals.append(manifold_sae_report(py, &atom.functional_evidence)?)?;
        }

        let selected_smooth = self
            .inner
            .selected_log_lambda_smooth
            .as_ref()
            .map(|values| values.iter().map(|value| value.exp()).collect::<Vec<_>>());
        let out = PyDict::new(py);
        out.set_item("K", self.inner.atoms.len())?;
        out.set_item("d_atom", common_dim)?;
        out.set_item("atom_dims", atom_dims)?;
        out.set_item("atom_topology", atom_topology)?;
        out.set_item("atom_topologies", atom_topologies)?;
        out.set_item("assignment", self.inner.assignment.clone())?;
        out.set_item("alpha", self.inner.alpha)?;
        out.set_item("learnable_alpha", self.inner.learnable_alpha)?;
        out.set_item("penalized_loss_score", self.inner.penalized_loss_score)?;
        out.set_item(
            "penalized_quasi_laplace_criterion",
            self.inner.penalized_quasi_laplace_criterion,
        )?;
        out.set_item(
            "criterion_kind",
            gam_sae::front_door::SaeCriterionKind::PenalizedQuasiLaplace.tag(),
        )?;
        out.set_item("reconstruction_r2", self.inner.reconstruction_r2)?;
        out.set_item("dispersion", self.inner.dispersion)?;
        out.set_item("avg_active_atoms", avg_active_atoms)?;
        out.set_item("mean_assignment_mass", mean_assignment_mass)?;
        out.set_item("active_dims", active_dims)?;
        out.set_item("atom_functionals", atom_functionals)?;
        out.set_item(
            "diagnostics",
            json_value_to_py(py, &self.inner.diagnostics)?,
        )?;
        out.set_item("cotrain", manifold_sae_report(py, &self.inner.cotrain)?)?;
        out.set_item("primitives", self.inner.primitive_names.clone())?;
        out.set_item("selected_smooth_lambdas", selected_smooth)?;
        Ok(out.unbind())
    }

    /// In-sample dense reconstruction `(N, p)` rebuilt from the stored per-atom
    /// coordinates, assignment codes, and decoder blocks — the Rust-owned
    /// counterpart of `ManifoldSAE.reconstruct_training`. Reads the codes from
    /// this handle's own state and calls the SAME pure-Rust core
    /// (`reconstruct_persisted_atom_set`) the `sae_manifold_reconstruct_ffi`
    /// pyfunction uses, so the output is bitwise-identical to the dataclass path.
    fn reconstruct_training<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = &self.inner;
        let decoder_owned: Vec<Array2<f64>> = inner
            .decoder_blocks
            .iter()
            .map(|b| manifold_sae_owned2(b))
            .collect::<PyResult<_>>()?;
        let coord_owned: Vec<Array2<f64>> = inner
            .coords
            .iter()
            .map(|c| manifold_sae_owned2(c))
            .collect::<PyResult<_>>()?;
        let assignments = manifold_sae_owned2(&inner.assignments)?;
        // Mirror the Python p_out: fitted columns when there are no atoms, else
        // the trained decoder block's output width.
        let p_out = if inner.decoder_blocks.is_empty() {
            inner.fitted.first().map_or(0, Vec::len)
        } else {
            inner.decoder_blocks[0].first().map_or(0, Vec::len)
        };
        let decoder_views: Vec<ndarray::ArrayView2<'_, f64>> =
            decoder_owned.iter().map(|a| a.view()).collect();
        let coord_views: Vec<ndarray::ArrayView2<'_, f64>> =
            coord_owned.iter().map(|a| a.view()).collect();
        let out = gam_sae::manifold::reconstruct_persisted_atom_set(
            &inner.geometry_plans,
            &decoder_views,
            &coord_views,
            assignments.view(),
            p_out,
        )
        .map_err(py_value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Dense reconstruction `(N, P)` from EXTERNALLY-supplied assignment codes
    /// `(N, K)`, decoded against this handle's stored per-atom coordinates and
    /// frozen decoder blocks — the accessor SAEBench's SCR / unlearning arm reads
    /// (zero a latent's code column, then decode to measure the ablated output).
    /// Identical persisted-atom-set assembler as
    /// [`reconstruct_training`](Self::reconstruct_training); only the assignment
    /// matrix is the caller's `codes` instead of the stored assignments. Like
    /// `reconstruct_training` it decodes each atom at its trained coordinate and
    /// does NOT re-apply the joint fit's hybrid collapse. The core validates
    /// `codes` has `K` columns (== atom count) and `p_out`-consistent widths.
    fn reconstruct_from_assignments<'py>(
        &self,
        py: Python<'py>,
        codes: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = &self.inner;
        let decoder_owned: Vec<Array2<f64>> = inner
            .decoder_blocks
            .iter()
            .map(|b| manifold_sae_owned2(b))
            .collect::<PyResult<_>>()?;
        let coord_owned: Vec<Array2<f64>> = inner
            .coords
            .iter()
            .map(|c| manifold_sae_owned2(c))
            .collect::<PyResult<_>>()?;
        let p_out = if inner.decoder_blocks.is_empty() {
            inner.fitted.first().map_or(0, Vec::len)
        } else {
            inner.decoder_blocks[0].first().map_or(0, Vec::len)
        };
        let decoder_views: Vec<ndarray::ArrayView2<'_, f64>> =
            decoder_owned.iter().map(|a| a.view()).collect();
        let coord_views: Vec<ndarray::ArrayView2<'_, f64>> =
            coord_owned.iter().map(|a| a.view()).collect();
        let out = gam_sae::manifold::reconstruct_persisted_atom_set(
            &inner.geometry_plans,
            &decoder_views,
            &coord_views,
            codes.as_array(),
            p_out,
        )
        .map_err(py_value_error)?;
        Ok(out.into_pyarray(py))
    }

    /// Frozen anchor dictionary `(K, P)` — one representative ambient direction
    /// per atom, the linear-`(K, P)`-dictionary analog SAEBench's curved
    /// `audit_sae` arm consumes when collapsing the curved per-atom decoders.
    ///
    /// MODELING CHOICE (documented, principled, basis-agnostic): row `k` is the
    /// MEAN decoded ambient direction of atom `k` over its OWN fitted coordinates,
    /// `mean_i Φ_k(coords_k[i])·B_k` — the "center" of the curved atom's shape.
    /// This is deliberately the atom's INTRINSIC mean shape (each row decoded at
    /// unit assignment weight, NOT its activation-weighted contribution), so an
    /// atom's dictionary direction does not shrink just because it was rarely
    /// active. For a d=1 Fourier atom it coincides with the DC / constant-harmonic
    /// decoder row; for a linear atom it is the mean of its linear image. Chosen
    /// over "decode at the single mean coordinate" because a coordinate-space mean
    /// is ill-defined for a periodic atom (angles need a circular mean), whereas
    /// the ambient-image mean is always well-defined. The per-atom decode reuses
    /// the same persisted-atom-set assembler as `reconstruct_training`; the row
    /// reduction is done in Rust. An atom with zero fitted rows yields a zero row.
    fn frozen_dictionary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = &self.inner;
        let k_atoms = inner.decoder_blocks.len();
        let p_out = if inner.decoder_blocks.is_empty() {
            inner.fitted.first().map_or(0, Vec::len)
        } else {
            inner.decoder_blocks[0].first().map_or(0, Vec::len)
        };
        let mut dictionary = Array2::<f64>::zeros((k_atoms, p_out));
        for k in 0..k_atoms {
            let decoder = manifold_sae_owned2(&inner.decoder_blocks[k])?;
            let coords = manifold_sae_owned2(&inner.coords[k])?;
            let n_rows = coords.nrows();
            if n_rows == 0 {
                continue;
            }
            // Decode atom k ALONE at its stored coordinates (unit weight) through
            // the shared assembler, then average the ambient rows (Rust-side).
            let assignments = Array2::<f64>::ones((n_rows, 1));
            let decoder_view = decoder.view();
            let coords_view = coords.view();
            let decoded = gam_sae::manifold::reconstruct_persisted_atom_set(
                std::slice::from_ref(&inner.geometry_plans[k]),
                std::slice::from_ref(&decoder_view),
                std::slice::from_ref(&coords_view),
                assignments.view(),
                p_out,
            )
            .map_err(py_value_error)?;
            let mean = decoded.mean_axis(ndarray::Axis(0)).ok_or_else(|| {
                py_value_error("frozen_dictionary: atom decoded to zero rows".to_string())
            })?;
            dictionary.row_mut(k).assign(&mean);
        }
        Ok(dictionary.into_pyarray(py))
    }

    /// Sample one atom's decoded curve `Φ_k(coords)·B_k` at coordinates
    /// `(n, d)` → `(n, P)`: atom `k` alone at unit assignment, through the same
    /// persisted-atom-set assembler as [`frozen_dictionary`](Self::frozen_dictionary).
    fn atom_curve<'py>(
        &self,
        py: Python<'py>,
        atom_k: usize,
        coords: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let inner = &self.inner;
        let (Some(plan), Some(decoder_block)) = (
            inner.geometry_plans.get(atom_k),
            inner.decoder_blocks.get(atom_k),
        ) else {
            return Err(py_value_error(format!(
                "ManifoldSAE.atom_curve: atom {atom_k} out of range for K={}",
                inner.decoder_blocks.len()
            )));
        };
        let decoder = manifold_sae_owned2(decoder_block)?;
        let coords = coords.as_array();
        let assignments = Array2::<f64>::ones((coords.nrows(), 1));
        let decoder_view = decoder.view();
        let curve = gam_sae::manifold::reconstruct_persisted_atom_set(
            std::slice::from_ref(plan),
            std::slice::from_ref(&decoder_view),
            std::slice::from_ref(&coords),
            assignments.view(),
            decoder.ncols(),
        )
        .map_err(py_value_error)?;
        Ok(curve.into_pyarray(py))
    }

    /// Steering plan with output dosimetry for one atom — the Rust-owned
    /// counterpart of `ManifoldSAE.steer` (#980/#2091). Reads the model geometry
    /// (decoder blocks, coords, logits, and the attached output-Fisher shard)
    /// from this handle's own state and routes through the SAME
    /// `steer_delta_from_arrays` rebuild the `sae_steer_delta` pyfunction uses, so
    /// the Fisher shard is NOT re-marshalled across the FFI boundary per call
    /// (acceptance bullet 2) and the returned plan is bitwise-identical to the
    /// dataclass path. The persisted geometry plans rebuild the exact fitted
    /// evaluator and reference metric for every atom.
    #[pyo3(signature = (atom_k, metric_row, amplitude, t_from, t_to))]
    fn steer<'py>(
        &self,
        py: Python<'py>,
        atom_k: usize,
        metric_row: usize,
        amplitude: f64,
        t_from: PyReadonlyArray1<'py, f64>,
        t_to: PyReadonlyArray1<'py, f64>,
    ) -> PyResult<Py<PyDict>> {
        let inner = &self.inner;
        let decoder_owned: Vec<Array2<f64>> = inner
            .decoder_blocks
            .iter()
            .map(|b| manifold_sae_owned2(b))
            .collect::<PyResult<_>>()?;
        let coord_owned: Vec<Array2<f64>> = inner
            .coords
            .iter()
            .map(|c| manifold_sae_owned2(c))
            .collect::<PyResult<_>>()?;
        let logits_owned = manifold_sae_owned2(&inner.low_level_logits)?;
        let decoder_views: Vec<ndarray::ArrayView2<'_, f64>> =
            decoder_owned.iter().map(|a| a.view()).collect();
        let coord_views: Vec<ndarray::ArrayView2<'_, f64>> =
            coord_owned.iter().map(|a| a.view()).collect();
        let top_k = inner
            .top_k
            .map(|support| {
                usize::try_from(support).map_err(|_| {
                    py_value_error(format!(
                        "ManifoldSAE.steer: saved top_k must be non-negative; got {support}"
                    ))
                })
            })
            .transpose()?;
        let plan = steer_delta_with_metric_from_arrays(
            atom_k,
            metric_row,
            amplitude,
            t_from.as_array(),
            t_to.as_array(),
            &inner.geometry_plans,
            &decoder_views,
            &coord_views,
            logits_owned.view(),
            inner.assignment.as_str(),
            top_k,
            inner.tau,
            inner.alpha,
            inner.threshold_gate_threshold,
            self.fisher_metric.clone(),
        )?;
        steer_plan_to_pydict(py, plan)
    }

    /// Target-dose steering (gh#2263): solve for how far to move one atom's
    /// coordinate along a chart direction so the move lands a requested output-KL
    /// dose. The move is written at the row's own fitted gate, so it stays a chord
    /// of the atom's decoded image; the landing coordinate `t_to` is returned, never
    /// requested. The required `request` mapping contains `atom_k`, `metric_row`,
    /// `target_nats`, `t_from`, and `direction`, and no other key: the solve
    /// resolves the displacement to its representation limit with no accuracy or
    /// probe-budget option. Returns the plan with `seed_displacement` and the solved
    /// `displacement` plus, when a plan-aware `probe` is supplied, one atomic
    /// observation mapping with `effective_delta`, `exact_directional_nats`,
    /// `measured_nats`, and required optional `certified_attainable_upper_nats`.
    /// The latter is `None` unless the callback can prove a global upper bound over
    /// every displacement along this direction; pointwise plateaus are not
    /// certificates. The callback receives the complete public steer-plan mapping,
    /// so it cannot silently execute a different activation move. Reuses the SAME
    /// frozen-dictionary rebuild as `steer`.
    #[pyo3(signature = (request, probe = None))]
    fn steer_to_target<'py>(
        &self,
        py: Python<'py>,
        request: &Bound<'py, PyDict>,
        probe: Option<PyObject>,
    ) -> PyResult<Py<PyDict>> {
        let ManifoldSteerToTargetRequest {
            atom_k,
            metric_row,
            target_nats,
            t_from,
            direction,
        } = ManifoldSteerToTargetRequest::from_pydict(request)?;
        let inner = &self.inner;
        // Same frozen-dictionary marshalling as `steer` (kept inline so the two
        // steering entries rebuild from identical handle state).
        let decoder_owned: Vec<Array2<f64>> = inner
            .decoder_blocks
            .iter()
            .map(|b| manifold_sae_owned2(b))
            .collect::<PyResult<_>>()?;
        let coord_owned: Vec<Array2<f64>> = inner
            .coords
            .iter()
            .map(|c| manifold_sae_owned2(c))
            .collect::<PyResult<_>>()?;
        let logits_owned = manifold_sae_owned2(&inner.low_level_logits)?;
        let decoder_views: Vec<ndarray::ArrayView2<'_, f64>> =
            decoder_owned.iter().map(|a| a.view()).collect();
        let coord_views: Vec<ndarray::ArrayView2<'_, f64>> =
            coord_owned.iter().map(|a| a.view()).collect();
        let top_k = inner
            .top_k
            .map(|support| {
                usize::try_from(support).map_err(|_| {
                    py_value_error(format!(
                        "ManifoldSAE.steer_to_target: saved top_k must be non-negative; got {support}"
                    ))
                })
            })
            .transpose()?;

        // The external model adapter receives the exact public plan and returns
        // the three inseparable quantities the Rust dose contract validates.
        let mut probe_boxed: Option<
            Box<gam_sae::inference::steering::AppliedDoseProbe<'_>>,
        > = probe.map(|obj| {
            let boxed: Box<gam_sae::inference::steering::AppliedDoseProbe<'_>> =
                Box::new(move |plan: &gam_sae::inference::steering::SteerPlan| {
                    Python::attach(|py| {
                        let plan_dict = steer_plan_to_pydict(py, plan.clone()).map_err(|error| {
                            format!("steer_to_target could not serialize probe plan: {error}")
                        })?;
                        let result = obj
                            .call1(py, (plan_dict,))
                            .map_err(|error| format!("steer_to_target probe raised: {error}"))?;
                        let result = result.bind(py).cast::<PyDict>().map_err(|error| {
                            format!(
                                "steer_to_target probe must return a mapping with effective_delta, \
                                 exact_directional_nats, measured_nats, and \
                                 certified_attainable_upper_nats: {error}"
                            )
                        })?;
                        let required = |key: &str| {
                            result
                                .get_item(key)
                                .map_err(|error| error.to_string())?
                                .ok_or_else(|| {
                                    format!("steer_to_target probe result is missing {key:?}")
                                })
                        };
                        let effective_delta = required("effective_delta")?
                            .extract::<Vec<f64>>()
                            .map_err(|error| {
                                format!(
                                    "steer_to_target probe effective_delta must be a float list: {error}"
                                )
                            })?;
                        let exact_directional_nats = required("exact_directional_nats")?
                            .extract::<f64>()
                            .map_err(|error| {
                                format!(
                                    "steer_to_target probe exact_directional_nats must be a float: {error}"
                                )
                            })?;
                        let measured_nats = required("measured_nats")?
                            .extract::<f64>()
                            .map_err(|error| {
                                format!(
                                    "steer_to_target probe measured_nats must be a float: {error}"
                                )
                            })?;
                        let certified_attainable_upper_nats =
                            required("certified_attainable_upper_nats")?
                                .extract::<Option<f64>>()
                                .map_err(|error| {
                                    format!(
                                        "steer_to_target probe \
                                         certified_attainable_upper_nats must be a float or \
                                         None: {error}"
                                    )
                                })?;
                        Ok(gam_sae::inference::steering::AppliedDoseObservation {
                            effective_delta: Array1::from(effective_delta),
                            exact_directional_nats,
                            measured_nats,
                            certified_attainable_upper_nats,
                        })
                    })
                });
            boxed
        });
        let probe_ref = probe_boxed.as_deref_mut();

        let plan = steer_to_target_from_arrays(
            SteerToTargetArraysRequest {
                atom_k,
                metric_row,
                target_nats,
                t_from: t_from.view(),
                direction: direction.view(),
                geometry_plans: &inner.geometry_plans,
                decoder_blocks: &decoder_views,
                coords: &coord_views,
                logits: logits_owned.view(),
                assignment_kind: inner.assignment.as_str(),
                top_k,
                tau: inner.tau,
                alpha: inner.alpha,
                threshold_gate_threshold: inner.threshold_gate_threshold,
                fisher_metric: self.fisher_metric.clone(),
            },
            probe_ref,
        )?;
        target_dose_plan_to_pydict(py, plan)
    }

    /// Held-out dense reconstruction `(N, p)` of `x_new` — the Rust-owned
    /// counterpart of `ManifoldSAE.reconstruct` for out-of-sample rows. Runs the
    /// frozen-decoder OOS Newton solve through the SAME typed gam-sae entry the
    /// `sae_manifold_predict_oos` pyfunction uses, reading the trained
    /// geometry, terminal ρ*, and hybrid-collapsed straight sub-models from this
    /// handle's own state (no per-call re-marshalling), and returns the payload's
    /// `fitted` array. Unlike the dataclass path there is no training-data
    /// shortcut: every call runs the OOS solve.
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<PyObject> {
        let payload = self.oos_payload_dict(py, x_new)?;
        let bound = payload.bind(py);
        let fitted = bound
            .get_item("fitted")?
            .ok_or_else(|| py_value_error("OOS payload missing 'fitted'".to_string()))?;
        Ok(fitted.unbind())
    }

    fn predict<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<PyObject> {
        let payload = self.oos_payload_dict(py, x_new)?;
        let bound = payload.bind(py);
        let fitted = bound
            .get_item("fitted")?
            .ok_or_else(|| py_value_error("OOS payload missing 'fitted'".to_string()))?;
        Ok(fitted.unbind())
    }

    /// One coherent converged latent state.
    ///
    /// With no input, this returns the state persisted by the training fit.
    /// With `x_new`, it runs one frozen-decoder OOS solve and returns its
    /// reconstruction, assignments, logits, coordinates, and penalized loss
    /// together; no field is recomputed by a separate inference call.
    #[pyo3(signature = (x_new=None))]
    fn converged_latents<'py>(
        &self,
        py: Python<'py>,
        x_new: Option<PyReadonlyArray2<'py, f64>>,
    ) -> PyResult<Py<PyDict>> {
        if let Some(values) = x_new {
            let payload = self.oos_payload_dict(py, values)?;
            let raw = payload.bind(py);
            let assignments = raw
                .get_item("assignments_z")?
                .ok_or_else(|| py_value_error("OOS payload missing 'assignments_z'".to_string()))?;
            let fitted = raw
                .get_item("fitted")?
                .ok_or_else(|| py_value_error("OOS payload missing 'fitted'".to_string()))?;
            let logits = raw
                .get_item("logits")?
                .ok_or_else(|| py_value_error("OOS payload missing 'logits'".to_string()))?;
            let penalized_loss = raw.get_item("oos_penalized_loss")?.ok_or_else(|| {
                py_value_error("OOS payload missing 'oos_penalized_loss'".to_string())
            })?;
            let penalized_loss_breakdown =
                raw.get_item("penalized_loss_breakdown")?.ok_or_else(|| {
                    py_value_error("OOS payload missing 'penalized_loss_breakdown'".to_string())
                })?;
            let atoms = raw
                .get_item("atoms")?
                .ok_or_else(|| py_value_error("OOS payload missing 'atoms'".to_string()))?;
            let atoms = atoms.cast::<PyList>()?;
            let coords = PyList::empty(py);
            let atom_images = PyList::empty(py);
            for atom in atoms.iter() {
                let atom = atom.cast::<PyDict>()?;
                let block = atom.get_item("on_atom_coords_t")?.ok_or_else(|| {
                    py_value_error("OOS atom payload missing 'on_atom_coords_t'".to_string())
                })?;
                coords.append(block)?;
                let reconstruction = atom.get_item("atom_reconstruction")?.ok_or_else(|| {
                    py_value_error("OOS atom payload missing 'atom_reconstruction'".to_string())
                })?;
                atom_images.append(reconstruction)?;
            }
            let out = PyDict::new(py);
            out.set_item("fitted", fitted)?;
            out.set_item("assignments", assignments)?;
            out.set_item("logits", logits)?;
            out.set_item("coords", coords)?;
            // The frozen-decoder solve's own negative penalized loss on these rows
            // and its components (#2933 F42). They belong to this batch, unlike the
            // training fit's `penalized_loss_score` and
            // `penalized_quasi_laplace_criterion` getters.
            out.set_item("oos_penalized_loss", penalized_loss)?;
            out.set_item("penalized_loss_breakdown", penalized_loss_breakdown)?;
            // Native, unweighted per-atom decoded images g_k(t_ik). Consumers
            // obtain the additive contribution as a_ik * g_k(t_ik).
            // Exposing the already-materialized OOS report prevents Python
            // callers from replaying an incomplete basis zoo (and getting
            // sphere / torus / Mobius decoding wrong).
            out.set_item("atom_images", atom_images)?;
            return Ok(out.unbind());
        }

        let out = PyDict::new(py);
        out.set_item("fitted", manifold_sae_vec2(py, &self.inner.fitted)?)?;
        out.set_item(
            "assignments",
            manifold_sae_vec2(py, &self.inner.assignments)?,
        )?;
        out.set_item(
            "logits",
            manifold_sae_vec2(py, &self.inner.low_level_logits)?,
        )?;
        out.set_item("coords", manifold_sae_list2(py, &self.inner.coords)?)?;
        Ok(out.unbind())
    }

    /// Held-out soft assignment codes `(N, K)` for `x_new` — the Rust-owned
    /// counterpart of `ManifoldSAE.encode`. Runs the same frozen-decoder OOS
    /// solve as [`reconstruct`](Self::reconstruct) and returns the payload's
    /// `assignments_z` array.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        x_new: PyReadonlyArray2<'py, f64>,
    ) -> PyResult<PyObject> {
        let payload = self.oos_payload_dict(py, x_new)?;
        let bound = payload.bind(py);
        let codes = bound
            .get_item("assignments_z")?
            .ok_or_else(|| py_value_error("OOS payload missing 'assignments_z'".to_string()))?;
        Ok(codes.unbind())
    }

    // --- dense numeric getters -------------------------------------------
    #[getter]
    fn fitted<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        manifold_sae_vec2(py, &self.inner.fitted)
    }
    #[getter]
    fn assignments<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        manifold_sae_vec2(py, &self.inner.assignments)
    }
    #[getter]
    fn low_level_logits<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f64>>> {
        manifold_sae_vec2(py, &self.inner.low_level_logits)
    }
    #[getter]
    fn training_mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        manifold_sae_vec1(py, &self.inner.training_mean)
    }
    #[getter]
    fn tier0_scale<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .tier0_scale
            .as_ref()
            .map(|scale| manifold_sae_vec1(py, scale))
    }
    #[getter]
    fn coords<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        manifold_sae_list2(py, &self.inner.coords)
    }
    #[getter]
    fn decoder_blocks<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        manifold_sae_list2(py, &self.inner.decoder_blocks)
    }
    /// Typed manifold-crosscoder layout and reports, or `None` for a plain SAE.
    #[getter]
    fn crosscoder(&self, py: Python<'_>) -> PyResult<PyObject> {
        match &self.inner.crosscoder {
            Some(payload) => {
                let value = serde_json::to_value(payload)
                    .map_err(|error| py_value_error(error.to_string()))?;
                json_value_to_py(py, &value)
            }
            None => Ok(py.None()),
        }
    }
    /// The per-atom object surface — a list of [`AtomCore`] handles, each read by
    /// attribute (`atom.basis`, `atom.decoder_coefficients()`, …), NOT a list of
    /// dicts. This preserves the `SaeManifoldAtomFit` duck-type consumers use.
    #[getter]
    fn atoms<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = PyList::empty(py);
        for (atom, plan) in self.inner.atoms.iter().zip(&self.inner.geometry_plans) {
            list.append(Py::new(
                py,
                AtomCore {
                    inner: atom.clone(),
                    basis: sae_atom_basis_kind_name(plan.kind()),
                },
            )?)?;
        }
        Ok(list)
    }
    #[getter]
    fn geometry_plans(&self, py: Python<'_>) -> PyResult<PyObject> {
        let value = serde_json::to_value(&self.inner.geometry_plans)
            .map_err(|error| py_value_error(error.to_string()))?;
        json_value_to_py(py, &value)
    }
    #[getter]
    fn fisher_factors<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyArray3<f64>>>> {
        match &self.inner.fisher_factors {
            None => Ok(None),
            Some(v) => Ok(Some(manifold_sae_vec3(py, v)?)),
        }
    }
    /// Atomically validate, pack, and install an output-Fisher shard.  No field
    /// becomes visible until the complete `RowMetric` has been constructed, so
    /// a failed attach leaves the prior model state untouched.
    #[pyo3(signature = (factors, provenance, factor_kind, mass_residual=None))]
    fn attach_fisher<'py>(
        &mut self,
        factors: PyReadonlyArray3<'py, f64>,
        provenance: String,
        factor_kind: String,
        mass_residual: Option<PyReadonlyArray1<'py, f64>>,
    ) -> PyResult<()> {
        let n_rows = self.inner.fitted.len();
        let p_out = self.inner.fitted.first().map_or(0, Vec::len);
        let request = SaeFisherRowMetricRequest::from_tag(
            factors.as_array(),
            n_rows,
            p_out,
            Some(&provenance),
            Some(&factor_kind),
            mass_residual.as_ref().map(|values| values.as_array()),
        )
        .map_err(py_value_error)?;
        let metric = build_sae_fisher_row_metric(request).map_err(py_value_error)?;
        let metric_label =
            gam_sae::manifold::metric_provenance_label(metric.provenance()).to_string();
        let factors_nested = factors
            .as_array()
            .outer_iter()
            .map(|matrix| matrix.rows().into_iter().map(|row| row.to_vec()).collect())
            .collect();
        let mass_nested = mass_residual.map(|values| values.as_array().to_vec());

        self.inner.fisher_factors = Some(factors_nested);
        self.inner.fisher_mass_residual = mass_nested;
        self.inner.fisher_provenance = Some(provenance);
        self.inner.fisher_factor_kind = Some(factor_kind);
        self.inner.metric_provenance = metric_label;
        self.fisher_metric = Some(metric);
        self.fisher_metric_build_count += 1;
        Ok(())
    }

    /// Explicitly remove the Fisher state.  Detach is a separate operation;
    /// `attach_fisher(None)` is not a compatibility alias.
    fn detach_fisher(&mut self) {
        self.inner.fisher_factors = None;
        self.inner.fisher_mass_residual = None;
        self.inner.fisher_provenance = None;
        self.inner.fisher_factor_kind = None;
        self.inner.metric_provenance = "Euclidean".to_string();
        self.fisher_metric = None;
    }

    #[getter]
    fn fisher_metric_build_count(&self) -> usize {
        self.fisher_metric_build_count
    }
    #[getter]
    fn fisher_mass_residual<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .fisher_mass_residual
            .as_ref()
            .map(|v| manifold_sae_vec1(py, v))
    }
    #[getter]
    fn selected_log_lambda_smooth<'py>(
        &self,
        py: Python<'py>,
    ) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .selected_log_lambda_smooth
            .as_ref()
            .map(|v| manifold_sae_vec1(py, v))
    }
    /// Selected per-atom smoothing precisions on their natural scale.
    ///
    /// The fitted payload stores log-precisions because the native outer solve
    /// works in unconstrained coordinates.  Exponentiation belongs here in the
    /// Rust-owned model surface, not in a torch wrapper that would otherwise
    /// duplicate model math.
    #[getter]
    fn selected_lambda_smooth<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyArray1<f64>>> {
        self.inner
            .selected_log_lambda_smooth
            .as_ref()
            .map(|values| {
                let lambdas = values.iter().map(|value| value.exp()).collect::<Vec<_>>();
                manifold_sae_vec1(py, &lambdas)
            })
    }
    #[getter]
    fn selected_log_ard<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyList>>> {
        match &self.inner.selected_log_ard {
            None => Ok(None),
            Some(v) => {
                let list = PyList::empty(py);
                for row in v {
                    list.append(manifold_sae_vec1(py, row))?;
                }
                Ok(Some(list))
            }
        }
    }

    // --- scalar config getters -------------------------------------------
    #[getter]
    fn schema(&self) -> String {
        self.inner.schema.clone()
    }
    #[getter]
    fn atom_topology(&self) -> PyResult<String> {
        self.atom_topology_name()
    }
    #[getter]
    fn assignment(&self) -> String {
        self.inner.assignment.clone()
    }
    #[getter]
    fn assignment_label(&self) -> String {
        self.inner.assignment_label.clone()
    }
    #[getter]
    fn metric_provenance(&self) -> String {
        self.inner.metric_provenance.clone()
    }
    #[getter]
    fn shape_covariance_operator(&self) -> String {
        self.inner.shape_covariance_operator.clone()
    }
    #[getter]
    fn shape_covariance_frame_conditioning_reason(&self) -> Option<String> {
        self.inner.shape_covariance_frame_conditioning_reason.clone()
    }
    #[getter]
    fn fisher_provenance(&self) -> Option<String> {
        self.inner.fisher_provenance.clone()
    }
    #[getter]
    fn fisher_factor_kind(&self) -> Option<String> {
        self.inner.fisher_factor_kind.clone()
    }
    #[getter]
    fn structure_certificate_json(&self) -> Option<String> {
        self.inner.structure_certificate.clone()
    }
    #[getter]
    fn alpha(&self) -> f64 {
        self.inner.alpha
    }
    #[getter]
    fn learnable_alpha(&self) -> bool {
        self.inner.learnable_alpha
    }
    #[getter]
    fn tau(&self) -> f64 {
        self.inner.tau
    }
    #[getter]
    fn sparsity_strength(&self) -> f64 {
        self.inner.sparsity_strength
    }
    #[getter]
    fn smoothness(&self) -> f64 {
        self.inner.smoothness
    }
    #[getter]
    fn learning_rate(&self) -> f64 {
        self.inner.learning_rate
    }
    #[getter]
    fn max_iter(&self) -> i64 {
        self.inner.max_iter
    }
    #[getter]
    fn random_state(&self) -> i64 {
        self.inner.random_state
    }
    #[getter]
    fn top_k(&self) -> Option<i64> {
        self.inner.top_k
    }
    #[getter]
    fn threshold_gate_threshold(&self) -> f64 {
        self.inner.threshold_gate_threshold
    }
    #[getter]
    fn dispersion(&self) -> f64 {
        self.inner.dispersion
    }
    /// Whether the immutable fit installed top-1 OOS projection routing.
    #[getter]
    fn oos_projection_top1(&self) -> bool {
        self.inner.oos_projection_top1
    }
    #[getter]
    fn reconstruction_r2(&self) -> f64 {
        self.inner.reconstruction_r2
    }
    /// The honest penalized-loss score (`None` for closed-form payloads).
    #[getter]
    fn penalized_loss_score(&self) -> Option<f64> {
        self.inner.penalized_loss_score
    }
    /// Terminal custom penalized quasi-Laplace scalar; not normalized LAML/REML/evidence.
    #[getter]
    fn penalized_quasi_laplace_criterion(&self) -> f64 {
        self.inner.penalized_quasi_laplace_criterion
    }
    /// Which criterion `penalized_quasi_laplace_criterion` is. An overcomplete
    /// support fit reports a different kind that does not compare (#2933 F27).
    #[getter]
    fn criterion_kind(&self) -> &'static str {
        gam_sae::front_door::SaeCriterionKind::PenalizedQuasiLaplace.tag()
    }
    #[getter]
    fn selected_log_lambda_sparse(&self) -> Option<f64> {
        self.inner.selected_log_lambda_sparse
    }
    /// The number of atoms the fit settled on (= `len(atoms)`).
    #[getter]
    fn chosen_k(&self) -> usize {
        self.inner.atoms.len()
    }

    // --- geometry-derived list getters -----------------------------------
    #[getter]
    fn atom_topologies(&self) -> PyResult<Vec<String>> {
        self.atom_topology_names()
    }
    #[getter]
    fn primitive_names(&self) -> Vec<String> {
        self.inner.primitive_names.clone()
    }
    #[getter]
    fn basis_kinds(&self) -> Vec<String> {
        self.basis_kind_names()
    }
    #[getter]
    fn atom_dims(&self) -> Vec<usize> {
        self.inner
            .geometry_plans
            .iter()
            .map(SaeAtomGeometryPlan::latent_dim)
            .collect()
    }
    #[getter]
    fn basis_sizes(&self) -> PyResult<Vec<usize>> {
        self.inner
            .geometry_plans
            .iter()
            .map(SaeAtomGeometryPlan::basis_size)
            .collect::<Result<Vec<_>, _>>()
            .map_err(py_value_error)
    }

    // --- diagnostic / certificate report-block getters -------------------
    #[getter]
    fn diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        json_value_to_py(py, &self.inner.diagnostics)
    }
    #[getter]
    fn solver_plan(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.solver_plan)
    }
    #[getter]
    fn atom_two_lens(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.atom_two_lens)
    }
    #[getter]
    fn residual_gauge(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.residual_gauge)
    }
    #[getter]
    fn incoherence_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.incoherence_report)
    }
    #[getter]
    fn curvature_report(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.curvature_report)
    }
    #[getter]
    fn coordinate_fidelity(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.coordinate_fidelity)
    }
    #[getter]
    fn decoder_embeddedness(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.decoder_embeddedness)
    }
    #[getter]
    fn topology_persistence(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.topology_persistence)
    }
    #[getter]
    fn atom_inference_reports(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.atom_inference)
    }
    #[getter]
    fn certificates(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.certificates)
    }
    #[getter]
    fn cotrain(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.cotrain)
    }
    #[getter]
    fn hybrid_split(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.hybrid_split)
    }
    /// The persisted outer-ρ termination verdict/ledger (#2235).
    #[getter]
    fn termination(&self, py: Python<'_>) -> PyResult<PyObject> {
        manifold_sae_report(py, &self.inner.termination)
    }
    /// The persisted per-pass structured-residual alternation diagnostics (#2021).
    #[getter]
    fn structured_residual_diagnostics(&self, py: Python<'_>) -> PyResult<PyObject> {
        json_value_to_py(
            py,
            &serde_json::Value::Array(self.inner.structured_residual_diagnostics.clone()),
        )
    }
}
