// The gamfit exception hierarchy and the typed engine→Python error
// adaptors now live in `crate::ffi_errors`; they are re-exported at the
// crate root so the `#[pyfunction]`s below keep referring to them by their
// bare names (`py_value_error`, `estimation_error_to_pyerr`, etc.).

#[pyfunction]
fn torch_from_fitted(
    module_cls: &Bound<'_, PyAny>,
    model: &Bound<'_, PyAny>,
) -> PyResult<Py<PyAny>> {
    if !model.hasattr("_model_bytes")? {
        return Err(py_value_error(
            "from_fitted requires a fitted gamfit.Model instance".to_string(),
        ));
    }
    let module = module_cls.call0()?;
    module.setattr("_model", model)?;
    Ok(module.unbind())
}

/// Return the terms-layer orthonormal coefficient chart for the weighted
/// sum-to-zero constraint `1ᵀ W B Z = 0`.
///
/// Python performs the `B @ Z` and `Z.T @ S @ Z` products in torch so the fit
/// remains connected to differentiable design/penalty inputs; Rust remains
/// the sole owner of the rank convention and gauge construction.
#[pyfunction(signature = (basis, weights = None))]
fn weighted_sum_to_zero_transform<'py>(
    py: Python<'py>,
    basis: PyReadonlyArray2<'py, f64>,
    weights: Option<PyReadonlyArray1<'py, f64>>,
) -> PyResult<Py<PyArray2<f64>>> {
    let basis_view = basis.as_array();
    if basis_view.nrows() == 0 {
        return Err(py_value_error(
            "weighted_sum_to_zero_transform requires at least one basis row".to_string(),
        ));
    }
    if let Some(((row, col), value)) = basis_view
        .indexed_iter()
        .find(|(_, value)| !value.is_finite())
    {
        return Err(py_value_error(format!(
            "basis[{row},{col}] must be finite; got {value}"
        )));
    }
    let weights_view = match weights.as_ref() {
        Some(weights) => {
            let view = weights.as_array();
            if view.len() != basis_view.nrows() {
                return Err(py_value_error(format!(
                    "weights length {} does not match basis rows {}",
                    view.len(),
                    basis_view.nrows()
                )));
            }
            if let Some((row, value)) = view
                .iter()
                .enumerate()
                .find(|(_, value)| !value.is_finite() || **value < 0.0)
            {
                return Err(py_value_error(format!(
                    "weights[{row}] must be finite and non-negative; got {value}"
                )));
            }
            if view.iter().all(|value| *value == 0.0) {
                return Err(py_value_error(
                    "weighted_sum_to_zero_transform requires positive total weight".to_string(),
                ));
            }
            Some(view)
        }
        None => None,
    };
    let (_, transform) = gam::terms::basis::apply_sum_to_zero_constraint(basis_view, weights_view)
        .map_err(basis_error_to_pyerr)?;
    Ok(transform.into_pyarray(py).unbind())
}

/// Exact continuum shape cone `A * beta >= b` for raw open-B-spline control
/// coefficients. The Rust terms layer owns the knot geometry so Torch and the
/// native fit path cannot drift into different monotonicity/curvature rules.
#[pyfunction]
fn bspline_shape_constraints(
    py: Python<'_>,
    knots: PyReadonlyArray1<'_, f64>,
    degree: usize,
    shape: &str,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray1<f64>>)> {
    let shape = gam::terms::smooth::parse_shape_constraint(shape).map_err(py_value_error)?;
    let constraints = gam::terms::smooth::shape_constraints::bspline_shape_linear_constraints(
        knots.as_array(),
        degree,
        shape,
    )
    .map_err(basis_error_to_pyerr)?
    .ok_or_else(|| {
        py_value_error("bspline_shape_constraints requires a non-None shape".to_string())
    })?;
    Ok((
        constraints.a.into_pyarray(py).unbind(),
        constraints.b.into_pyarray(py).unbind(),
    ))
}

fn build_wrapped_periodic_harmonic_basis_with_jet(
    t: ArrayView1<'_, f64>,
    n_harmonics: usize,
    label: &str,
) -> Result<(Array2<f64>, Array3<f64>, Array2<f64>), String> {
    if t.iter().any(|value| !value.is_finite()) {
        return Err(format!("{label} requires finite t values"));
    }

    let n_rows = t.len();
    let n_cols = 1 + 2 * n_harmonics;
    let mut phi = Array2::<f64>::zeros((n_rows, n_cols));
    let mut jet = Array3::<f64>::zeros((n_rows, n_cols, 1));
    let mut penalty = Array2::<f64>::zeros((n_cols, n_cols));

    phi.column_mut(0).fill(1.0);
    penalty[[0, 0]] = 1.0e-8;

    for h in 1..=n_harmonics {
        let h_f = h as f64;
        let frequency = std::f64::consts::TAU * h_f;
        let sin_col = 1 + 2 * (h - 1);
        let cos_col = sin_col + 1;
        let harmonic_penalty = h_f * h_f * h_f * h_f;

        penalty[[sin_col, sin_col]] = harmonic_penalty;
        penalty[[cos_col, cos_col]] = harmonic_penalty;

        for row in 0..n_rows {
            let angle = frequency * t[row].rem_euclid(1.0);
            let sin_value = angle.sin();
            let cos_value = angle.cos();

            phi[[row, sin_col]] = sin_value;
            phi[[row, cos_col]] = cos_value;
            jet[[row, sin_col, 0]] = frequency * cos_value;
            jet[[row, cos_col, 0]] = -frequency * sin_value;
        }
    }

    Ok((phi, jet, penalty))
}

#[pyfunction(signature = (points, centers, m = 2))]
fn duchon_basis_with_jet<'py>(
    py: Python<'py>,
    points: PyReadonlyArray2<'py, f64>,
    centers: PyReadonlyArray2<'py, f64>,
    m: usize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>, Py<PyArray2<f64>>)> {
    if m == 0 {
        return Err(py_value_error("Duchon m must be at least 1".to_string()));
    }
    let pts = points.as_array();
    let ctrs = centers.as_array();
    if pts.ncols() != ctrs.ncols() {
        return Err(py_value_error(format!(
            "points has d={} but centers has d={}",
            pts.ncols(),
            ctrs.ncols()
        )));
    }
    if pts.iter().any(|value| !value.is_finite()) || ctrs.iter().any(|value| !value.is_finite()) {
        return Err(py_value_error(
            "duchon_basis_with_jet requires finite points and centers".to_string(),
        ));
    }

    let requested_nullspace = duchon_nullspace_order_from_m(m);
    let spec = DuchonBasisSpec {
        radial_reparam: None,
        center_strategy: CenterStrategy::UserProvided(ctrs.to_owned()),
        length_scale: None,
        power: 0.0,
        nullspace_order: requested_nullspace,
        identifiability: SpatialIdentifiability::None,
        aniso_log_scales: None,
        operator_penalties: Default::default(),
        periodic: None,
        boundary: OneDimensionalBoundary::Open,
    };
    // The pure scale-free Duchon design (`power = 0`, `length_scale = None`)
    // and its analytic input-location first jet are built *together* by the
    // single Rust-core helper `duchon_sae_atom_basis_with_jet`. Building both
    // from one constraint null space `Z` and one kernel amplification `α`
    // guarantees the returned jet is the exact `t`-derivative of the returned
    // `Φ` column-for-column (`J_kernel = α·K'(t,C)·Z`, polynomial columns
    // carrying their own monomial derivative and no amplification) — there is
    // no second, independently-scaled forward pipeline that could drift out of
    // lockstep on the amplification, the null-space basis, or the polynomial
    // column ordering. This is the model the issue prescribes.
    let (phi, jet) = py
        .detach_on_pool(|| duchon_sae_atom_basis_with_jet(pts, ctrs, requested_nullspace))
        .map_err(basis_error_to_pyerr)?;

    // The penalty matrix `S = Zᵀ K_CC Z` is the conditionally-PD penalty of the
    // *same* basis. It comes from the forward builder over the identical spec,
    // which uses the same `Z` and `α` as the helper above, so `S` is the
    // penalty of exactly the `Φ` returned here.
    let built = py
        .detach_on_pool(|| build_duchon_basis(pts, &spec))
        .map_err(basis_error_to_pyerr)?;
    let penalty = built
        .active_penalties
        .iter()
        .find(|penalty| {
            matches!(
                penalty.info.source,
                gam::terms::basis::PenaltySource::Primary
            )
        })
        .ok_or_else(|| {
            py_value_error("duchon_basis_with_jet: primary penalty was not built".to_string())
        })?
        .matrix
        .clone();

    if phi.ncols() != jet.shape()[1] {
        return Err(py_value_error(format!(
            "duchon_basis_with_jet shape mismatch: Phi has {} columns but Jet has {}",
            phi.ncols(),
            jet.shape()[1]
        )));
    }
    if penalty.nrows() != phi.ncols() || penalty.ncols() != phi.ncols() {
        return Err(py_value_error(format!(
            "duchon_basis_with_jet penalty shape mismatch: expected {}x{}, got {}x{}",
            phi.ncols(),
            phi.ncols(),
            penalty.nrows(),
            penalty.ncols()
        )));
    }

    Ok((
        phi.into_pyarray(py).unbind(),
        jet.into_pyarray(py).unbind(),
        penalty.into_pyarray(py).unbind(),
    ))
}

fn required_usize_param(params: &Bound<'_, PyDict>, key: &str) -> PyResult<usize> {
    params
        .get_item(key)?
        .ok_or_else(|| py_value_error(format!("basis_with_jet params missing {key:?}")))?
        .extract::<usize>()
}

#[pyfunction(signature = (kind, t, params))]
fn basis_with_jet<'py>(
    py: Python<'py>,
    kind: &str,
    t: PyReadonlyArray2<'py, f64>,
    params: &Bound<'py, PyDict>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>, Py<PyArray2<f64>>)> {
    match kind.to_ascii_lowercase().replace('-', "_").as_str() {
        "duchon" | "euclidean" | "euclidean_patch" => {
            let centers = params
                .get_item("centers")?
                .ok_or_else(|| {
                    py_value_error("basis_with_jet params missing \"centers\"".to_string())
                })?
                .extract::<PyReadonlyArray2<'py, f64>>()?;
            let m = required_usize_param(params, "m")?;
            duchon_basis_with_jet(py, t, centers, m)
        }
        "periodic" | "periodic_spline" | "circle" => {
            let n_harmonics = required_usize_param(params, "n_harmonics")?;
            let coords = t.as_array();
            if coords.ncols() != 1 {
                return Err(py_value_error(format!(
                    "basis_with_jet periodic basis is intrinsically 1D and requires t with exactly one column, got shape ({}, {})",
                    coords.nrows(),
                    coords.ncols()
                )));
            }
            let (phi, jet, penalty) = build_wrapped_periodic_harmonic_basis_with_jet(
                coords.column(0),
                n_harmonics,
                "basis_with_jet periodic basis",
            )
            .map_err(py_value_error)?;

            Ok((
                phi.into_pyarray(py).unbind(),
                jet.into_pyarray(py).unbind(),
                penalty.into_pyarray(py).unbind(),
            ))
        }
        "sphere" => ambient_sphere_basis_with_jet(py, t, 2),
        "bspline" | "b_spline" | "b-spline" => {
            let coords = t.as_array();
            if coords.ncols() != 1 {
                return Err(py_value_error(format!(
                    "basis_with_jet bspline basis is intrinsically 1D and requires t with exactly one column, got shape ({}, {})",
                    coords.nrows(),
                    coords.ncols()
                )));
            }
            if coords.iter().any(|value| !value.is_finite()) {
                return Err(py_value_error(
                    "basis_with_jet bspline basis requires finite t values".to_string(),
                ));
            }
            let degree = params
                .get_item("degree")?
                .map(|v| v.extract::<usize>())
                .transpose()?
                .unwrap_or(3);
            let order = params
                .get_item("order")?
                .map(|v| v.extract::<usize>())
                .transpose()?
                .unwrap_or(2);
            let periodic = params
                .get_item("periodic")?
                .map(|v| v.extract::<bool>())
                .transpose()?
                .unwrap_or(false);
            let knots_array: Array1<f64> = match params.get_item("knots")? {
                Some(obj) => obj
                    .extract::<PyReadonlyArray1<'py, f64>>()?
                    .as_array()
                    .to_owned(),
                None => {
                    let n_basis = params
                        .get_item("n_basis")?
                        .map(|v| v.extract::<usize>())
                        .transpose()?
                        .ok_or_else(|| {
                            py_value_error(
                                "basis_with_jet bspline params require either \"knots\" or \"n_basis\""
                                    .to_string(),
                            )
                        })?;
                    if n_basis < degree + 1 {
                        return Err(py_value_error(format!(
                            "basis_with_jet bspline: n_basis ({n_basis}) must be >= degree+1 ({})",
                            degree + 1
                        )));
                    }
                    // `n_basis` means the same thing in both branches: the
                    // number of design columns on the unit parameter domain.
                    // A periodic basis takes its knots as the uniform cyclic
                    // grid over that domain (one cyclic control per interval,
                    // see `periodic_knot_domain`); an open basis takes the
                    // canonical clamped uniform vector with
                    // `n_basis - (degree + 1)` internal knots. Both grids come
                    // from the gam-terms owner that the formula front door
                    // `resolve_basis_locations_1d` uses, so the same request
                    // gives the same lattice through either door (#3179
                    // item 6). `Array1::linspace(0.0, 1.0, n_basis + 1)` was
                    // not that lattice: its last point is one unit in the last
                    // place below 1.0 for 8 of the counts in `2..=200`, and
                    // `periodic_knot_domain` reads the last point as the end of
                    // the period, so the recovered period was short.
                    if periodic {
                        gam::terms::basis::position_basis::cyclic_uniform_grid(
                            0.0, 1.0, n_basis,
                        )
                    } else {
                        gam::terms::basis::generate_full_knot_vector(
                            (0.0, 1.0),
                            n_basis - (degree + 1),
                            degree,
                        )
                        .map_err(basis_error_to_pyerr)?
                    }
                }
            };
            let t_1d = coords.column(0).to_owned();
            let phi = bspline_basis_impl(t_1d.view(), knots_array.view(), degree, periodic)
                .map_err(py_value_error)?;
            let n_rows = phi.nrows();
            let n_cols = phi.ncols();
            // The forward periodic basis (`bspline_basis_impl(..., periodic=true)`)
            // is the normalized cyclic B-spline on the closed parameter circle
            // `[left, right]` with `num_basis = knots.len() - 1` cyclic control
            // points (see `periodic_knot_domain`). Its exact input-location
            // derivative is the periodic wrapped-spline jet — the SAME pair the
            // PyTorch `_BsplineJetFn` uses — NOT the Fourier harmonic basis
            // produced by `kind="periodic"`. So differentiate the actual design
            // matrix here via `periodic_bspline_first_derivative_nd`, which is
            // the closed form `phi'` that the latent periodic-curve fits
            // also rely on. The non-periodic branch uses the open-uniform
            // analytic first derivative.
            let (jet, penalty) = if periodic {
                let (left, right, num_basis) =
                    periodic_knot_domain(knots_array.view()).map_err(py_value_error)?;
                let jet =
                    periodic_bspline_first_derivative_nd(coords, (left, right), degree, num_basis)
                        .map_err(basis_error_to_pyerr)?;
                if jet.shape() != [n_rows, n_cols, 1] {
                    return Err(py_value_error(format!(
                        "basis_with_jet bspline shape mismatch: phi=({n_rows},{n_cols}) jet={:?}",
                        jet.shape()
                    )));
                }
                let penalty = cyclic_bspline_derivative_penalty_matrix(
                    degree,
                    num_basis,
                    right - left,
                    order,
                )
                .map_err(basis_error_to_pyerr)?;
                (jet, penalty)
            } else {
                let deriv = bspline_basis_derivative_impl(
                    t_1d.view(),
                    knots_array.view(),
                    degree,
                    1,
                    false,
                )
                .map_err(py_value_error)?;
                if deriv.nrows() != n_rows || deriv.ncols() != n_cols {
                    return Err(py_value_error(format!(
                        "basis_with_jet bspline shape mismatch: phi=({n_rows},{n_cols}) deriv=({},{})",
                        deriv.nrows(),
                        deriv.ncols()
                    )));
                }
                let mut jet = Array3::<f64>::zeros((n_rows, n_cols, 1));
                for row in 0..n_rows {
                    for col in 0..n_cols {
                        jet[[row, col, 0]] = deriv[[row, col]];
                    }
                }
                let (penalty, null_basis) =
                    smoothness_penalty_impl(knots_array.view(), degree, order)
                        .map_err(py_value_error)?;
                if null_basis.ncols() > penalty.ncols() {
                    return Err(py_value_error(format!(
                        "basis_with_jet bspline returned a nullspace with {} columns for a {}-coefficient penalty",
                        null_basis.ncols(),
                        penalty.ncols()
                    )));
                }
                (jet, penalty)
            };
            Ok((
                phi.into_pyarray(py).unbind(),
                jet.into_pyarray(py).unbind(),
                penalty.into_pyarray(py).unbind(),
            ))
        }
        "linear" | "affine" | "linear_rank1" => {
            // A genuinely linear (rank-1 affine) atom carries the curve γ(t)=t·b,
            // so each coordinate axis IS its own basis function: φ(t)=t with a
            // constant identity input-derivative and no curvature to penalize.
            // For the scalar SAE projection (d=1) this is the single-column design
            // φ=t, jet ∂φ/∂t=1, penalty=[0] — exactly the M_k=1 linear comparison
            // arm the #1026 EV-vs-K ladder fits against the curved atom.
            let coords = t.as_array();
            if coords.iter().any(|value| !value.is_finite()) {
                return Err(py_value_error(
                    "basis_with_jet linear basis requires finite t values".to_string(),
                ));
            }
            let n_rows = coords.nrows();
            let d = coords.ncols();
            if d == 0 {
                return Err(py_value_error(
                    "basis_with_jet linear basis requires t with at least one column".to_string(),
                ));
            }
            let phi = coords.to_owned();
            let mut jet = Array3::<f64>::zeros((n_rows, d, d));
            for row in 0..n_rows {
                for axis in 0..d {
                    jet[[row, axis, axis]] = 1.0;
                }
            }
            // Linear functions lie entirely in the smoothing nullspace: no
            // second-derivative energy, hence a zero curvature penalty.
            let penalty = Array2::<f64>::zeros((d, d));
            Ok((
                phi.into_pyarray(py).unbind(),
                jet.into_pyarray(py).unbind(),
                penalty.into_pyarray(py).unbind(),
            ))
        }
        other => Err(py_value_error(format!(
            "basis_with_jet unsupported basis kind {other:?}"
        ))),
    }
}

/// Real spherical harmonics on `S²` in AMBIENT coordinates, with analytic jet.
///
/// `t` is an `(N, 3)` array of unit vectors `(x, y, z)`. The columns are the
/// `(degree+1)²` real harmonics through `degree`, and the returned penalty is
/// the exact Laplace-Beltrami spectrum `[l(l+1)]²` — derived, not tabulated.
///
/// This replaced a seven-column `(lat, lon)` chart helper. `S²` admits no
/// global 2-D chart, and that one paid for it: the poles were an optimiser
/// boundary, longitude was gauge there, the trust-region metric was wrong by
/// `cos²(lat)`, and the span was not closed under `SO(3)`. The ambient form has
/// none of those, and at degree 2 it spans all five `l = 2` harmonics where the
/// chart carried three.
#[pyfunction(signature = (t, degree = 2))]
fn ambient_sphere_basis_with_jet<'py>(
    py: Python<'py>,
    t: PyReadonlyArray2<'py, f64>,
    degree: usize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>, Py<PyArray2<f64>>)> {
    // The evaluator and its spectrum live in the core SAE path; this helper only
    // routes the caller's coordinates through that single source of truth, which
    // is what keeps the core and PyFFI derivatives from drifting.
    let coords = t.as_array();
    let evaluator = AmbientSphereHarmonicEvaluator::new(degree).map_err(py_value_error)?;
    let (phi, jet) = evaluator.evaluate(coords).map_err(py_value_error)?;
    let modes = evaluator.spectral_modes();
    let mut penalty = Array2::<f64>::zeros((modes.len(), modes.len()));
    for (column, mode) in modes.iter().enumerate() {
        penalty[[column, column]] = mode.l2_gram_weight * mode.laplace_eigenvalue.powi(2);
    }
    Ok((
        phi.into_pyarray(py).unbind(),
        jet.into_pyarray(py).unbind(),
        penalty.into_pyarray(py).unbind(),
    ))
}

/// String dispatch for the torch fit entry — translate a Python `Smooth`
/// subclass name into the matching torch entry kind string.
#[pyfunction]
fn torch_smooth_dispatch_key(spec_kind: &str) -> PyResult<String> {
    gam::terms::torch_dispatch::dispatch_key(spec_kind)
        .map(|entry| entry.as_str().to_string())
        .map_err(PyValueError::new_err)
}

/// Select a skip-transcoder style integer rank in `[0, max_rank]` with the
/// continuous log-hyperparameters profiled at every visited rank (#3920).
///
/// `profile(evaluation_id, rank, log_hyperparameters, transition, warm_start)`
/// is the inner fit: it fits rank `rank` at `log_hyperparameters` to
/// convergence and returns `(value, gradient, gradient_scale)`, the negative
/// log evidence, its analytic gradient in the log-hyperparameters and the
/// positive magnitude of the terms that gradient is summed from.
/// `transition` is `"seed"`, `"birth"`, `"death"` or `"continuous"`, and
/// `warm_start` is the `evaluation_id` of an earlier fit to start from (or
/// `None`). The BFGS profile, the stationarity certificate and the
/// birth/death walk all run in
/// `gam_solve::profiled_rank_selection`; an exception raised by `profile` is
/// re-raised unchanged.
///
/// Returns JSON: `{"status": "selected", "selected": E, "death": E | null,
/// "birth": E | null, "moves": [{"from_rank", "to_rank", "value_gap",
/// "accepted"}], "evaluations": n}`, or `{"status": "non_converged",
/// "evaluation": E, "reason": str}` when a rank's profile stopped without the
/// certificate. Each `E` is `{"evaluation_id", "rank", "log_hyperparameters",
/// "value", "gradient", "gradient_scale", "stationarity_defect",
/// "stationarity_tolerance"}`.
#[pyfunction]
fn select_rank_with_profiled_hyperparameters(
    initial_rank: usize,
    max_rank: usize,
    initial_log_hyperparameters: Vec<f64>,
    profile: &Bound<'_, PyAny>,
) -> PyResult<String> {
    use gam::solver::profiled_rank_selection::{
        ProfileEvaluation, ProfileQuery, ProfileSample, RankSelectionError,
        select_rank_with_profiled_hyperparameters as select,
    };

    fn evaluation_json(evaluation: &ProfileEvaluation) -> serde_json::Value {
        serde_json::json!({
            "evaluation_id": evaluation.evaluation_id,
            "rank": evaluation.rank,
            "log_hyperparameters": evaluation.log_hyperparameters.to_vec(),
            "value": evaluation.value,
            "gradient": evaluation.gradient.to_vec(),
            "gradient_scale": evaluation.gradient_scale,
            "stationarity_defect": evaluation.stationarity_defect(),
            "stationarity_tolerance": evaluation.stationarity_tolerance(),
        })
    }

    let outcome = select(
        initial_rank,
        max_rank,
        Array1::from_vec(initial_log_hyperparameters),
        |query: &ProfileQuery| -> PyResult<ProfileSample> {
            let (value, gradient, gradient_scale) = profile
                .call1((
                    query.evaluation_id,
                    query.rank,
                    query.log_hyperparameters.to_vec(),
                    query.transition.as_str(),
                    query.warm_start,
                ))?
                .extract::<(f64, Vec<f64>, f64)>()?;
            Ok(ProfileSample {
                value,
                gradient: Array1::from_vec(gradient),
                gradient_scale,
            })
        },
    );
    let out = match outcome {
        Ok(selection) => serde_json::json!({
            "status": "selected",
            "selected": evaluation_json(&selection.selected),
            "death": selection.death.as_ref().map(evaluation_json),
            "birth": selection.birth.as_ref().map(evaluation_json),
            "moves": selection
                .moves
                .iter()
                .map(|step| {
                    serde_json::json!({
                        "from_rank": step.from_rank,
                        "to_rank": step.to_rank,
                        "value_gap": step.value_gap,
                        "accepted": step.accepted,
                    })
                })
                .collect::<Vec<_>>(),
            "evaluations": selection.evaluations,
        }),
        Err(RankSelectionError::Oracle(error)) => return Err(error),
        Err(RankSelectionError::NonConvergence { evaluation, reason }) => serde_json::json!({
            "status": "non_converged",
            "evaluation": evaluation_json(&evaluation),
            "reason": reason,
        }),
        Err(error @ (RankSelectionError::InvalidRequest(_)
        | RankSelectionError::InvalidSample { .. })) => {
            return Err(py_value_error(format!(
                "select_rank_with_profiled_hyperparameters: {error}"
            )));
        }
    };
    serde_json::to_string(&out).map_err(|err| {
        py_value_error(format!(
            "select_rank_with_profiled_hyperparameters: serialise: {err}"
        ))
    })
}
