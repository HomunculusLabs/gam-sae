#[pyfunction]
fn poincare_distance<'py>(
    py: Python<'py>,
    a: PyReadonlyArray1<'py, f64>,
    b: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<f64> {
    let a_owned = a.as_array().to_owned();
    let b_owned = b.as_array().to_owned();
    detach_geometry_result(py, "poincare_distance", move || {
        poincare_distance_impl(a_owned.view(), b_owned.view(), curvature)
    })
}

/// K-aware default ordered Beta--Bernoulli concentration `α` (#1784) from the Rust source of truth
/// `assignment::default_ordered_beta_bernoulli_concentration_for_k_atoms`. Exposed so the Python
/// facade calls the core formula (`α = max(1, 1/(exp(1/K) − 1))`) instead of
/// mirroring it — the thin-wrapper SPEC: no numeric policy lives in Python.
#[pyfunction]
fn sae_default_ordered_beta_bernoulli_concentration_for_k_atoms(k_atoms: usize) -> f64 {
    gam_sae::assignment::default_ordered_beta_bernoulli_concentration_for_k_atoms(k_atoms)
}

/// Read the topology an atlas of certified local charts determines for `z`.
///
/// Thin exposure of `manifold::observe_atlas_topology`: this builds the atlas
/// through the crate's own `LocalAtlas::build` and returns the observation the
/// crate produces. No loop, no policy, no analysis — the Rust side stays the
/// single source of truth for what the invariants are and for whether they name
/// a manifold, and Python owns only what to do with the answer.
///
/// The construction is pure and deterministic: farthest-point centers,
/// nearest-row patches, local-PCA charts each certified injective or rejected,
/// orthogonal Procrustes transitions, exact `GF(2)` homology, and a verdict read
/// off `(d, b₀, b₁, b₂, χ, w₁)` by closed-form table lookup. There is no fit, no
/// RNG and no threshold anywhere in it.
///
/// `intrinsic_dim` is the chart rank `d` to certify. The three cover parameters
/// default to `LocalAtlasConfig::balanced`, whose derivation lives in the crate;
/// they are echoed back under `config` so a caller records the cover it actually
/// measured rather than the one it assumed.
///
/// A refusal is a result, not an error, and the caller is required to say which
/// case it is in. The return carries exactly one of
///
/// * `topology["named"]` — `kind` plus the full invariant block, or
/// * `topology["refused"]` — `reason` (the typed refusal with its own counts)
///   plus the same invariant block.
///
/// Both arms carry the invariants, because they are what a caller debugging a
/// refused cloud needs; what they cannot do is read them without knowing which
/// arm they are in. The invariants deliberately do NOT sit at the top level:
/// structureless Gaussian noise measures `b0=1, b1=0, b2=1, chi=2` — the sphere
/// row of the classification table — and is refused only by the
/// orientation-subcomplex gate, so a top-level `betti` let a caller read a
/// manifold's signature off a cloud that is not a manifold (#2280).
///
/// Only a malformed atlas (empty input, non-finite rows, no certifiable chart)
/// raises.
#[pyfunction]
#[pyo3(signature = (z, intrinsic_dim, patch_count=None, patch_size=None, min_overlap=None))]
fn sae_observe_atlas_topology<'py>(
    py: Python<'py>,
    z: PyReadonlyArray2<'py, f64>,
    intrinsic_dim: usize,
    patch_count: Option<usize>,
    patch_size: Option<usize>,
    min_overlap: Option<usize>,
) -> PyResult<Py<PyDict>> {
    use gam_sae::manifold::{
        AtlasOrientability, LocalAtlas, LocalAtlasConfig, TopologyRefusal, observe_atlas_topology,
        observed_manifold_name,
    };

    let z = z.as_array();
    let mut config = LocalAtlasConfig::balanced(z.nrows(), intrinsic_dim);
    if let Some(value) = patch_count {
        config.patch_count = value;
    }
    if let Some(value) = patch_size {
        config.patch_size = value;
    }
    if let Some(value) = min_overlap {
        config.min_overlap = value;
    }

    // `LocalAtlasConfig` is `Copy`, so the echoed `config` below is the one the
    // atlas was actually built at, not a reconstruction of it.
    let atlas = LocalAtlas::build(z, config).map_err(|error| py_value_error(error.to_string()))?;
    let readout = observe_atlas_topology(&atlas).map_err(py_value_error)?;
    let invariants = readout.invariants();

    let betti = PyDict::new(py);
    betti.set_item("b0", invariants.betti.b0)?;
    betti.set_item("b1", invariants.betti.b1)?;
    betti.set_item("b2", invariants.betti.b2)?;

    let cover = PyDict::new(py);
    cover.set_item("intrinsic_dim", config.intrinsic_dim)?;
    cover.set_item("patch_count", config.patch_count)?;
    cover.set_item("patch_size", config.patch_size)?;
    cover.set_item("min_overlap", config.min_overlap)?;

    let refusal = match readout.refusal() {
        None => None,
        Some(reason) => {
            let out = PyDict::new(py);
            match reason {
                TopologyRefusal::EmptyAtlas => {
                    out.set_item("kind", "empty_atlas")?;
                }
                TopologyRefusal::DisconnectedCover { components } => {
                    out.set_item("kind", "disconnected_cover")?;
                    out.set_item("components", *components)?;
                }
                TopologyRefusal::IncoherentOverlap { pairs } => {
                    out.set_item("kind", "incoherent_overlap")?;
                    out.set_item("pairs", *pairs)?;
                }
                TopologyRefusal::OrientationCocycleOpen {
                    open_triangles,
                    total,
                } => {
                    out.set_item("kind", "orientation_cocycle_open")?;
                    out.set_item("open_triangles", *open_triangles)?;
                    out.set_item("total", *total)?;
                }
                TopologyRefusal::OrientationSubcomplexIncomplete {
                    signed_b0,
                    signed_b1,
                    nerve_b0,
                    nerve_b1,
                } => {
                    out.set_item("kind", "orientation_subcomplex_incomplete")?;
                    out.set_item("signed_b0", *signed_b0)?;
                    out.set_item("signed_b1", *signed_b1)?;
                    out.set_item("nerve_b0", *nerve_b0)?;
                    out.set_item("nerve_b1", *nerve_b1)?;
                }
                TopologyRefusal::NoTwoCells => {
                    out.set_item("kind", "no_two_cells")?;
                }
                other => {
                    out.set_item("kind", "other")?;
                    out.set_item("detail", format!("{other:?}"))?;
                }
            }
            Some(out)
        }
    };

    // #2280 — the invariants are reachable in BOTH arms, but only through a
    // branch the caller cannot skip.
    //
    // They used to sit at the top level beside an optional `refusal`, so
    // `result["betti"]` read fine on a refusal and returned a manifold's
    // signature for a cloud that is not a manifold. That is not hypothetical:
    // structureless Gaussian noise measures `b0=1, b1=0, b2=1, chi=2` here — the
    // sphere row of the classification table, matching a planted sphere invariant
    // for invariant — and is refused only by the orientation-subcomplex gate. A
    // caller reading the invariants without the verdict saw a sphere in noise.
    //
    // The fix is NOT to hide the invariants on a refusal: they are exactly what a
    // user debugging a refused cloud needs, and reading them on a refusal is how
    // the above was found. It is to make the CASE mandatory. Exactly one of
    // `topology["named"]` / `topology["refused"]` exists, each carrying the full
    // invariant block, so the old mistake is now a `KeyError` rather than a wrong
    // number. This matches the sibling surface `atlas_nerve_diagram`, which
    // already gates its payload behind `computed`.
    let invariant_block = PyDict::new(py);
    invariant_block.set_item("intrinsic_dim", invariants.intrinsic_dim)?;
    invariant_block.set_item("betti", betti)?;
    invariant_block.set_item(
        "euler_characteristic",
        i64::try_from(invariants.euler_characteristic).map_err(|_| {
            py_value_error(format!(
                "Euler characteristic {} does not fit in i64",
                invariants.euler_characteristic
            ))
        })?,
    )?;
    invariant_block.set_item("simplex_counts", invariants.simplex_counts.clone())?;
    invariant_block.set_item(
        "orientation_class",
        match invariants.orientation_class {
            AtlasOrientability::Orientable => "orientable",
            AtlasOrientability::NonOrientable => "non_orientable",
        },
    )?;
    invariant_block.set_item(
        "orientation_cocycle_closes",
        invariants.orientation_cocycle_closes,
    )?;
    invariant_block.set_item(
        "open_orientation_triangles",
        invariants.open_orientation_triangles,
    )?;
    invariant_block.set_item(
        "unsigned_orientation_triangles",
        invariants.unsigned_orientation_triangles,
    )?;
    let signed_betti = PyDict::new(py);
    signed_betti.set_item("b0", invariants.signed_subcomplex_betti.b0)?;
    signed_betti.set_item("b1", invariants.signed_subcomplex_betti.b1)?;
    signed_betti.set_item("b2", invariants.signed_subcomplex_betti.b2)?;
    invariant_block.set_item("signed_subcomplex_betti", signed_betti)?;
    invariant_block.set_item(
        "incoherent_overlap_pairs",
        invariants.incoherent_overlap_pairs,
    )?;
    invariant_block.set_item("max_cover_multiplicity", invariants.max_cover_multiplicity)?;
    invariant_block.set_item(
        "mean_cover_multiplicity",
        invariants.mean_cover_multiplicity,
    )?;
    invariant_block.set_item("chart_count", invariants.chart_count)?;
    invariant_block.set_item("dropped_center_count", invariants.dropped_center_count)?;
    invariant_block.set_item(
        "orientation_gauge",
        readout
            .orientation_gauge()
            .iter()
            .map(|sign| i64::from(*sign))
            .collect::<Vec<_>>(),
    )?;
    invariant_block.set_item("twisted_edges", readout.twisted_edges().to_vec())?;

    // Exactly one arm is present, so a caller must name the case it is in.
    let topology = PyDict::new(py);
    match (readout.observed_manifold(), refusal) {
        (Some(kind), _) => {
            invariant_block.set_item("kind", observed_manifold_name(kind))?;
            topology.set_item("named", invariant_block)?;
        }
        (None, Some(reason)) => {
            invariant_block.set_item("reason", reason)?;
            topology.set_item("refused", invariant_block)?;
        }
        (None, None) => {
            return Err(py_value_error(
                "atlas readout named no manifold and carried no refusal; this is a \
                 contradiction in the readout, not a result"
                    .to_string(),
            ));
        }
    }

    let out = PyDict::new(py);
    out.set_item("topology", topology)?;
    out.set_item("config", cover)?;
    Ok(out.unbind())
}

/// #2232 Inc 5b (Gap B) — MODELING-CHOICE admission for an EXPLICIT
/// linear-dictionary request (`atom_topology="linear"` + hard top-k support):
/// the sparse-code lane at ANY `K`, owned by the Rust front door
/// (`front_door::admit_linear_dictionary`) so the Python facade routes on the
/// same rule the crate enforces. Shape validation only; the lane is selected
/// by the REQUEST, not by the `K` vs `P` comparison.
#[pyfunction]
#[pyo3(signature = (n_obs, output_dim, n_atoms, block_size=1))]
fn sae_linear_dictionary_admission<'py>(
    py: Python<'py>,
    n_obs: usize,
    output_dim: usize,
    n_atoms: usize,
    block_size: usize,
) -> PyResult<Py<PyDict>> {
    let admission = gam_sae::front_door::admit_linear_dictionary(
        n_obs, output_dim, n_atoms, block_size,
    )
    .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("lane", "sparse_codes")?;
    out.set_item("n_obs", admission.n_obs)?;
    out.set_item("output_dim", admission.output_dim)?;
    out.set_item("n_atoms", admission.n_atoms)?;
    out.set_item("dense_assignment_cells", admission.dense_assignment_cells)?;
    out.set_item("response_cells", admission.response_cells)?;
    Ok(out.unbind())
}

#[pyfunction]
#[pyo3(signature = (n_obs, output_dim, n_atoms, d_max=1, topk_support=None))]
fn sae_fit_admission<'py>(
    py: Python<'py>,
    n_obs: usize,
    output_dim: usize,
    n_atoms: usize,
    d_max: usize,
    topk_support: Option<usize>,
) -> PyResult<Py<PyDict>> {
    // Mode-aware: a hard top-k support request is admitted by the CONCRETE
    // in-core memory budget (the TRUE manifold engine at any K > P within
    // budget; a typed refusal over budget — never a silent linear
    // substitution). Penalty-gated modes keep the architectural K ≤ P rule.
    let admission = match topk_support {
        Some(support) => gam_sae::front_door::admit_topk_manifold(
            n_obs, output_dim, n_atoms, d_max, support,
        )
        .map_err(py_value_error)?,
        None => gam_sae::front_door::admit_sae_fit(n_obs, output_dim, n_atoms)
            .map_err(py_value_error)?,
    };
    let lane = match admission.lane {
        gam_sae::front_door::SaeFitLane::DenseCertification => "dense_certification",
        gam_sae::front_door::SaeFitLane::SparseCodes => "sparse_codes",
        gam_sae::front_door::SaeFitLane::CurvedStreaming => "curved_streaming",
    };
    let out = PyDict::new(py);
    out.set_item("lane", lane)?;
    out.set_item("n_obs", admission.n_obs)?;
    out.set_item("output_dim", admission.output_dim)?;
    out.set_item("n_atoms", admission.n_atoms)?;
    out.set_item("dense_assignment_cells", admission.dense_assignment_cells)?;
    out.set_item("response_cells", admission.response_cells)?;
    Ok(out.unbind())
}

/// Assemble the fit-measured Theorem-4 coding ingredients from the optional
/// scalar kwargs: all five supplied gives `Some`, none gives `None`, and a
/// partial set is refused rather than silently dropped.
fn measured_coding_from_kwargs(
    d_eff_atom: Option<f64>,
    n_eff: Option<f64>,
    n_rows: Option<f64>,
    k_bar: Option<f64>,
    d_bar: Option<f64>,
) -> PyResult<Option<gam_sae::k_selection::MeasuredCoding>> {
    match (d_eff_atom, n_eff, n_rows, k_bar, d_bar) {
        (Some(d_eff_atom), Some(n_eff), Some(n_rows), Some(k_bar), Some(d_bar)) => {
            Ok(Some(gam_sae::k_selection::MeasuredCoding {
                d_eff_atom,
                n_eff,
                n_rows,
                k_bar,
                d_bar,
            }))
        }
        (None, None, None, None, None) => Ok(None),
        _ => Err(py_value_error(
            "the measured coding ingredients d_eff_atom, n_eff, n_rows, k_bar and d_bar \
             must be supplied together or not at all"
                .to_string(),
        )),
    }
}

#[pyfunction(signature = (points, mode = "kneedle", knee_slope_fraction = 0.10, flat_span_tol = 1.0e-6, d_eff_atom = None, n_eff = None, n_rows = None, k_bar = None, d_bar = None))]
fn sae_select_k(
    py: Python<'_>,
    points: Vec<(usize, f64)>,
    mode: &str,
    knee_slope_fraction: f64,
    flat_span_tol: f64,
    d_eff_atom: Option<f64>,
    n_eff: Option<f64>,
    n_rows: Option<f64>,
    k_bar: Option<f64>,
    d_bar: Option<f64>,
) -> PyResult<PyObject> {
    let curve = gam_sae::k_selection::curve_from_pairs(&points).map_err(py_value_error)?;
    let config = gam_sae::k_selection::KSelectionConfig {
        mode: gam_sae::k_selection::KSelectionMode::parse(mode).map_err(py_value_error)?,
        knee_slope_fraction,
        flat_span_tol,
        measured_coding: measured_coding_from_kwargs(d_eff_atom, n_eff, n_rows, k_bar, d_bar)?,
    };
    let selected =
        gam_sae::k_selection::select_k(&curve, &config).map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("k", selected.k)?;
    out.set_item("ev", selected.ev)?;
    out.set_item("flag", selected.flag.as_str())?;
    out.set_item("is_knee", selected.flag.is_knee())?;
    out.set_item("score", selected.score)?;
    Ok(out.into())
}

#[pyfunction(signature = (manifold_points, linear_points, manifold_params_per_atom, linear_params_per_atom, mode = "kneedle", knee_slope_fraction = 0.10, flat_span_tol = 1.0e-6, d_eff_atom = None, n_eff = None, n_rows = None, k_bar = None, d_bar = None))]
fn sae_auto_k_recommendation(
    py: Python<'_>,
    manifold_points: Vec<(usize, f64)>,
    linear_points: Vec<(usize, f64)>,
    manifold_params_per_atom: f64,
    linear_params_per_atom: f64,
    mode: &str,
    knee_slope_fraction: f64,
    flat_span_tol: f64,
    d_eff_atom: Option<f64>,
    n_eff: Option<f64>,
    n_rows: Option<f64>,
    k_bar: Option<f64>,
    d_bar: Option<f64>,
) -> PyResult<PyObject> {
    let manifold =
        gam_sae::k_selection::curve_from_pairs(&manifold_points).map_err(py_value_error)?;
    let linear =
        gam_sae::k_selection::curve_from_pairs(&linear_points).map_err(py_value_error)?;
    let config = gam_sae::k_selection::KSelectionConfig {
        mode: gam_sae::k_selection::KSelectionMode::parse(mode).map_err(py_value_error)?,
        knee_slope_fraction,
        flat_span_tol,
        measured_coding: measured_coding_from_kwargs(d_eff_atom, n_eff, n_rows, k_bar, d_bar)?,
    };
    // The manifold-vs-linear advantage is now measured in DECODER PARAMETERS, not
    // atom count: a manifold atom stores `basis_size·p` scalars, a linear atom
    // `p`, so `efficiency_ratio` is the parameter ratio `linear_params /
    // manifold_params` and only exceeds 1 when the manifold reaches the target EV
    // with fewer stored scalars.
    let rec = gam_sae::k_selection::recommend_auto_k(
        &manifold,
        &linear,
        &config,
        manifold_params_per_atom,
        linear_params_per_atom,
    )
    .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("k", rec.selection.k)?;
    out.set_item("ev", rec.selection.ev)?;
    out.set_item("flag", rec.selection.flag.as_str())?;
    out.set_item("is_knee", rec.selection.flag.is_knee())?;
    out.set_item("score", rec.selection.score)?;
    out.set_item("target_ev", rec.advantage.target_ev)?;
    out.set_item("manifold_k", rec.advantage.k_manifold)?;
    out.set_item("linear_k", rec.advantage.k_linear)?;
    out.set_item("manifold_params", rec.advantage.manifold_params)?;
    out.set_item("linear_params", rec.advantage.linear_params)?;
    out.set_item("efficiency_ratio", rec.advantage.compression_ratio)?;
    out.set_item("confirmed", rec.advantage.manifold_dominates())?;
    Ok(out.into())
}

pub(crate) fn manifold_description_length_to_pydict<'py>(
    py: Python<'py>,
    dl: &gam_sae::description_length::ManifoldFitDl,
) -> PyResult<PyObject> {
    let out = PyDict::new(py);
    out.set_item("bits_per_token", dl.bits_per_token)?;
    out.set_item("total_bits", dl.total_bits)?;
    out.set_item("code_bits", dl.code_bits)?;
    out.set_item("residual_bits", dl.residual_bits)?;
    out.set_item("selection_bits", dl.selection_bits)?;
    out.set_item("dict_bits", dl.dict_bits)?;
    out.set_item("code_bits_per_token", dl.code_bits_per_token)?;
    out.set_item("residual_bits_per_token", dl.residual_bits_per_token)?;
    out.set_item("distortion", dl.distortion)?;
    out.set_item("selection_bits_per_token", dl.selection_bits_per_token)?;
    out.set_item("dict_bits_per_token", dl.dict_bits_per_token)?;
    out.set_item("coordinate_rate_bits", dl.coordinate_rate_bits)?;
    out.set_item("atom_occupancy", dl.atom_occupancy.clone())?;
    out.set_item(
        "atom_code_bits_per_token",
        dl.atom_code_bits_per_token.clone(),
    )?;
    out.set_item(
        "gate_amplitude_bits_per_token",
        dl.gate_amplitude_bits_per_token,
    )?;
    out.set_item("dictionary_code", dl.dictionary_code.as_str())?;
    out.set_item("dictionary_header_bits", dl.dictionary_header_bits)?;
    out.set_item("dictionary_distortion", dl.dictionary_distortion)?;
    out.set_item("l_param_bits", dl.l_param_bits)?;
    out.set_item("ev", dl.ev)?;
    out.set_item("n_tokens", dl.n_tokens)?;
    out.set_item("k_active", dl.k_active)?;
    out.set_item("coord_dim", dl.coord_dim)?;
    out.set_item("g_dict", dl.g_dict)?;
    out.set_item("n_params", dl.n_params)?;
    out.set_item("score_kind", dl.score_kind.as_str())?;
    Ok(out.into())
}

/// Format a float the way Python's `f"{x:g}"` does (default precision 6), so the
/// per-target dict keys (`bits_at_r2_0.9`, …) are byte-identical to the NumPy
/// scorer's. Fixed notation for `|x| ∈ [1e-4, 1e6)`, exponential otherwise, with
/// trailing zeros (and a bare trailing point) stripped.
fn format_g(x: f64) -> String {
    if x == 0.0 {
        return "0".to_string();
    }
    let strip = |s: String| -> String {
        if s.contains('.') {
            let trimmed = s.trim_end_matches('0');
            trimmed.trim_end_matches('.').to_string()
        } else {
            s
        }
    };
    let exp = x.abs().log10().floor() as i32;
    if !(-4..6).contains(&exp) {
        // Exponential form with 6 significant digits (5 after the point).
        let s = format!("{x:.5e}");
        // Rust emits `e-5`/`e0`; Python `%g` emits `e-05`/`e+00`. Normalize.
        if let Some((mantissa, exp_part)) = s.split_once('e') {
            let mantissa = strip(mantissa.to_string());
            let (sign, digits) = match exp_part.strip_prefix('-') {
                Some(rest) => ('-', rest),
                None => ('+', exp_part.trim_start_matches('+')),
            };
            format!("{mantissa}e{sign}{:0>2}", digits)
        } else {
            strip(s)
        }
    } else {
        let precision = (5 - exp).max(0) as usize;
        strip(format!("{x:.precision$}"))
    }
}

/// Eq. 4 fixed-distortion description length of one fitted featurizer.
///
/// The single Rust home for the `gamfit._description_length` scorer: it prices a
/// featurizer's reconstruction of `test_x` at each R² target into support / code
/// / residual / dictionary bits. Every numeric term (the combinatorial support
/// cost, the residual raw second-moment eigendecomposition, each atom's full raw
/// contribution spectrum split at its code dimension, and the joint
/// firing-weighted reverse-water-filling) lives in `eq4_description_length`; this
/// only marshals the arrays and drives the Python `atom_contribution` callback
/// that materialises each atom's firing rows. `dictionary_params` is the stored
/// decoder scalar COUNT fed to a declared BIC-inspired amortised parameter penalty
/// (not a storage code, #2933 F20) and `amortization_horizon` is its DECLARED `N`
/// (the tokens the parameters are amortised over), passed separately from the
/// `test_x` row count so the dictionary term is invariant to the estimation
/// subsample (#2283). Returns `support_bits`, `independent_support_bits`,
/// `achieved_block_l0`, `dictionary_bits`, `estimation_rows`,
/// `amortization_horizon`, `bits_at_r2_{g}` / `code_bits_at_r2_{g}` /
/// `resid_bits_at_r2_{g}` / `truncation_bits_at_r2_{g}` per target (truncation
/// bits are the residual-coded atom modes beyond `code_dims`, already inside the
/// residual bits), `intrinsic_atoms` (how many atoms the callback priced by
/// their chart), and `native_bits_per_token` when given.
///
/// `atom_contribution(atom, take)` returns either the `(|take|, d)` float64
/// contribution matrix (ambient linear code) or a chart mapping `{"code":
/// (|take|, k), "jacobian": (|take|, d, k), "axes": [...]}` with
/// `k = code_dims[atom]`, priced by the intrinsic decoder-aware code
/// (#2933 F17, #3437).
#[pyfunction]
#[pyo3(signature = (
    test_x, recon, gate, code_dims, dictionary_params, amortization_horizon,
    atom_contribution, r2_targets = None, native_bits_per_token = None,
))]
fn sae_eq4_description_length<'py>(
    py: Python<'py>,
    test_x: PyReadonlyArray2<'py, f64>,
    recon: PyReadonlyArray2<'py, f64>,
    gate: PyReadonlyArray2<'py, f64>,
    code_dims: PyReadonlyArray1<'py, i64>,
    dictionary_params: i64,
    amortization_horizon: i64,
    atom_contribution: Bound<'py, PyAny>,
    r2_targets: Option<Vec<f64>>,
    native_bits_per_token: Option<f64>,
) -> PyResult<Py<PyDict>> {
    let test_x = test_x.as_array();
    let recon = recon.as_array();
    let gate = gate.as_array();
    let code_dims = code_dims.as_array();
    let code_dims: Vec<i64> = code_dims.iter().copied().collect();
    let targets = r2_targets.unwrap_or_else(|| {
        gam_sae::eq4_description_length::DEFAULT_EQ4_R2_TARGETS.to_vec()
    });

    // Captures the real Python exception raised inside the callback so it
    // propagates with its original type instead of being flattened to a
    // ValueError; the closure returns the message the core threads back.
    let callback_err: std::cell::RefCell<Option<PyErr>> = std::cell::RefCell::new(None);
    let fetch = |atom: usize, take: &[usize]| -> Result<AtomFiringCode, String> {
        let keep = |e: PyErr| {
            let message = e.to_string();
            *callback_err.borrow_mut() = Some(e);
            message
        };
        let take_arr = take
            .iter()
            .map(|&i| i as i64)
            .collect::<Vec<i64>>()
            .into_pyarray(py);
        let result = atom_contribution.call1((atom, take_arr)).map_err(keep)?;
        eq4_atom_firing_code(atom, &result).map_err(keep)
    };

    let dl = gam_sae::eq4_description_length::eq4_fixed_distortion_description_length(
        test_x,
        recon,
        gate,
        &code_dims,
        dictionary_params,
        amortization_horizon,
        &targets,
        native_bits_per_token,
        fetch,
    )
    .map_err(|message| {
        callback_err
            .borrow_mut()
            .take()
            .unwrap_or_else(|| py_value_error(message))
    })?;

    let out = PyDict::new(py);
    out.set_item("support_bits", dl.support_bits)?;
    out.set_item("independent_support_bits", dl.independent_support_bits)?;
    out.set_item("achieved_block_l0", dl.achieved_block_l0)?;
    out.set_item("dictionary_bits", dl.dictionary_bits)?;
    out.set_item("estimation_rows", dl.estimation_rows)?;
    out.set_item("amortization_horizon", dl.amortization_horizon)?;
    for row in &dl.per_target {
        let suffix = format_g(row.target);
        out.set_item(format!("bits_at_r2_{suffix}"), row.bits)?;
        out.set_item(format!("code_bits_at_r2_{suffix}"), row.code_bits)?;
        out.set_item(format!("resid_bits_at_r2_{suffix}"), row.resid_bits)?;
        out.set_item(
            format!("truncation_bits_at_r2_{suffix}"),
            row.truncation_bits,
        )?;
    }
    if let Some(native) = dl.native_bits_per_token {
        out.set_item("native_bits_per_token", native)?;
    }
    out.set_item("intrinsic_atoms", dl.intrinsic_atoms)?;
    out.set_item("score_kind", dl.score_kind.as_str())?;
    Ok(out.into())
}

use gam_sae::eq4_description_length::{AtomChart, AtomFiringCode, ChartAxis};

/// Read one `atom_contribution` callback return: a float64 `(rows, d)`
/// contribution matrix (the ambient code) or a chart mapping with `code`
/// `(rows, k)`, `jacobian` `(rows, d, k)` and `axes` (one per chart coordinate:
/// `"euclidean"`, `"amplitude"`, or a float period for a circle coordinate),
/// priced by the intrinsic decoder-aware code (#3437).
fn eq4_atom_firing_code<'py>(atom: usize, value: &Bound<'py, PyAny>) -> PyResult<AtomFiringCode> {
    let Ok(chart) = value.cast::<PyDict>() else {
        let contribution = value.extract::<PyReadonlyArray2<f64>>().map_err(|e| {
            PyTypeError::new_err(format!(
                "atom {atom} contribution must be a float64 (rows, d) matrix or a chart \
                 mapping with code / jacobian / axes: {}",
                PyErr::from(e)
            ))
        })?;
        return Ok(AtomFiringCode::Ambient(contribution.as_array().to_owned()));
    };
    let entry = |name: &str| -> PyResult<Bound<'py, PyAny>> {
        chart.get_item(name)?.ok_or_else(|| {
            PyValueError::new_err(format!("atom {atom} chart mapping is missing `{name}`"))
        })
    };
    let code = entry("code")?
        .extract::<PyReadonlyArray2<f64>>()
        .map_err(|e| {
            PyTypeError::new_err(format!(
                "atom {atom} chart `code` must be a float64 (rows, k) matrix: {}",
                PyErr::from(e)
            ))
        })?
        .as_array()
        .to_owned();
    let jacobian = entry("jacobian")?
        .extract::<PyReadonlyArray3<f64>>()
        .map_err(|e| {
            PyTypeError::new_err(format!(
                "atom {atom} chart `jacobian` must be a float64 (rows, d, k) array: {}",
                PyErr::from(e)
            ))
        })?
        .as_array()
        .to_owned();
    let mut axes = Vec::new();
    for item in entry("axes")?.try_iter()? {
        let item = item?;
        let axis = match item.extract::<String>() {
            Ok(tag) => match tag.as_str() {
                "euclidean" => ChartAxis::Euclidean,
                "amplitude" => ChartAxis::Amplitude,
                other => {
                    return Err(PyValueError::new_err(format!(
                        "atom {atom} chart axis {other:?} is not \"euclidean\", \"amplitude\" \
                         or a float period"
                    )));
                }
            },
            Err(_) => ChartAxis::Periodic {
                period: item.extract::<f64>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "atom {atom} chart axes must be \"euclidean\", \"amplitude\" or a \
                         float period"
                    ))
                })?,
            },
        };
        axes.push(axis);
    }
    Ok(AtomFiringCode::Intrinsic(AtomChart {
        code,
        jacobian,
        axes,
    }))
}

#[pyfunction]
fn poincare_project_into_ball<'py>(
    py: Python<'py>,
    point: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = point.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_project_into_ball", move || {
        poincare_project_into_ball_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_log_origin<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = y.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_log_origin", move || {
        poincare_log_origin_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_exp_origin<'py>(
    py: Python<'py>,
    v: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = v.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_exp_origin", move || {
        poincare_exp_origin_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_conformal_factor<'py>(
    py: Python<'py>,
    p: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<f64> {
    let p_owned = p.as_array().to_owned();
    detach_geometry_result(py, "poincare_conformal_factor", move || {
        poincare_conformal_factor_impl(p_owned.view(), curvature)
    })
}

#[pyfunction]
fn poincare_exp_map<'py>(
    py: Python<'py>,
    p: PyReadonlyArray1<'py, f64>,
    v: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let p_owned = p.as_array().to_owned();
    let v_owned = v.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_exp_map", move || {
        poincare_exp_map_impl(p_owned.view(), v_owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_log_map<'py>(
    py: Python<'py>,
    p: PyReadonlyArray1<'py, f64>,
    q: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let p_owned = p.as_array().to_owned();
    let q_owned = q.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_log_map", move || {
        poincare_log_map_impl(p_owned.view(), q_owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_to_lorentz<'py>(
    py: Python<'py>,
    y: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = y.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_to_lorentz", move || {
        poincare_to_lorentz_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_from_lorentz<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = x.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_from_lorentz", move || {
        poincare_from_lorentz_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_lorentz_log_origin<'py>(
    py: Python<'py>,
    x: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = x.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_lorentz_log_origin", move || {
        poincare_lorentz_log_origin_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn poincare_lorentz_exp_origin<'py>(
    py: Python<'py>,
    v_spatial: PyReadonlyArray1<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray1<f64>>> {
    let owned = v_spatial.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_lorentz_exp_origin", move || {
        poincare_lorentz_exp_origin_impl(owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// Forward pass for the Poincaré tangent-space-at-origin decoder.
///
/// Returns `(x_hat, atoms_projected, v, tangents, proj_scale)` so the Python
/// autograd.Function can stash them and use them on the backward pass without
/// recomputing. `proj_scale` (shape `(F,)`) is the per-atom radial
/// ball-projection factor needed by the backward to chain gradients through
/// the projection back to the raw atom storage.
#[pyfunction]
fn poincare_tangent_decode_forward<'py>(
    py: Python<'py>,
    atoms: PyReadonlyArray2<'py, f64>,
    gates: PyReadonlyArray2<'py, f64>,
    curvature: f64,
) -> PyResult<(
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray2<f64>>,
    Py<PyArray1<f64>>,
)> {
    let atoms_owned = atoms.as_array().to_owned();
    let gates_owned = gates.as_array().to_owned();
    let (x_hat, cache) =
        detach_geometry_result(py, "poincare_tangent_decode_forward", move || {
            poincare_tangent_decode_forward_impl(atoms_owned.view(), gates_owned.view(), curvature)
        })?;
    Ok((
        x_hat.into_pyarray(py).unbind(),
        cache.atoms_projected.into_pyarray(py).unbind(),
        cache.v.into_pyarray(py).unbind(),
        cache.tangents.into_pyarray(py).unbind(),
        cache.proj_scale.into_pyarray(py).unbind(),
    ))
}

/// Backward pass that consumes the cached state returned by the forward.
///
/// Returns `(grad_gates, grad_atoms)`.
#[pyfunction]
fn poincare_tangent_decode_backward<'py>(
    py: Python<'py>,
    atoms_projected: PyReadonlyArray2<'py, f64>,
    gates: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    tangents: PyReadonlyArray2<'py, f64>,
    proj_scale: PyReadonlyArray1<'py, f64>,
    grad_x_hat: PyReadonlyArray2<'py, f64>,
    curvature: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let atoms_p = atoms_projected.as_array().to_owned();
    let gates_owned = gates.as_array().to_owned();
    let v_owned = v.as_array().to_owned();
    let tangents_owned = tangents.as_array().to_owned();
    let proj_scale_owned = proj_scale.as_array().to_owned();
    let grad_owned = grad_x_hat.as_array().to_owned();
    let (gg, ga) = detach_geometry_result(py, "poincare_tangent_decode_backward", move || {
        let cache = gam::geometry::poincare::TangentDecodeCache {
            atoms_projected: atoms_p,
            gates: gates_owned,
            v: v_owned,
            tangents: tangents_owned,
            proj_scale: proj_scale_owned,
            curvature,
        };
        poincare_tangent_decode_backward_impl(&cache, grad_owned.view())
    })?;
    Ok((gg.into_pyarray(py).unbind(), ga.into_pyarray(py).unbind()))
}

#[pyfunction]
fn poincare_lorentz_decode_forward<'py>(
    py: Python<'py>,
    atoms: PyReadonlyArray2<'py, f64>,
    gates: PyReadonlyArray2<'py, f64>,
    curvature: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let atoms_owned = atoms.as_array().to_owned();
    let gates_owned = gates.as_array().to_owned();
    let out = detach_geometry_result(py, "poincare_lorentz_decode_forward", move || {
        poincare_lorentz_decode_forward_impl(atoms_owned.view(), gates_owned.view(), curvature)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// Backward pass for the Lorentz-path decoder. Consumes the cache returned
/// by `poincare_tangent_decode_forward` (the Poincaré and Lorentz tangent
/// decoders are algebraically the same function of the inputs, so the
/// Poincaré cache is the right state to differentiate from). Returns
/// `(grad_gates, grad_atoms)`.
#[pyfunction]
fn poincare_lorentz_decode_backward<'py>(
    py: Python<'py>,
    atoms_projected: PyReadonlyArray2<'py, f64>,
    gates: PyReadonlyArray2<'py, f64>,
    v: PyReadonlyArray2<'py, f64>,
    tangents: PyReadonlyArray2<'py, f64>,
    proj_scale: PyReadonlyArray1<'py, f64>,
    grad_x_hat: PyReadonlyArray2<'py, f64>,
    curvature: f64,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray2<f64>>)> {
    let atoms_p = atoms_projected.as_array().to_owned();
    let gates_owned = gates.as_array().to_owned();
    let v_owned = v.as_array().to_owned();
    let tangents_owned = tangents.as_array().to_owned();
    let proj_scale_owned = proj_scale.as_array().to_owned();
    let grad_owned = grad_x_hat.as_array().to_owned();
    let (gg, ga) = detach_geometry_result(py, "poincare_lorentz_decode_backward", move || {
        let cache = gam::geometry::poincare::TangentDecodeCache {
            atoms_projected: atoms_p,
            gates: gates_owned,
            v: v_owned,
            tangents: tangents_owned,
            proj_scale: proj_scale_owned,
            curvature,
        };
        poincare_lorentz_decode_backward_impl(&cache, grad_owned.view())
    })?;
    Ok((gg.into_pyarray(py).unbind(), ga.into_pyarray(py).unbind()))
}

// ── Torch compositional-geometry surface (ILR chart + autograd jets) ─────────
//
// These back `gam_sae.torch.geometry`. The ILR chart, its inverse, and the ALR
// Aitchison Gram have no NumPy twin (the `_response_geometry` surface stops at
// CLR/ALR); the `*_jet` variants return the per-row analytic Jacobian the torch
// autograd `Function`s contract against so gradients survive the FFI round-trip.
// All math lives in `gam::geometry::manifolds::aitchison_ilr`.

#[pyfunction]
fn response_geometry_ilr<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = values.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_ilr", move || {
        gam::geometry::manifolds::aitchison_ilr::ilr(arr.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn response_geometry_inverse_ilr<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let arr = coords.as_array().to_owned();
    let out = detach_py_result(py, "response_geometry_inverse_ilr", move || {
        gam::geometry::manifolds::aitchison_ilr::inverse_ilr(arr.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn response_geometry_aitchison_metric<'py>(
    py: Python<'py>,
    parts: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let out = detach_py_result(py, "response_geometry_aitchison_metric", move || {
        gam::geometry::manifolds::aitchison_ilr::aitchison_metric(parts)
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// CLR value and its per-row Jacobian `J[n,j,i] = ∂clr(x)_{n,j}/∂x_{n,i}` for the
/// torch autograd `Function`.
#[pyfunction]
fn response_geometry_clr_jet<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>)> {
    let arr = values.as_array().to_owned();
    let (value, jac) = detach_py_result(py, "response_geometry_clr_jet", move || {
        gam::geometry::manifolds::aitchison_ilr::clr_jet(arr.view())
    })?;
    Ok((
        value.into_pyarray(py).unbind(),
        jac.into_pyarray(py).unbind(),
    ))
}

/// Simplex log map value and its per-row Jacobian w.r.t. `values` (base held
/// constant). `coordinates` is `"ilr"`/`"simplex"`, `"clr"`, or `"alr"`.
#[pyfunction(signature = (values, base, coordinates, reference = -1))]
fn response_geometry_simplex_log_map_jet<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
    coordinates: String,
    reference: isize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>)> {
    let arr = values.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let (value, jac) = detach_py_result(py, "response_geometry_simplex_log_map_jet", move || {
        let coord = gam::geometry::manifolds::aitchison_ilr::parse_log_ratio_coord(&coordinates)?;
        gam::geometry::manifolds::aitchison_ilr::simplex_log_map_jet(
            arr.view(),
            base_owned.view(),
            coord,
            reference,
        )
    })?;
    Ok((
        value.into_pyarray(py).unbind(),
        jac.into_pyarray(py).unbind(),
    ))
}

/// Simplex exp map value and its per-row Jacobian w.r.t. `tangent` (base held
/// constant), inverting [`response_geometry_simplex_log_map_jet`].
#[pyfunction(signature = (tangent, base, coordinates, reference = -1))]
fn response_geometry_simplex_exp_map_jet<'py>(
    py: Python<'py>,
    tangent: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
    coordinates: String,
    reference: isize,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>)> {
    let t_owned = tangent.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let (value, jac) = detach_py_result(py, "response_geometry_simplex_exp_map_jet", move || {
        let coord = gam::geometry::manifolds::aitchison_ilr::parse_log_ratio_coord(&coordinates)?;
        gam::geometry::manifolds::aitchison_ilr::simplex_exp_map_jet(
            t_owned.view(),
            base_owned.view(),
            coord,
            reference,
        )
    })?;
    Ok((
        value.into_pyarray(py).unbind(),
        jac.into_pyarray(py).unbind(),
    ))
}

/// Sphere exp map value and its per-row Jacobian w.r.t. `tangent` (base held
/// constant) for the torch autograd `Function`.
#[pyfunction]
fn response_geometry_sphere_exp_map_jet<'py>(
    py: Python<'py>,
    tangent: PyReadonlyArray2<'py, f64>,
    base: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Py<PyArray2<f64>>, Py<PyArray3<f64>>)> {
    let t_owned = tangent.as_array().to_owned();
    let base_owned = base.as_array().to_owned();
    let (value, jac) = detach_py_result(py, "response_geometry_sphere_exp_map_jet", move || {
        gam::geometry::manifolds::aitchison_ilr::sphere_exp_map_jet(
            t_owned.view(),
            base_owned.view(),
        )
    })?;
    Ok((
        value.into_pyarray(py).unbind(),
        jac.into_pyarray(py).unbind(),
    ))
}

/// Replicate latent-angle agreement modulo exactly the circle's `O(2)` gauge
/// (#2260). Returns per-replicate embedding-rank certificates and every pair's
/// rotation/reflection resultants; aggregate scores are `None` when any
/// replicate is collapsed and the quotient alignment is ill-posed.
#[pyfunction]
#[pyo3(signature = (coordinates, period=1.0))]
fn sae_circular_concordance<'py>(
    py: Python<'py>,
    coordinates: PyReadonlyArray2<'py, f64>,
    period: f64,
) -> PyResult<Py<PyDict>> {
    let coordinates_owned = coordinates.as_array().to_owned();
    let report = py
        .detach_on_pool(move || {
            gam_sae::circular_concordance::circular_concordance(
                coordinates_owned.view(),
                period,
            )
        })
        .map_err(PyValueError::new_err)?;
    let out = PyDict::new(py);
    out.set_item("n_replicates", report.n_replicates)?;
    out.set_item("n_rows", report.n_rows)?;
    out.set_item("period", report.period)?;
    out.set_item("minimum_aligned_score", report.minimum_aligned_score)?;
    out.set_item("mean_aligned_score", report.mean_aligned_score)?;

    let coverage = PyList::empty(py);
    for entry in report.coverage {
        let item = PyDict::new(py);
        item.set_item("replicate", entry.replicate)?;
        item.set_item(
            "minimum_embedding_eigenvalue",
            entry.minimum_embedding_eigenvalue,
        )?;
        item.set_item(
            "maximum_embedding_eigenvalue",
            entry.maximum_embedding_eigenvalue,
        )?;
        item.set_item("isotropic_coverage", entry.isotropic_coverage)?;
        item.set_item("rank_resolution", entry.rank_resolution)?;
        item.set_item("well_posed", entry.well_posed)?;
        coverage.append(item)?;
    }
    out.set_item("coverage", coverage)?;

    let pairs = PyList::empty(py);
    for entry in report.pairs {
        let item = PyDict::new(py);
        item.set_item("left", entry.left)?;
        item.set_item("right", entry.right)?;
        item.set_item("rotation_score", entry.rotation_score)?;
        item.set_item("reflection_score", entry.reflection_score)?;
        item.set_item("aligned_score", entry.aligned_score)?;
        item.set_item("reflected", entry.reflected)?;
        item.set_item("phase_shift", entry.phase_shift)?;
        pairs.append(item)?;
    }
    out.set_item("pairs", pairs)?;
    Ok(out.unbind())
}

/// Per-row / per-atom SAE trust scores from an assignment matrix and the
/// per-atom trust vector. Returns `(row, per_atom)` where `row` is `(N,)` and
/// `per_atom` is `(N, K)`. See `gam_sae::trust_scores::row_trust_scores`.
#[pyfunction]
fn sae_row_trust_scores<'py>(
    py: Python<'py>,
    assignments: PyReadonlyArray2<'py, f64>,
    atom_trust: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Py<PyArray1<f64>>, Py<PyArray2<f64>>)> {
    let assignments_owned = assignments.as_array().to_owned();
    let atom_trust_owned = atom_trust.as_array().to_owned();
    let (row, per_atom) = py
        .detach_on_pool(move || {
            gam_sae::trust_scores::row_trust_scores(
                assignments_owned.view(),
                atom_trust_owned.view(),
            )
        })
        .map_err(PyValueError::new_err)?;
    Ok((
        row.into_pyarray(py).unbind(),
        per_atom.into_pyarray(py).unbind(),
    ))
}

#[pyfunction]
fn equivariant_rho<'py>(
    py: Python<'py>,
    group: String,
    g: PyReadonlyArrayDyn<'py, f64>,
) -> PyResult<Py<PyArrayDyn<f64>>> {
    let g_owned = g.as_array().to_owned();
    let out = detach_py_result(py, "equivariant_rho", move || {
        gam::geometry::lie_so::rho(group.as_str(), g_owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn equivariant_rho_so2<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let theta_owned = theta.as_array().to_owned();
    let out = detach_py_result(py, "equivariant_rho_so2", move || {
        Ok(gam::geometry::lie_so::rho_so2(theta_owned.view()))
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn equivariant_rho_so2_jvp<'py>(
    py: Python<'py>,
    theta: PyReadonlyArray1<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let theta_owned = theta.as_array().to_owned();
    let out = detach_py_result(py, "equivariant_rho_so2_jvp", move || {
        Ok(gam::geometry::lie_so::rho_so2_jvp(theta_owned.view()))
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn equivariant_rho_so3<'py>(
    py: Python<'py>,
    omega: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let omega_owned = omega.as_array().to_owned();
    let out = detach_py_result(py, "equivariant_rho_so3", move || {
        gam::geometry::lie_so::rho_so3(omega_owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction]
fn equivariant_rho_so3_jvp<'py>(
    py: Python<'py>,
    omega: PyReadonlyArray2<'py, f64>,
    domega: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray3<f64>>> {
    let o_owned = omega.as_array().to_owned();
    let d_owned = domega.as_array().to_owned();
    let out = detach_py_result(py, "equivariant_rho_so3_jvp", move || {
        gam::geometry::lie_so::rho_so3_jvp(o_owned.view(), d_owned.view())
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (aux_values, theta, d_aux, weight = 1.0))]
fn equivariant_gauge_companion_loss<'py>(
    py: Python<'py>,
    aux_values: Option<PyReadonlyArray2<'py, f64>>,
    theta: PyReadonlyArray2<'py, f64>,
    d_aux: usize,
    weight: f64,
) -> PyResult<f64> {
    let Some(aux_values) = aux_values else {
        return Ok(0.0);
    };
    let aux_owned = aux_values.as_array().to_owned();
    let theta_owned = theta.as_array().to_owned();
    detach_py_result(py, "equivariant_gauge_companion_loss", move || {
        gam::terms::analytic_penalties::equivariant_penalty::gauge_companion_loss(
            aux_owned.view(),
            theta_owned.view(),
            d_aux,
            weight,
        )
    })
}

/// Identifiability theorem precondition checks (Principle (f)).
///
/// Caller serialises a `gam::inference::identifiability_precondition_checks::FitSummary` as
/// JSON; Rust does all numerical work (min std, faer-SVD rank, decoder
/// zero-fraction, activation variance bounds) and returns a JSON array of
/// per-theorem results. This is the *single source of truth* — Python's
/// `gam_sae.identifiability.check`, the CLI, and any future R/Julia binding
/// all consume this same FFI.
#[pyfunction]
fn identifiability_check_json(input: &str) -> PyResult<String> {
    gam::identifiability::precondition::identifiability_check_json(input).map_err(py_value_error)
}

#[pymodule(name = "_rust", gil_used = false)]
fn rust_extension(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gam::init_parallelism();
    // Engine diagnostics go to Python `logging` (the `gam_sae` logger), never
    // straight to stderr.
    crate::ffi::python_log::install();
    module.add("__doc__", "PyO3 boundary for the gam-sae engine.")?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    module.add_function(wrap_pyfunction!(
        crate::ffi::python_log::sync_log_level_from_python,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sae_observe_atlas_topology, module)?)?;
    module.add_function(wrap_pyfunction!(identifiability_check_json, module)?)?;
    module.add_function(wrap_pyfunction!(torch_from_fitted, module)?)?;
    module.add_function(wrap_pyfunction!(
        crate::manifold::manifold_sae_coercion::sae_flat_block_assignment,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sae_manifold_payload_roundtrip, module)?)?;
    module.add_class::<ManifoldSaeCore>()?;
    // The overcomplete K>P representation is a separate public type, not a
    // variant of the dense one; leaving it unregistered is what let two classes
    // share one `__name__` (#2567).
    module.add_class::<crate::manifold::support_sparse_sae_ffi::SupportSparseManifoldSaeCore>()?;
    module.add_class::<AtomCore>()?;
    module.add_function(wrap_pyfunction!(bspline_shape_constraints, module)?)?;
    module.add_function(wrap_pyfunction!(basis_with_jet, module)?)?;
    module.add_function(wrap_pyfunction!(weighted_sum_to_zero_transform, module)?)?;
    module.add_function(wrap_pyfunction!(ambient_sphere_basis_with_jet, module)?)?;
    module.add_function(wrap_pyfunction!(torch_smooth_dispatch_key, module)?)?;
    module.add_function(wrap_pyfunction!(
        select_rank_with_profiled_hyperparameters,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(gumbel_schedule_tau, module)?)?;
    module.add_function(wrap_pyfunction!(smooth_threshold_gate_value_grad, module)?)?;
    module.add_function(wrap_pyfunction!(riemannian_gradient_step, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_mobius_add, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_distance, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_project_into_ball, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_log_origin, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_exp_origin, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_conformal_factor, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_exp_map, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_log_map, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_to_lorentz, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_from_lorentz, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_lorentz_log_origin, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_lorentz_exp_origin, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_tangent_decode_forward, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_tangent_decode_backward, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_lorentz_decode_forward, module)?)?;
    module.add_function(wrap_pyfunction!(poincare_lorentz_decode_backward, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_ilr, module)?)?;
    module.add_function(wrap_pyfunction!(response_geometry_inverse_ilr, module)?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_aitchison_metric,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(response_geometry_clr_jet, module)?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_simplex_log_map_jet,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_simplex_exp_map_jet,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        response_geometry_sphere_exp_map_jet,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sae_circular_concordance, module)?)?;
    module.add_function(wrap_pyfunction!(sae_row_trust_scores, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_rho, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_rho_so2, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_rho_so2_jvp, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_rho_so3, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_rho_so3_jvp, module)?)?;
    module.add_function(wrap_pyfunction!(equivariant_gauge_companion_loss, module)?)?;
    module.add_function(wrap_pyfunction!(
        sae_default_ordered_beta_bernoulli_concentration_for_k_atoms,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(sae_select_k, module)?)?;
    module.add_function(wrap_pyfunction!(sae_auto_k_recommendation, module)?)?;
    module.add_function(wrap_pyfunction!(sae_eq4_description_length, module)?)?;
    module.add_function(wrap_pyfunction!(sae_manifold_fit_model, module)?)?;
    module.add_class::<Tier0SaeCore>()?;
    module.add_function(wrap_pyfunction!(sae_crosscoder_fit, module)?)?;
    module.add_class::<ManifoldCrosscoderCore>()?;
    module.add_function(wrap_pyfunction!(sae_behavior_fit, module)?)?;
    module.add_class::<ManifoldBehaviorCore>()?;
    module.add_function(wrap_pyfunction!(sae_manifold_predict_oos, module)?)?;
    module.add_function(wrap_pyfunction!(sae_manifold_certify_external, module)?)?;
    module.add_function(wrap_pyfunction!(sae_steer_delta, module)?)?;
    module.add_function(wrap_pyfunction!(sae_manifold_reconstruction_r2, module)?)?;
    module.add_function(wrap_pyfunction!(sae_streaming_plan, module)?)?;
    module.add_function(wrap_pyfunction!(layer_transport_fit, module)?)?;
    module.add_function(wrap_pyfunction!(layer_transport_ladder, module)?)?;
    module.add_class::<PyFittedTransport>()?;
    module.add_function(wrap_pyfunction!(fit_transport, module)?)?;
    module.add_function(wrap_pyfunction!(chart_transfer_operator, module)?)?;
    module.add_function(wrap_pyfunction!(certify_chart_transfer, module)?)?;
    module.add_function(wrap_pyfunction!(sae_checkpoint_dynamics, module)?)?;
    module.add_class::<PyInterventionCalibrationPlan>()?;
    module.add_function(wrap_pyfunction!(intervention_calibration_plan, module)?)?;
    module.add_function(wrap_pyfunction!(kl_measurement_floor, module)?)?;
    inference_instruments::register(module)?;
    crate::dense_linalg_ffi::register(module)?;
    module.add_function(wrap_pyfunction!(gated_sae_decode, module)?)?;
    module.add_function(wrap_pyfunction!(interchange_decode_forward, module)?)?;
    module.add_function(wrap_pyfunction!(interchange_decode_backward, module)?)?;
    module.add_function(wrap_pyfunction!(interchange_swap_forward, module)?)?;
    module.add_function(wrap_pyfunction!(interchange_swap_backward, module)?)?;
    module.add_function(wrap_pyfunction!(mechanism_sparsity_jacobian, module)?)?;
    module.add_function(wrap_pyfunction!(derive_ivae_aux_scale, module)?)?;
    module.add_function(wrap_pyfunction!(identifiable_factor_weights, module)?)?;
    module.add_function(wrap_pyfunction!(conditional_prior_ivae, module)?)?;
    module.add_function(wrap_pyfunction!(partial_supervision_solve, module)?)?;
    module.add_function(wrap_pyfunction!(thin_svd_scores, module)?)?;
    module.add_function(wrap_pyfunction!(linear_dictionary_fit, module)?)?;
    module.add_function(wrap_pyfunction!(linear_dictionary_transform_ffi, module)?)?;
    module.add_function(wrap_pyfunction!(sae_fit_admission, module)?)?;
    module.add_function(wrap_pyfunction!(sae_linear_dictionary_admission, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_dictionary_fit, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_dictionary_transform_ffi, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_dictionary_reconstruct_ffi, module)?)?;
    module.add_function(wrap_pyfunction!(sae_manifold_reconstruct_ffi, module)?)?;
    module.add_function(wrap_pyfunction!(block_sparse_dictionary_fit, module)?)?;
    module.add_function(wrap_pyfunction!(
        fixed_budget_block_sparse_dictionary_fit,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_transform_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_reconstruct_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_block_coords_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_lift_block_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_project_residual_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_firings_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_sparse_dictionary_seed_manifest_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        block_coordinate_chart_compose_ffi,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(rank_charge_dof, module)?)?;
    module.add_class::<SparseDictStream>()?;
    module.add_class::<BlockSparseDictStream>()?;
    module.add_function(wrap_pyfunction!(
        identifiable_factor_profile_log_likelihood,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(dimension_spectrometer, module)?)?;
    module.add_function(wrap_pyfunction!(block_firing_coordinates, module)?)?;
    module.add_function(wrap_pyfunction!(routability_floor, module)?)?;
    module.add_function(wrap_pyfunction!(routability_audit, module)?)?;
    module.add_function(wrap_pyfunction!(sparse_dict_dual_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(audit_sae, module)?)?;
    module.add_function(wrap_pyfunction!(atlas_nerve_diagram, module)?)?;
    module.add_function(wrap_pyfunction!(separation_limit, module)?)?;
    module.add_function(wrap_pyfunction!(recover_spikes, module)?)?;
    module.add_function(wrap_pyfunction!(compose_contracts, module)?)?;
    module.add_function(wrap_pyfunction!(whole_set_containment, module)?)?;
    module.add_function(wrap_pyfunction!(loop_holonomy, module)?)?;
    module.add_function(wrap_pyfunction!(
        conditional_coactivation_influence,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(coupling_robustness_certificate, module)?)?;
    module.add_function(wrap_pyfunction!(effect_weighted_retention, module)?)?;
    module.add_function(wrap_pyfunction!(chart_interp_score, module)?)?;
    module.add_function(wrap_pyfunction!(dose_response_calibration, module)?)?;
    module.add_function(wrap_pyfunction!(
        coordinate_posterior_from_precision,
        module
    )?)?;
    Ok(())
}

/// Smoothed column-2-norm penalty on a decoder weight matrix W of shape
/// `(d_obs, k_latent)`. Returns `(value, grad)` where `grad` has the same
/// shape as `W`.
#[pyfunction(signature = (weight, epsilon, w))]
fn mechanism_sparsity_jacobian<'py>(
    py: Python<'py>,
    weight: f64,
    epsilon: f64,
    w: PyReadonlyArray2<'py, f64>,
) -> PyResult<(f64, Py<PyArray2<f64>>)> {
    let pen = gam_sae::identifiability::MechanismSparsityJacobian::new(weight, epsilon)
        .map_err(py_value_error)?;
    let (value, grad) = pen.value_and_grad(w.as_array());
    Ok((value, grad.into_pyarray(py).unbind()))
}

/// Derive the iVAE auxiliary-conditional scale σ(u) from the auxiliary table.
#[pyfunction]
fn derive_ivae_aux_scale<'py>(
    py: Python<'py>,
    aux: PyReadonlyArray2<'py, f64>,
) -> PyResult<Py<PyArray2<f64>>> {
    let scale = gam_sae::identifiability::derive_ivae_aux_scale(aux.as_array());
    Ok(scale.into_pyarray(py).unbind())
}

/// Resolve the identifiable-factor penalty weights `(aux_prior, mech_sparsity)`;
/// `None` takes the recipe weight.
#[pyfunction]
fn identifiable_factor_weights(
    aux_prior_weight: Option<f64>,
    mech_sparsity_weight: Option<f64>,
) -> PyResult<(f64, f64)> {
    gam_sae::identifiability::identifiable_factor_weights(
        aux_prior_weight,
        mech_sparsity_weight,
    )
    .map_err(py_value_error)
}

/// iVAE conditional-Gaussian log-prior. Given per-row `(mean, scale)` arrays
/// of shape `(n_rows, latent_dim)`, returns the negative log-prior value and
/// its gradient w.r.t. `t` (same shape as `t`).
#[pyfunction(signature = (weight, t, mean, scale))]
fn conditional_prior_ivae<'py>(
    py: Python<'py>,
    weight: f64,
    t: PyReadonlyArray2<'py, f64>,
    mean: PyReadonlyArray2<'py, f64>,
    scale: PyReadonlyArray2<'py, f64>,
) -> PyResult<(f64, Py<PyArray2<f64>>)> {
    let pen = gam_sae::identifiability::ConditionalPriorIvae::new(
        mean.as_array().to_owned(),
        scale.as_array().to_owned(),
        weight,
    )
    .map_err(py_value_error)?;
    let (value, grad) = pen.value_and_grad(t.as_array());
    Ok((value, grad.into_pyarray(py).unbind()))
}

/// Penalized profile log-likelihood of one converged identifiable-factor fit at
/// fixed hyperparameters (not a marginal likelihood; see
/// `gam_sae::identifiability::identifiable_factor_profile_log_likelihood`).
///
/// This is deliberately scalar. A sampled RSS/penalty table cannot supply the
/// analytic hyperparameter derivatives needed for continuous hyperparameter
/// optimization and is therefore not accepted at the FFI boundary.
#[pyfunction]
fn identifiable_factor_profile_log_likelihood(
    residual_sum_squares: f64,
    penalty: f64,
    n_obs: i64,
) -> PyResult<f64> {
    if n_obs <= 0 {
        return Err(py_value_error(format!(
            "identifiable_factor_profile_log_likelihood: n_obs must be > 0, got {n_obs}"
        )));
    }
    gam_sae::identifiability::identifiable_factor_profile_log_likelihood(
        residual_sum_squares,
        penalty,
        n_obs as usize,
    )
    .map_err(py_value_error)
}

/// Partial-supervision gauge-fix solver.
///
/// Single-call FFI for the supervised + free latent-block gauge fix used by
/// `gamfit.examples.partial_supervision` (and reusable from the CLI / R /
/// Julia bindings). All linear-algebra work — orthogonal Procrustes via
/// SVD, anchor least-squares via SVD pseudo-inverse, the soft-L2 function-mass
/// shrinkage map via SVD with its closed-form REML weight, and the orthogonal-
/// complement projection via SVD — runs in Rust through the faer bridge.
///
/// Parameters
/// ----------
/// t_sup, aux : (N, d_sup) f64 arrays
///     Initial supervised block and the auxiliary target it aligns to.
/// t_free : (N, d_free) f64 array
///     Free block; ``d_free`` may be zero.
/// method : {"procrustes", "anchor", "soft_l2"}
///     Supervised-block alignment method.
/// anchor_idx : Vec<i64>
///     Anchor rows for the ``anchor`` method (ignored otherwise).
/// free_constraint : {"orthogonal_to_sup", "none"}
///     Decorrelation rule for the free block.
///
/// Returns a dict with keys: ``t_supervised``, ``t_free``,
/// ``alignment_score``, ``selected_weight``, ``map_r``, ``map_a``,
/// ``map_b``. Values not produced by the chosen method are returned as
/// Python ``None``.
#[pyfunction(signature = (t_sup, aux, t_free, method, anchor_idx, free_constraint))]
fn partial_supervision_solve<'py>(
    py: Python<'py>,
    t_sup: PyReadonlyArray2<'py, f64>,
    aux: PyReadonlyArray2<'py, f64>,
    t_free: PyReadonlyArray2<'py, f64>,
    method: &str,
    anchor_idx: Vec<i64>,
    free_constraint: &str,
) -> PyResult<Py<PyDict>> {
    let method_enum = match method {
        "procrustes" => gam_sae::identifiability::PartialSupervisionSupMethod::Procrustes,
        "anchor" => gam_sae::identifiability::PartialSupervisionSupMethod::Anchor,
        "soft_l2" => gam_sae::identifiability::PartialSupervisionSupMethod::SoftL2,
        other => {
            return Err(py_value_error(format!(
                "partial_supervision_solve: method must be 'procrustes', 'anchor' or \
                 'soft_l2'; got {other:?}"
            )));
        }
    };
    let free_enum = match free_constraint {
        "orthogonal_to_sup" => {
            gam_sae::identifiability::PartialSupervisionFreeConstraint::OrthogonalToSup
        }
        "none" => gam_sae::identifiability::PartialSupervisionFreeConstraint::None,
        other => {
            return Err(py_value_error(format!(
                "partial_supervision_solve: free_constraint must be 'orthogonal_to_sup' or \
                 'none'; got {other:?}"
            )));
        }
    };
    let mut anchor_usize: Vec<usize> = Vec::with_capacity(anchor_idx.len());
    for idx in &anchor_idx {
        if *idx < 0 {
            return Err(py_value_error(format!(
                "partial_supervision_solve: anchor_idx entries must be non-negative; got {idx}"
            )));
        }
        anchor_usize.push(*idx as usize);
    }
    let result = gam_sae::identifiability::partial_supervision_solve(
        t_sup.as_array(),
        aux.as_array(),
        t_free.as_array(),
        method_enum,
        &anchor_usize,
        free_enum,
    )
    .map_err(py_value_error)?;
    let out = PyDict::new(py);
    out.set_item("t_supervised", result.t_supervised.into_pyarray(py))?;
    out.set_item("t_free", result.t_free.into_pyarray(py))?;
    out.set_item("alignment_score", result.alignment_score)?;
    match result.selected_weight {
        Some(v) => out.set_item("selected_weight", v)?,
        None => out.set_item("selected_weight", py.None())?,
    }
    match result.map_r {
        Some(arr) => out.set_item("map_r", arr.into_pyarray(py))?,
        None => out.set_item("map_r", py.None())?,
    }
    match result.map_a {
        Some(arr) => out.set_item("map_a", arr.into_pyarray(py))?,
        None => out.set_item("map_a", py.None())?,
    }
    match result.map_b {
        Some(arr) => out.set_item("map_b", arr.into_pyarray(py))?,
        None => out.set_item("map_b", py.None())?,
    }
    Ok(out.unbind())
}

/// Column-centred thin-SVD scores for the leading `k` components.
///
/// Returns `U[:, :k] * Σ[:k]` of `X − mean(X, axis=0)`, computed via the
/// faer SVD bridge. Used by the partial-supervision recipe to seed an
/// initial latent block when the caller does not provide one.
#[pyfunction(signature = (x, k))]
fn thin_svd_scores<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    k: i64,
) -> PyResult<Py<PyArray2<f64>>> {
    if k < 0 {
        return Err(py_value_error(format!(
            "thin_svd_scores: k must be non-negative, got {k}"
        )));
    }
    let out = gam_sae::identifiability::thin_svd_scores(x.as_array(), k as usize)
        .map_err(py_value_error)?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (
    x,
    k,
    max_iter = 30,
    top_k = 1,
    assignment = "top_k",
    temperature = 0.25,
    tolerance = 1.0e-7,
    center_rank_one = false
))]
fn linear_dictionary_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    k: usize,
    max_iter: usize,
    top_k: usize,
    assignment: &str,
    temperature: f64,
    tolerance: f64,
    center_rank_one: bool,
) -> PyResult<Py<PyDict>> {
    let x_values = x.as_array().to_owned();
    let assignment_kind = LinearDictionaryAssignment::parse(assignment).map_err(py_value_error)?;
    let config = LinearDictionaryConfig {
        n_atoms: k,
        max_iter,
        top_k,
        assignment: assignment_kind,
        temperature,
        tolerance,
        center_rank_one,
    };
    let fit = detach_typed_py_result(
        py,
        "linear_dictionary_fit",
        move || fit_linear_dictionary(x_values.view(), &config),
        linear_dictionary_error_to_pyerr,
    )?;
    let out = PyDict::new(py);
    out.set_item("atoms", fit.atoms.into_pyarray(py))?;
    out.set_item("assignments", fit.assignments.into_pyarray(py))?;
    out.set_item("fitted", fit.fitted.into_pyarray(py))?;
    // Origin of the affine model (the centered K=1 lane); `None` for a linear fit.
    out.set_item("mean", fit.mean.map(|mean| mean.into_pyarray(py)))?;
    // Posterior-mean code shrinkage the rank-one lane applied; `None` otherwise.
    out.set_item("posterior_shrinkage", fit.posterior_shrinkage)?;
    out.set_item("lambdas", fit.lambdas.into_pyarray(py))?;
    out.set_item("reml_scores", fit.reml_scores.into_pyarray(py))?;
    out.set_item("explained_variance", fit.explained_variance)?;
    out.set_item("iterations", fit.iterations)?;
    let convergence = PyDict::new(py);
    convergence.set_item("ev_residual", fit.convergence.ev_residual)?;
    convergence.set_item("routing_residual", fit.convergence.routing_residual)?;
    convergence.set_item("accepted_births", fit.convergence.accepted_births)?;
    convergence.set_item("tolerance", fit.convergence.tolerance)?;
    out.set_item("convergence", convergence)?;
    out.set_item("assignment", fit.assignment.as_str())?;
    out.set_item("top_k", fit.top_k)?;
    Ok(out.unbind())
}

fn linear_dictionary_error_to_pyerr(py: Python<'_>, error: LinearDictionaryError) -> PyErr {
    let message = error.to_string();
    match error {
        LinearDictionaryError::InvalidInput { .. } => InvalidInputError::new_err(message),
        LinearDictionaryError::NumericalFailure { .. } => FitNumericalError::new_err(message),
        LinearDictionaryError::NonConvergence {
            iterations,
            explained_variance,
            ev_residual,
            routing_residual,
            accepted_births,
            tolerance,
        } => {
            let error = DictionaryConvergenceError::new_err(message);
            let bound = error.value(py);
            let attach_result: PyResult<()> = (|| {
                bound.setattr("iterations", iterations)?;
                bound.setattr("explained_variance", explained_variance)?;
                bound.setattr("ev_residual", ev_residual)?;
                bound.setattr("routing_residual", routing_residual)?;
                bound.setattr("accepted_births", accepted_births)?;
                bound.setattr("tolerance", tolerance)?;
                Ok(())
            })();
            if let Err(attach_error) = attach_result {
                attach_error.write_unraisable(py, Some(&bound));
            }
            error
        }
    }
}

/// Out-of-sample encode: route held-out rows `x` (`M x P`) through a fitted
/// linear dictionary `atoms` (`K x P`) with the fitted model's assignment rule
/// (`"top_k"` ridge solve or `"softmax"` at `temperature`) against the fitted
/// origin `mean` (the fit's `"mean"`, `None` for a linear model) and the fitted
/// `posterior_shrinkage` (the fit's `"posterior_shrinkage"`), returning the
/// `(M, K)` code matrix. `posterior_shrinkage` has no default: it is read off the
/// fit, and a default would encode a rank-one model's held-out rows on a
/// different scale from its own codes. The input contract is checked in Rust.
#[pyfunction(signature = (
    x,
    atoms,
    top_k,
    posterior_shrinkage,
    mean = None,
    assignment = "top_k",
    temperature = 0.25
))]
fn linear_dictionary_transform_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    atoms: PyReadonlyArray2<'py, f64>,
    top_k: usize,
    posterior_shrinkage: Option<f64>,
    mean: Option<PyReadonlyArray1<'py, f64>>,
    assignment: &str,
    temperature: f64,
) -> PyResult<Py<PyArray2<f64>>> {
    let x_values = x.as_array().to_owned();
    let atoms_values = atoms.as_array().to_owned();
    let mean_values = mean.map(|mean| mean.as_array().to_owned());
    let assignment_kind = LinearDictionaryAssignment::parse(assignment).map_err(py_value_error)?;
    let codes = detach_py_result(py, "linear_dictionary_transform", move || {
        linear_dictionary_transform(
            x_values.view(),
            atoms_values.view(),
            mean_values.as_ref().map(|mean| mean.view()),
            posterior_shrinkage,
            top_k,
            assignment_kind,
            temperature,
        )
    })?;
    Ok(codes.into_pyarray(py).unbind())
}

/// #1026 collapsed linear lane — fit a fixed-`K` **sparse, minibatched** linear
/// dictionary. Unlike `linear_dictionary_fit` (dense `N×K` assignments, full-`K`
/// scoring) this routes each row against the dictionary in `K`-tiles, keeps only
/// the top-`active` atoms, and returns fixed-width sparse routing
/// (`indices[N, active]`, `codes[N, active]`) so very large `K` stays tractable.
/// All heavy state is FP32. The exact manifold engine is untouched; this is an
/// additive path.
fn score_route_stats_dict<'py>(
    py: Python<'py>,
    stats: gam_sae::sparse_dict::ScoreRouteStats,
) -> PyResult<Bound<'py, PyDict>> {
    let out = PyDict::new(py);
    out.set_item("minibatches", stats.minibatches)?;
    out.set_item("admitted_minibatches", stats.admitted_minibatches)?;
    out.set_item("device_minibatches", stats.device_minibatches)?;
    out.set_item("cpu_minibatches", stats.cpu_minibatches)?;
    out.set_item("score_elements", stats.score_elements.to_string())?;
    out.set_item("score_tiles", stats.score_tiles)?;
    out.set_item("peak_score_bytes", stats.peak_score_bytes)?;
    out.set_item("device_dtoh_bytes", stats.device_dtoh_bytes.to_string())?;
    out.set_item(
        "unfused_score_dtoh_bytes_avoided",
        stats.unfused_score_dtoh_bytes_avoided.to_string(),
    )?;
    out.set_item(
        "dot_flops_lower_bound",
        stats.dot_flops_lower_bound.to_string(),
    )?;
    Ok(out)
}

fn parse_sparse_dict_score_mode(score_mode: &str) -> PyResult<gam::gpu::GpuPolicy> {
    gam::gpu::GpuPolicy::parse(score_mode).ok_or_else(|| {
        py_value_error(format!(
            "sparse dictionary score_mode must be 'auto', 'required', or 'off'; got {score_mode:?}"
        ))
    })
}

/// Cap on the number of top strictly-improving birth candidates a sparse-dict
/// fit's dual certificate reports. A safety bound on the report size, not a
/// tuned selection knob (the birth threshold itself is the derived `1`).
const SPARSE_DICT_DUAL_CERT_MAX_BIRTHS: usize = 16;

// The `DualCertificateReport` → PyDict builder shared by this lane's fits and the
// SAE-spectral diagnostics lane lives once, as `dual_certificate_report_dict` in
// `latent/sae_spectral_ffi.rs`. Both files are `include!`d into the crate root
// (lib.rs) and share one namespace, so the entrypoints below reach it by bare
// name. Keeping a single definition avoids the duplicate crate-root free function
// that would otherwise make the crate (and the gamfit wheel) fail to compile.

#[pyfunction(signature = (
    x,
    k,
    active = 1,
    minibatch = 512,
    max_epochs = 30,
    score_tile = 4096,
    tolerance = 1.0e-6,
    score_mode = "auto"
))]
fn sparse_dictionary_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    k: usize,
    active: usize,
    minibatch: usize,
    max_epochs: usize,
    score_tile: usize,
    tolerance: f64,
    score_mode: &str,
) -> PyResult<Py<PyDict>> {
    let score_mode = parse_sparse_dict_score_mode(score_mode)?;
    let x_values = x.as_array().to_owned();
    let admission =
        gam_sae::front_door::admit_sae_fit(x_values.nrows(), x_values.ncols(), k)
            .map_err(py_value_error)?;
    // The fit selects one shared REML ridge from the library's starting ridge.
    let config = SparseDictConfig {
        n_atoms: k,
        active,
        minibatch,
        max_epochs,
        score_tile,
        tolerance,
        score_mode,
        ..SparseDictConfig::default()
    };
    let (fit, dual_cert) = detach_py_result(py, "sparse_dictionary_fit", move || {
        let fit = fit_sparse_dictionary(x_values.view(), &config)?;
        // Global-optimality dual certificate, computed inside the same detached
        // block from the fitted routing so every lane fit emits it.
        let dual_cert = gam_sae::dual_certificate::sparse_dict_dual_certificate(
            x_values.view(),
            &fit,
            SPARSE_DICT_DUAL_CERT_MAX_BIRTHS,
        )?;
        Ok::<_, String>((fit, dual_cert))
    })?;
    let out = PyDict::new(py);
    let lane = match admission.lane {
        gam_sae::front_door::SaeFitLane::DenseCertification => "dense_certification",
        gam_sae::front_door::SaeFitLane::SparseCodes => "sparse_codes",
        // Unreachable from `admit_sae_fit` (the curved lane is TopK-only), but
        // the label is kept coherent with the admission FFI.
        gam_sae::front_door::SaeFitLane::CurvedStreaming => "curved_streaming",
    };
    out.set_item("front_door_lane", lane)?;
    out.set_item("decoder", fit.decoder.into_pyarray(py))?;
    out.set_item("indices", fit.indices.into_pyarray(py))?;
    out.set_item("codes", fit.codes.into_pyarray(py))?;
    out.set_item("explained_variance", fit.explained_variance)?;
    out.set_item("epochs", fit.epochs)?;
    let convergence = PyDict::new(py);
    convergence.set_item("inner_ev_residual", fit.convergence.inner_ev_residual)?;
    convergence.set_item("inner_tolerance", fit.convergence.inner_tolerance)?;
    convergence.set_item("decoder_residual", fit.convergence.decoder_residual)?;
    convergence.set_item("decoder_tolerance", fit.convergence.decoder_tolerance)?;
    convergence.set_item("routing_residual", fit.convergence.routing_residual)?;
    convergence.set_item("routing_tolerance", fit.convergence.routing_tolerance)?;
    convergence.set_item("outer_rho_residual", fit.convergence.outer_rho_residual)?;
    convergence.set_item("outer_tolerance", fit.convergence.outer_tolerance)?;
    convergence.set_item("selected_rho", fit.convergence.selected_rho)?;
    convergence.set_item("outer_iterations", fit.convergence.outer_iterations)?;
    convergence.set_item("seeded_inner_runs", fit.convergence.seeded_inner_runs)?;
    convergence.set_item("continued_inner_runs", fit.convergence.continued_inner_runs)?;
    convergence.set_item("accepted_births", fit.convergence.accepted_births)?;
    convergence.set_item("certified", fit.convergence.certified)?;
    out.set_item("convergence", convergence)?;
    out.set_item("active", fit.active)?;
    out.set_item(
        "score_route_stats",
        score_route_stats_dict(py, fit.score_route_stats)?,
    )?;
    out.set_item(
        "dual_certificate",
        dual_certificate_report_dict(py, &dual_cert)?,
    )?;
    Ok(out.unbind())
}

/// Out-of-sample encode: route held-out rows `x` (`M x P`, f32) through a fitted
/// sparse dictionary `decoder` (`K x P`) via the Rust tiled router + active-set
/// ridge solve, returning `(indices, codes)` each `M x active`.
#[pyfunction(signature = (
    x,
    decoder,
    active,
    score_tile = 4096,
    code_ridge = 1.0e-6,
    score_mode = "auto"
))]
fn sparse_dictionary_transform_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    active: usize,
    score_tile: usize,
    code_ridge: f32,
    score_mode: &str,
) -> PyResult<Py<PyDict>> {
    let score_mode = parse_sparse_dict_score_mode(score_mode)?;
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let transform = detach_py_result(py, "sparse_dictionary_transform", move || {
        sparse_dictionary_transform_with_mode(
            x_values.view(),
            decoder_values.view(),
            active,
            score_tile,
            code_ridge,
            score_mode,
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("indices", transform.indices.into_pyarray(py))?;
    out.set_item("codes", transform.codes.into_pyarray(py))?;
    out.set_item(
        "score_route_stats",
        score_route_stats_dict(py, transform.score_route_stats)?,
    )?;
    Ok(out.unbind())
}

#[pyfunction(signature = (decoder, indices, codes))]
fn sparse_dictionary_reconstruct_ffi<'py>(
    py: Python<'py>,
    decoder: PyReadonlyArray2<'py, f32>,
    indices: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray2<'py, f32>,
) -> PyResult<Py<PyArray2<f32>>> {
    let decoder_values = decoder.as_array().to_owned();
    let index_values = indices.as_array().to_owned();
    let code_values = codes.as_array().to_owned();
    let out = detach_py_result(py, "sparse_dictionary_reconstruct", move || {
        reconstruct_sparse_rows(
            decoder_values.view(),
            index_values.view(),
            code_values.view(),
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (
    geometry_plans,
    decoder_blocks,
    coords,
    assignments,
    p_out,
))]
fn sae_manifold_reconstruct_ffi<'py>(
    py: Python<'py>,
    geometry_plans: &Bound<'py, PyAny>,
    decoder_blocks: Vec<PyReadonlyArray2<'py, f64>>,
    coords: Vec<PyReadonlyArray2<'py, f64>>,
    assignments: PyReadonlyArray2<'py, f64>,
    p_out: usize,
) -> PyResult<Py<PyArray2<f64>>> {
    let geometry_plans = sae_geometry_plans_from_py("sae_manifold_reconstruct", geometry_plans)?;
    let decoder_values = decoder_blocks
        .iter()
        .map(|block| block.as_array().to_owned())
        .collect::<Vec<_>>();
    let coord_values = coords
        .iter()
        .map(|coord| coord.as_array().to_owned())
        .collect::<Vec<_>>();
    let assignment_values = assignments.as_array().to_owned();
    let out = detach_py_result(py, "sae_manifold_reconstruct", move || {
        let decoder_views = decoder_values
            .iter()
            .map(|block| block.view())
            .collect::<Vec<_>>();
        let coord_views = coord_values
            .iter()
            .map(|coord| coord.view())
            .collect::<Vec<_>>();
        gam_sae::manifold::reconstruct_persisted_atom_set(
            &geometry_plans,
            &decoder_views,
            &coord_views,
            assignment_values.view(),
            p_out,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

/// #1026 block-sparse lane — fit a **block-sparse** dictionary: the `K = G·b`
/// atoms are grouped into `G` blocks of `b` orthonormal atoms, routing selects
/// whole blocks by their group ℓ₂ gate `‖z_g‖₂` (block-TopK, signed codes, no
/// ReLU), and each block is a Stiefel-constrained frame refreshed by polar steps.
/// Presence (`gates`) and amplitude (`codes`) are returned as separate arrays;
/// every selection is invariant to each block's internal `O(b)` gauge. Returns
/// per-block utilisation + stable rank for the MDL lane. Additive path; the atom
/// lane and the exact manifold engine are untouched.
#[pyfunction(signature = (
    x,
    n_blocks,
    block_size = 2,
    block_topk = 1,
    max_epochs = 30,
    minibatch = 512,
    block_tile = 1024,
    frame_ridge = 1.0e-9,
    aux_k = 0,
    matryoshka_prefix = false,
    tolerance = 1.0e-6
))]
fn block_sparse_dictionary_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    n_blocks: usize,
    block_size: usize,
    block_topk: usize,
    max_epochs: usize,
    minibatch: usize,
    block_tile: usize,
    frame_ridge: f64,
    aux_k: usize,
    matryoshka_prefix: bool,
    tolerance: f64,
) -> PyResult<Py<PyDict>> {
    let x_values = x.as_array().to_owned();
    let config = BlockSparseConfig {
        n_blocks,
        block_size,
        block_topk,
        max_epochs,
        minibatch,
        block_tile,
        frame_ridge,
        aux_k,
        matryoshka_prefix,
        tolerance,
    };
    block_sparse_dictionary_fit_payload(py, x_values, config, "block_sparse_dictionary_fit")
}

/// Comparison-safe block-sparse fit whose capacity and active budget are both
/// expressed in scalar decoder coordinates.  `n_atoms` is the exact decoder-row
/// count and `active` is the exact maximum scalar coordinates per row.  Rust
/// refuses a block layout that would require rounding either number.
#[pyfunction(signature = (
    x,
    n_atoms,
    active,
    block_size,
    max_epochs = 30,
    minibatch = 512,
    block_tile = 1024,
    frame_ridge = 1.0e-9,
    aux_k = 0,
    matryoshka_prefix = false,
    tolerance = 1.0e-6
))]
fn fixed_budget_block_sparse_dictionary_fit<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    n_atoms: usize,
    active: usize,
    block_size: usize,
    max_epochs: usize,
    minibatch: usize,
    block_tile: usize,
    frame_ridge: f64,
    aux_k: usize,
    matryoshka_prefix: bool,
    tolerance: f64,
) -> PyResult<Py<PyDict>> {
    let x_values = x.as_array().to_owned();
    let mut config = BlockSparseConfig::from_scalar_budget(n_atoms, active, block_size)
        .map_err(py_value_error)?;
    config.max_epochs = max_epochs;
    config.minibatch = minibatch;
    config.block_tile = block_tile;
    config.frame_ridge = frame_ridge;
    config.aux_k = aux_k;
    config.matryoshka_prefix = matryoshka_prefix;
    config.tolerance = tolerance;
    block_sparse_dictionary_fit_payload(
        py,
        x_values,
        config,
        "fixed_budget_block_sparse_dictionary_fit",
    )
}

fn block_sparse_dictionary_fit_payload<'py>(
    py: Python<'py>,
    x_values: Array2<f32>,
    config: BlockSparseConfig,
    operation: &'static str,
) -> PyResult<Py<PyDict>> {
    let n_atoms = config.n_atoms();
    let active_atoms = config.active_atoms();
    let (fit, dual_cert) = detach_py_result(py, operation, move || {
        let fit = fit_block_sparse_dictionary(x_values.view(), &config)?;
        // Block-lane global-optimality dual certificate (gate of the residual),
        // computed in the same detached block so every block fit emits it.
        let dual_cert = gam_sae::dual_certificate::block_dual_certificate(
            x_values.view(),
            &fit,
            SPARSE_DICT_DUAL_CERT_MAX_BIRTHS,
        )?;
        Ok::<_, String>((fit, dual_cert))
    })?;
    let fitted = fit.reconstruct();
    let out = PyDict::new(py);
    out.set_item("decoder", fit.decoder.into_pyarray(py))?;
    out.set_item("blocks", fit.blocks.into_pyarray(py))?;
    out.set_item("gates", fit.gates.into_pyarray(py))?;
    out.set_item("codes", fit.codes.into_pyarray(py))?;
    out.set_item("fitted", fitted.into_pyarray(py))?;
    out.set_item("gamma", fit.gamma)?;
    out.set_item("block_utilization", fit.block_utilization)?;
    out.set_item("block_stable_rank", fit.block_stable_rank)?;
    out.set_item("matryoshka_prefix_losses", fit.matryoshka_prefix_losses)?;
    out.set_item("explained_variance", fit.explained_variance)?;
    out.set_item("epochs", fit.epochs)?;
    let convergence = PyDict::new(py);
    convergence.set_item("ev_residual", fit.convergence.ev_residual)?;
    convergence.set_item("gamma_residual", fit.convergence.gamma_residual)?;
    convergence.set_item("frame_residual", fit.convergence.frame_residual)?;
    convergence.set_item("routing_residual", fit.convergence.routing_residual)?;
    convergence.set_item(
        "reconstruction_residual",
        fit.convergence.reconstruction_residual,
    )?;
    convergence.set_item("accepted_births", fit.convergence.accepted_births)?;
    convergence.set_item("polar_failures", fit.convergence.polar_failures)?;
    convergence.set_item("tolerance", fit.convergence.tolerance)?;
    convergence.set_item("certified", fit.convergence.certified)?;
    out.set_item("convergence", convergence)?;
    out.set_item("block_topk", fit.block_topk)?;
    out.set_item("block_size", fit.block_size)?;
    out.set_item("n_atoms", n_atoms)?;
    out.set_item("active", active_atoms)?;
    out.set_item(
        "dual_certificate",
        dual_certificate_report_dict(py, &dual_cert)?,
    )?;
    Ok(out.unbind())
}

/// Out-of-sample BLOCK encode: route held-out rows `x` (`M×P`, f32) through frozen
/// block frames `decoder` (`K×P`, `K = G·b`) with tied scalar `gamma`, returning the
/// fixed-width sparse block routing `(blocks[M,k], gates[M,k], codes[M,k,b])` via the
/// Rust core — the same group-ℓ₂ gate + block-TopK + tied signed codes the trainer
/// uses. Lets the Python `transform` delegate instead of reimplementing the routing.
#[pyfunction(signature = (x, decoder, gamma, block_size, block_topk, block_tile = 1024))]
fn block_sparse_dictionary_transform_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    gamma: f32,
    block_size: usize,
    block_topk: usize,
    block_tile: usize,
) -> PyResult<(Py<PyArray2<u32>>, Py<PyArray2<f32>>, Py<PyArray3<f32>>)> {
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let (blocks, gates, codes) =
        detach_py_result(py, "block_sparse_dictionary_transform", move || {
            block_sparse_dictionary_transform(
                x_values.view(),
                decoder_values.view(),
                gamma,
                block_size,
                block_topk,
                block_tile,
            )
        })?;
    Ok((
        blocks.into_pyarray(py).unbind(),
        gates.into_pyarray(py).unbind(),
        codes.into_pyarray(py).unbind(),
    ))
}

#[pyfunction(signature = (decoder, blocks, codes, block_size))]
fn block_sparse_dictionary_reconstruct_ffi<'py>(
    py: Python<'py>,
    decoder: PyReadonlyArray2<'py, f32>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
    block_size: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let decoder_values = decoder.as_array().to_owned();
    let block_values = blocks.as_array().to_owned();
    let code_values = codes.as_array().to_owned();
    let out = detach_py_result(py, "block_sparse_dictionary_reconstruct", move || {
        reconstruct_block_sparse_rows(
            decoder_values.view(),
            block_values.view(),
            code_values.view(),
            block_size,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (x, decoder, block_size, block))]
fn block_sparse_dictionary_block_coords_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    block_size: usize,
    block: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let out = detach_py_result(py, "block_sparse_dictionary_block_coords", move || {
        block_sparse_dictionary_block_coords(
            x_values.view(),
            decoder_values.view(),
            block_size,
            block,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (coords, decoder, block_size, block))]
fn block_sparse_dictionary_lift_block_ffi<'py>(
    py: Python<'py>,
    coords: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    block_size: usize,
    block: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let coord_values = coords.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let out = detach_py_result(py, "block_sparse_dictionary_lift_block", move || {
        block_sparse_dictionary_lift_block(
            coord_values.view(),
            decoder_values.view(),
            block_size,
            block,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (x, decoder, gamma, block_size, block_topk, block, block_tile = 1024))]
fn block_sparse_dictionary_project_residual_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    gamma: f32,
    block_size: usize,
    block_topk: usize,
    block: usize,
    block_tile: usize,
) -> PyResult<Py<PyArray2<f32>>> {
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let out = detach_py_result(py, "block_sparse_dictionary_project_residual", move || {
        block_sparse_dictionary_project_residual(
            x_values.view(),
            decoder_values.view(),
            gamma,
            block_size,
            block_topk,
            block_tile,
            block,
        )
    })?;
    Ok(out.into_pyarray(py).unbind())
}

#[pyfunction(signature = (blocks, n_blocks))]
fn block_sparse_dictionary_firings_ffi<'py>(
    py: Python<'py>,
    blocks: PyReadonlyArray2<'py, u32>,
    n_blocks: usize,
) -> PyResult<Vec<usize>> {
    let block_values = blocks.as_array().to_owned();
    detach_py_result(py, "block_sparse_dictionary_firings", move || {
        block_sparse_dictionary_firings(block_values.view(), n_blocks)
    })
}

#[pyfunction(signature = (
    x,
    decoder,
    blocks,
    block_utilization,
    block_stable_rank,
    gamma,
    block_size,
    block_topk,
    explained_variance,
    residual_target = true,
    n_basis_chart = 4,
    include_bases = true,
    name_prefix = "block",
    block_tile = 1024
))]
fn block_sparse_dictionary_seed_manifest_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    blocks: PyReadonlyArray2<'py, u32>,
    block_utilization: PyReadonlyArray1<'py, f32>,
    block_stable_rank: PyReadonlyArray1<'py, f32>,
    gamma: f32,
    block_size: usize,
    block_topk: usize,
    explained_variance: f64,
    residual_target: bool,
    n_basis_chart: usize,
    include_bases: bool,
    name_prefix: &str,
    block_tile: usize,
) -> PyResult<Py<PyDict>> {
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let block_values = blocks.as_array().to_owned();
    let utilization = block_utilization.as_array().to_vec();
    let stable_rank = block_stable_rank.as_array().to_vec();
    let config = BlockSeedManifestConfig {
        block_size,
        block_topk,
        gamma,
        residual_target,
        n_basis_chart,
        include_bases,
        name_prefix: name_prefix.to_string(),
        block_tile,
    };
    let manifest = detach_py_result(py, "block_sparse_dictionary_seed_manifest", move || {
        block_sparse_dictionary_seed_manifest(
            x_values.view(),
            decoder_values.view(),
            block_values.view(),
            &utilization,
            &stable_rank,
            explained_variance,
            &config,
        )
    })?;
    block_seed_manifest_to_py(py, &manifest)
}

#[pyfunction(signature = (x, decoder, blocks, codes, gamma, block_size, block_topk))]
fn block_coordinate_chart_compose_ffi<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
    gamma: f32,
    block_size: usize,
    block_topk: usize,
) -> PyResult<Py<PyDict>> {
    let x_values = x.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    let block_values = blocks.as_array().to_owned();
    let code_values = codes.as_array().to_owned();
    // The fitted dictionary supplies the geometry; every composition policy
    // value is the library's `BlockChartComposeConfig::default()`.
    let config = BlockChartComposeConfig {
        block_size,
        block_topk,
        gamma,
        ..BlockChartComposeConfig::default()
    };
    let result = detach_py_result(py, "block_coordinate_chart_compose", move || {
        compose_block_coordinate_charts(
            x_values.view(),
            decoder_values.view(),
            block_values.view(),
            code_values.view(),
            &config,
        )
    })?;
    let out = PyDict::new(py);
    out.set_item("reconstructed", result.reconstructed.into_pyarray(py))?;
    out.set_item("selected_blocks", result.selected_blocks)?;
    out.set_item("selected_chart_blocks", result.selected_chart_blocks)?;
    out.set_item("selected_chart_pairs", result.selected_chart_pairs)?;
    out.set_item("blocks", chart_records_to_py(py, &result.block_records)?)?;
    out.set_item("pairs", chart_records_to_py(py, &result.pair_records)?)?;
    Ok(out.unbind())
}

fn chart_records_to_py(py: Python<'_>, records: &[BlockChartRecord]) -> PyResult<Py<PyList>> {
    let rows = PyList::empty(py);
    for record in records {
        let e = &record.evidence;
        let row = PyDict::new(py);
        row.set_item("block0", record.block0)?;
        row.set_item("block1", record.block1)?;
        row.set_item("screen_score", record.screen_score)?;
        row.set_item("n_rows", e.n_rows)?;
        row.set_item("n_effective", e.n_effective)?;
        row.set_item("linear_loss", e.linear_loss)?;
        row.set_item("chart_loss", e.chart_loss)?;
        row.set_item("deviance_gain", e.deviance_gain)?;
        row.set_item("mean_delta", e.mean_delta)?;
        row.set_item("sandwich_se", e.se)?;
        row.set_item("ci_low", e.ci_low)?;
        row.set_item("ci_high", e.ci_high)?;
        row.set_item("charge", e.charge)?;
        row.set_item("margin", e.margin)?;
        row.set_item("selected_by_bic", e.selected_by_bic)?;
        rows.append(row)?;
    }
    Ok(rows.unbind())
}

fn block_seed_manifest_to_py(py: Python<'_>, manifest: &BlockSeedManifest) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("schema", "block_seed_manifest.v1")?;
    out.set_item("n_blocks", manifest.n_blocks)?;
    out.set_item("block_size", manifest.block_size)?;
    out.set_item("block_topk", manifest.block_topk)?;
    out.set_item("ambient_p", manifest.ambient_p)?;
    out.set_item("gamma", manifest.gamma)?;
    out.set_item("explained_variance", manifest.explained_variance)?;
    out.set_item("residual_target", manifest.residual_target)?;
    out.set_item("n_basis_chart", manifest.n_basis_chart)?;
    out.set_item(
        "blocks",
        block_seed_records_to_py(py, &manifest.blocks, false)?,
    )?;
    out.set_item(
        "block_seeds",
        block_seed_records_to_py(py, &manifest.blocks, true)?,
    )?;
    let featurizers = PyList::empty(py);
    for record in &manifest.blocks {
        featurizers.append(mdl_featurizer_to_py(py, &record.mdl_block)?)?;
        featurizers.append(mdl_featurizer_to_py(py, &record.mdl_chart)?)?;
    }
    out.set_item("mdl_featurizers", featurizers)?;
    Ok(out.unbind())
}

fn block_seed_records_to_py(
    py: Python<'_>,
    records: &[BlockSeedRecord],
    include_mdl: bool,
) -> PyResult<Py<PyList>> {
    let rows = PyList::empty(py);
    for record in records {
        let row = PyDict::new(py);
        row.set_item("block", record.block)?;
        row.set_item("block_dim", record.block_dim)?;
        row.set_item("n_firings", record.n_firings)?;
        row.set_item("utilization", record.utilization)?;
        row.set_item("stable_rank", record.stable_rank)?;
        row.set_item("coded_var", record.coded_var.clone())?;
        row.set_item("total_var", record.total_var)?;
        row.set_item("block_linear_ev", record.block_linear_ev)?;
        if let Some(basis) = &record.basis {
            row.set_item("basis", basis.clone())?;
        }
        if include_mdl {
            row.set_item("mdl_block", mdl_featurizer_to_py(py, &record.mdl_block)?)?;
            row.set_item("mdl_chart", mdl_featurizer_to_py(py, &record.mdl_chart)?)?;
        }
        rows.append(row)?;
    }
    Ok(rows.unbind())
}

fn mdl_featurizer_to_py(py: Python<'_>, row: &MdlFeaturizerRow) -> PyResult<Py<PyDict>> {
    let out = PyDict::new(py);
    out.set_item("name", &row.name)?;
    out.set_item("kind", &row.kind)?;
    out.set_item("total_var", row.total_var)?;
    out.set_item("n_tokens", row.n_tokens)?;
    out.set_item("n_firings", row.n_firings)?;
    out.set_item("n_params", row.n_params)?;
    out.set_item("coded_var", row.coded_var.clone())?;
    out.set_item("g_dict", row.g_dict)?;
    out.set_item("k_active", row.k_active)?;
    if let Some(block_name) = &row.block_name {
        out.set_item("block_name", block_name)?;
    }
    if let Some(chart_name) = &row.chart_name {
        out.set_item("chart_name", chart_name)?;
    }
    Ok(out.unbind())
}

/// Streaming (partial-fit) handle for the collapsed linear lane: a native-side
/// [`SparseDictStreamState`] so a Python loop can stream epochs over shards
/// without round-tripping the `K×P` decoder or any `N×K` object through Python.
///
/// `fit_begin` is the constructor (seed sample + config); `partial_fit(shard)`
/// routes and accumulates one shard; `end_epoch()` refreshes the decoder and
/// revives dead atoms; `finalize()` returns the decoder + metadata. The decoder
/// and dead-atom revival state warm-start across every call.
#[pyclass(module = "gam_sae._rust", name = "SparseDictStream")]
struct SparseDictStream {
    inner: SparseDictStreamState,
}

#[pymethods]
impl SparseDictStream {
    #[new]
    #[pyo3(signature = (
        seed,
        k,
        active = 1,
        minibatch = 512,
        max_epochs = 30,
        score_tile = 4096,
        tolerance = 1.0e-6,
        score_mode = "auto"
    ))]
    fn new(
        py: Python<'_>,
        seed: PyReadonlyArray2<'_, f32>,
        k: usize,
        active: usize,
        minibatch: usize,
        max_epochs: usize,
        score_tile: usize,
        tolerance: f64,
        score_mode: &str,
    ) -> PyResult<Self> {
        let score_mode = parse_sparse_dict_score_mode(score_mode)?;
        let seed_values = seed.as_array().to_owned();
        let config = SparseDictConfig {
            n_atoms: k,
            active,
            minibatch,
            max_epochs,
            score_tile,
            tolerance,
            score_mode,
            ..SparseDictConfig::default()
        };
        let inner = py
            .detach_on_pool(|| SparseDictStreamState::new(seed_values.view(), &config))
            .map_err(py_value_error)?;
        Ok(Self { inner })
    }

    /// Route + sparse-code one shard against the current decoder and fold its
    /// contributions into the running epoch. Returns `{rows, rss, alive_atoms,
    /// score_route_stats}`.
    fn partial_fit<'py>(
        &mut self,
        py: Python<'py>,
        shard: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Py<PyDict>> {
        let shard_values = shard.as_array().to_owned();
        let stats = py
            .detach_on_pool(|| self.inner.partial_fit(shard_values.view()))
            .map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("rows", stats.rows)?;
        out.set_item("rss", stats.rss)?;
        out.set_item("alive_atoms", stats.alive_atoms)?;
        out.set_item(
            "score_route_stats",
            score_route_stats_dict(py, stats.score_route_stats)?,
        )?;
        Ok(out.unbind())
    }

    /// Refresh the decoder from the epoch's accumulated normal equations, revive
    /// dead atoms onto worst-reconstructed residual rows, and reset the epoch.
    /// Returns `{explained_variance, revived, dead, decoder_residual, converged, epoch}`.
    fn end_epoch(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let stats = py
            .detach_on_pool(|| self.inner.end_epoch())
            .map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("explained_variance", stats.explained_variance)?;
        out.set_item("revived", stats.revived)?;
        out.set_item("dead", stats.dead)?;
        out.set_item("decoder_residual", stats.decoder_residual)?;
        out.set_item("converged", stats.converged)?;
        out.set_item("epoch", stats.epoch)?;
        Ok(out.unbind())
    }

    /// Hand back the converged decoder (`K×P`, unit-norm) plus run metadata and
    /// aggregate score-route telemetry. Raises if the streaming loop has not
    /// converged — the handle stays resumable (SPEC 20).
    fn finalize(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let artifact = self.inner.finalize().map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("decoder", artifact.decoder.into_pyarray(py))?;
        out.set_item("active", artifact.active)?;
        out.set_item("epochs", artifact.epochs)?;
        out.set_item("explained_variance", artifact.explained_variance)?;
        out.set_item(
            "score_route_stats",
            score_route_stats_dict(py, artifact.score_route_stats)?,
        )?;
        Ok(out.unbind())
    }

    /// A live copy of the current warm-started decoder (`K×P`, unit-norm rows).
    fn decoder(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.inner.decoder().to_owned().into_pyarray(py).unbind()
    }

    /// Active budget `s` in use (`min(active, K)`).
    #[getter]
    fn active(&self) -> usize {
        self.inner.active()
    }

    /// Epochs closed so far.
    #[getter]
    fn epochs_run(&self) -> usize {
        self.inner.epochs_run()
    }
}

/// Streaming (partial-fit) handle for the block-sparse lane: a native-side
/// [`BlockSparseStreamState`] so a Python loop can stream epochs over shards of a
/// sharded corpus without round-tripping the `K×P` frames or any `N×k` object.
/// Mirrors [`SparseDictStream`]: `fit_begin` (seed + config), `partial_fit(shard)`
/// routes + accumulates one shard, `end_epoch()` refreshes γ + frames and revives
/// dead blocks, `finalize()` returns the frames + γ + per-block report. The frames,
/// γ, and revival state warm-start across every call.
#[pyclass(module = "gam_sae._rust", name = "BlockSparseDictStream")]
struct BlockSparseDictStream {
    inner: BlockSparseStreamState,
}

#[pymethods]
impl BlockSparseDictStream {
    #[new]
    #[pyo3(signature = (
        seed,
        n_blocks,
        block_size = 2,
        block_topk = 1,
        max_epochs = 30,
        minibatch = 512,
        block_tile = 1024,
        aux_k = 0,
        tolerance = 1.0e-6
    ))]
    fn new(
        py: Python<'_>,
        seed: PyReadonlyArray2<'_, f32>,
        n_blocks: usize,
        block_size: usize,
        block_topk: usize,
        max_epochs: usize,
        minibatch: usize,
        block_tile: usize,
        aux_k: usize,
        tolerance: f64,
    ) -> PyResult<Self> {
        let seed_values = seed.as_array().to_owned();
        // The streaming lane reads no frame ridge; that field keeps its default.
        let config = BlockSparseConfig {
            n_blocks,
            block_size,
            block_topk,
            max_epochs,
            minibatch,
            block_tile,
            aux_k,
            matryoshka_prefix: false,
            tolerance,
            ..BlockSparseConfig::default()
        };
        let inner = py
            .detach_on_pool(|| BlockSparseStreamState::new(seed_values.view(), &config))
            .map_err(py_value_error)?;
        Ok(Self { inner })
    }

    /// Route + tied-code one shard against the current frames and fold its
    /// contributions into the running epoch. Returns `{rows, rss, alive_blocks}`.
    fn partial_fit<'py>(
        &mut self,
        py: Python<'py>,
        shard: PyReadonlyArray2<'py, f32>,
    ) -> PyResult<Py<PyDict>> {
        let shard_values = shard.as_array().to_owned();
        let stats = py
            .detach_on_pool(|| self.inner.partial_fit(shard_values.view()))
            .map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("rows", stats.rows)?;
        out.set_item("rss", stats.rss)?;
        out.set_item("alive_blocks", stats.alive_blocks)?;
        Ok(out.unbind())
    }

    /// Refresh γ + block frames from the epoch's accumulators and advance the
    /// exact residual-row birth transaction. Returns
    /// `{explained_variance, accepted_births, birth_pending, dead, gamma,
    /// gamma_residual, frame_residual, frame_displacement_residual,
    /// frame_gradient_residual, frame_binding_block, frame_binding_block_rows,
    /// frame_blocks_above_tolerance, frame_residual_median, rerouted_rows,
    /// support_changes, mean_admitted_blocks, converged, epoch}`.
    fn end_epoch(&mut self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let stats = py
            .detach_on_pool(|| self.inner.end_epoch())
            .map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("explained_variance", stats.explained_variance)?;
        out.set_item("accepted_births", stats.accepted_births)?;
        out.set_item("birth_pending", stats.birth_pending)?;
        out.set_item("dead", stats.dead)?;
        out.set_item("gamma", stats.gamma)?;
        out.set_item("gamma_residual", stats.gamma_residual)?;
        out.set_item("frame_residual", stats.frame_residual)?;
        out.set_item(
            "frame_displacement_residual",
            stats.frame_displacement_residual,
        )?;
        out.set_item("frame_gradient_residual", stats.frame_gradient_residual)?;
        out.set_item("frame_binding_block", stats.frame_binding_block)?;
        out.set_item("frame_binding_block_rows", stats.frame_binding_block_rows)?;
        out.set_item(
            "frame_blocks_above_tolerance",
            stats.frame_blocks_above_tolerance,
        )?;
        out.set_item("frame_residual_median", stats.frame_residual_median)?;
        out.set_item("rerouted_rows", stats.rerouted_rows)?;
        out.set_item("support_changes", stats.support_changes)?;
        out.set_item("mean_admitted_blocks", stats.mean_admitted_blocks)?;
        out.set_item("converged", stats.converged)?;
        out.set_item("epoch", stats.epoch)?;
        Ok(out.unbind())
    }

    /// Hand back the converged block frames (`K×P`) + γ + per-block report +
    /// metadata: `{decoder, gamma, block_topk, block_size, block_utilization,
    /// block_stable_rank, epochs, explained_variance, convergence}`, where
    /// `convergence` is `{corpus_rows, epoch, ev_residual, gamma_residual,
    /// frame_residual, accepted_births, tolerance}`. Raises if the streaming loop
    /// has not converged — the handle stays resumable (SPEC 20).
    fn finalize(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
        let artifact = self.inner.finalize().map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("decoder", artifact.decoder.into_pyarray(py))?;
        out.set_item("gamma", artifact.gamma)?;
        out.set_item("block_topk", artifact.block_topk)?;
        out.set_item("block_size", artifact.block_size)?;
        out.set_item("block_utilization", artifact.block_utilization)?;
        out.set_item("block_stable_rank", artifact.block_stable_rank)?;
        out.set_item("epochs", artifact.epochs)?;
        out.set_item("explained_variance", artifact.explained_variance)?;
        let convergence = PyDict::new(py);
        convergence.set_item("corpus_rows", artifact.convergence.corpus_rows)?;
        convergence.set_item("epoch", artifact.convergence.epoch)?;
        convergence.set_item("ev_residual", artifact.convergence.ev_residual)?;
        convergence.set_item("gamma_residual", artifact.convergence.gamma_residual)?;
        convergence.set_item("frame_residual", artifact.convergence.frame_residual)?;
        convergence.set_item("accepted_births", artifact.convergence.accepted_births)?;
        convergence.set_item("tolerance", artifact.convergence.tolerance)?;
        out.set_item("convergence", convergence)?;
        Ok(out.unbind())
    }

    /// A live copy of the current warm-started frames (`K×P`, block-orthonormal).
    fn decoder(&self, py: Python<'_>) -> Py<PyArray2<f32>> {
        self.inner.decoder().to_owned().into_pyarray(py).unbind()
    }

    /// Current shared tied scalar γ.
    #[getter]
    fn gamma(&self) -> f32 {
        self.inner.gamma()
    }

    /// Block routing budget `k` in use (`min(block_topk, G)`).
    #[getter]
    fn block_topk(&self) -> usize {
        self.inner.block_topk()
    }

    /// Block size `b`.
    #[getter]
    fn block_size(&self) -> usize {
        self.inner.block_size()
    }

    /// Epochs closed so far.
    #[getter]
    fn epochs_run(&self) -> usize {
        self.inner.epochs_run()
    }

    /// Per-BLOCK honest-charge ledger from the last CLOSED epoch (#23
    /// certification surface): the same `realised_rank_charge_dof` currency the
    /// joint PROMOTE/DEMOTE gates charge, priced in deviance units against
    /// `½·d_eff·ln(n_obs)`. The block is the certification unit (its `b` atoms
    /// share one jointly-fitted frame and one code Gram — atom ids for block
    /// `g` are `g*b .. (g+1)*b`). Returns parallel lists
    /// `{block, n_eff, d_eff, delta_deviance, charge, margin, kept}`. `margin`
    /// is a descriptive BIC-shaped margin, not a log e-value: under a regular
    /// null `delta_deviance` is asymptotically `χ²_d/2` and `E[exp(χ²_d/2)]`
    /// diverges, so it must not be fed to an e-BH certificate. Errors if no
    /// epoch has closed yet.
    fn block_rank_charges(&self, py: Python<'_>, n_obs: usize) -> PyResult<Py<PyDict>> {
        let charges = py
            .detach_on_pool(|| self.inner.block_rank_charges(n_obs))
            .map_err(py_value_error)?;
        let out = PyDict::new(py);
        out.set_item("block", charges.block)?;
        out.set_item("n_eff", charges.n_eff)?;
        out.set_item("d_eff", charges.d_eff)?;
        out.set_item("delta_deviance", charges.delta_deviance)?;
        out.set_item("charge", charges.charge)?;
        out.set_item("margin", charges.margin)?;
        out.set_item("kept", charges.kept)?;
        Ok(out.unbind())
    }
}

/// Exact realised rank-charge DOF — the single evidence currency (PROMOTE /
/// DEMOTE / streaming block ledger), exposed so Python drivers price candidates
/// with the criterion itself instead of re-deriving it (re-derivations drift; a
/// ½-factor mismatch was caught in the first attempt). `gram` is the
/// candidate's `M×M` weighted design Gram, `decoder` its `M×p` decoder block,
/// `n_eff` the effective sample mass, `p_out` the output dimension,
/// `dispersion` the reconstruction φ̂ (MP floor).
#[pyfunction]
#[pyo3(signature = (gram, decoder, n_eff, p_out, dispersion))]
fn rank_charge_dof(
    py: Python<'_>,
    gram: PyReadonlyArray2<'_, f64>,
    decoder: PyReadonlyArray2<'_, f64>,
    n_eff: f64,
    p_out: f64,
    dispersion: f64,
) -> PyResult<f64> {
    let gram_values = gram.as_array().to_owned();
    let decoder_values = decoder.as_array().to_owned();
    py.detach_on_pool(|| {
        gam_sae::manifold::rank_charge_dof(
            &gram_values,
            &decoder_values,
            n_eff,
            p_out,
            dispersion,
        )
    })
    .map_err(py_value_error)
}
