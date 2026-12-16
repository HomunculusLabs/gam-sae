use super::*;

#[test]
fn sae_atom_construction_stays_in_gam_sae_2236() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let binding_fragments = [
        manifest.join("src/latent/latent_basis_and_sae_ffi.rs"),
        manifest.join("src/latent/latent_basis_and_sae_ffi_tail.rs"),
    ];
    let forbidden_definitions = [
        "struct SaeAtomBuildPlan",
        "fn sae_build_atom_plans",
        "fn sae_build_padded_basis_stacks",
        "fn sae_build_periodic_atom",
        "fn sae_build_sphere_atom",
        "fn sae_build_torus_atom",
        "fn sae_build_duchon_atom",
        "fn sae_build_euclidean_atom_with_degree",
        "fn sae_build_euclidean_atom",
    ];

    let mut hits = Vec::new();
    for path in binding_fragments {
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        for definition in forbidden_definitions {
            if source.contains(definition) {
                hits.push(format!("{} defines {definition}", path.display()));
            }
        }
    }

    assert!(
        hits.is_empty(),
        "SAE atom construction is core orchestration and must remain in gam-sae:\n{}",
        hits.join("\n")
    );
}

#[test]
fn sae_fisher_metric_construction_stays_in_gam_sae_2236() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let binding_fragments = [
        manifest.join("src/latent/latent_basis_and_sae_ffi.rs"),
        manifest.join("src/latent/latent_basis_and_sae_ffi_tail.rs"),
    ];
    let forbidden_orchestration = [
        "fn row_metric_from_fisher_provenance",
        "RowMetric::output_fisher(",
        "RowMetric::output_fisher_downstream(",
        "RowMetric::behavioral_fisher(",
        "let mut u_flat",
    ];

    let mut hits = Vec::new();
    for path in binding_fragments {
        let source = std::fs::read_to_string(&path)
            .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
        for pattern in forbidden_orchestration {
            if source.contains(pattern) {
                hits.push(format!("{} contains {pattern}", path.display()));
            }
        }
    }

    assert!(
        hits.is_empty(),
        "SAE Fisher validation, packing, and provenance are core orchestration and must remain in gam-sae:\n{}",
        hits.join("\n")
    );
}

/// The refusal this test reads is a `PyErr`, and formatting one is interpreter work:
/// `manifold_sae_resident_fisher_metric` refuses through `py_value_error`, so
/// `error.to_string()` below needs a live interpreter to render the exception.
///
/// This crate does NOT take pyo3's `auto-initialize` for that. The feature would start
/// one implicitly, but it refuses to build a wheel against an interpreter that embeds
/// statically — the manylinux free-threaded cp314t — which is why `test_support` exists
/// and says so at `lib.rs`. A test that needs the interpreter attaches to it explicitly;
/// it does not acquire the feature flag on that test's behalf.
///
/// Without the attach this failed at `4057627f4b` inside pyo3 itself, at
/// `pyo3-0.29.0/src/interpreter_lifecycle.rs:134`, not at any assertion in this file:
///
/// ```text
/// assertion `left != right` failed: The Python interpreter is not initialized and the
/// `auto-initialize` feature is not enabled. | Consider calling `Python::initialize()`
/// before attempting to use Python APIs. | left: 0 | right: 0
/// ```
///
/// That `left != right` is pyo3's own lifecycle check on the initialization count, which
/// every Python API entry passes through — reading it as this test's `assert!` is the
/// first wrong turn available, and the second is the feature flag above.
#[test]
fn manifold_sae_structured_metric_without_behavior_shard_is_loadable() {
    crate::test_support::attach(|_| {
        let mut payload = crate::manifold::manifold_sae_payload::ManifoldSaePayload::from_json(
            include_str!("../../../../tests/fixtures/manifold_sae/golden_full.json"),
        )
        .expect("golden ManifoldSAE payload");
        payload.fisher_factors = None;
        payload.fisher_provenance = None;
        payload.fisher_mass_residual = None;
        payload.fisher_factor_kind = None;
        payload.metric_provenance = "WhitenedStructured".to_string();

        assert!(
            manifold_sae_resident_fisher_metric(&payload)
                .expect("structured fit without a behavioral shard is valid")
                .is_none(),
            "WhitenedStructured fit provenance must not fabricate a resident behavioral metric"
        );

        payload.metric_provenance = "OutputFisher".to_string();
        let error = manifold_sae_resident_fisher_metric(&payload)
            .err()
            .expect("behavioral provenance without retained factors must be rejected");
        let rendered = error.to_string();
        assert!(
            rendered.contains("requires retained fisher_factors"),
            "the refusal must name what it wants retained: {rendered}"
        );
    });
}

#[test]
fn sae_fit_seed_construction_stays_in_gam_sae_2236() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest.join("src/latent/latent_basis_and_sae_ffi.rs");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let fit_inner = source
        .split_once("fn sae_manifold_fit_inner")
        .map(|(_, body)| body)
        .expect("sae_manifold_fit_inner source");
    let forbidden_orchestration = [
        "term_from_padded_blocks_with_mode(",
        "build_sae_basis_evaluators(",
        "seed_reconstruction_dispersion(",
        "SaeManifoldRho::new(",
        "base_term.set_fit_config(",
    ];
    let hits = forbidden_orchestration
        .into_iter()
        .filter(|pattern| fit_inner.contains(pattern))
        .collect::<Vec<_>>();

    assert!(
        fit_inner.contains("build_sae_fit_seed(SaeFitSeedRequest"),
        "sae_manifold_fit_inner must delegate seed construction to the typed gam-sae entry"
    );
    assert!(
        !source.contains("sae_promotion_align_min")
            && !source.contains("beta_quantile")
            && !source.contains("align_min_from_rank"),
        "residual-promotion policy must be derived inside the typed gam-sae fit entry"
    );
    assert!(
        hits.is_empty(),
        "SAE seed construction/config/rho policy must remain in gam-sae; binding contains: {}",
        hits.join(", ")
    );
}

#[test]
fn sae_fit_report_fields_are_marshaled_without_recomputation_2236() {
    let manifest = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
    let path = manifest.join("src/latent/latent_basis_and_sae_ffi.rs");
    let source = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("read {}: {err}", path.display()));
    let fit_inner = source
        .split_once("fn sae_manifold_fit_inner")
        .map(|(_, body)| body)
        .expect("sae_manifold_fit_inner source");

    assert!(!fit_inner.contains("let active_mask: Vec<bool>"));
    assert!(!fit_inner.contains("let mut rss = 0.0_f64"));
    assert!(!fit_inner.contains("let mut tss = 0.0_f64"));
    assert!(fit_inner.contains("atom_active_mask\", active_mask"));
    assert!(fit_inner.contains("reconstruction_r2\", reconstruction_r2"));
}
