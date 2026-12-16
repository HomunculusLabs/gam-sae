//! Integration test for SAE-manifold torus atom topologies.
//!
//! Regression cover for GitHub issue #172: toroidal `atom_topology` used to fall
//! through to the Duchon collocation validator and panic. The Rust dispatch now
//! routes it to `TorusHarmonicEvaluator` (tensor-product periodic harmonic basis
//! of size `(2H+1)^d`). This test drives it through the public
//! `SaeManifoldTerm::run_joint_fit_arrow_schur` Newton loop on synthetic data
//! drawn from T² and asserts the in-sample reconstruction R² clears the 0.5
//! floor specified by the issue repro plans.
//!
//! The sphere half lived here until `b4150e873` (`feat(#2602)!: delete the
//! (lat, lon) sphere chart, no legacy path`) removed `SphereChartEvaluator`.
//! Its replacement is the ambient-sphere basis, pinned against the chart, the
//! poles and SO(3) by the tests `71d7a391e` added in `gam-sae/src/basis.rs` —
//! so the coverage moved rather than being dropped. Porting this file's sphere
//! case was not a rename: `AmbientSphereHarmonicEvaluator::new(degree)` is
//! `latent_dim = 3`, against the chart's 2.
//!
//! No `let _`, no `#[allow]`, no `#[ignore]`, no env vars, no `unwrap_or`
//! masks.

use std::f64::consts::PI;
use std::sync::Arc;

use ndarray::{Array1, Array2};

use gam_sae::manifold::{AssignmentMode, PeriodicHarmonicEvaluator, SaeAssignment, SaeAtomBasisKind, SaeBasisEvaluator, SaeManifoldAtom, SaeManifoldRho, SaeManifoldTerm, TorusHarmonicEvaluator};
use gam_sae::latent_manifold::LatentManifold;

/// Newton loop driver shared by both topology tests. Mirrors the inner loop
/// `sae_manifold_fit` uses on the Rust side; returns the final fitted matrix
/// once the loss stabilises (or `max_outer` iterations elapse).
fn fit_single_atom(
    z: &Array2<f64>,
    atom: SaeManifoldAtom,
    true_coords: Array2<f64>,
    latent: LatentManifold,
    max_outer: usize,
) -> Array2<f64> {
    let n = z.nrows();
    // The ARD block is per-AXIS: `validated_ard_precisions` accepts 0 axes
    // (ARD disabled) or exactly the coordinate's latent dimension, nothing in
    // between. Pinning 1 here refused every atom whose chart is not
    // one-dimensional (the torus chart is 2-D), so read the width off the
    // coordinates the caller actually supplied.
    let ard_axes = true_coords.ncols();
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::<f64>::zeros((n, 1)),
        vec![true_coords],
        vec![latent],
        AssignmentMode::softmax(0.5),
    )
    .expect("assignment construction");
    let mut term = SaeManifoldTerm::new(vec![atom], assignment).expect("term construction");
    let mut rho = SaeManifoldRho::new(0.0, -4.0, vec![Array1::<f64>::zeros(ard_axes)]);
    // #2822 — the data least-squares decoder at the supplied chart; an entry refuses a zero decoder.
    term.refit_decoder_least_squares_at_current_state(z.view(), Some(&rho))
        .expect("the planted signal spans a nonzero least-squares decoder");
    let ridge = 1.0e-6;
    for _ in 0..max_outer {
        let loss = term
            .run_joint_fit_arrow_schur(z.view(), &mut rho, None, 1, 1.0, ridge, ridge)
            .expect("Newton step");
        if !loss.total().is_finite() {
            break;
        }
    }
    term.fitted()
}

fn reconstruction_r2(z: &Array2<f64>, fitted: &Array2<f64>) -> f64 {
    let mut sse = 0.0_f64;
    let mut sst = 0.0_f64;
    for ((row, col), v) in z.indexed_iter() {
        sst += v * v;
        let r = fitted[[row, col]] - v;
        sse += r * r;
    }
    1.0 - sse / sst.max(1.0e-12)
}

/// Issue #172: `atom_topology='torus'` must route to the product-of-circles
/// harmonic basis (no fallthrough to Duchon). Synthesise n=300 points with
/// two phase coordinates on T² and fit a single torus atom.
#[test]
fn torus_topology_recovers_synthetic_signal() {
    let n = 300usize;
    let p = 4usize;
    let d = 2usize;
    let h = 3usize;
    let evaluator = TorusHarmonicEvaluator::new(d, h).expect("torus evaluator");
    let m = evaluator.basis_size();
    assert_eq!(m, (2 * h + 1).pow(d as u32));

    let mut true_coords = Array2::<f64>::zeros((n, d));
    let mut z = Array2::<f64>::zeros((n, p));
    for i in 0..n {
        let t1 = ((i as f64) * 0.137).rem_euclid(1.0);
        let t2 = ((i as f64) * 0.241 + 0.13).rem_euclid(1.0);
        true_coords[[i, 0]] = t1;
        true_coords[[i, 1]] = t2;
        let a1 = 2.0 * PI * t1;
        let a2 = 2.0 * PI * t2;
        z[[i, 0]] = a1.sin() + 0.3 * a2.cos();
        z[[i, 1]] = a1.cos() + 0.2 * (a1 + a2).sin();
        z[[i, 2]] = a2.sin();
        z[[i, 3]] = 0.5 * (a1 - a2).cos();
    }
    let (phi0, jet0) = evaluator
        .evaluate(true_coords.view())
        .expect("torus evaluation");
    let mut penalty = Array2::<f64>::eye(m);
    penalty *= 1.0e-4;
    let atom = SaeManifoldAtom::new_with_provided_function_gram(
        "torus_atom",
        SaeAtomBasisKind::Torus,
        d,
        phi0,
        jet0,
        Array2::<f64>::zeros((m, p)),
        penalty,
    )
    .expect("torus atom")
    .with_basis_evaluator(Arc::new(
        TorusHarmonicEvaluator::new(d, h).expect("torus evaluator clone"),
    ) as Arc<dyn SaeBasisEvaluator>);

    let latent = LatentManifold::Product(vec![
        LatentManifold::Circle { period: 1.0 },
        LatentManifold::Circle { period: 1.0 },
    ]);
    let fitted = fit_single_atom(&z, atom, true_coords, latent, 12);
    let r2 = reconstruction_r2(&z, &fitted);
    assert!(
        r2 >= 0.5,
        "torus SAE reconstruction R² too low: {r2:.4} (n={n}, p={p})"
    );
}

/// Issue #174: K=2 independent 1-D periodic atoms must recover a torus
/// signal whose phases live in `[0, 1)`. Before the fix,
/// `LatentManifold::Circle` wrapped modulo `2π` (radians) while
/// `PeriodicHarmonicEvaluator` interprets the latent as a fraction of one
/// period (basis `cos(2π·h·t)`), so Newton updates landed at the wrong
/// principal interval and the optimiser stalled near R² ≈ 0. The fix
/// collapses the variant to `Circle { period: f64 }` and
/// `SaeAtomBasisKind::Periodic` constructs it with `period = 1.0` so the
/// manifold wrap matches the basis convention.
#[test]
fn k2_periodic_atoms_recover_torus_signal() {
    let n = 600usize;
    let p = 8usize;
    let k = 2usize;
    let m = 11usize;

    let mut z = Array2::<f64>::zeros((n, p));
    let mut true_coords_per_atom: Vec<Array2<f64>> = Vec::with_capacity(k);
    for _ in 0..k {
        true_coords_per_atom.push(Array2::<f64>::zeros((n, 1)));
    }
    for i in 0..n {
        let t1 = ((i as f64) * 0.137).rem_euclid(1.0);
        let t2 = ((i as f64) * 0.241 + 0.13).rem_euclid(1.0);
        true_coords_per_atom[0][[i, 0]] = t1;
        true_coords_per_atom[1][[i, 0]] = t2;
        let a1 = std::f64::consts::TAU * t1;
        let a2 = std::f64::consts::TAU * t2;
        let raw = [a1.cos(), a1.sin(), a2.cos(), a2.sin()];
        for j in 0..p {
            let mut acc = 0.0;
            for (r_idx, r_val) in raw.iter().enumerate() {
                acc += r_val * (1.0 / (1.0 + ((j + r_idx) % 7) as f64));
            }
            z[[i, j]] = acc;
        }
    }

    let evaluator = PeriodicHarmonicEvaluator::new(m).expect("periodic evaluator");
    let mut atoms: Vec<SaeManifoldAtom> = Vec::with_capacity(k);
    let mut coords_init: Vec<Array2<f64>> = Vec::with_capacity(k);
    for ai in 0..k {
        let mut init = Array2::<f64>::zeros((n, 1));
        for i in 0..n {
            init[[i, 0]] =
                (true_coords_per_atom[ai][[i, 0]] + 0.27 * (ai as f64 + 1.0)).rem_euclid(1.0);
        }
        let (phi0, jet0) = evaluator
            .evaluate(init.view())
            .expect("periodic atom evaluation");
        let mut penalty = Array2::<f64>::eye(m);
        penalty *= 1.0e-4;
        let atom = SaeManifoldAtom::new_with_provided_function_gram(
            &format!("periodic_atom_{ai}"),
            SaeAtomBasisKind::Periodic,
            1,
            phi0,
            jet0,
            Array2::<f64>::zeros((m, p)),
            penalty,
        )
        .expect("periodic atom")
        .with_basis_evaluator(Arc::new(
            PeriodicHarmonicEvaluator::new(m).expect("periodic evaluator clone"),
        ) as Arc<dyn SaeBasisEvaluator>);
        atoms.push(atom);
        coords_init.push(init);
    }

    let manifolds: Vec<LatentManifold> = (0..k)
        .map(|_| LatentManifold::Circle { period: 1.0 })
        .collect();
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::<f64>::zeros((n, k)),
        coords_init,
        manifolds,
        AssignmentMode::softmax(0.5),
    )
    .expect("assignment construction");
    let mut term = SaeManifoldTerm::new(atoms, assignment).expect("term construction");
    let mut rho = SaeManifoldRho::new(0.0, -4.0, vec![Array1::<f64>::zeros(1); k]);
    // #2822 — the data least-squares decoders at the initial charts; an entry refuses a zero decoder.
    term.refit_decoder_least_squares_at_current_state(z.view(), Some(&rho))
        .expect("the planted torus signal spans nonzero least-squares decoders");
    let ridge = 1.0e-6;
    let mut prev = f64::INFINITY;
    for _ in 0..40 {
        let loss = term
            .run_joint_fit_arrow_schur(z.view(), &mut rho, None, 1, 1.0, ridge, ridge)
            .expect("Newton step");
        let total = loss.total();
        if !total.is_finite() {
            break;
        }
        if (prev - total).abs() < 1.0e-6 * prev.abs().max(1.0e-12) {
            break;
        }
        prev = total;
    }

    let fitted = term.fitted();
    let r2 = reconstruction_r2(&z, &fitted);
    assert!(
        r2 >= 0.5,
        "issue #174: K=2 periodic-torus R² too low: {r2:.4} (n={n}, p={p}, k={k})"
    );
}
