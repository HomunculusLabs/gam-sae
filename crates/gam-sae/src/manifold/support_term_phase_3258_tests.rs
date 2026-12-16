//! #3258 — the support term on the noisy ring, where a weak periodic ARD prior is the only
//! thing that selects an atom's phase: the `pair_chart_fit_is_certified_reml_on_a_noisy_ring`
//! cloud (256 rows, 8 periodic atoms, top 2, seed `0xC0FFEE00D15EA5E5`).

use super::super::*;
use super::*;
use std::f64::consts::TAU;

/// The noisy-ring support term at its seed, and the centered target.
fn noisy_ring_seed_3258() -> (SaeSupportSparseTerm, Array2<f64>) {
    let n = 256usize;
    let mut cloud = Array2::<f64>::zeros((n, 2));
    let mut z = 0x9E37_79B9_7F4A_7C15u64;
    let mut noise = move || {
        z ^= z >> 12;
        z ^= z << 25;
        z ^= z >> 27;
        (z.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for i in 0..n {
        let theta = TAU * (i as f64) / (n as f64);
        cloud[[i, 0]] = theta.cos() + 0.04 * noise();
        cloud[[i, 1]] = theta.sin() + 0.04 * noise();
    }
    let mean = cloud.mean_axis(ndarray::Axis(0)).expect("rows");
    let target = Array2::from_shape_fn((n, 2), |(row, column)| cloud[[row, column]] - mean[column]);
    let basis = vec!["periodic".to_string(); 8];
    let dims = vec![1usize; 8];
    let random_state = 0xC0FF_EE00_D15E_A5E5u64;
    let d_max = sae_support_effective_atom_dims(&basis, &dims)
        .expect("effective dims")
        .into_iter()
        .max()
        .unwrap_or(1);
    let admission = crate::front_door::admit_topk_manifold(n, 2, 8, d_max, 2).expect("admission");
    let seed = build_sae_support_seed(SaeSupportSeedRequest {
        target: target.view(),
        atom_basis: &basis,
        atom_dim: &dims,
        support_k: 2,
        random_state,
        admission,
    })
    .expect("seed");
    let retained = seed.retained_atom_indices;
    let term = build_sae_support_term_seed(SaeSupportTermSeedRequest {
        assignment: seed.assignment,
        atom_basis: retained.iter().map(|&atom| basis[atom].clone()).collect(),
        atom_dim: retained.iter().map(|&atom| dims[atom]).collect(),
        output_dim: 2,
        random_state,
    })
    .expect("term seed")
    .term;
    (term, target)
}

/// The noisy ring at one smoothing strength and one prior precision: the fixed point must
/// return, with its exact Newton displacement within tolerance. A weak prior barely selects
/// an atom's phase, so the exact Hessian is nearly singular along it.
fn noisy_ring_returns_3258(log_lambda: f64, alpha: f64) {
    let (mut term, target) = noisy_ring_seed_3258();
    let lambda = vec![log_lambda.exp(); term.k_atoms()];
    let ard = vec![vec![alpha]; term.k_atoms()];
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0)
        .unwrap_or_else(|error| panic!("log λ = {log_lambda}, α = {alpha:e}: {error}"));
    let parameter_scale = term.parameter_iterate_scale().expect("parameter scale");
    assert!(
        report.newton_displacement.certifies(parameter_scale, tolerance),
        "log λ = {log_lambda}, α = {alpha:e}: displacement {:.3e}",
        report.newton_displacement.max_abs(),
    );
}

#[test]
fn noisy_ring_returns_under_a_strong_prior_3258() {
    noisy_ring_returns_3258(0.0, 1.0);
}

#[test]
fn noisy_ring_returns_under_a_weak_prior_3258() {
    noisy_ring_returns_3258(2.0, 1.0e-3);
}

#[test]
fn noisy_ring_returns_under_a_weaker_prior_3258() {
    noisy_ring_returns_3258(4.0, 1.0e-4);
}
