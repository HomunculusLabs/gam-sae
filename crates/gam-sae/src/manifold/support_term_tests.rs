//! Unit tests of the support-sparse term, moved out of `support_term.rs` unchanged (#780
//! line-count gate). The module is still `support_term::tests`.
#![cfg(test)]

use super::exact_arrow::{ExactHessian, least_shift};
use super::*;
use crate::assignment_state::SaeAssignmentAtomSpec;
use ndarray::array;

/// Three atoms of two bases over two channels, with every atom shared by two
/// rows so the scatter has a real accumulation order to preserve.
fn beta_operator_fixture() -> SupportBetaOperator {
    let width = 2usize;
    let basis_sizes = vec![2usize, 2, 2];
    let beta_offsets = vec![0usize, 4, 8];
    // Deliberately not round: partial sums of these are not exactly
    // representable, so a reassociated sum would differ in the low bits.
    let phi = |a: f64, b: f64| ndarray::Array1::from(vec![a, b]);
    let mk = |offset: usize, a: f64, b: f64| SupportBasisBlock {
        beta_offset: offset,
        phi: phi(a, b),
    };
    let third = 1.0_f64 / 3.0;
    let root = 2.0_f64.sqrt() / 7.0;
    let rows = vec![
        SupportLinearizedRow {
            blocks: vec![mk(0, third, root), mk(4, -root, third * 0.5)],
            jacobian: ndarray::Array2::zeros((1, 1)),
        },
        SupportLinearizedRow {
            blocks: vec![mk(4, third * 1.7, -root), mk(8, root * 3.1, third)],
            jacobian: ndarray::Array2::zeros((1, 1)),
        },
        SupportLinearizedRow {
            blocks: vec![mk(0, -third * 0.9, root * 2.3), mk(8, third, -root)],
            jacobian: ndarray::Array2::zeros((1, 1)),
        },
    ];
    let mut atom_blocks: Vec<Vec<(u32, u32)>> = vec![Vec::new(); 3];
    for (row_index, row) in rows.iter().enumerate() {
        for (block_index, block) in row.blocks.iter().enumerate() {
            let atom = beta_offsets
                .iter()
                .position(|&o| o == block.beta_offset)
                .expect("offset belongs to an atom");
            atom_blocks[atom].push((row_index as u32, block_index as u32));
        }
    }
    let penalties = vec![
        array![[2.0, -0.5], [-0.5, 1.25]],
        array![[1.0, third], [third, 3.0]],
        array![[0.75, 0.0], [0.0, 0.5]],
    ];
    SupportBetaOperator {
        rows,
        atom_blocks,
        beta_offsets,
        basis_sizes,
        penalties,
        lambda_smooth: vec![0.7, 1.9, third],
        output_dim: width,
        beta_dim: 12,
    }
}

/// The serial sweep `apply` replaced, kept here as the reference the fan-out
/// has to reproduce exactly.
fn beta_operator_apply_serially(
    op: &SupportBetaOperator,
    vector: ndarray::ArrayView1<'_, f64>,
    out: &mut Array1<f64>,
) {
    out.fill(0.0);
    let mut output = vec![0.0; op.output_dim];
    for row in &op.rows {
        output.fill(0.0);
        for block in &row.blocks {
            for basis in 0..block.phi.len() {
                let base = block.beta_offset + basis * op.output_dim;
                for channel in 0..op.output_dim {
                    output[channel] += block.phi[basis] * vector[base + channel];
                }
            }
        }
        for block in &row.blocks {
            for basis in 0..block.phi.len() {
                let base = block.beta_offset + basis * op.output_dim;
                for channel in 0..op.output_dim {
                    out[base + channel] += block.phi[basis] * output[channel];
                }
            }
        }
    }
    for atom in 0..op.penalties.len() {
        let lambda = op.lambda_smooth[atom];
        let m = op.basis_sizes[atom];
        let offset = op.beta_offsets[atom];
        for left in 0..m {
            for right in 0..m {
                let weight = lambda * op.penalties[atom][[left, right]];
                for channel in 0..op.output_dim {
                    out[offset + left * op.output_dim + channel] +=
                        weight * vector[offset + right * op.output_dim + channel];
                }
            }
        }
    }
}

#[test]
fn beta_operator_fan_out_is_bit_identical_to_the_serial_sweep() {
    let op = beta_operator_fixture();
    let vector = Array1::from(
        (0..12)
            .map(|i| ((i as f64) * 0.37).sin() + (i as f64) / 7.0)
            .collect::<Vec<f64>>(),
    );

    let mut expected = Array1::<f64>::zeros(12);
    beta_operator_apply_serially(&op, vector.view(), &mut expected);
    let mut actual = Array1::<f64>::zeros(12);
    op.apply(vector.view(), &mut actual);

    for index in 0..12 {
        // EXACT: reassociating the sum would move the low bits, and moving
        // them is precisely what this test exists to forbid.
        assert_eq!(
            actual[index].to_bits(),
            expected[index].to_bits(),
            "entry {index}: fan-out {} is not bit-identical to serial {}",
            actual[index],
            expected[index]
        );
    }
    // Guard against a fixture that made the assertion trivial.
    assert!(
        expected.iter().any(|v| v.abs() > 1e-6),
        "fixture produced an all-zero reference, so the comparison proves nothing"
    );
}

#[test]
fn beta_operator_fan_out_is_stable_across_repeated_application() {
    // rayon may split the work differently between calls; the result must
    // not depend on how it happened to schedule.
    let op = beta_operator_fixture();
    let vector = Array1::from((0..12).map(|i| 1.0 / (i as f64 + 1.3)).collect::<Vec<f64>>());
    let mut first = Array1::<f64>::zeros(12);
    op.apply(vector.view(), &mut first);
    for _ in 0..8 {
        let mut again = Array1::<f64>::zeros(12);
        op.apply(vector.view(), &mut again);
        for index in 0..12 {
            assert_eq!(again[index].to_bits(), first[index].to_bits());
        }
    }
}

#[test]
fn beta_operator_blocks_diagonal_and_dense_match_column_probes() {
    // #2576: the block-Jacobi build reads these instead of probing `apply`, so
    // they must equal the probed columns. They add the same terms in the same
    // order, so the comparison is exact.
    use gam_solve::arrow_schur::{BetaBlockId, BetaPenaltyOp};
    let op = beta_operator_fixture();
    let k = op.beta_dim;
    let mut probed = Array2::<f64>::zeros((k, k));
    for column in 0..k {
        let mut unit = Array1::<f64>::zeros(k);
        unit[column] = 1.0;
        let mut applied = Array1::<f64>::zeros(k);
        op.apply(unit.view(), &mut applied);
        probed.column_mut(column).assign(&applied);
    }
    let mut diagonal = vec![0.0_f64; k];
    op.diagonal(&mut diagonal);
    for index in 0..k {
        assert_eq!(diagonal[index], probed[[index, index]], "diagonal entry {index}");
    }
    // Each atom's own range, then one range that spans atoms 0, 1 and 2.
    let ranges = vec![0..4, 4..8, 8..12, 2..10];
    for id in 0..ranges.len() {
        let range = ranges[id].clone();
        let width = range.end - range.start;
        let mut block = Array2::<f64>::zeros((width, width));
        op.block(BetaBlockId(id), &ranges, &mut block);
        for bi in 0..width {
            for bj in 0..width {
                assert_eq!(
                    block[[bi, bj]],
                    probed[[range.start + bi, range.start + bj]],
                    "range {range:?} entry ({bi}, {bj})"
                );
            }
        }
    }
    let dense = op.to_dense();
    for i in 0..k {
        for j in 0..k {
            assert_eq!(dense[[i, j]], probed[[i, j]], "dense entry ({i}, {j})");
        }
    }
    // The spanning range has to hold a cross-atom coupling, or it checks
    // nothing the per-atom ranges do not.
    assert!(
        (2..4).any(|i| (4..10).any(|j| probed[[i, j]] != 0.0)),
        "fixture has no cross-atom coupling inside the spanning range"
    );
}

/// `S` is rank 2 with null direction `e3`; `G` is full rank.
fn penalized_solve_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let penalty = array![[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let gram = array![[3.0, 1.0, 0.5], [1.0, 4.0, 0.25], [0.5, 0.25, 2.0]];
    let rhs = array![[1.0], [2.0], [3.0]];
    (gram, penalty, rhs)
}

#[test]
fn penalized_solve_survives_the_smoothing_fellner_schall_actually_produces() {
    let (gram, penalty, rhs) = penalized_solve_fixture();
    // The magnitude Fellner-Schall reaches when an atom's roughness goes to
    // zero -- the ladder picking the linear rung, not a divergence.
    let lambda = 2.2e16;

    // The old route: assemble `G + lambda*S` and solve it. This must FAIL,
    // or the fix below is answering a question nobody asked.
    let mut assembled = &penalty * lambda;
    assembled += &gram;
    let assembled_result = SaeSupportSparseTerm::solve_psd_minimum_norm(
        &assembled,
        &rhs,
        "assembled",
    );
    assert!(
        assembled_result.is_err(),
        "assembling G + lambda*S was expected to lose null(S) to its own rank floor, \
         but it returned {assembled_result:?}"
    );

    let solved = SaeSupportSparseTerm::solve_penalized_normal_equations(
        &gram, &penalty, lambda, &rhs, "penalized",
    )
    .expect("the lambda-free scaling must solve what the assembled matrix could not");

    // Exact limit, by hand: the penalty annihilates everything outside
    // null(S) = span(e3), so beta = e3 * (rhs_3 / G_33) = e3 * 3/2.
    assert!(solved[[0, 0]].abs() < 1e-9, "range(S) must be driven to zero, got {}", solved[[0, 0]]);
    assert!(solved[[1, 0]].abs() < 1e-9, "range(S) must be driven to zero, got {}", solved[[1, 0]]);
    assert!(
        (solved[[2, 0]] - 1.5).abs() < 1e-9,
        "null(S) must keep its unpenalised least squares value 1.5, got {}",
        solved[[2, 0]]
    );
}

#[test]
fn penalized_solve_agrees_with_the_assembled_matrix_where_that_is_conditioned() {
    let (gram, penalty, rhs) = penalized_solve_fixture();
    // Stability at 1e16 is worthless if it moved the answer at lambdas that
    // were never in trouble.
    for lambda in [0.0, 1e-3, 1.0, 25.0, 1e4] {
        let mut assembled = &penalty * lambda;
        assembled += &gram;
        let reference =
            SaeSupportSparseTerm::solve_psd_minimum_norm(&assembled, &rhs, "reference")
                .expect("well-conditioned assembled solve");
        let solved = SaeSupportSparseTerm::solve_penalized_normal_equations(
            &gram, &penalty, lambda, &rhs, "penalized",
        )
        .expect("well-conditioned scaled solve");
        for index in 0..3 {
            let gap = (solved[[index, 0]] - reference[[index, 0]]).abs();
            assert!(
                gap < 1e-9 * reference[[index, 0]].abs().max(1.0),
                "lambda={lambda} entry {index}: scaled {} vs assembled {}",
                solved[[index, 0]],
                reference[[index, 0]]
            );
        }
    }
}
use std::sync::Arc;

fn atom(
    name: &str,
    kind: SaeAtomBasisKind,
    d: usize,
    evaluator: Arc<dyn SaeBasisSecondJet>,
    coords: &[f64],
    decoder: Array2<f64>,
) -> SaeManifoldAtom {
    let coord = Array2::from_shape_vec((1, d), coords.to_vec()).expect("coords");
    let (phi, jet) = evaluator.evaluate(coord.view()).expect("evaluate");
    let m = phi.ncols();
    SaeManifoldAtom::new_with_provided_function_gram(
        name,
        kind,
        d,
        phi,
        jet,
        decoder,
        Array2::eye(m),
    )
    .expect("atom")
    .with_basis_second_jet(evaluator)
}

/// A steep line whose two outputs pull the coordinate in opposite directions. What is left of
/// the gradient, about `1e8 · 1e-15`, is above the tolerance but below the rounding of the two
/// terms it is the difference of, so no step can be shown to help. Such a row is as solved as it
/// can be. It must not turn into an error, which would take every other row of the call with it.
#[test]
fn frozen_decoder_solve_keeps_a_row_no_step_can_improve_2469() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let atoms = vec![atom(
        "steep-line",
        SaeAtomBasisKind::Linear,
        1,
        evaluator,
        &[0.0],
        array![[0.0, 0.0], [1.0e8, 1.0e8]],
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        1,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]],
        vec![vec![0.0]],
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = array![[1.0_f64, -1.0 + 1.0e-15]];
    let tolerance = term.fixed_point_tolerance();
    let gradient = 1.0e8 * (target[[0, 0]] + target[[0, 1]]);
    assert!(gradient > 2.0 * tolerance, "the row must miss the tolerance; gradient {gradient:.3e}");
    let sweeps = term
        .solve_coordinates(target.view(), &[vec![0.0]], tolerance, 1.0)
        .expect("a row at the limit of its rounding is solved");
    assert_eq!(sweeps, 1);
    assert_eq!(term.assignment.coords_row(0), [0.0]);
}

/// #2469 (SPEC rule 23): the frozen-decoder solve has no sweep budget. One row on a
/// linear chart, decode `f(t) = t`, starts at `t = 0` against target `4`, and a trust
/// radius of `1e-2` moves it at most `1e-2` per sweep. It cannot come near the
/// minimizer before sweep 400, so it must certify well past the 256 sweeps the engine
/// budget used to allow.
#[test]
fn frozen_decoder_solve_certifies_a_slow_row_past_256_sweeps_2469() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let atoms = vec![atom(
        "slow-line",
        SaeAtomBasisKind::Linear,
        1,
        evaluator,
        &[0.0],
        array![[0.0], [1.0]],
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        1,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]],
        vec![vec![0.0]],
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = array![[4.0_f64]];
    let ard = vec![vec![1.0e-6_f64]];
    let tolerance = term.fixed_point_tolerance();
    let sweeps = term
        .solve_coordinates(target.view(), &ard, tolerance, 1.0e-2)
        .expect("a slow row is solved");
    assert!(
        sweeps > 256,
        "a row limited to 1e-2 per sweep needs over 400 sweeps to reach t near 4; \
         stopped after {sweeps}"
    );
}

/// #2634 second-order gate: a periodic chart can be first-order attracted
/// to a blockwise fixed point whose exact joint curvature is negative.  The
/// generalized mode has arbitrary sign, so the escape must test both signs,
/// choose an actual objective decrease, and leave the ordinary fixed-point
/// solver in a certifiable minimum basin.
#[test]
fn exact_generalized_mode_escapes_a_periodic_saddle_2634() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    // At t=1/2 the von-Mises prior has curvature -1.  A small sine decoder
    // contributes only (0.1*2pi)^2 through Gauss--Newton, so the exact
    // coordinate curvature remains resolved negative while the majorizer
    // pencil is strictly positive and therefore classifiable.
    let atoms = vec![atom(
        "periodic-saddle",
        SaeAtomBasisKind::Periodic,
        1,
        evaluator,
        &[0.5],
        array![[0.0], [0.1], [0.0]],
    )];
    let specs = vec![SaeAssignmentAtomSpec {
        latent_dim: 1,
        manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
        retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
    }];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        1,
        1,
        1,
        specs,
        vec![vec![0]],
        vec![vec![0.5]],
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = array![[0.0_f64]];
    let lambda = vec![1.0_f64];
    let ard = vec![vec![1.0_f64]];
    let falling = term
        .with_exact_hessian(target.view(), &lambda, &ard, |hessian| hessian.falling())
        .expect("curvature")
        .expect("the planted saddle curves down");
    assert!(falling.curvature < -0.1, "{:.3e}", falling.curvature);
    let before = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("saddle objective");
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, 1.0e-8, 1.0)
        .expect("the solve leaves the saddle");
    assert!(report.objective < before);
    let coordinate = term.assignment.coords_row(0)[0];
    assert!(
        (coordinate - coordinate.round()).abs() <= 1.0e-6,
        "the prior's minimum is at zero, not {coordinate}"
    );
}

/// Ten circles in eight columns, five in the first four and five in the last four, each row on
/// one of either kind. The planes of one kind meet at 36° or more, and each circle starts its
/// turn elsewhere, so a point of one circle is often nearer to a tried point of another than to
/// one of its own. Every new row must still find its two circles and lie on them exactly, and
/// what it finds must not depend on the rows given with it.
#[test]
fn placed_rows_find_their_own_circles() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let (rows, circles) = (200_usize, 10_usize);
    let atoms = (0..circles)
        .map(|circle| {
            let (tilt, turn) = (
                std::f64::consts::PI * (circle % 5) as f64 / 5.0,
                std::f64::consts::TAU * circle as f64 / 15.0,
            );
            let first = 4 * (circle / 5);
            let mut decoder = Array2::<f64>::zeros((3, 8));
            for (basis, [along, across]) in
                [[turn.cos(), turn.sin()], [-turn.sin(), turn.cos()]].into_iter().enumerate()
            {
                decoder[[basis + 1, first]] = along * tilt.cos();
                decoder[[basis + 1, first + 1]] = across * tilt.cos();
                decoder[[basis + 1, first + 2]] = along * tilt.sin();
                decoder[[basis + 1, first + 3]] = across * tilt.sin();
            }
            atom(
                "circle",
                SaeAtomBasisKind::Periodic,
                1,
                Arc::clone(&evaluator),
                &[0.0],
                decoder,
            )
        })
        .collect::<Vec<_>>();
    let specs = vec![
        SaeAssignmentAtomSpec {
            latent_dim: 1,
            manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        };
        circles
    ];
    let supports = (0..rows)
        .map(|row| vec![(row % 5) as u32, (5 + row / 5 % 5) as u32])
        .collect::<Vec<_>>();
    let turns = |shift: f64| {
        (0..rows)
            .map(|row| {
                let row = row as f64;
                vec![(0.618_034 * row + shift).fract(), (0.754_878 * row + shift).fract()]
            })
            .collect::<Vec<_>>()
    };
    let build = |shift: f64| {
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            rows,
            circles,
            2,
            specs.clone(),
            supports.clone(),
            turns(shift),
        )
        .expect("state");
        SaeSupportSparseTerm::new(atoms.clone(), state).expect("term")
    };
    let fitted = build(0.0);
    let target = build(0.03).reconstruct().expect("new rows");
    let prior = vec![vec![0.0]; circles];
    let place = |target: ArrayView2<'_, f64>| {
        fitted.place_rows(target, &prior, 1.0e4, 1.0).expect("placed rows")
    };
    let placed = place(target.view());
    for (row, support) in supports.iter().enumerate() {
        assert_eq!(placed.assignment.support_indices(row), support.as_slice(), "row {row}");
    }
    let left = placed.raw_residual(target.view()).expect("residual");
    let largest = left.iter().fold(0.0_f64, |largest, value| largest.max(value.abs()));
    assert!(largest < 1.0e-6, "a row is {largest:.3e} off its circles");

    let alone = place(target.slice(ndarray::s![7..8, ..]));
    assert_eq!(alone.assignment.support_indices(0), placed.assignment.support_indices(7));
    for (alone, together) in
        alone.assignment.coords_row(0).iter().zip(placed.assignment.coords_row(7))
    {
        assert!((alone - together).abs() < 1.0e-9, "{alone} alone, {together} together");
    }

    // The row leaves eight circles unused. Without them it keeps its fit.
    let (small, used) = alone.without_unused_atoms().expect("the used circles");
    assert_eq!(used, supports[7].iter().map(|&atom| atom as usize).collect::<Vec<_>>());
    assert_eq!(small.assignment.support_indices(0), [0, 1]);
    assert_eq!(
        small.reconstruct().expect("two circles"),
        alone.reconstruct().expect("ten circles")
    );
}

/// #2576 — a linear atom's affine gauge is profiled to the prior-selected
/// representative: the fit is unchanged, the penalized objective strictly
/// decreases, the routed coordinates are centered, and a second profile finds
/// nothing left to install.
#[test]
fn linear_affine_gauge_profile_lowers_the_prior_at_a_fixed_fit_2576() {
    let rows = 8usize;
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let probe = Array2::from_shape_vec((1, 1), vec![0.0]).expect("probe");
    let (phi, jet) = evaluator.evaluate(probe.view()).expect("evaluate");
    let atoms = vec![
        SaeManifoldAtom::new_with_provided_function_gram(
            "offset-line",
            SaeAtomBasisKind::Linear,
            1,
            phi,
            jet,
            array![[0.3, -0.2], [2.0, 0.5]],
            array![[0.0, 0.0], [0.0, 1.0]],
        )
        .expect("atom")
        .with_basis_second_jet(evaluator),
    ];
    let coordinates: Vec<Vec<f64>> = (0..rows)
        .map(|row| vec![5.0 + 3.0 * (row as f64 - 3.5) / 3.5])
        .collect();
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]; rows],
        coordinates,
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let before = term.reconstruct().expect("fitted");
    let target = before.mapv(|value| value + 1.0e-3);
    let lambda = vec![0.5];
    let ard = vec![vec![1.0]];
    let objective_before = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("objective");

    assert_eq!(
        term.profile_linear_affine_gauges(&lambda, &ard)
            .expect("profile"),
        1,
        "an offset, unscaled linear atom must be profiled"
    );
    let after = term.reconstruct().expect("fitted");
    let scale = before.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
    assert!(
        before
            .iter()
            .zip(after.iter())
            .all(|(left, right)| (left - right).abs() <= 1.0e-10 * scale),
        "the affine gauge must leave the reconstruction unchanged"
    );
    let objective_after = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("objective");
    assert!(
        objective_after < objective_before,
        "profiling must lower the penalized objective: {objective_before} -> {objective_after}"
    );
    let mean = (0..rows)
        .map(|row| term.assignment.coords_for_slot(row, 0)[0])
        .sum::<f64>()
        / rows as f64;
    assert!(mean.abs() <= 1.0e-12, "profiled coordinates must be centered, mean {mean}");
    assert_eq!(
        term.profile_linear_affine_gauges(&lambda, &ard)
            .expect("profile"),
        0,
        "a profiled atom is already at its prior-selected representative"
    );
}

/// #2576 — the degree-2 patch counterpart: profiling an offset, unscaled patch
/// atom leaves the fit unchanged and strictly lowers the penalized objective,
/// and a further profile never raises it.
#[test]
fn euclidean_patch_affine_gauge_profile_lowers_the_prior_at_a_fixed_fit_2576() {
    let rows = 8usize;
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch"));
    let probe = Array2::from_shape_vec((1, 1), vec![0.0]).expect("probe");
    let (phi, jet) = evaluator.evaluate(probe.view()).expect("evaluate");
    // The flat Dirichlet Gram over reference rows [-1, 0, 1]: the sum of
    // `∇φ(r)∇φ(r)ᵀ` with `∇φ = [0, 1, 2r]`, zero on the constant.
    let atoms = vec![
        SaeManifoldAtom::new_with_provided_function_gram(
            "offset-patch",
            SaeAtomBasisKind::EuclideanPatch,
            1,
            phi,
            jet,
            array![[0.3, -0.2], [2.0, 0.5], [0.4, 0.1]],
            array![[0.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 8.0]],
        )
        .expect("atom")
        .with_basis_second_jet(evaluator),
    ];
    let coordinates: Vec<Vec<f64>> = (0..rows)
        .map(|row| vec![2.5 + 1.5 * (row as f64 - 3.5) / 3.5])
        .collect();
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]; rows],
        coordinates,
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let before = term.reconstruct().expect("fitted");
    let target = before.mapv(|value| value + 1.0e-3);
    let lambda = vec![0.5];
    let ard = vec![vec![1.0]];
    let objective_before = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("objective");

    assert_eq!(
        term.profile_euclidean_patch_affine_gauges(&lambda, &ard)
            .expect("profile"),
        1,
        "an offset, unscaled patch atom must be profiled"
    );
    let after = term.reconstruct().expect("fitted");
    let scale = before.iter().fold(1.0_f64, |acc, value| acc.max(value.abs()));
    assert!(
        before
            .iter()
            .zip(after.iter())
            .all(|(left, right)| (left - right).abs() <= 1.0e-9 * scale),
        "the affine gauge must leave the reconstruction unchanged"
    );
    let objective_after = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("objective");
    assert!(
        objective_after < objective_before,
        "profiling must lower the penalized objective: {objective_before} -> {objective_after}"
    );
    term.profile_euclidean_patch_affine_gauges(&lambda, &ard)
        .expect("profile");
    let objective_again = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("objective");
    assert!(
        objective_again <= objective_after,
        "a further profile must not raise the objective: {objective_after} -> {objective_again}"
    );
}

/// #2933 F08 fixture: one degree-1 patch atom `f(t) = β₀ + β₁t` over eight rows
/// at `t₀ = ±1`, penalty `S = I`, ARD precision `α` and smoothing `λ = α`. The
/// fit is invariant along the scale orbit `(s·t₀, β₁*/s)`, so only the priors
/// curve it, `V(s) = ½αTs² + ½λβ₁*²s⁻²` with `T = Σt₀² = 8`, stationary at `s = 1`
/// when `β₁*² = αT/λ = T`. The target `y = (β₁* + α/β₁*)·t₀` leaves the residual
/// `r = α·t₀/β₁*`. That residual balances every coordinate's prior pull, and
/// because `Σt₀ = 0` and `Σt₀r = αT/β₁* = λβ₁*` it balances both decoder
/// gradients too. Neither affine profiler touches a degree-1 patch, so the orbit
/// is left to the solve.
fn scale_orbit_fixture_2933(
    alpha: f64,
    orbit_scale: f64,
) -> (SaeSupportSparseTerm, Array2<f64>, Vec<f64>, Vec<Vec<f64>>, f64) {
    let rows = 8usize;
    let base: Vec<f64> = (0..rows)
        .map(|row| if row % 2 == 0 { -1.0 } else { 1.0 })
        .collect();
    let slope = (rows as f64).sqrt();
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let atoms = vec![atom(
        "scale-orbit",
        SaeAtomBasisKind::EuclideanPatch,
        1,
        evaluator,
        &[0.0],
        array![[0.0], [slope / orbit_scale]],
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]; rows],
        base.iter().map(|&t| vec![orbit_scale * t]).collect(),
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target =
        Array2::from_shape_fn((rows, 1), |(row, _)| (slope + alpha / slope) * base[row]);
    (term, target, vec![alpha], vec![vec![alpha]], slope)
}

/// #2933 F08 — five percent along the scale orbit (`α = 1e-6`) the state is
/// `β₁* − β₁*/1.05 ≈ 0.135` from the optimum in the slope and `0.05` in every coordinate,
/// although the gradient is small, because the orbit hardly curves. The exact Newton
/// displacement recovers both distances to first order. At the stationary point itself it is
/// within tolerance.
#[test]
fn exact_newton_displacement_measures_the_distance_along_an_orbit_2933_f08() {
    let alpha = 1.0e-6;
    let orbit_scale = 1.05;
    let (term, target, lambda, ard, slope) = scale_orbit_fixture_2933(alpha, orbit_scale);
    let tolerance = term.fixed_point_tolerance();
    let displacement = term.newton_displacement(target.view(), &lambda, &ard);
    let largest =
        |values: &Array1<f64>| values.iter().fold(0.0_f64, |max, value| max.max(value.abs()));
    let slope_distance = slope - slope / orbit_scale;
    let coordinate_distance = orbit_scale - 1.0;
    for (found, planted) in [
        (largest(&displacement.decoder), slope_distance),
        (largest(&displacement.coordinates), coordinate_distance),
    ] {
        assert!(
            found >= 0.5 * planted && found <= 2.0 * planted,
            "displacement {found:.6e} must recover the distance {planted:.6e}"
        );
    }

    let (optimum, target, lambda, ard, _) = scale_orbit_fixture_2933(alpha, 1.0);
    let at_optimum = optimum.newton_displacement(target.view(), &lambda, &ard);
    let bound = tolerance * optimum.parameter_iterate_scale();
    assert!(
        at_optimum.max_abs() <= bound,
        "the stationary point must certify: {:.3e} against {bound:.3e}",
        at_optimum.max_abs(),
    );
}

/// #2933 F08 — `solve_fixed_point` returns only a state whose exact Newton
/// displacement is within tolerance, and that state is the optimum. Started five
/// percent along the scale orbit with `α = 1e-7`, alternating sweeps move along the
/// orbit by about `α/2` of its remaining distance per cycle, so they look settled
/// while the slope is still `0.135` from `β₁* = √8`. The analytic optimum, not
/// the solve's own number, is the oracle.
#[test]
fn fixed_point_certifies_the_orbit_optimum_not_its_crawl_2933_f08() {
    let alpha = 1.0e-7;
    let (mut term, target, lambda, ard, slope) = scale_orbit_fixture_2933(alpha, 1.05);
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0)
        .expect("the orbit optimum is certifiable");
    let parameter_scale = term.parameter_iterate_scale();
    assert!(
        report.newton_displacement.certifies(parameter_scale, tolerance),
        "returned displacement {:.3e} vs bound {:.3e}",
        report.newton_displacement.max_abs(),
        tolerance * parameter_scale,
    );
    let fitted_slope = term.atoms[0].decoder_coefficients()[[1, 0]];
    assert!(
        (fitted_slope - slope).abs() <= 1.0e-4 * slope,
        "certified slope {fitted_slope:.9e} must be the orbit optimum {slope:.9e}",
    );
    for row in 0..term.n_obs() {
        let expected = if row % 2 == 0 { -1.0 } else { 1.0 };
        let coordinate = term.assignment.coords_for_slot(row, 0)[0];
        assert!(
            (coordinate - expected).abs() <= 1.0e-4,
            "row {row}: certified coordinate {coordinate:.9e} must be the orbit optimum \
             {expected}",
        );
    }
}

/// `support_outer`'s two-row fixture: a periodic harmonic atom and a degree-1 plane
/// patch, one row each, `P = 1`, with a residual that does not vanish.
fn support_outer_fixture_2933() -> (SaeSupportSparseTerm, Array2<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let periodic_eval: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let patch_eval: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(2, 1).expect("patch"));
    let atoms = vec![
        atom(
            "circle",
            SaeAtomBasisKind::Periodic,
            1,
            periodic_eval,
            &[0.3],
            array![[0.2], [1.1], [-0.4]],
        ),
        atom(
            "plane",
            SaeAtomBasisKind::Linear,
            2,
            patch_eval,
            &[0.1, -0.2],
            array![[0.3], [2.0], [-1.0]],
        ),
    ];
    let specs = vec![
        SaeAssignmentAtomSpec {
            latent_dim: 1,
            manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        },
        SaeAssignmentAtomSpec::euclidean(2),
    ];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        2,
        2,
        1,
        specs,
        vec![vec![0], vec![1]],
        vec![vec![0.1], vec![3.0, 1.0]],
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    (
        term,
        array![[1.4], [4.3]],
        vec![0.35, 2.8],
        vec![vec![1.0], vec![1.0, 1.0]],
    )
}

/// #2933 F08 — a support fit driven to round-off certifies. `support_outer`'s
/// objective asks this fixture's fixed point for `1e-9`, below the fixture's
/// resolution `fixed_point_tolerance()` (≈ 2.3e-8 at six cells), so the fixed point
/// runs on to a state whose gradient is round-off. The plane atom can also rotate its
/// coordinates and slopes together, so the exact Hessian is singular there. The
/// displacement must leave that direction out: round-off along it, divided by the shift
/// the factorization adds, would be larger than the tolerance.
#[test]
fn fixed_point_certifies_a_state_converged_to_roundoff_2933_f08() {
    let (mut term, target, lambda, ard) = support_outer_fixture_2933();
    // `support_outer`'s inner tolerance, which drives this fixture to round-off.
    let tolerance = 1.0e-9;
    assert!(
        tolerance < term.fixed_point_tolerance(),
        "the control must ask for less than the fixture resolves, or it never reaches round-off",
    );
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0)
        .expect("a support fit converged to round-off must certify");
    let parameter_scale = term.parameter_iterate_scale();
    assert!(
        report.newton_displacement.certifies(parameter_scale, tolerance),
        "returned displacement {:.3e} vs bound {:.3e}",
        report.newton_displacement.max_abs(),
        tolerance * parameter_scale,
    );
}

/// Asked for less than f64 resolves, the solve stops where no step shows any more, instead of
/// going on for ever or failing (#2576).
#[test]
fn fixed_point_returns_when_the_tolerance_is_below_rounding_2576() {
    let (mut term, target, lambda, ard, _) = scale_orbit_fixture_2933(1.0, 1.5);
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, f64::MIN_POSITIVE, 1.0)
        .expect("a solve at the arithmetic's resolution returns");
    assert!(
        report.newton_displacement.max_abs() <= 1.0e-12 && report.iterations < 40,
        "{:.3e} left after {} rounds",
        report.newton_displacement.max_abs(),
        report.iterations,
    );
}

/// The coupled step does the travelling where sweeps would crawl (#2576). The scale-orbit
/// fixture (`α = 1`) starts at orbit scale 2, so every row's coordinate sits at `|t| = 2` and
/// the optimum is `|t| = 1`. The sweeps may move a row by at most `1e-3` each, which would take
/// a thousand of them.
#[test]
fn fixed_point_does_not_crawl_where_the_sweeps_would_2576() {
    let (mut term, target, lambda, ard, slope) = scale_orbit_fixture_2933(1.0, 2.0);
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0e-3)
        .expect("the orbit optimum is reached");
    assert!(report.iterations < 40, "{} rounds", report.iterations);
    let fitted_slope = term.atoms[0].decoder_coefficients()[[1, 0]];
    assert!(
        (fitted_slope - slope).abs() <= 1.0e-4 * slope,
        "slope {fitted_slope:.9e} must be the orbit optimum {slope:.9e}",
    );
}

/// #2576 — certification never skips the curvature audit. One degree-1 patch atom
/// `f(t) = β₀ + β₁t` (penalty `S = I`, `λ = 1`, ARD precision `α = 1`) with a zero
/// decoder sits at `t = 0` on each of `n = 512` rows, against the balanced target
/// `y = ±1`. Every gradient is exactly zero: the residual is `y`, and `Σy = 0`, `t = 0`
/// and `β₁ = 0` zero the decoder, coordinate and prior terms. Every block's own curvature
/// is positive (`α` per coordinate, `n + λ` and `λ` on the decoder), so no sweep moves the
/// state, and the Newton step is zero.
/// Only the coupled curvature sees the saddle: the data term couples each coordinate to
/// the slope by `−y`, so the slope's Schur complement is `λ − Σy²/α = 1 − n < 0`. The
/// only other stationary points are the two minima `β₁ = ±√(√n − 1)`,
/// `t = β₁y/(β₁² + α)`, `β₀ = 0`.
///
/// The solve must leave the saddle for the analytic minimum. The planted state's own falling
/// direction is the control.
#[test]
fn fixed_point_leaves_a_saddle_only_the_coupling_shows_2576() {
    let rows = 512usize;
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let atoms = vec![atom(
        "bilinear-saddle",
        SaeAtomBasisKind::EuclideanPatch,
        1,
        evaluator,
        &[0.0],
        array![[0.0], [0.0]],
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        1,
        1,
        vec![SaeAssignmentAtomSpec::euclidean(1)],
        vec![vec![0]; rows],
        vec![vec![0.0]; rows],
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target =
        Array2::from_shape_fn((rows, 1), |(row, _)| if row % 2 == 0 { -1.0 } else { 1.0 });
    let lambda = vec![1.0_f64];
    let ard = vec![vec![1.0_f64]];
    let falling = |term: &SaeSupportSparseTerm| {
        term.with_exact_hessian(target.view(), &lambda, &ard, |hessian| hessian.falling())
            .expect("curvature")
    };
    let planted = falling(&term).expect("the planted state curves down");
    assert!(planted.curvature < -1.0, "{:.3e}", planted.curvature);
    let saddle_objective = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("saddle objective");
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0)
        .expect("the solve leaves the saddle");
    assert!(report.objective < saddle_objective);
    assert!(falling(&term).is_none(), "the returned state must curve up");
    let minimum_slope = ((rows as f64).sqrt() - 1.0).sqrt();
    let decoder = term.atoms[0].decoder_coefficients();
    assert!(
        (decoder[[1, 0]].abs() - minimum_slope).abs() <= 1.0e-4 * minimum_slope
            && decoder[[0, 0]].abs() <= 1.0e-4 * minimum_slope,
        "certified decoder ({:.9e}, {:.9e}) must be a minimum (0, ±{minimum_slope:.9e})",
        decoder[[0, 0]],
        decoder[[1, 0]],
    );
}

/// #2933 F08 — the round-off floor does not certify a displaced state. At the
/// analytic optimum of the scale-orbit fixture with `α = 1` the displacement
/// certifies. Moving the slope by `offset` puts the state, to first order, `offset`
/// from its root in the slope alone, so the decoder displacement must read back
/// `offset` there and the certificate must refuse. The planted offset is the oracle.
#[test]
fn planted_decoder_offset_refuses_under_the_roundoff_floor_2933_f08() {
    let (mut term, target, lambda, ard, _) = scale_orbit_fixture_2933(1.0, 1.0);
    let tolerance = term.fixed_point_tolerance();
    let optimum_scale = term.parameter_iterate_scale();
    let at_optimum = term.newton_displacement(target.view(), &lambda, &ard);
    assert!(
        at_optimum.certifies(optimum_scale, tolerance),
        "the optimum must certify: displacement {:.3e} vs bound {:.3e}",
        at_optimum.max_abs(),
        tolerance * optimum_scale,
    );

    let offset = 1.0e-3;
    let mut decoder = term.atoms[0].decoder_coefficients().clone();
    decoder[[1, 0]] += offset;
    term.atoms[0]
        .set_decoder_coefficients(decoder)
        .expect("plant the slope offset");
    let displaced_scale = term.parameter_iterate_scale();
    let displaced = term.newton_displacement(target.view(), &lambda, &ard);
    let (beta_offsets, _) = term.beta_layout().expect("beta layout");
    // `offset(atom) + basis · P + channel` for basis 1, channel 0.
    let slope_index = beta_offsets[0] + term.output_dim;
    assert!(
        (displaced.decoder[slope_index] - offset).abs() <= 0.5 * offset,
        "the slope displacement {:.6e} must read back the planted offset {offset:.3e}",
        displaced.decoder[slope_index],
    );
    assert!(
        displaced.max_abs() <= 2.0 * offset,
        "no parameter may be displaced beyond the planted offset: {:.6e}",
        displaced.max_abs(),
    );
    assert!(
        !displaced.certifies(displaced_scale, tolerance),
        "a planted offset {offset:.3e} must not certify against bound {:.3e}",
        tolerance * displaced_scale,
    );
}

/// The factorization by rows decides and solves as the dense exact Hessian does. Four rows
/// each carry a periodic atom and a plane patch, so every row has two slots and the
/// cross-atom decoder and cross-slot coordinate entries exist. Near the fit the Hessian is
/// positive definite; far from it, it is not. The dense matrix is built column by column
/// from the exact Hessian's apply.
#[test]
fn exact_arrow_decides_and_solves_as_the_dense_hessian() {
    let periodic_eval: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let patch_eval: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(2, 1).expect("patch"));
    let atoms = vec![
        atom(
            "circle",
            SaeAtomBasisKind::Periodic,
            1,
            periodic_eval,
            &[0.3],
            array![[0.2, -0.7], [1.1, 0.4], [-0.4, 0.9]],
        ),
        atom(
            "plane",
            SaeAtomBasisKind::Linear,
            2,
            patch_eval,
            &[0.1, -0.2],
            array![[0.3, 1.2], [2.0, -0.6], [-1.0, 0.5]],
        ),
    ];
    let specs = vec![
        SaeAssignmentAtomSpec {
            latent_dim: 1,
            manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        },
        SaeAssignmentAtomSpec::euclidean(2),
    ];
    let rows = 4usize;
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        2,
        2,
        specs,
        vec![vec![0, 1]; rows],
        vec![
            vec![0.1, 3.0, 1.0],
            vec![0.37, -0.5, 0.8],
            vec![0.62, 1.4, -2.2],
            vec![0.85, 0.2, 0.6],
        ],
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let offset = array![[0.4, -0.3], [-0.7, 0.8], [-0.1, 0.5], [0.6, -0.9]];
    let lambda = vec![0.35, 2.8];
    let ard = vec![vec![1.0], vec![1.0, 0.5]];
    let (_, beta_len) = term.beta_layout().expect("beta layout");
    let t_len = term.coordinate_state_len();
    assert_eq!((t_len, beta_len), (12, 12));
    for (reach, curves_up) in [(1.0e-2, true), (30.0, false)] {
        let target = term.reconstruct().expect("fitted") + &offset * reach;
        let dim = t_len + beta_len;
        term.with_exact_hessian(target.view(), &lambda, &ard, |hessian| {
            let dense = dense_hessian(hessian);
            let (spectrum, _) = dense.eigh(Side::Lower).expect("dense spectrum");
            assert_eq!(spectrum[0] > 0.0, curves_up, "reach {reach}: {spectrum:?}");
            let factor = hessian.factor(least_shift()).expect("factor");
            let falling = hessian.falling().expect("curvature");
            assert_eq!((factor.is_some(), falling.is_some()), (curves_up, !curves_up));
            if let Some(factor) = factor {
                let rhs = Array1::from_shape_fn(dim, |i| (0.37 * i as f64).sin() + 0.1);
                let solved = flat(&factor.solve(&split(&rhs, t_len)).expect("solve"));
                let expected = dense
                    .cholesky(Side::Lower)
                    .expect("dense factor")
                    .solvevec(&rhs);
                let gap = (&solved - &expected).mapv(f64::abs).sum();
                let size = expected.mapv(f64::abs).sum();
                assert!(gap <= 1.0e-9 * size, "gap {gap:.3e} against {size:.3e}");
            }
            if let Some(falling) = falling {
                let direction = flat(&falling.direction);
                let curvature = direction.dot(&dense.dot(&direction));
                assert!(curvature < 0.0, "the direction must curve down: {curvature:.3e}");
                assert!((curvature - falling.curvature).abs() <= 1.0e-9 * curvature.abs());
            }
        });
    }
}

/// #2933 F08 — the exact Newton displacement solves at a row the majorizer does not
/// curve. At `t = 1/2 + 1e-8` the von-Mises prior's PSD clamp is 0 and a cosine
/// decoder's tangent is about `4π²·1e-8`, so the row's majorizer block is about
/// 1.6e-13, while the exact block carries the residual curvature `−r·f'' = 4π²` less
/// the prior's `1`. A solve preconditioned by the majorizer amplified such a row by the
/// reciprocal of its block: the two-circle Tier-2 witness had `B = 5.8e-14` against
/// `A = 12.4`.
#[test]
fn exact_newton_displacement_solves_at_a_row_the_majorizer_does_not_curve_2933_f08() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let decoder = array![[0.2], [0.0], [1.0]];
    let coordinates = [0.5 + 1.0e-8, 0.1, 0.3];
    let residuals = [-1.0, 0.3, -0.2];
    let n = coordinates.len();
    let atoms = vec![atom(
        "flat-tangent",
        SaeAtomBasisKind::Periodic,
        1,
        evaluator,
        &[coordinates[0]],
        decoder.clone(),
    )];
    let specs = vec![SaeAssignmentAtomSpec {
        latent_dim: 1,
        manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
        retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
    }];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        n,
        1,
        1,
        specs,
        vec![vec![0]; n],
        coordinates.iter().map(|&t| vec![t]).collect(),
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = Array2::from_shape_fn((n, 1), |(row, _)| {
        let phase = std::f64::consts::TAU * coordinates[row];
        decoder[[0, 0]] + decoder[[1, 0]] * phase.sin() + decoder[[2, 0]] * phase.cos()
            + residuals[row]
    });
    // Strong enough that the decoder cannot follow the row, which would make this a saddle.
    let lambda = vec![10.0_f64];
    let ard = vec![vec![1.0_f64]];
    let system = term
        .assemble_arrow_schur(target.view(), &lambda, &ard)
        .expect("arrow system");
    let majorizer = system.rows[0].htt[[0, 0]];
    assert!(
        majorizer <= f64::EPSILON.sqrt(),
        "the fixture's row must be one the majorizer does not curve: {majorizer:.3e}",
    );
    let displacement = term.newton_displacement(target.view(), &lambda, &ard);
    // Divided by the majorizer's block instead of its own curvature of about 4π², the row
    // would move by many orders of magnitude more than one.
    assert!(
        displacement.coordinates[0].abs() < 1.0,
        "{:.3e}",
        displacement.coordinates[0],
    );
}

/// A periodic atom whose penalty leaves its constant column unpenalized (#2576).
fn unpenalized_constant_periodic_atom_2576(
    name: &str,
    coordinate: f64,
    decoder: Array2<f64>,
) -> SaeManifoldAtom {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let reference = Array2::from_shape_vec((1, 1), vec![coordinate]).expect("reference");
    let (phi, jet) = evaluator.evaluate(reference.view()).expect("evaluate");
    SaeManifoldAtom::new_with_provided_function_gram(
        name,
        SaeAtomBasisKind::Periodic,
        1,
        phi,
        jet,
        decoder,
        Array2::from_diag(&array![0.0, 1.0, 1.0]),
    )
    .expect("atom")
    .with_basis_second_jet(evaluator)
}

/// Periodic atoms with unpenalized constants, every row routed to the pair `routes[row]`.
fn constant_redistribution_fixture_2576(
    k_atoms: usize,
    routes: &[[u32; 2]],
) -> (SaeSupportSparseTerm, Array2<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let atoms = (0..k_atoms)
        .map(|atom| {
            unpenalized_constant_periodic_atom_2576(
                &format!("ring-{atom}"),
                0.1 * atom as f64,
                array![[0.2 * atom as f64], [0.7], [-0.3 + 0.1 * atom as f64]],
            )
        })
        .collect();
    let specs = (0..k_atoms)
        .map(|_| SaeAssignmentAtomSpec {
            latent_dim: 1,
            manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        })
        .collect();
    let rows = routes.len();
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        k_atoms,
        2,
        specs,
        routes.iter().map(|route| route.to_vec()).collect(),
        (0..rows)
            .map(|row| vec![0.05 + 0.13 * row as f64, 0.61 - 0.07 * row as f64])
            .collect(),
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target =
        Array2::from_shape_fn((rows, 1), |(row, _)| (0.9 * row as f64).sin() + 0.2 * row as f64);
    (term, target, vec![1.0; k_atoms], vec![vec![1.0]; k_atoms])
}

/// A fit whose minimum is an orbit returns: the plane atom of `support_outer_fixture_2933`
/// can rotate its coordinates and slopes together, and two atoms that share every row can
/// trade their unpenalized constants. Both leave the exact Hessian singular (#2576).
#[test]
fn fixed_point_returns_where_an_exact_symmetry_makes_the_minimum_an_orbit_2576() {
    for (name, (mut term, target, lambda, ard)) in [
        ("rotation", support_outer_fixture_2933()),
        ("shared constant", constant_redistribution_fixture_2576(2, &[[0, 1]; 8])),
    ] {
        let tolerance = term.fixed_point_tolerance();
        let report = term
            .solve_fixed_point(target.view(), &lambda, &ard, tolerance, 1.0)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let parameter_scale = term.parameter_iterate_scale();
        assert!(
            report.newton_displacement.certifies(parameter_scale, tolerance),
            "{name}: displacement {:.3e}",
            report.newton_displacement.max_abs(),
        );
    }
}

/// On a sphere the assembled gradient and exact Hessian are the first and second derivatives
/// of the objective along the great circles the coordinates move on. Central differences are
/// the oracle, at a state whose residual does not vanish, so the outward part of the ambient
/// gradient and the curvature it adds are both there.
#[test]
fn sphere_gradient_and_hessian_match_the_objective_along_great_circles() {
    let (n, p) = (7usize, 3usize);
    let sphere = crate::basis::AmbientSphereHarmonicEvaluator::new(2).expect("degree two");
    let width = sphere.basis_size();
    let evaluator: Arc<dyn SaeBasisSecondJet> = Arc::new(sphere);
    let wave = |index: usize| (1.7 * index as f64 + 0.4).sin();
    let start = (0..n)
        .map(|row| {
            let point = [wave(3 * row), wave(3 * row + 1), wave(3 * row + 2)];
            let radius = point.iter().map(|value| value * value).sum::<f64>().sqrt();
            point.iter().map(|value| value / radius).collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let atoms = vec![atom(
        "sphere",
        SaeAtomBasisKind::Sphere,
        3,
        evaluator,
        &start[0],
        Array2::from_shape_fn((width, p), |(basis, out)| wave(50 + p * basis + out)),
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        n,
        1,
        1,
        vec![SaeAssignmentAtomSpec {
            latent_dim: 3,
            manifold: SaeAtomBasisKind::Sphere.latent_manifold(3),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        }],
        vec![vec![0]; n],
        start.clone(),
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = Array2::from_shape_fn((n, p), |(row, out)| 2.0 * wave(200 + p * row + out));
    let (lambda, ard) = (vec![0.7], vec![vec![0.5; 3]]);
    let (_, beta_dim) = term.beta_layout().expect("beta layout");
    for trial in 0..6 {
        let mut direction = SaeArrowVector {
            t: Array1::from_shape_fn(3 * n, |index| wave(300 + 97 * trial + index)),
            beta: Array1::from_shape_fn(beta_dim, |index| wave(700 + 89 * trial + index)),
        };
        for (row, point) in start.iter().enumerate() {
            let point = Array1::from(point.clone());
            let mut step = direction.t.slice_mut(ndarray::s![3 * row..3 * row + 3]);
            let outward = step.dot(&point);
            step.scaled_add(-outward, &point);
        }
        let (slope, curvature) =
            term.with_exact_hessian(target.view(), &lambda, &ard, |hessian| {
                (
                    sae_inner(&hessian.gradient(), &direction),
                    sae_inner(&hessian.apply(&direction), &direction),
                )
            });
        let h = 1.0e-3;
        let at =
            |scale: f64| term.objective_along(target.view(), &lambda, &ard, &direction, scale);
        // Fourth-order central differences.
        let (near, far) = ([at(h), at(-h)], [at(2.0 * h), at(-2.0 * h)]);
        let here = at(0.0);
        let measured_slope = (8.0 * (near[0] - near[1]) - (far[0] - far[1])) / (12.0 * h);
        let measured_curvature = (16.0 * (near[0] + near[1]) - (far[0] + far[1]) - 30.0 * here)
            / (12.0 * h * h);
        assert!(
            (slope - measured_slope).abs() <= 1.0e-6 * slope.abs().max(1.0),
            "direction {trial}: gradient {slope:.9e}, measured {measured_slope:.9e}"
        );
        assert!(
            (curvature - measured_curvature).abs() <= 1.0e-5 * curvature.abs().max(1.0),
            "direction {trial}: curvature {curvature:.9e}, measured {measured_curvature:.9e}"
        );
    }
}

/// #4006: a support-sparse sphere row certifies its coordinate block by the
/// feasible-direction gradient `P g`, not the ambient one. Eleven of twelve rows on S²
/// sit at a zero-residual planted fit; row 10 sits at the Riemannian stationary point
/// a tangent solve from 0.15 rad latitude / 0.2 rad longitude off its planted point
/// reached, which keeps a residual. There the ambient gradient is the constraint's
/// normal multiplier (`|g_z| = 1.40e-3`, tangent `6.0e-16` measured). The
/// frozen-decoder solve must certify the state in place rather than refuse it as a
/// stall.
#[test]
fn sphere_rows_certify_the_tangent_coordinate_gradient_4006() {
    let n = 12usize;
    let p = 4usize;
    let sphere = crate::basis::AmbientSphereHarmonicEvaluator::new(2).expect("degree two");
    let width = sphere.basis_size();
    let evaluator: Arc<dyn SaeBasisSecondJet> = Arc::new(sphere);
    let unit = |lat: f64, lon: f64| vec![lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()];
    let rows = |lat_offset: f64, lon_offset: f64| -> Vec<Vec<f64>> {
        (0..n)
            .map(|row| {
                let t = (row as f64 + 0.5) / n as f64;
                unit(-1.1 + 2.2 * t + lat_offset, 0.4 + 5.3 * t + lon_offset)
            })
            .collect()
    };
    let planted = rows(0.0, 0.0);
    let stationary_row = 10usize;
    let mut start = planted.clone();
    let stationary = [0.0785431468_f64, -0.6221332895, 0.7789615807];
    let radius = stationary.iter().map(|value| value * value).sum::<f64>().sqrt();
    start[stationary_row] = stationary.iter().map(|value| value / radius).collect();
    let decoder = Array2::<f64>::from_shape_fn((width, p), |(basis, out)| {
        0.3 + 0.9 * ((3 * basis + 5 * out) as f64 * 0.7 + 0.2).sin()
    });
    let planted_coords = Array2::from_shape_fn((n, 3), |(row, axis)| planted[row][axis]);
    let (planted_phi, _) = evaluator
        .evaluate(planted_coords.view())
        .expect("unit coordinates evaluate");
    let target = planted_phi.dot(&decoder);
    let atoms = vec![atom(
        "sphere",
        SaeAtomBasisKind::Sphere,
        3,
        Arc::clone(&evaluator),
        &start[0],
        decoder.clone(),
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        n,
        1,
        1,
        vec![SaeAssignmentAtomSpec {
            latent_dim: 3,
            manifold: SaeAtomBasisKind::Sphere.latent_manifold(3),
            retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
        }],
        vec![vec![0]; n],
        start.clone(),
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let ard = vec![vec![0.0_f64; 3]];
    let tolerance = term.fixed_point_tolerance();
    let sweeps = term
        .solve_coordinates(target.view(), &ard, tolerance, 0.25)
        .expect("a Riemannian stationary sphere row certifies");
    assert_eq!(sweeps, 1);
    for row in 0..n {
        assert_eq!(
            term.assignment.coords_row(row),
            start[row].as_slice(),
            "row {row} is already certified and takes no step"
        );
    }

    let residual = term.raw_residual(target.view()).expect("residual");
    // The fixture must exercise the constrained case: the certified row keeps a
    // residual whose ambient gradient is its normal multiplier, far above tolerance.
    let solved = Array2::from_shape_fn((n, 3), |(row, axis)| term.assignment.coords_row(row)[axis]);
    let (_, jet) = evaluator
        .evaluate(solved.view())
        .expect("unit coordinates evaluate");
    let mut ambient_max = 0.0_f64;
    for row in 0..n {
        let coords = term.assignment.coords_row(row);
        let radius = coords.iter().map(|value| value * value).sum::<f64>().sqrt();
        assert!(
            (radius - 1.0).abs() <= 8.0 * f64::EPSILON,
            "row {row} left the sphere: |u| = {radius:.17e}"
        );
        let mut gradient = [0.0_f64; 3];
        for (axis, component) in gradient.iter_mut().enumerate() {
            for out in 0..p {
                let jacobian = (0..width)
                    .map(|basis| jet[[row, basis, axis]] * decoder[[basis, out]])
                    .sum::<f64>();
                *component -= jacobian * residual[[row, out]];
            }
        }
        let normal = gradient
            .iter()
            .zip(coords.iter())
            .map(|(g, u)| g * u)
            .sum::<f64>();
        let tangent = gradient
            .iter()
            .zip(coords.iter())
            .map(|(g, u)| (g - normal * u).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            tangent <= tolerance,
            "row {row}: tangent gradient {tangent:.3e} above tolerance"
        );
        ambient_max = gradient
            .iter()
            .fold(ambient_max, |max, value| max.max(value.abs()));
    }
    assert!(
        ambient_max > 1.0e3 * tolerance,
        "row {stationary_row} is not a constrained stationary point with a residual (ambient KKT {ambient_max:.3e})"
    );
}

#[path = "support_term_phase_3258_tests.rs"]
mod phase_3258;

fn flat(vector: &SaeArrowVector) -> Array1<f64> {
    ndarray::concatenate![ndarray::Axis(0), vector.t, vector.beta]
}

fn split(flat: &Array1<f64>, coordinates: usize) -> SaeArrowVector {
    SaeArrowVector {
        t: flat.slice(ndarray::s![..coordinates]).to_owned(),
        beta: flat.slice(ndarray::s![coordinates..]).to_owned(),
    }
}

/// The exact Hessian, column by column.
fn dense_hessian(hessian: &ExactHessian<'_>) -> Array2<f64> {
    let gradient = hessian.gradient();
    let dim = gradient.t.len() + gradient.beta.len();
    let mut dense = Array2::<f64>::zeros((dim, dim));
    for column in 0..dim {
        let mut unit = Array1::<f64>::zeros(dim);
        unit[column] = 1.0;
        let applied = hessian.apply(&split(&unit, gradient.t.len()));
        dense.column_mut(column).assign(&flat(&applied));
    }
    dense
}

/// Where every row is fitted exactly and no prior curves down, the Gauss–Newton Hessian is the
/// exact one, so the evidence must be the log determinant of the dense exact Hessian. Its
/// derivatives by the state, the smoothing strengths and the prior precisions must be those of
/// its value, for rows that share atoms of different shapes. The last circle has no rows. It must
/// have no part in any of this.
#[test]
fn evidence_is_a_log_determinant_with_its_derivatives() {
    let (n, p) = (6usize, 3usize);
    let wave = |index: usize| (1.7 * index as f64 + 0.4).sin();
    let circle: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let plane: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(2, 1).expect("patch"));
    let sphere = crate::basis::AmbientSphereHarmonicEvaluator::new(2).expect("degree two");
    let sphere_width = sphere.basis_size();
    let sphere: Arc<dyn SaeBasisSecondJet> = Arc::new(sphere);
    let point = |atom: usize, row: usize| -> Vec<f64> {
        let at = |axis: usize| wave(40 * atom + 3 * row + axis);
        match atom {
            0 => vec![0.2 * at(0)],
            1 => vec![at(0), at(1)],
            _ => {
                let radius = (at(0).powi(2) + at(1).powi(2) + at(2).powi(2)).sqrt();
                (0..3).map(|axis| at(axis) / radius).collect()
            }
        }
    };
    for with_sphere in [false, true] {
        let mut shapes = vec![
            (SaeAtomBasisKind::Periodic, 1usize, Arc::clone(&circle), 3usize),
            (SaeAtomBasisKind::Linear, 2, Arc::clone(&plane), 3),
        ];
        if with_sphere {
            shapes.push((SaeAtomBasisKind::Sphere, 3, Arc::clone(&sphere), sphere_width));
        }
        let used = shapes.len();
        shapes.push((SaeAtomBasisKind::Periodic, 1, Arc::clone(&circle), 3));
        let atoms = shapes
            .iter()
            .enumerate()
            .map(|(index, (kind, d, evaluator, width))| {
                let decoder = Array2::from_shape_fn((*width, p), |(basis, out)| {
                    wave(500 + 100 * index + p * basis + out)
                });
                let start = &[1.0, 0.0, 0.0][..*d];
                atom("shape", kind.clone(), *d, Arc::clone(evaluator), start, decoder)
            })
            .collect::<Vec<_>>();
        let specs = shapes
            .iter()
            .map(|(kind, d, _, _)| SaeAssignmentAtomSpec {
                latent_dim: *d,
                manifold: kind.latent_manifold(*d),
                retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
            })
            .collect();
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            n,
            shapes.len(),
            used,
            specs,
            vec![(0..used as u32).collect(); n],
            (0..n)
                .map(|row| (0..used).flat_map(|atom| point(atom, row)).collect())
                .collect(),
        )
        .expect("state");
        let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
        let target = term.reconstruct().expect("exact fit");
        let lambda = (0..shapes.len())
            .map(|atom| 0.7 + 0.4 * atom as f64)
            .collect::<Vec<_>>();
        let ard = shapes
            .iter()
            .enumerate()
            .map(|(atom, (_, d, _, _))| vec![0.5 + 0.3 * atom as f64; *d])
            .collect::<Vec<_>>();
        let evidence = |term: &SaeSupportSparseTerm, lambda: &[f64], ard: &[Vec<f64>]| {
            let system = term
                .assemble_arrow_schur(target.view(), lambda, ard)
                .expect("arrow system");
            term.evidence(&system, target.view(), lambda, ard)
                .expect("evidence")
        };
        let value = |term: &SaeSupportSparseTerm, lambda: &[f64], ard: &[Vec<f64>]| {
            let evidence = evidence(term, lambda, ard);
            evidence.row_log_det + evidence.reduced_log_det
        };
        let here = evidence(&term, &lambda, &ard);
        if !with_sphere {
            let dense = term.with_exact_hessian(target.view(), &lambda, &ard, dense_hessian);
            let factor = dense.cholesky(Side::Lower).expect("the exact fit curves up");
            let expected = 2.0 * factor.diag().mapv(f64::ln).sum();
            // The unused circle's block of the dense Hessian is `λI`.
            let unused = (3 * p) as f64 * lambda[used].ln();
            let given = here.row_log_det + here.reduced_log_det + unused;
            assert!(
                (given - expected).abs() <= 1.0e-9 * expected.abs(),
                "log|H| is {given:.12e}, the dense one {expected:.12e}"
            );
        }

        let h = 1.0e-3;
        let check = |what: String, given: f64, at: &dyn Fn(f64) -> f64| {
            let measured = (8.0 * (at(h) - at(-h)) - (at(2.0 * h) - at(-2.0 * h))) / (12.0 * h);
            assert!(
                (given - measured).abs() <= 1.0e-6 * (1.0 + measured.abs()),
                "with sphere {with_sphere}, {what}: {given:.9e}, measured {measured:.9e}"
            );
        };
        for trial in 0..6 {
            let mut direction = SaeArrowVector {
                t: Array1::from_shape_fn(here.state.t.len(), |at| wave(900 + 97 * trial + at)),
                beta: Array1::from_shape_fn(here.state.beta.len(), |at| {
                    wave(1700 + 89 * trial + at)
                }),
            };
            if with_sphere {
                // Coordinates on the sphere move along it.
                for row in 0..n {
                    let point = Array1::from(point(2, row));
                    let own = 6 * row + 3..6 * row + 6;
                    let mut step = direction.t.slice_mut(ndarray::s![own]);
                    let outward = step.dot(&point);
                    step.scaled_add(-outward, &point);
                }
            }
            check(
                format!("state direction {trial}"),
                sae_inner(&here.state, &direction),
                &|scale: f64| value(&term.moved(&direction, scale), &lambda, &ard),
            );
        }
        let mut places = 0;
        let coordinate = ard
            .iter()
            .map(|axes| {
                places += axes.len();
                (places - axes.len()..places).map(Some).collect()
            })
            .collect::<Vec<Vec<Option<usize>>>>();
        let entries = term
            .support_ard_prior_entries(&ard, &coordinate, places)
            .expect("prior entries");
        let by_precision = entries.contract(&here.variances, |entry| entry.majorizer);
        for atom in 0..shapes.len() {
            check(format!("smoothing of atom {atom}"), here.smoothing[atom], &|step: f64| {
                let mut lambda = lambda.clone();
                lambda[atom] *= step.exp();
                value(&term, &lambda, &ard)
            });
            for (axis, place) in coordinate[atom].iter().enumerate() {
                let given = by_precision[place.expect("every axis is priced")];
                check(format!("precision of atom {atom}, axis {axis}"), given, &|step: f64| {
                    let mut ard = ard.clone();
                    ard[atom][axis] *= step.exp();
                    value(&term, &lambda, &ard)
                });
            }
        }
        assert_eq!(here.smoothing[used], 0.0);
    }
}
