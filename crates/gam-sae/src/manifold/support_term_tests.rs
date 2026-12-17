//! Unit tests of the support-sparse term, moved out of `support_term.rs` unchanged (#780
//! line-count gate). The module is still `support_term::tests`.
#![cfg(test)]

use super::exact_arrow::{ExactHessian, least_shift, probe};
use super::linearized::Modes;
use super::*;
use crate::assignment_state::SaeAssignmentAtomSpec;
use ndarray::array;

/// `S` is rank 2 with null direction `e3`; `G` is full rank.
fn penalized_solve_fixture() -> (Array2<f64>, Array2<f64>, Array2<f64>) {
    let penalty = array![[2.0, -1.0, 0.0], [-1.0, 2.0, 0.0], [0.0, 0.0, 0.0]];
    let gram = array![[3.0, 1.0, 0.5], [1.0, 4.0, 0.25], [0.5, 0.25, 2.0]];
    let rhs = array![[1.0], [2.0], [3.0]];
    (gram, penalty, rhs)
}

/// A penalty of the strength that a search reaches when the data show no bend leaves the
/// coefficients it does not reach to the data, and takes the others to zero.
#[test]
fn decoder_modes_solve_under_a_penalty_sixteen_orders_above_the_data() {
    let (gram, penalty, rhs) = penalized_solve_fixture();
    let modes = Modes::of(&(&gram + &(&penalty * 2.2e16)), 5).expect("modes");
    assert!(modes.zero_directions().is_empty());
    let solved = modes.solve(&rhs);
    // `null(S)` is the last axis, so what is left there is `rhs₃ / G₃₃`.
    for (value, expected) in solved.iter().zip([0.0, 0.0, 1.5]) {
        assert!((value - expected).abs() < 1.0e-9, "{solved:?}");
    }
}

#[test]
fn decoder_modes_solve_as_a_factorization_and_find_what_changes_nothing() {
    let (gram, penalty, rhs) = penalized_solve_fixture();
    for lambda in [0.0, 1.0e-3, 1.0, 25.0, 1.0e4] {
        let matrix = &gram + &(&penalty * lambda);
        let expected = matrix
            .cholesky(Side::Lower)
            .expect("positive definite")
            .solvevec(&rhs.column(0).to_owned());
        let solved = Modes::of(&matrix, 5).expect("modes").solve(&rhs);
        for (value, expected) in solved.iter().zip(&expected) {
            assert!(
                (value - expected).abs() < 1.0e-9 * expected.abs().max(1.0),
                "lambda {lambda}: {value} and {expected}"
            );
        }
    }
    // Two columns that are always equal: only their sum shows.
    let shared = array![[4.0, 4.0, 1.0], [4.0, 4.0, 1.0], [1.0, 1.0, 1.0e9]];
    let modes = Modes::of(&shared, 5).expect("modes");
    let zero = modes.zero_directions();
    assert_eq!(zero.len(), 1);
    let sign = zero[0][0].signum();
    for (value, expected) in zero[0].iter().zip([0.5_f64.sqrt(), -(0.5_f64.sqrt()), 0.0]) {
        assert!((sign * value - expected).abs() < 1.0e-12, "{:?}", zero[0]);
    }
    let solved = modes.solve(&array![[8.0], [8.0], [2.0]]);
    assert!((solved[[0, 0]] - 1.0).abs() < 1.0e-9 && (solved[[1, 0]] - 1.0).abs() < 1.0e-9);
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
    term.solve_coordinates(target.view(), &[vec![0.0]])
        .expect("a row at the limit of its rounding is solved");
    assert_eq!(term.assignment.coords_row(0), [0.0]);
}

/// The width of a Möbius band ends at 1. With this decoder its image is a disc of radius 1. A
/// row beyond the rim must come to rest on it, at the angle nearest to the row, and must not
/// count what still pulls it outward. A row inside must leave the rim.
#[test]
fn a_coordinate_stops_at_the_end_of_its_interval_and_leaves_it_again() {
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(crate::basis::MobiusHarmonicEvaluator::new(1, 1).expect("band"));
    // The basis is `1`, `w sin πs` and `w cos πs`.
    let atoms = vec![atom(
        "band",
        SaeAtomBasisKind::Mobius,
        2,
        evaluator,
        &[0.0, 0.0],
        array![[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]],
    )];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        2,
        1,
        1,
        vec![SaeAssignmentAtomSpec {
            latent_dim: 2,
            manifold: SaeAtomBasisKind::Mobius.latent_manifold(2),
        }],
        vec![vec![0]; 2],
        vec![vec![0.2, 0.5], vec![0.6, 1.0]],
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let (angles, radii) = ([0.3_f64, 0.7], [2.0_f64, 0.7]);
    let target = Array2::from_shape_fn((2, 2), |(row, column)| {
        let (sine, cosine) = (std::f64::consts::PI * angles[row]).sin_cos();
        radii[row] * [sine, cosine][column]
    });
    let ard = vec![vec![0.0; 2]];
    let left = term
        .solve_coordinates(target.view(), &ard)
        .expect("both rows are solved");
    for (row, width) in [1.0_f64, 0.7].into_iter().enumerate() {
        let point = term.assignment.coords_row(row);
        assert!((point[0] - angles[row]).abs() < 1.0e-6, "row {row}: angle {}", point[0]);
        assert!((point[1] - width).abs() < 1.0e-6, "row {row}: width {}", point[1]);
    }
    assert!((left[0] - 0.5).abs() < 1.0e-9 && left[1] < 1.0e-9, "{left:?}");
    let gradient = term
        .linearize(target.view(), &[1.0], &ard)
        .expect("linearized fit")
        .gradient()
        .t;
    assert!(gradient.iter().all(|value| value.abs() < 1.0e-5), "{gradient}");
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
        .with_exact_hessian(target.view(), &lambda, &ard, true, |hessian| hessian.falling())
        .expect("curvature")
        .expect("the planted saddle curves down");
    assert!(falling.curvature < -0.1, "{:.3e}", falling.curvature);
    let before = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("saddle objective");
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, 1.0e-8)
        .expect("the solve leaves the saddle");
    assert!(report.objective < before);
    let coordinate = term.assignment.coords_row(0)[0];
    assert!(
        (coordinate - coordinate.round()).abs() <= 1.0e-6,
        "the prior's minimum is at zero, not {coordinate}"
    );
}

/// Ten circles in eight columns, five in the first four and five in the last four, each row on
/// one of either kind, or every fourth on only one. The planes of one kind meet at 36° or more,
/// and each circle starts its turn elsewhere, so a point of one circle is often nearer to a tried
/// point of another than to one of its own. Every new row must still find its circles and no
/// other, and lie on them exactly, and what it finds must not depend on the rows given with it.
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
        };
        circles
    ];
    let supports = (0..rows)
        .map(|row| {
            let mut own = vec![(row % 5) as u32, (5 + row / 5 % 5) as u32];
            if row % 4 == 2 {
                own.remove(row / 4 % 2);
            }
            own
        })
        .collect::<Vec<_>>();
    let turns = |shift: f64| {
        supports
            .iter()
            .enumerate()
            .map(|(row, own)| {
                [0.618_034, 0.754_878][..own.len()]
                    .iter()
                    .map(|ratio| (ratio * row as f64 + shift).fract())
                    .collect::<Vec<f64>>()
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
        fitted.place_rows(target, &prior, 1.0e4).expect("placed rows")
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

/// #2576 — `t = a + b·t'` leaves the image of a line or a parabola where it is, so only the
/// priors choose among such coordinates. Started far from the best ones, the solve must end
/// where neither `a` nor `b` lowers the priors' energy
/// `½α Σt² + ½λ (g₁‖β₁‖² + g₂‖β₂‖²)`, with `g` the diagonal of the atom's penalty.
#[test]
fn the_priors_choose_among_affine_coordinates_2576() {
    let rows = 8usize;
    let (alpha, lambda) = (1.0, 0.5);
    let cases = [
        (
            SaeAtomBasisKind::Linear,
            array![[0.3, -0.2], [2.0, 0.5]],
            array![0.0, 1.0],
            (5.0, 3.0),
        ),
        // The slope's square summed over reference rows at −1, 0 and 1.
        (
            SaeAtomBasisKind::EuclideanPatch,
            array![[0.3, -0.2], [2.0, 0.5], [0.4, 0.1]],
            array![0.0, 3.0, 8.0],
            (2.5, 1.5),
        ),
    ];
    for (kind, decoder, stiffness, (center, half_width)) in cases {
        let evaluator: Arc<dyn SaeBasisSecondJet> =
            Arc::new(EuclideanPatchEvaluator::new(1, decoder.nrows() - 1).expect("patch"));
        let (phi, jet) = evaluator.evaluate(array![[0.0]].view()).expect("evaluate");
        let atoms = vec![
            SaeManifoldAtom::new_with_provided_function_gram(
                "far-off",
                kind.clone(),
                1,
                phi,
                jet,
                decoder,
                Array2::from_diag(&stiffness),
            )
            .expect("atom")
            .with_basis_second_jet(evaluator),
        ];
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            rows,
            1,
            1,
            vec![SaeAssignmentAtomSpec::euclidean(1)],
            vec![vec![0]; rows],
            (0..rows)
                .map(|row| vec![center + half_width * (row as f64 - 3.5) / 3.5])
                .collect(),
        )
        .expect("state");
        let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
        let target = term.reconstruct().expect("fitted");
        let tolerance = term.fixed_point_tolerance();
        term.solve_fixed_point(target.view(), &[lambda], &[vec![alpha]], tolerance)
            .expect("solve");

        let coordinates = (0..rows)
            .map(|row| term.assignment.coords_for_slot(row, 0)[0])
            .collect::<Array1<f64>>();
        let decoder = term.atoms[0].decoder_coefficients();
        // How the energy changes with `a` and with `ln b`. The slope of the image is
        // `β₁ + 2aβ₂` in the moved coordinates, and `βₘ` grows as `bᵐ`.
        let mut shift = -alpha * coordinates.sum();
        let mut scale = -alpha * coordinates.dot(&coordinates);
        let size = -scale;
        for degree in 1..decoder.nrows() {
            let own = decoder.row(degree);
            scale += lambda * degree as f64 * stiffness[degree] * own.dot(&own);
            if degree == 2 {
                shift += 2.0 * lambda * stiffness[1] * decoder.row(1).dot(&own);
            }
        }
        assert!(size > 1.0, "{kind:?}: the atom collapsed, Σt² = {size:.3e}");
        assert!(shift.abs() < 1.0e-5 * size, "{kind:?}: a shift by {shift:.3e} is left");
        assert!(scale.abs() < 1.0e-5 * size, "{kind:?}: a scale by {scale:.3e} is left");
    }
}

/// #2933 F08 fixture: one degree-1 patch atom `f(t) = β₀ + β₁t` over eight rows
/// at `t₀ = ±1`, penalty `S = I`, ARD precision `α` and smoothing `λ = α`. The
/// fit is invariant along the scale orbit `(s·t₀, β₁*/s)`, so only the priors
/// curve it, `V(s) = ½αTs² + ½λβ₁*²s⁻²` with `T = Σt₀² = 8`, stationary at `s = 1`
/// when `β₁*² = αT/λ = T`. The target `y = (β₁* + α/β₁*)·t₀` leaves the residual
/// `r = α·t₀/β₁*`. That residual balances every coordinate's prior pull, and
/// because `Σt₀ = 0` and `Σt₀r = αT/β₁* = λβ₁*` it balances both decoder
/// gradients too.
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
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance)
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
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance)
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
        .solve_fixed_point(target.view(), &lambda, &ard, f64::MIN_POSITIVE)
        .expect("a solve at the arithmetic's resolution returns");
    assert!(
        report.newton_displacement.max_abs() <= 1.0e-12 && report.iterations < 40,
        "{:.3e} left after {} rounds",
        report.newton_displacement.max_abs(),
        report.iterations,
    );
}

/// The coupled step does the travelling where solving in turn would crawl (#2576). The scale-orbit
/// fixture (`α = 1`) starts at orbit scale 2, so every row's coordinate sits at `|t| = 2` and
/// the optimum is `|t| = 1`. Solving for coordinates and decoders in turn barely moves along the
/// orbit, because the data hold the product of the two.
#[test]
fn fixed_point_does_not_crawl_along_an_orbit_2576() {
    let (mut term, target, lambda, ard, slope) = scale_orbit_fixture_2933(1.0, 2.0);
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance)
        .expect("the orbit optimum is reached");
    assert!(report.iterations < 40, "{} rounds", report.iterations);
    let fitted_slope = term.atoms[0].decoder_coefficients()[[1, 0]];
    assert!(
        (fitted_slope - slope).abs() <= 1.0e-4 * slope,
        "slope {fitted_slope:.9e} must be the orbit optimum {slope:.9e}",
    );
}

/// A circle a thousand or more times larger than the noise, drawn with two harmonics. Against the
/// data, neither the turn of its angles nor a change of their spacing that the second harmonic
/// follows curves the objective by more than a billionth. The fit must reach the minimum all the
/// same, from any turn, and soon. Newton steps alone took over 5000 rounds for the smaller one,
/// and stopped short of the minimum for the larger. The minima are those of a separate program.
#[test]
fn fixed_point_reaches_the_minimum_where_data_outweigh_the_priors() {
    use std::f64::consts::TAU;
    let rows = 48usize;
    let planted = |row: usize| {
        let even = row as f64 / rows as f64;
        even + 0.2 * (TAU * even + 1.0).sin() / TAU + 0.21
    };
    for (radius, lambda, minimum) in [(1.0e3, 1.0e-5, 34.988173), (1.0e4, 1.0e-7, 35.047203)] {
        for turn in [0.07, 0.4] {
            let evaluator: Arc<dyn SaeBasisSecondJet> =
                Arc::new(PeriodicHarmonicEvaluator::new(5).expect("periodic"));
            let circle = atom(
                "circle",
                SaeAtomBasisKind::Periodic,
                1,
                evaluator,
                &[0.0],
                Array2::zeros((5, 3)),
            );
            let state = SaeAssignmentState::from_topk_support_heterogeneous(
                rows,
                1,
                1,
                vec![SaeAssignmentAtomSpec {
                    latent_dim: 1,
                    manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
                }],
                vec![vec![0]; rows],
                (0..rows)
                    .map(|row| vec![planted(row) + turn + 1.0e-3 * (1.7 * row as f64).sin()])
                    .collect(),
            )
            .expect("state");
            let mut term = SaeSupportSparseTerm::new(vec![circle], state).expect("term");
            let target = Array2::from_shape_fn((rows, 3), |(row, column)| match column {
                0 => radius * (TAU * planted(row)).cos(),
                1 => radius * (TAU * planted(row)).sin(),
                _ => 1.0 - 2.0 * (row % 2) as f64,
            });
            let tolerance = term.fixed_point_tolerance();
            let report = term
                .solve_fixed_point(target.view(), &[lambda], &[vec![1.0]], tolerance)
                .expect("the circle is fitted");
            assert!(
                report.iterations < 100 && (report.objective - minimum).abs() < 1.0e-5,
                "radius {radius}, turn {turn}: {:.7} after {} rounds",
                report.objective,
                report.iterations,
            );
        }
    }
}

/// The errors stated for a circle's coordinates are how far they scatter. The same circle is
/// fitted to many draws of noise. What all rows of a draw have turned together is taken off
/// first, as it is not part of the error. How firmly the prior holds that turn must not matter.
#[test]
fn coordinate_errors_are_the_scatter_of_the_fitted_coordinates() {
    use std::f64::consts::TAU;
    let (rows, draws, noise) = (24usize, 200usize, 0.1_f64);
    let uniform = |index: usize| {
        let hash = gam_linalg::utils::splitmix64_hash(index as u64);
        ((hash >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    };
    let planted = |row: usize| (row as f64 + 0.6 * uniform(row)) / rows as f64;
    let evaluator: Arc<dyn SaeBasisSecondJet> =
        Arc::new(PeriodicHarmonicEvaluator::new(3).expect("periodic"));
    let mut decoder = Array2::<f64>::zeros((3, 4));
    (decoder[[1, 1]], decoder[[2, 0]]) = (1.0, 1.0);
    let circle = atom("circle", SaeAtomBasisKind::Periodic, 1, evaluator, &[0.0], decoder);
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        1,
        1,
        vec![SaeAssignmentAtomSpec {
            latent_dim: 1,
            manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
        }],
        vec![vec![0]; rows],
        (0..rows).map(|row| vec![planted(row)]).collect(),
    )
    .expect("state");
    let start = SaeSupportSparseTerm::new(vec![circle], state).expect("term");
    let clean = start.reconstruct().expect("circle");
    let (lambda, precision) = ([1.0e-6], (noise * noise).recip());
    let (mut scatter, mut stated) = (0.0_f64, 0.0_f64);
    for draw in 0..draws {
        let target = Array2::from_shape_fn((rows, 4), |(row, column)| {
            let index = 1000 + 2 * (column + 4 * (row + rows * draw));
            let size = (-2.0 * uniform(index).ln()).sqrt();
            clean[[row, column]] + noise * size * (TAU * uniform(index + 1)).cos()
        });
        let fitted = |alpha: f64| {
            let mut term = start.clone();
            let (ard, tolerance) = ([vec![alpha]], term.fixed_point_tolerance());
            term.solve_fixed_point(target.view(), &lambda, &ard, tolerance).expect("fit");
            let errors = term
                .coordinate_errors(target.view(), &lambda, &ard, precision)
                .expect("errors");
            let errors = errors.into_iter().map(|own| own[0].expect("held")).collect::<Vec<_>>();
            (term, errors)
        };
        let (term, errors) = fitted(1.0e-4);
        if draw == 0 {
            for (first, second) in errors.iter().zip(fitted(1.0e-6).1) {
                assert!((first / second - 1.0).abs() < 1.0e-2, "{first} or {second}");
            }
        }
        let moves = (0..rows)
            .map(|row| TAU * (term.assignment.coords_for_slot(row, 0)[0] - planted(row)))
            .collect::<Vec<_>>();
        let shared = moves.iter().map(|angle| angle.sin()).sum::<f64>();
        let shared = shared.atan2(moves.iter().map(|angle| angle.cos()).sum::<f64>());
        for (angle, error) in moves.iter().zip(errors) {
            let own = (angle - shared).sin().atan2((angle - shared).cos()) / TAU;
            scatter += own * own;
            stated += error * error;
        }
    }
    let ratio = (scatter / stated).sqrt();
    assert!((ratio - 1.0).abs() < 0.1, "they scatter {ratio:.3} times as far as stated");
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
    let falling = |term: &SaeSupportSparseTerm, held: bool| {
        term.with_exact_hessian(target.view(), &lambda, &ard, held, |hessian| hessian.falling())
            .expect("curvature")
    };
    // A unit slope with `t = y`, which adds `n` to its square of one in the metric.
    let curvature = (1.0 - rows as f64) / (1.0 + rows as f64);
    for held in [true, false] {
        let planted = falling(&term, held).expect("the planted state curves down");
        assert!(
            (planted.curvature - curvature).abs() < 1.0e-6,
            "{:.9e} must be {curvature:.9e}",
            planted.curvature
        );
    }
    let saddle_objective = term
        .penalized_objective(target.view(), &lambda, &ard)
        .expect("saddle objective");
    let tolerance = term.fixed_point_tolerance();
    let report = term
        .solve_fixed_point(target.view(), &lambda, &ard, tolerance)
        .expect("the solve leaves the saddle");
    assert!(report.objective < saddle_objective);
    for held in [true, false] {
        assert!(falling(&term, held).is_none(), "the returned state must curve up");
    }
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
    let (t_len, beta_len) = (12, 12);
    for (reach, curves_up) in [(1.0e-2, true), (30.0, false)] {
        let target = term.reconstruct().expect("fitted") + &offset * reach;
        let dim = t_len + beta_len;
        for held in [true, false] {
            term.with_exact_hessian(target.view(), &lambda, &ard, held, |hessian| {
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
    let at = term
        .linearize(target.view(), &lambda, &ard)
        .expect("linearized fit");
    let majorizer = at.rows[0].majorizer[[0, 0]];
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
            .solve_fixed_point(target.view(), &lambda, &ard, tolerance)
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
            term.with_exact_hessian(target.view(), &lambda, &ard, true, |hessian| {
                (
                    sae_inner(&hessian.at.gradient(), &direction),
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
        }],
        vec![vec![0]; n],
        start.clone(),
    )
    .expect("state");
    let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let ard = vec![vec![0.0_f64; 3]];
    let tolerance = term.fixed_point_tolerance();
    term.solve_coordinates(target.view(), &ard)
        .expect("a Riemannian stationary sphere row certifies");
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
    let gradient = hessian.at.gradient();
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
/// its value, for rows that share atoms of different shapes. No penalty reaches the constants, and
/// every row uses the same atoms, so only the sum of their constants shows. The last circle has
/// no rows, so its constant does not show at all, and the rest of it only in its penalty.
///
/// From probes the value is another one, but the slopes must be its own. Over all unit vectors
/// the mean is the trace, so there everything must be as without probes.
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
                let start = Array2::from_shape_fn((1, *d), |(_, axis)| {
                    f64::from(u8::from(axis == 0))
                });
                let (phi, jet) = evaluator.evaluate(start.view()).expect("evaluate");
                let mut penalty = Array2::<f64>::eye(*width);
                penalty[[0, 0]] = 0.0;
                SaeManifoldAtom::new_with_provided_function_gram(
                    "shape",
                    kind.clone(),
                    *d,
                    phi,
                    jet,
                    decoder,
                    penalty,
                )
                .expect("atom")
                .with_basis_second_jet(Arc::clone(evaluator))
            })
            .collect::<Vec<_>>();
        let specs = shapes
            .iter()
            .map(|(kind, d, _, _)| SaeAssignmentAtomSpec {
                latent_dim: *d,
                manifold: kind.latent_manifold(*d),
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
        let at = term
            .linearize(target.view(), &lambda, &ard)
            .expect("linearized fit");
        let shape = (at.gram.nrows(), p);
        let width = shape.0 * p;
        let units = (0..width)
            .map(|index| {
                let mut unit = Array2::<f64>::zeros(shape);
                unit[[index / p, index % p]] = (width as f64).sqrt();
                unit
            })
            .collect::<Vec<_>>();
        let all = |starts: &[Array2<f64>]| {
            let found = term.evidence_from(&at, &lambda, starts).expect("evidence");
            let slopes = found.penalties.iter().chain(found.priors.iter().flatten());
            let slopes = slopes.copied().collect::<Vec<_>>();
            [
                ("state", flat(&found.state).to_vec()),
                ("adjoint", flat(&found.adjoint).to_vec()),
                ("slope", slopes.iter().map(|slope| slope.log_det).collect()),
                ("response", slopes.iter().map(|slope| slope.response).collect()),
                // The symmetry of a sphere counts as a constant with probes, and not without.
                ("value", vec![if with_sphere { 0.0 } else { found.reduced_log_det }]),
            ]
        };
        let mut apart = Vec::new();
        for ((name, held), (_, probed)) in all(&[]).into_iter().zip(all(&units)) {
            for (index, (held, probed)) in held.iter().zip(probed).enumerate() {
                if !((held - probed).abs() <= 1.0e-5 * (1.0 + held.abs())) {
                    apart.push(format!("{name} {index}: {held:.9e}, from probes {probed:.9e}"));
                }
            }
        }
        assert!(apart.is_empty(), "with sphere {with_sphere}:\n{}", apart.join("\n"));
        for starts in [Vec::new(), vec![probe(shape, 0), probe(shape, 1)]] {
            let evidence = |term: &SaeSupportSparseTerm, lambda: &[f64], ard: &[Vec<f64>]| {
                let at = term
                    .linearize(target.view(), lambda, ard)
                    .expect("linearized fit");
                term.evidence_from(&at, lambda, &starts).expect("evidence")
            };
            let value = |term: &SaeSupportSparseTerm, lambda: &[f64], ard: &[Vec<f64>]| {
                let evidence = evidence(term, lambda, ard);
                evidence.row_log_det + evidence.reduced_log_det
            };
            let here = evidence(&term, &lambda, &ard);
            assert_eq!(here.idle, used * p);
            if !with_sphere && starts.is_empty() {
                let dense = term.with_exact_hessian(target.view(), &lambda, &ard, true, dense_hessian);
                let (values, _) = dense.eigh(Side::Lower).expect("dense spectrum");
                let mut values = values.to_vec();
                values.sort_by(f64::total_cmp);
                let (zero, seen) = values.split_at(here.idle);
                assert!(
                    zero.iter().all(|value| value.abs() < 1.0e-10) && seen[0] > 1.0e-6,
                    "{values:?}"
                );
                let expected = seen.iter().map(|value| value.ln()).sum::<f64>();
                let given = here.row_log_det + here.reduced_log_det;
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
                    "with sphere {with_sphere}, {} probes, {what}: {given:.9e}, measured {measured:.9e}",
                    starts.len()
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
            for atom in 0..shapes.len() {
                let given = here.penalties[atom].log_det;
                check(format!("smoothing of atom {atom}"), given, &|step: f64| {
                    let mut lambda = lambda.clone();
                    lambda[atom] *= step.exp();
                    value(&term, &lambda, &ard)
                });
                for (axis, slope) in here.priors[atom].iter().enumerate() {
                    let what = format!("precision of atom {atom}, axis {axis}");
                    check(what, slope.log_det, &|step: f64| {
                        let mut ard = ard.clone();
                        ard[atom][axis] *= step.exp();
                        value(&term, &lambda, &ard)
                    });
                }
            }
            // Two penalized directions per output, by which the penalty's normalizer moves too.
            assert!((here.penalties[used].log_det - (2 * p) as f64).abs() < 1.0e-9);
        }
    }
}

/// gam-sae#13 — the two-atom planted-null fixture. A degree-2 patch atom whose slope row
/// carries no penalty (stiffness `[0, 0, 8]`) shares every row with a degree-1 patch whose
/// slope is penalized (stiffness `[0, 1]`). The target is the term's own decode, so the
/// data fit starts exact. The row-varying decode the data pin is `β₁t + γ₁u`, and the map
/// `(t, β₁) → (t/b, bβ₁)` holds it fixed at every `b`, while the priors see `b`: the ARD
/// energy `½αΣt²` falls as `b⁻²` and atom 0's slope penalty is zero at every `b`. Atom 1 is
/// the control: its slope penalty grows as `b²`, so its slide must stop at the stationarity
/// `αΣu² = λγ₁²`, as in `the_priors_choose_among_affine_coordinates_2576`.
///
/// `quad` is atom 0's planted quadratic coefficient. `0` plants data straight along the
/// atom — the orbit's energy `½αΣt²b⁻²` then has no minimum. Otherwise the quadratic row
/// grows as `b²` against stiffness `κ = 8`, and a minimum sits at
/// `b⁶ = αΣt²/(2λκβ₂²)` from any state on the orbit. `slide` starts the state slid by
/// `b = slide`: atom 0's coordinates divided, its decoder rows multiplied.
fn gauge_null_slope_fixture_13(
    quad: f64,
    slide: f64,
) -> (SaeSupportSparseTerm, Array2<f64>, Vec<f64>, Vec<Vec<f64>>) {
    let rows = 8usize;
    let (alpha, lambda) = (1.0, 0.5);
    let patch2: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch"));
    let patch1: Arc<dyn SaeBasisSecondJet> =
        Arc::new(EuclideanPatchEvaluator::new(1, 1).expect("patch"));
    let (phi2, jet2) = patch2.evaluate(array![[0.0]].view()).expect("evaluate");
    let (phi1, jet1) = patch1.evaluate(array![[0.0]].view()).expect("evaluate");
    let atoms = vec![
        SaeManifoldAtom::new_with_provided_function_gram(
            "null-slope",
            SaeAtomBasisKind::EuclideanPatch,
            1,
            phi2,
            jet2,
            array![[0.3], [2.0 * slide], [quad * slide * slide]],
            Array2::from_diag(&array![0.0, 0.0, 8.0]),
        )
        .expect("atom")
        .with_basis_second_jet(patch2),
        SaeManifoldAtom::new_with_provided_function_gram(
            "control-slope",
            SaeAtomBasisKind::Linear,
            1,
            phi1,
            jet1,
            array![[-0.2], [0.5]],
            Array2::from_diag(&array![0.0, 1.0]),
        )
        .expect("atom")
        .with_basis_second_jet(patch1),
    ];
    let state = SaeAssignmentState::from_topk_support_heterogeneous(
        rows,
        2,
        2,
        vec![SaeAssignmentAtomSpec::euclidean(1); 2],
        vec![vec![0, 1]; rows],
        (0..rows)
            .map(|row| {
                let place = (row as f64 - 3.5) / 3.5;
                vec![(2.5 + 1.5 * place) / slide, place]
            })
            .collect(),
    )
    .expect("state");
    let term = SaeSupportSparseTerm::new(atoms, state).expect("term");
    let target = term.reconstruct().expect("the planted decode");
    (
        term,
        target,
        vec![lambda, lambda],
        vec![vec![alpha], vec![alpha]],
    )
}

/// Print the terminal triple of the #13 fixture: the slid state's coordinate spread,
/// decoder row norms, data fit, and the scale derivative of the priors' energy at the
/// state the solve returned, for both atoms. `Σt²` and `β₁²` trade along the orbit, so
/// their product is the invariant the data hold; `b = √(startΣt²/Σt²)` is the slide.
fn report_gauge_terminal_13(
    label: &str,
    term: &SaeSupportSparseTerm,
    target: ArrayView2<'_, f64>,
    start_sum_t2: f64,
    report: &SaeSupportFixedPointReport,
    tolerance: f64,
    iterate_scale: f64,
) {
    let residual = term.raw_residual(target).expect("residual");
    let worst = residual
        .iter()
        .fold(0.0_f64, |worst, value| worst.max(value.abs()));
    let t: Vec<f64> = (0..term.n_obs())
        .map(|row| term.assignment.coords_for_slot(row, 0)[0])
        .collect();
    let u: Vec<f64> = (0..term.n_obs())
        .map(|row| term.assignment.coords_for_slot(row, 1)[0])
        .collect();
    let sum_t = t.iter().sum::<f64>();
    let sum_t2 = t.iter().map(|value| value * value).sum::<f64>();
    let sum_u2 = u.iter().map(|value| value * value).sum::<f64>();
    let beta = term.atoms[0].decoder_coefficients();
    let gamma = term.atoms[1].decoder_coefficients();
    let (b1, b2) = (beta[[1, 0]], beta[[2, 0]]);
    let g1 = gamma[[1, 0]].abs();
    let g1_sign = gamma[[1, 0]].signum();
    // d(energy)/d(ln b) of atom 0 and of the control, as in the #2576 test.
    let scale0 = -sum_t2 + 8.0 * b2 * b2;
    let shift0 = -sum_t;
    let scale1 = -sum_u2 + 0.5 * g1 * g1;
    let slide = (start_sum_t2 / sum_t2).sqrt();
    let decode = term.reconstruct().expect("decode");
    println!(
        "{label}: rounds {r}, objective {o:.9e}, displacement {d:.3e} (tolerance {t:.3e}, \
         iterate scale {s:.3e}); slide b = {slide:.4} (start sum t2 {start_sum_t2:.3}); \
         atom 0: sum t2 {st2:.4} (t in [{tmin:.3}, {tmax:.3}]), beta1 {b1:.6}, beta2 \
         {b2:.6}, product beta1^2 sum t2 {p:.6}; atom 1: sum u2 {su2:.4}, gamma1 {g1:.6}; \
         data fit {worst:.3e}; scale derivative atom 0 {scale0:.6}, atom 1 {scale1:.6}, \
         shift derivative atom 0 {shift0:.6}",
        r = report.iterations,
        o = report.objective,
        d = report.newton_displacement.max_abs(),
        t = tolerance,
        s = iterate_scale,
        st2 = sum_t2,
        tmin = t.iter().cloned().fold(f64::INFINITY, f64::min),
        tmax = t.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
        p = b1 * b1 * sum_t2,
        su2 = sum_u2,
    );
    println!(
        "{label}: terminal t = {t:?}; terminal u = {u:?}; beta0 {b0:.6}, gamma0 {g0:.6}; \
         beta2 {b2e:.3e}; per-row target = {target_row:?}; per-row decode = {decode_row:?}",
        b0 = beta[[0, 0]],
        g0 = gamma[[0, 0]],
        b2e = b2,
        target_row = target.column(0).to_vec(),
        decode_row = decode.column(0).to_vec(),
    );
    println!(
        "{label}: signed gamma1 {g1_signed:.6e}",
        g1_signed = g1_sign * g1,
    );
}

/// gam-sae#13 regime A — data straight along the planted-null atom: the orbit has no
/// minimum, so the receipt is where the solve stops and what it reports there. Asserts
/// only the wiring invariant (the data fit stays exact); the printed state is the
/// measurement.
#[test]
fn gauge_null_slope_straight_data_terminal_13() {
    for slide in [1.0, 4.0] {
        let (mut term, target, lambda, ard) = gauge_null_slope_fixture_13(0.0, slide);
        let start_sum_t2: f64 = (0..term.n_obs())
            .map(|row| {
                let t = term.assignment.coords_for_slot(row, 0)[0];
                t * t
            })
            .sum();
        let tolerance = term.fixed_point_tolerance();
        let label = format!("#13 straight data, quad 0, start slide {slide}");
        match term.solve_fixed_point(target.view(), &lambda, &ard, tolerance) {
            Ok(report) => {
                report_gauge_terminal_13(
                    &label,
                    &term,
                    target.view(),
                    start_sum_t2,
                    &report,
                    tolerance,
                    term.parameter_iterate_scale(),
                );
                let residual = term.raw_residual(target.view()).expect("residual");
                let worst = residual
                    .iter()
                    .fold(0.0_f64, |worst, value| worst.max(value.abs()));
                assert!(worst < 1.0e-6, "the data fit broke: {worst:.3e}");
            }
            Err(error) => println!("{label}: the solve refused: {error}"),
        }
    }
}

/// gam-sae#13 regime B — data curved along the planted-null atom: the quadratic row
/// against stiffness 8 makes a minimum at `b⁶ = Σt²/(8β₂²)` from any state on the orbit.
/// The receipt is whether the solve's terminal state sits there.
#[test]
fn gauge_null_slope_curved_data_terminal_13() {
    for slide in [1.0, 4.0] {
        let (mut term, target, lambda, ard) = gauge_null_slope_fixture_13(0.4, slide);
        let start_sum_t2: f64 = (0..term.n_obs())
            .map(|row| {
                let t = term.assignment.coords_for_slot(row, 0)[0];
                t * t
            })
            .sum();
        let tolerance = term.fixed_point_tolerance();
        let label = format!("#13 curved data, quad 0.4, start slide {slide}");
        match term.solve_fixed_point(target.view(), &lambda, &ard, tolerance) {
            Ok(report) => {
                report_gauge_terminal_13(
                    &label,
                    &term,
                    target.view(),
                    start_sum_t2,
                    &report,
                    tolerance,
                    term.parameter_iterate_scale(),
                );
                let b2 = term.atoms[0].decoder_coefficients()[[2, 0]];
                let sum_t2: f64 = (0..term.n_obs())
                    .map(|row| {
                        let t = term.assignment.coords_for_slot(row, 0)[0];
                        t * t
                    })
                    .sum();
                let stationarity_b = (sum_t2 / (8.0 * b2 * b2)).powf(1.0 / 6.0);
                println!(
                    "{label}: stationarity needs a further b of {stationarity_b:.4} from \
                     the terminal state",
                );
                let residual = term.raw_residual(target.view()).expect("residual");
                let worst = residual
                    .iter()
                    .fold(0.0_f64, |worst, value| worst.max(value.abs()));
                assert!(worst < 1.0e-6, "the data fit broke: {worst:.3e}");
            }
            Err(error) => println!("{label}: the solve refused: {error}"),
        }
    }
}

/// gam-sae#13, single atom — the two-atom fixture's control atom dies into the null-slope
/// atom's row, so the airtight receipt is one degree-2 patch alone (stiffness `[0, 0, 8]`,
/// `quad` straight or curved), its own decode as the target. There is no other atom to
/// absorb anything: whatever the solve returns is the single-atom landscape's answer.
#[test]
fn gauge_null_slope_single_atom_terminal_13() {
    for quad in [0.0, 0.4] {
        let rows = 8usize;
        let (alpha, lambda) = (1.0, 0.5);
        let patch2: Arc<dyn SaeBasisSecondJet> =
            Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("patch"));
        let (phi, jet) = patch2.evaluate(array![[0.0]].view()).expect("evaluate");
        let atoms = vec![SaeManifoldAtom::new_with_provided_function_gram(
            "alone",
            SaeAtomBasisKind::EuclideanPatch,
            1,
            phi,
            jet,
            array![[0.3], [2.0], [quad]],
            Array2::from_diag(&array![0.0, 0.0, 8.0]),
        )
        .expect("atom")
        .with_basis_second_jet(patch2)];
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            rows,
            1,
            1,
            vec![SaeAssignmentAtomSpec::euclidean(1)],
            vec![vec![0]; rows],
            (0..rows)
                .map(|row| vec![2.5 + 1.5 * (row as f64 - 3.5) / 3.5])
                .collect(),
        )
        .expect("state");
        let mut term = SaeSupportSparseTerm::new(atoms, state).expect("term");
        let target = term.reconstruct().expect("the planted decode");
        let start_sum_t2: f64 = (0..term.n_obs())
            .map(|row| {
                let t = term.assignment.coords_for_slot(row, 0)[0];
                t * t
            })
            .sum();
        let tolerance = term.fixed_point_tolerance();
        let label = format!("#13 single atom, quad {quad}");
        match term.solve_fixed_point(target.view(), &[lambda], &[vec![alpha]], tolerance) {
            Ok(report) => {
                let t: Vec<f64> = (0..term.n_obs())
                    .map(|row| term.assignment.coords_for_slot(row, 0)[0])
                    .collect();
                let sum_t2 = t.iter().map(|value| value * value).sum::<f64>();
                let beta = term.atoms[0].decoder_coefficients();
                let residual = term.raw_residual(target.view()).expect("residual");
                let worst = residual
                    .iter()
                    .fold(0.0_f64, |worst, value| worst.max(value.abs()));
                let slide = (start_sum_t2 / sum_t2).sqrt();
                println!(
                    "{label}: rounds {r}, objective {o:.9e}, displacement {d:.3e} \
                     (tolerance {tolerance:.3e}, iterate scale {s:.3e}); slide b = {slide:.4}; \
                     sum t2 {sum_t2:.6e}, beta1 {b1:.6}, beta2 {b2:.6e}; terminal t = {t:?}; \
                     data fit {worst:.3e}",
                    r = report.iterations,
                    o = report.objective,
                    d = report.newton_displacement.max_abs(),
                    s = term.parameter_iterate_scale(),
                    b1 = beta[[1, 0]],
                    b2 = beta[[2, 0]],
                );
                assert!(worst < 1.0e-6, "the data fit broke: {worst:.3e}");
            }
            Err(error) => println!("{label}: the solve refused: {error}"),
        }
    }
}
