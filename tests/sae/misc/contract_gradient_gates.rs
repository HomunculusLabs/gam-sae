//! The analytic SAE gradient is the differential of the penalized objective.

use gam_sae::manifold::{
    AssignmentMode, EuclideanPatchEvaluator, LatentManifold, PeriodicHarmonicEvaluator,
    SaeAssignment, SaeAtomBasisKind, SaeBasisEvaluator, SaeManifoldAtom, SaeManifoldRho,
    SaeManifoldTerm,
};
use ndarray::{Array1, Array2, array};
use std::sync::Arc;

const FD_STEP: f64 = 5.0e-6;
const REL_TOL: f64 = 1.0e-5;
const REL_FLOOR: f64 = 1.0e-8;
const ABS_TOL: f64 = 1.0e-9;

struct GradientChannel {
    name: &'static str,
    analytic: Vec<f64>,
    fd: Vec<f64>,
}

/// Every way `channel` breaks the contract, one line each.
fn channel_violations(row: &str, channel: &GradientChannel, rel_tol: f64) -> Vec<String> {
    if channel.analytic.len() != channel.fd.len() {
        return vec![format!(
            "{row}/{} length mismatch: analytic={} fd={}",
            channel.name,
            channel.analytic.len(),
            channel.fd.len()
        )];
    }
    let mut violations = Vec::new();
    for idx in 0..channel.analytic.len() {
        let analytic = channel.analytic[idx];
        let fd = channel.fd[idx];
        if !(analytic.is_finite() && fd.is_finite()) {
            violations.push(format!(
                "{row}/{}[{idx}] non-finite: analytic={analytic:.12e} fd={fd:.12e}",
                channel.name
            ));
            continue;
        }
        let rel = (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(REL_FLOOR);
        let abs = (analytic - fd).abs();
        if !(abs < ABS_TOL || rel < rel_tol) {
            violations.push(format!(
                "{row}/{}[{idx}] gradient is not the differential of the value: \
                 analytic={analytic:.12e} fd={fd:.12e} abs={abs:.3e} rel={rel:.3e} (bar={rel_tol:.1e})",
                channel.name
            ));
        }
    }
    violations
}

#[test]
fn sae_gradient_is_differential_contract_gate() {
    let rows: [(&str, fn() -> Vec<GradientChannel>); 2] = [
        ("sae/euclidean-line", sae_euclidean_line_row),
        ("sae/k2-periodic-overlap", sae_k2_periodic_overlap_row),
    ];
    // Every row is evaluated before the gate asserts, so one red row cannot hide
    // whether the other holds.
    let mut violations = Vec::new();
    for (name, run) in rows {
        let channels = run();
        if channels.is_empty() {
            violations.push(format!("{name} must report at least one gradient channel"));
        }
        for channel in channels {
            violations.extend(channel_violations(name, &channel, REL_TOL));
        }
    }
    assert!(
        violations.is_empty(),
        "{} gradient contract violation(s):\n{}",
        violations.len(),
        violations.join("\n")
    );
}

fn warm_sae(term: &mut SaeManifoldTerm, z: &Array2<f64>, rho: &mut SaeManifoldRho) {
    for step in 0..4 {
        let loss = term
            .run_joint_fit_arrow_schur(z.view(), rho, None, 1, 1.0, 1.0e-6, 1.0e-6)
            .unwrap_or_else(|err| panic!("SAE warm step {step} failed: {err}"));
        assert!(
            loss.total().is_finite(),
            "SAE warm step {step} returned non-finite loss"
        );
    }
}

fn sae_value(term: &SaeManifoldTerm, z: &Array2<f64>, rho: &SaeManifoldRho) -> f64 {
    term.penalized_objective_total(z.view(), rho, None, 1.0)
        .expect("SAE penalized objective")
}

fn set_coord(term: &mut SaeManifoldTerm, atom: usize, row: usize, axis: usize, value: f64) {
    let mut coords = term.assignment.coords[atom].as_matrix();
    coords[[row, axis]] = value;
    term.assignment.coords[atom].set_flat(Array1::from_iter(coords.iter().copied()).view());
    term.atoms[atom]
        .refresh_basis(coords.view())
        .expect("refresh perturbed SAE coordinates");
}

/// Central difference of the SAE penalized objective along one input of `term`, taken on
/// `term` itself and restored afterwards. `assemble_arrow_schur` freezes the decoder-repulsion,
/// barrier-coactivation and amplitude-barrier gates on the term it assembles, and the gradient
/// it returns differentiates the objective under those frozen gates. `SaeManifoldTerm::clone`
/// drops all three gates, so a clone prices the separation barrier from live routing: a
/// different objective, carrying a logit derivative the frozen-gate gradient deliberately
/// omits (#1625, c3183566a).
fn sae_central_difference(
    term: &mut SaeManifoldTerm,
    z: &Array2<f64>,
    rho: &SaeManifoldRho,
    base: f64,
    h: f64,
    mut set: impl FnMut(&mut SaeManifoldTerm, f64),
) -> f64 {
    set(term, base + h);
    let plus = sae_value(term, z, rho);
    set(term, base - h);
    let minus = sae_value(term, z, rho);
    set(term, base);
    (plus - minus) / (2.0 * h)
}

fn sae_euclidean_line_fixture() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 72usize;
    let p = 6usize;
    let mut coords = Array2::<f64>::zeros((n, 1));
    let mut z = Array2::<f64>::zeros((n, p));
    for row in 0..n {
        let u = -1.0 + 2.0 * row as f64 / (n as f64 - 1.0);
        coords[[row, 0]] = 2.5 + 3.0 * u;
        for col in 0..p {
            let phase = (row * (col + 3)) as f64;
            z[[row, col]] = 0.08 * ((col % 3) as f64 - 1.0)
                + (0.35 + 0.07 * col as f64) * u
                + 0.04 * (phase.sin() + 0.5 * (0.37 * phase).cos());
        }
    }

    let evaluator = Arc::new(EuclideanPatchEvaluator::new(1, 2).expect("evaluator"));
    let (phi, jet) = evaluator.evaluate(coords.view()).expect("basis");
    let m = phi.ncols();
    let smooth_penalty =
        gam::test_support::coefficient_difference_penalty(m, 2);
    let atom = SaeManifoldAtom::new_with_provided_function_gram(
        "contract-line",
        SaeAtomBasisKind::EuclideanPatch,
        1,
        phi,
        jet,
        Array2::<f64>::zeros((m, p)),
        smooth_penalty,
    )
    .expect("atom")
    .with_basis_second_jet(evaluator);
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        Array2::<f64>::zeros((n, 1)),
        vec![coords],
        vec![LatentManifold::Euclidean],
        AssignmentMode::softmax(1.0),
    )
    .expect("assignment");
    let mut term = SaeManifoldTerm::new(vec![atom], assignment).expect("term");
    let rho = SaeManifoldRho::new(0.0, (0.01_f64).ln(), vec![Array1::<f64>::zeros(1)]);
    // The joint fit refuses an identically zero decoder (it has no column space
    // to install a frame from), so the line is seeded from the data, as that
    // refusal directs (gam#4582).
    term.refit_decoder_least_squares_at_current_state(z.view(), Some(&rho))
        .expect("seed the line's decoder from the data");
    (term, z, rho)
}

fn sae_euclidean_line_row() -> Vec<GradientChannel> {
    let (mut term, z, mut rho) = sae_euclidean_line_fixture();
    warm_sae(&mut term, &z, &mut rho);
    let sys = term
        .assemble_arrow_schur(z.view(), &rho, None)
        .expect("SAE line assemble");
    assert_eq!(
        sys.k,
        term.beta_dim(),
        "line row must stay in full beta coordinates"
    );

    let coord_probes = [3usize, 35, 68];
    let mut coord_an = Vec::new();
    let mut coord_fd = Vec::new();
    for row in coord_probes {
        let base = term.assignment.coords[0].as_matrix()[[row, 0]];
        coord_an.push(sys.rows[row].gt[0]);
        coord_fd.push(sae_central_difference(
            &mut term,
            &z,
            &rho,
            base,
            FD_STEP,
            |t, v| set_coord(t, 0, row, 0, v),
        ));
    }

    let decoder_probes = [(0usize, 0usize), (0, 2), (0, 5)];
    let mut decoder_an = Vec::new();
    let mut decoder_fd = Vec::new();
    let p = term.output_dim();
    for (basis_col, out_col) in decoder_probes {
        let beta_idx = basis_col * p + out_col;
        let base = term.atoms[0].decoder_coefficients()[[basis_col, out_col]];
        decoder_an.push(sys.gb[beta_idx]);
        decoder_fd.push(sae_central_difference(
            &mut term,
            &z,
            &rho,
            base,
            FD_STEP,
            |t, v| t.atoms[0].decoder_coefficients_mut()[[basis_col, out_col]] = v,
        ));
    }

    vec![
        GradientChannel {
            name: "coords",
            analytic: coord_an,
            fd: coord_fd,
        },
        GradientChannel {
            name: "decoder",
            analytic: decoder_an,
            fd: decoder_fd,
        },
    ]
}

fn softmax2(logit0: f64, logit1: f64, temperature: f64) -> [f64; 2] {
    let m = logit0.max(logit1);
    let e0 = ((logit0 - m) / temperature).exp();
    let e1 = ((logit1 - m) / temperature).exp();
    let denom = e0 + e1;
    [e0 / denom, e1 / denom]
}

fn sae_k2_fixture() -> (SaeManifoldTerm, Array2<f64>, SaeManifoldRho) {
    let n = 36usize;
    let p = 3usize;
    let m = 3usize;
    let temperature = 0.9;
    let evaluator = Arc::new(PeriodicHarmonicEvaluator::new(m).expect("periodic evaluator"));
    let weights = [
        [
            [0.10, -0.05, 0.03],
            [0.35, -0.20, 0.12],
            [-0.16, 0.18, 0.08],
        ],
        [
            [-0.08, 0.04, 0.06],
            [0.22, 0.10, -0.18],
            [0.11, -0.24, 0.15],
        ],
    ];
    let mut logits = Array2::<f64>::zeros((n, 2));
    let mut coords = vec![Array2::<f64>::zeros((n, 1)), Array2::<f64>::zeros((n, 1))];
    let mut target = Array2::<f64>::zeros((n, p));
    for row in 0..n {
        let phase = (row as f64 + 0.35) / n as f64;
        coords[0][[row, 0]] = phase;
        coords[1][[row, 0]] = (phase + 0.21).fract();
        logits[[row, 0]] = if row % 2 == 0 { 0.8 } else { -0.6 };
        let assignments = softmax2(logits[[row, 0]], logits[[row, 1]], temperature);
        for atom in 0..2 {
            let theta = std::f64::consts::TAU * coords[atom][[row, 0]];
            let basis = [1.0, theta.sin(), theta.cos()];
            for out_col in 0..p {
                for basis_col in 0..m {
                    target[[row, out_col]] +=
                        assignments[atom] * basis[basis_col] * weights[atom][basis_col][out_col];
                }
            }
        }
    }

    let mut atoms = Vec::new();
    for atom_idx in 0..2 {
        let (phi, jet) = evaluator
            .evaluate(coords[atom_idx].view())
            .expect("periodic basis");
        let decoder = Array2::from_shape_fn((m, p), |(basis_col, out_col)| {
            weights[atom_idx][basis_col][out_col]
        });
        atoms.push(
            SaeManifoldAtom::new_with_provided_function_gram(
                format!("k2_{atom_idx}"),
                SaeAtomBasisKind::Periodic,
                1,
                phi,
                jet,
                decoder,
                Array2::<f64>::eye(m),
            )
            .expect("periodic atom")
            .with_basis_second_jet(evaluator.clone()),
        );
    }
    let assignment = SaeAssignment::from_blocks_with_mode_and_manifolds(
        logits,
        coords,
        vec![LatentManifold::Circle { period: 1.0 }; 2],
        AssignmentMode::softmax(temperature),
    )
    .expect("K2 assignment");
    let term = SaeManifoldTerm::new(atoms, assignment).expect("K2 term");
    let rho = SaeManifoldRho::new(-6.0, -6.0, vec![array![-6.0], array![-6.0]]);
    (term, target, rho)
}

fn sae_k2_periodic_overlap_row() -> Vec<GradientChannel> {
    let (mut term, z, mut rho) = sae_k2_fixture();
    warm_sae(&mut term, &z, &mut rho);
    let sys = term
        .assemble_arrow_schur(z.view(), &rho, None)
        .expect("SAE K2 assemble");

    let mut logit_an = Vec::new();
    let mut logit_fd = Vec::new();
    for row in [0usize, 11, 28] {
        let analytic = sys.rows[row].gt[0];
        logit_an.push(analytic);
        let central = |term: &mut SaeManifoldTerm, h: f64| {
            let base = term.assignment.logits[[row, 0]];
            sae_central_difference(term, &z, &rho, base, h, |t, v| {
                t.assignment.logits[[row, 0]] = v;
            })
        };
        let fd = central(&mut term, FD_STEP);
        logit_fd.push(fd);

        // #2228 step sweep, emitted ONLY when this channel already misses the
        // bar, so a passing run pays nothing. The three explanations for an
        // analytic/FD gap scale differently in `h`, which is what makes this
        // decisive rather than suggestive:
        //
        //   missing term      rel is FLAT in h
        //   truncation        rel shrinks like h^2  (genuine FD error)
        //   inner-solve noise rel grows like 1/h    (the probit row's regime)
        //
        // The last case is why `PROBIT_REML_FD_STEP` is 200x `FD_STEP`: a wider
        // step divides a fixed noise floor by a bigger number. This row carries
        // the TIGHT step and the TIGHT bar while its value comes from
        // `penalized_quasi_laplace_criterion`, whose inner solve #2228 records
        // as frequently non-convergent -- so which regime it is in decides
        // whether the bar is miscalibrated or the gradient is wrong.
        let rel = (analytic - fd).abs() / analytic.abs().max(fd.abs()).max(REL_FLOOR);
        if rel >= REL_TOL {
            let coarse = central(&mut term, FD_STEP * 10.0);
            let fine = central(&mut term, FD_STEP / 10.0);
            let rel_of = |v: f64| (analytic - v).abs() / analytic.abs().max(v.abs()).max(REL_FLOOR);
            eprintln!(
                "[FD-SWEEP #2228] sae/k2-periodic-overlap/logits row={row} \
                 analytic={analytic:.12e} | h={:.1e} rel={:.3e} | h={:.1e} rel={:.3e} \
                 | h={:.1e} rel={:.3e} -- flat=missing term, ~h^2=truncation, ~1/h=noise floor",
                FD_STEP * 10.0,
                rel_of(coarse),
                FD_STEP,
                rel,
                FD_STEP / 10.0,
                rel_of(fine),
            );
        }
    }

    let mut coord_an = Vec::new();
    let mut coord_fd = Vec::new();
    for (row, atom, local_pos) in [(4usize, 0usize, 1usize), (17, 1, 2), (31, 0, 1)] {
        let base = term.assignment.coords[atom].as_matrix()[[row, 0]];
        coord_an.push(sys.rows[row].gt[local_pos]);
        coord_fd.push(sae_central_difference(
            &mut term,
            &z,
            &rho,
            base,
            FD_STEP,
            |t, v| set_coord(t, atom, row, 0, v),
        ));
    }

    let mut decoder_an = Vec::new();
    let mut decoder_fd = Vec::new();
    let p = term.output_dim();
    let per_atom_beta = term.atoms[0].decoder_coefficients().len();
    for (atom, basis_col, out_col) in [(0usize, 1usize, 1usize), (1, 2, 2), (1, 0, 0)] {
        let beta_idx = atom * per_atom_beta + basis_col * p + out_col;
        let base = term.atoms[atom].decoder_coefficients()[[basis_col, out_col]];
        decoder_an.push(sys.gb[beta_idx]);
        decoder_fd.push(sae_central_difference(
            &mut term,
            &z,
            &rho,
            base,
            FD_STEP,
            |t, v| t.atoms[atom].decoder_coefficients_mut()[[basis_col, out_col]] = v,
        ));
    }

    vec![
        GradientChannel {
            name: "logits",
            analytic: logit_an,
            fd: logit_fd,
        },
        GradientChannel {
            name: "coords",
            analytic: coord_an,
            fd: coord_fd,
        },
        GradientChannel {
            name: "decoder",
            analytic: decoder_an,
            fd: decoder_fd,
        },
    ]
}
