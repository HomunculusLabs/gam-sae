//! The support-sparse term recovers planted shapes at `K <= P`: one circle, two circles
//! present in every row, a sphere, a torus, and dictionaries of circles of which each row
//! holds a few. Every fit starts cold, runs through [`fit_sae_support_sparse`] and is
//! scored by its explained variance and by how its fitted coordinates match the planted ones,
//! because a chart can collapse behind a decent explained variance (#2691, #2027).

use super::tests::{deterministic_circle_noise, global_ev, planted_circle_data};
use super::tests_chart_collapse_2691::{circular_recovery_r2, planted_circle_cloud};
use super::tests_cocollapse_disjoint_2027::two_circle_whitened_target;
use super::*;
use crate::assignment_state::{SaeAssignmentAtomSpec, SaeAssignmentState};
use gam_linalg::utils::splitmix64_hash;
use std::f64::consts::{PI, TAU};

const SEEDS: std::ops::Range<u64> = 0..3;

fn fit(
    target: ArrayView2<'_, f64>,
    basis: &str,
    dim: usize,
    k: usize,
    random_state: u64,
) -> Result<SaeSupportSparseFit, String> {
    fit_sparse(target, basis, dim, k, k, random_state)
}

fn fit_sparse(
    target: ArrayView2<'_, f64>,
    basis: &str,
    dim: usize,
    k: usize,
    support_k: usize,
    random_state: u64,
) -> Result<SaeSupportSparseFit, String> {
    fit_sae_support_sparse(SaeSupportSparseFitRequest {
        target,
        atom_basis: vec![basis.to_string(); k],
        atom_dim: vec![dim; k],
        support_k,
        initial_smoothness: 1.0,
        random_state,
    })
}

/// A fit of circles that starts with every row on all of them, at the given turns.
fn fit_from(
    target: ArrayView2<'_, f64>,
    turns: &[Array1<f64>],
) -> Result<SaeSupportOuterReport, String> {
    let (n, k) = (target.nrows(), turns.len());
    let spec = || SaeAssignmentAtomSpec {
        latent_dim: 1,
        manifold: SaeAtomBasisKind::Periodic.latent_manifold(1),
        retraction: gam_problem::LatentRetractionRegistry::all_euclidean(),
    };
    let assignment = SaeAssignmentState::from_topk_support_heterogeneous(
        n,
        k,
        k,
        (0..k).map(|_| spec()).collect(),
        vec![(0..k as u32).collect(); n],
        (0..n).map(|row| turns.iter().map(|turns| turns[row]).collect()).collect(),
    )?;
    let seed = build_sae_support_term_seed(SaeSupportTermSeedRequest {
        assignment,
        atom_basis: vec!["periodic".to_string(); k],
        atom_dim: vec![1; k],
        output_dim: target.ncols(),
        random_state: 0,
    })?;
    run_sae_support_outer(SaeSupportOuterRequest {
        term: seed.term,
        target: &target - &target.mean_axis(ndarray::Axis(0)).ok_or("no rows")?,
        initial_smoothness: 1.0,
        ard_precisions: vec![vec![0.5]; k],
    })
    .map_err(|error| error.to_string())
}

/// The rows that use atom `atom`, and its fitted coordinates there.
fn coordinates(fit: &SaeSupportSparseFit, atom: usize) -> (Vec<usize>, Array2<f64>) {
    let assignment = &fit.outer.term.assignment;
    let (rows, slots): (Vec<usize>, Vec<usize>) = (0..assignment.n_obs())
        .filter_map(|row| {
            let support = assignment.support_indices(row);
            support.iter().position(|&own| own as usize == atom).map(|slot| (row, slot))
        })
        .unzip();
    let shape = (rows.len(), assignment.atom_coord_dim(atom));
    let coords = Array2::from_shape_fn(shape, |(index, axis)| {
        assignment.coords_for_slot(rows[index], slots[index])[axis]
    });
    (rows, coords)
}

/// How well the phases of the rows that use an atom match the planted ones.
fn phase_r2(fit: &SaeSupportSparseFit, atom: usize, theta: &Array1<f64>) -> f64 {
    let (rows, coords) = coordinates(fit, atom);
    circular_recovery_r2(&coords.column(0).to_owned(), &theta.select(ndarray::Axis(0), &rows))
}

/// Collects every case's failure, so one run reports them all, and times each case.
struct Cases {
    failed: Vec<String>,
    since: std::time::Instant,
}

impl Default for Cases {
    fn default() -> Self {
        // `RUST_LOG=debug` shows the steps of every search. Another test may have started it.
        env_logger::builder().is_test(true).try_init().ok();
        Self {
            failed: Vec::new(),
            since: std::time::Instant::now(),
        }
    }
}

impl Cases {
    fn check(&mut self, case: &str, outcome: Result<(bool, String), String>) {
        let (passed, detail) = outcome.unwrap_or_else(|error| (false, format!("refused: {error}")));
        eprintln!("RECOVERY {case}: {detail} [{:.1} s]", self.since.elapsed().as_secs_f64());
        self.since = std::time::Instant::now();
        if !passed {
            self.failed.push(format!("{case}: {detail}"));
        }
    }

    fn finish(self) {
        assert!(self.failed.is_empty(), "not recovered:\n{}", self.failed.join("\n"));
    }
}

/// The planted circles of the dense tests, at their bars: `EV > 0.95` in the plane, and a
/// phase recovery above 0.9 in `R^p` at the noise that collapsed the dense chart. The learned
/// noise variance must be the planted noise's.
#[test]
fn support_term_recovers_a_planted_circle() {
    let mut cases = Cases::default();
    for seed in SEEDS {
        for (n, sigma) in [(40usize, 0.02), (40, 0.05), (250, 0.18)] {
            let z = planted_circle_data(n, sigma);
            let theta = Array1::from_shape_fn(n, |row| TAU * row as f64 / n as f64);
            cases.check(
                &format!("plane n={n} sigma={sigma} seed={seed}"),
                fit(z.view(), "periodic", 2, 1, seed).map(|fit| {
                    let ev = global_ev(z.view(), fit.fitted.view());
                    let r2 = phase_r2(&fit, 0, &theta);
                    (ev > 0.95 && r2 > 0.9, format!("ev={ev:.4} phase_r2={r2:.4}"))
                }),
            );
        }
        for (n, p, sigma) in [(60usize, 4usize, 0.0), (70, 8, 0.352), (240, 12, 0.352)] {
            let cloud = planted_circle_cloud(n, p, 2.086, sigma);
            let noise = &cloud.z - &planted_circle_cloud(n, p, 2.086, 0.0).z;
            let noise_variance = noise.iter().map(|value| value * value).sum::<f64>()
                / noise.len() as f64;
            cases.check(
                &format!("cloud n={n} p={p} sigma={sigma} seed={seed}"),
                fit(cloud.z.view(), "periodic", 2, 1, seed).map(|fit| {
                    let ev = global_ev(cloud.z.view(), fit.fitted.view());
                    let r2 = phase_r2(&fit, 0, &cloud.theta);
                    let learned = 1.0 / fit.outer.noise_precision;
                    let scale_found =
                        sigma == 0.0 || (learned / noise_variance).ln().abs() < 0.25;
                    (
                        r2 > 0.9 && scale_found,
                        format!(
                            "ev={ev:.4} phase_r2={r2:.4} noise variance learned={learned:.3e} \
                             planted={noise_variance:.3e} outer iterations={}",
                            fit.outer.outer_iterations
                        ),
                    )
                }),
            );
        }
    }
    cases.finish();
}

/// The units of the activations are not information: the same cloud in other units must give
/// the same fit in those units, and the reported strengths must solve rows given in them.
#[test]
fn support_fit_is_the_same_in_any_units() {
    let cloud = planted_circle_cloud(120, 6, 2.086, 0.352).z;
    let reference = fit(cloud.view(), "periodic", 2, 1, 0).expect("reference fit");
    let reference_ev = global_ev(cloud.view(), reference.fitted.view());
    let mut cases = Cases::default();
    for scale in [1.0, 1.0e-4, 1.0e4] {
        let z = &cloud * scale;
        let outcome = fit(z.view(), "periodic", 2, 1, 0).and_then(|fit| {
            let ev = global_ev(z.view(), fit.fitted.view());
            let smoothing =
                (fit.outer.lambda_smooth[0] / reference.outer.lambda_smooth[0]).ln();
            let noise = (fit.outer.noise_precision * scale * scale
                / reference.outer.noise_precision)
                .ln();
            let centered = Array2::from_shape_fn(z.dim(), |(row, column)| {
                z[[row, column]] - fit.training_mean[column]
            });
            let routed = fit
                .outer
                .term
                .place_rows(
                    centered.view(),
                    &fit.outer.ard_precisions,
                    fit.outer.noise_precision,
                )
                .map_err(|error| format!("new rows: {error}"))?;
            let new_rows_ev = global_ev(centered.view(), routed.reconstruct()?.view());
            Ok((
                (ev - reference_ev).abs() < 1.0e-6
                    && smoothing.abs() < 1.0e-3
                    && noise.abs() < 1.0e-3
                    && new_rows_ev > ev - 1.0e-3,
                format!(
                    "ev={ev:.6} (reference {reference_ev:.6}) log smoothing shift={smoothing:.2e} \
                     log noise shift={noise:.2e} new rows ev={new_rows_ev:.6}"
                ),
            ))
        });
        cases.check(&format!("units x{scale:e}"), outcome);
    }
    cases.finish();
}

/// The dense tests' two whitened circles on opposite column parities (#2027). Each atom must
/// hold one of them: over four fifths of its decoder energy on that circle's columns. The dense
/// tests asked only for more than half, which two mixtures of both circles pass.
///
/// The second circle turns at twice the first one's rate. The criterion tells the two apart all
/// the same, so a fit must also score within one unit of log evidence of the fit that starts
/// from the planted phases.
#[test]
fn support_term_separates_the_two_whitened_circles() {
    let mut cases = Cases::default();
    for (n, p) in [(96usize, 16usize), (120, 96)] {
        let z = two_circle_whitened_target(n, p, 0.05);
        let mut planted = f64::NEG_INFINITY;
        let compared = fit(z.view(), "periodic", 1, 1, 0).and_then(|one| {
            let first = Array1::from_shape_fn(n, |row| row as f64 / n as f64);
            let second = first.mapv(|turn| (2.0 * turn + 0.37 / n as f64).fract());
            let truth = fit_from(z.view(), &[first, second])?;
            let fitted = truth.term.reconstruct()?;
            let centered = &z - &z.mean_axis(ndarray::Axis(0)).ok_or("no rows")?;
            planted = truth.criterion.value();
            Ok((
                true,
                format!(
                    "one atom: ev={:.4} criterion={:.3}; started from the truth: ev={:.4} \
                     criterion={planted:.3} even-column energy={:.3?}",
                    global_ev(z.view(), one.fitted.view()),
                    one.outer.criterion.value(),
                    global_ev(centered.view(), fitted.view()),
                    even_energy(&truth.term),
                ),
            ))
        });
        cases.check(&format!("whitened pair n={n} p={p}"), compared);
        for seed in SEEDS {
            cases.check(
                &format!("whitened pair n={n} p={p} seed={seed}"),
                fit(z.view(), "periodic", 2, 2, seed).map(|fit| {
                    let ev = global_ev(z.view(), fit.fitted.view());
                    let even = even_energy(&fit.outer.term);
                    let most = even.iter().copied().fold(0.0, f64::max);
                    let least = even.iter().copied().fold(1.0, f64::min);
                    let apart = even.len() == 2 && most > 0.8 && least < 0.2;
                    let criterion = fit.outer.criterion.value();
                    (
                        apart && criterion < planted + 1.0,
                        format!(
                            "ev={ev:.4} criterion={criterion:.3} even-column energy={even:.3?}"
                        ),
                    )
                }),
            );
        }
    }
    cases.finish();
}

/// The share of each atom's decoder energy on the even columns.
fn even_energy(term: &SaeSupportSparseTerm) -> Vec<f64> {
    let share = |atom: &SaeManifoldAtom| {
        let energy = atom.decoder_coefficients().mapv(|value| value * value);
        energy.slice(s![.., ..;2]).sum() / energy.sum()
    };
    term.atoms.iter().map(share).collect()
}

/// Two circles of independent phase, one per column parity. Neither can stand in for the
/// other, so each atom must hold one circle and its own phase, in over nine tenths of the
/// rows. Constants can move from one atom to the other. So one of the curves may pass
/// through zero, and a row whose point lies there does not need that atom.
#[test]
fn support_term_recovers_two_independent_circles() {
    let mut cases = Cases::default();
    for (n, p) in [(120usize, 8usize), (240, 16)] {
        // Additive recurrences of the golden and plastic ratios fill the torus evenly.
        let phase = |ratio: f64| Array1::from_shape_fn(n, |row| TAU * (row as f64 * ratio).fract());
        let phases = [phase(0.618_033_988_749_895), phase(0.754_877_666_246_693)];
        let z = Array2::from_shape_fn((n, p), |(row, column)| {
            let theta = phases[column % 2][row];
            deterministic_circle_noise(column, 0) * theta.cos()
                + deterministic_circle_noise(column, 1) * theta.sin()
                + 0.05 * deterministic_circle_noise(row, column + 7)
        });
        for seed in SEEDS {
            cases.check(
                &format!("independent pair n={n} p={p} seed={seed}"),
                fit(z.view(), "periodic", 1, 2, seed).map(|fit| {
                    let ev = global_ev(z.view(), fit.fitted.view());
                    let r2 = |atom: usize, circle: usize| phase_r2(&fit, atom, &phases[circle]);
                    let matched =
                        r2(0, 0).min(r2(1, 1)).max(r2(0, 1).min(r2(1, 0)));
                    let share = |atom: usize| coordinates(&fit, atom).0.len() as f64 / n as f64;
                    let share = share(0).min(share(1));
                    (
                        ev > 0.95 && matched > 0.9 && share > 0.9,
                        format!(
                            "ev={ev:.4} worse phase_r2={matched:.4} smaller share of rows={share:.3}"
                        ),
                    )
                }),
            );
        }
    }
    cases.finish();
}

/// The dense test's band on a sphere at its bar, `R² >= 0.5`, and a whole noisy sphere in
/// `R^6`, whose fitted directions must be the planted ones up to one rotation.
#[test]
fn support_term_recovers_a_planted_sphere() {
    let band = |i: usize, n: usize| {
        let t = i as f64 / n as f64;
        (t - 0.5, TAU * (t - 0.5))
    };
    let whole = |i: usize, n: usize| {
        let height = 1.0 - 2.0 * (i as f64 + 0.5) / n as f64;
        (height.asin(), TAU * (i as f64 * 0.618_033_988_749_895).fract())
    };
    let mut cases = Cases::default();
    for seed in SEEDS {
        for (name, n, p, sigma) in [("band", 96usize, 3usize, 0.0), ("whole", 200, 6, 0.05)] {
            let directions = Array2::from_shape_fn((n, 3), |(row, axis)| {
                let (lat, lon) = if name == "band" { band(row, n) } else { whole(row, n) };
                [lat.cos() * lon.cos(), lat.cos() * lon.sin(), lat.sin()][axis]
            });
            let frame = Array2::from_shape_fn((3, p), |(axis, column)| {
                if p == 3 {
                    f64::from(axis == column)
                } else {
                    deterministic_circle_noise(column, axis)
                }
            });
            let z = directions.dot(&frame)
                + Array2::from_shape_fn((n, p), |(row, column)| {
                    sigma * deterministic_circle_noise(row, column + 7)
                });
            cases.check(
                &format!("sphere {name} n={n} p={p} seed={seed}"),
                fit(z.view(), "sphere", 2, 1, seed).and_then(|fit| {
                    let ev = global_ev(z.view(), fit.fitted.view());
                    // The nuclear norm of the cross moment is the mean cosine between the
                    // planted and fitted directions after the best rotation or reflection.
                    let cross = coordinates(&fit, 0).1.t().dot(&directions) / n as f64;
                    let (squares, _) = cross
                        .t()
                        .dot(&cross)
                        .eigh(Side::Lower)
                        .map_err(|error| format!("{error:?}"))?;
                    let cosine = squares.iter().map(|value| value.max(0.0).sqrt()).sum::<f64>();
                    let recovered = if name == "band" {
                        ev >= 0.5
                    } else {
                        ev > 0.95 && cosine > 0.95
                    };
                    Ok((recovered, format!("ev={ev:.4} mean cosine={cosine:.4}")))
                }),
            );
        }
    }
    cases.finish();
}

/// The dense fixtures' single shapes at their bars: a circle with a second harmonic, drawn by
/// a flat two-dimensional chart and by one periodic harmonic (`R² > 0.9`), and a torus, drawn
/// by one torus atom and by two periodic atoms on overlapping planes (`R² >= 0.5`).
#[test]
fn support_term_recovers_the_circle_and_torus_fixtures() {
    let circle = Array2::from_shape_fn((180, 24), |(row, column)| {
        let theta = TAU * (row as f64 * 0.061_803 + 0.13).fract();
        let signal = match column {
            0 => theta.cos(),
            1 => theta.sin(),
            2 => 0.4 * (2.0 * theta).cos(),
            _ => 0.0,
        };
        signal + 0.03 * deterministic_circle_noise(row, column)
    });
    let phases = |row: usize| {
        (
            TAU * (row as f64 * 0.137).fract(),
            TAU * (row as f64 * 0.241 + 0.13).fract(),
        )
    };
    let torus = Array2::from_shape_fn((300, 4), |(row, column)| {
        let (a, b) = phases(row);
        [
            a.sin() + 0.3 * b.cos(),
            a.cos() + 0.2 * (a + b).sin(),
            b.sin(),
            0.5 * (a - b).cos(),
        ][column]
    });
    let circles = Array2::from_shape_fn((600, 8), |(row, column)| {
        let (a, b) = phases(row);
        [a.cos(), a.sin(), b.cos(), b.sin()]
            .iter()
            .enumerate()
            .map(|(term, value)| value / (1 + (column + term) % 7) as f64)
            .sum()
    });
    let mut cases = Cases::default();
    for seed in SEEDS {
        for (name, z, basis, dim, k, bar) in [
            ("circle in a flat chart", &circle, "euclidean", 2, 1, 0.9),
            ("circle in one harmonic", &circle, "periodic", 1, 1, 0.9),
            ("torus atom", &torus, "torus", 2, 1, 0.5),
            ("torus as two circles", &circles, "periodic", 5, 2, 0.5),
        ] {
            cases.check(
                &format!("fixture {name} seed={seed}"),
                fit(z.view(), basis, dim, k, seed).map(|fit| {
                    let ev = global_ev(z.view(), fit.fitted.view());
                    (ev > bar, format!("ev={ev:.4}"))
                }),
            );
        }
    }
    cases.finish();
}

/// More circles than columns, one in each row, on random planes that meet at any angle. Every
/// circle must own one atom: over nine tenths of its rows, at the planted angles.
#[test]
fn support_term_recovers_more_circles_than_columns() {
    let mut cases = Cases::default();
    for (n, p, k) in [(400, 4, 5), (600, 5, 6)] {
        for seed in SEEDS {
            let normal = |stream: usize, index: usize| {
                let (radius, turn) = (uniform(index, 2 * stream), uniform(index, 2 * stream + 1));
                (-2.0 * (1.0 - radius).ln()).sqrt() * (TAU * turn).cos()
            };
            let planes = (0..k)
                .map(|circle| {
                    let axis = |side: usize| {
                        Array1::from_shape_fn(p, |column| {
                            normal(100 + 10 * seed as usize + side, circle * p + column)
                        })
                    };
                    let (mut u, mut v) = (axis(0), axis(1));
                    let length = u.dot(&u).sqrt();
                    u /= length;
                    let overlap = u.dot(&v);
                    v.scaled_add(-overlap, &u);
                    let length = v.dot(&v).sqrt();
                    v /= length;
                    [u, v]
                })
                .collect::<Vec<_>>();
            let circle = (0..n)
                .map(|row| (uniform(row, 60 + seed as usize) * k as f64) as usize)
                .collect::<Vec<_>>();
            let theta = Array1::from_shape_fn(n, |row| TAU * uniform(row, 80 + seed as usize));
            let target = Array2::from_shape_fn((n, p), |(row, column)| {
                let [u, v] = &planes[circle[row]];
                theta[row].cos() * u[column]
                    + theta[row].sin() * v[column]
                    + 0.02 * normal(200 + seed as usize, row * p + column)
            });
            cases.check(
                &format!("one of {k} circles in {p} columns seed={seed}"),
                fit_sparse(target.view(), "periodic", 1, k, 1, seed).and_then(|fit| {
                    let ev = global_ev(target.view(), fit.fitted.view());
                    let centered = &target - &ArrayView1::from(&fit.training_mean);
                    let placed = fit.outer.term.place_rows(
                        centered.view(),
                        &fit.outer.ard_precisions,
                        fit.outer.noise_precision,
                    )?;
                    let placed_ev = global_ev(centered.view(), placed.reconstruct()?.view());
                    let assignment = &fit.outer.term.assignment;
                    let atom_of = |row: usize| assignment.support_indices(row)[0];
                    let (mut share, mut phase) = (1.0_f64, 1.0_f64);
                    for planted in 0..k {
                        let rows = (0..n).filter(|&row| circle[row] == planted).collect::<Vec<_>>();
                        let count = |atom: u32| rows.iter().filter(|&&row| atom_of(row) == atom).count();
                        let atom = (0..k as u32).max_by_key(|&atom| count(atom)).unwrap_or(0);
                        share = share.min(count(atom) as f64 / rows.len() as f64);
                        let own = rows
                            .iter()
                            .copied()
                            .filter(|&row| atom_of(row) == atom)
                            .collect::<Vec<_>>();
                        let coords = Array1::from_shape_fn(own.len(), |index| {
                            assignment.coords_for_slot(own[index], 0)[0]
                        });
                        let turns = Array1::from_shape_fn(own.len(), |index| theta[own[index]]);
                        phase = phase.min(circular_recovery_r2(&coords, &turns));
                    }
                    Ok((
                        ev > 0.95 && share > 0.9 && phase > 0.9 && placed_ev > ev - 0.01,
                        format!(
                            "ev={ev:.4} as new rows={placed_ev:.4} smallest share={share:.3} \
                             phase R2={phase:.3}"
                        ),
                    ))
                }),
            );
        }
    }
    cases.finish();
}

/// Two parabolas in every row. The fit does not change when an atom's coordinates shrink by `b`,
/// its slope grows by `b` and its bend by `b²`, and the coordinates' prior falls. A penalty on the
/// slope sets a best scale, which every start must reach. So does the penalty on the bend alone,
/// if the data bend. If they are straight, nothing does. What the solve then returns is printed.
/// There is no noise, as it would bend straight data by chance.
#[test]
fn support_solve_with_and_without_a_penalty_on_the_slope() {
    let rows = 64usize;
    let turns = [0usize, 1].map(|atom| {
        Array1::from_shape_fn(rows, |row| 2.0 * uniform(row, 11 + atom) - 1.0)
    });
    let solve = |slope_penalty: f64, bend: f64, scale: f64| -> Result<[f64; 5], String> {
        let target = Array2::from_shape_fn((rows, 4), |(row, column)| {
            let turn = turns[column % 2][row];
            if column < 2 { 2.0 * turn } else { bend * turn * turn }
        });
        let evaluator: Arc<dyn SaeBasisSecondJet> = Arc::new(EuclideanPatchEvaluator::new(1, 2)?);
        let (phi, jet) = evaluator.evaluate(Array2::zeros((1, 1)).view())?;
        let atoms = [0usize, 1].map(|atom| {
            let mut decoder = Array2::<f64>::zeros((3, 4));
            decoder[[1, atom]] = 2.0 / scale;
            decoder[[2, 2 + atom]] = bend / (scale * scale);
            let penalty = Array2::from_diag(&Array1::from(vec![0.0, slope_penalty, 8.0]));
            SaeManifoldAtom::new_with_provided_function_gram(
                "parabola",
                SaeAtomBasisKind::EuclideanPatch,
                1,
                phi.clone(),
                jet.clone(),
                decoder,
                penalty,
            )
            .map(|atom| atom.with_basis_second_jet(evaluator.clone()))
        });
        let state = SaeAssignmentState::from_topk_support_heterogeneous(
            rows,
            2,
            2,
            vec![SaeAssignmentAtomSpec::euclidean(1); 2],
            vec![vec![0, 1]; rows],
            (0..rows).map(|row| turns.iter().map(|own| scale * own[row]).collect()).collect(),
        )?;
        let atoms = atoms.into_iter().collect::<Result<Vec<_>, _>>()?;
        let mut term = SaeSupportSparseTerm::new(atoms, state)?;
        let tolerance = term.fixed_point_tolerance();
        let precisions = vec![vec![1.0]; 2];
        let report =
            term.solve_fixed_point(target.view(), &[0.5; 2], &precisions, tolerance)?;
        let squares = (0..rows).flat_map(|row| term.assignment.coords_row(row).to_vec());
        let squares = squares.map(|value| value * value).sum::<f64>();
        let slopes = term.atoms.iter().map(|atom| {
            let slope = atom.decoder_coefficients().row(1).to_owned();
            slope.dot(&slope).sqrt()
        });
        let left = term.raw_residual(target.view())?;
        Ok([
            (squares / (2 * rows) as f64).sqrt(),
            slopes.fold(0.0_f64, f64::max),
            (left.iter().map(|value| value * value).sum::<f64>() / left.len() as f64).sqrt(),
            report.objective,
            report.iterations as f64,
        ])
    };
    let show = |[spread, slope, left, objective, rounds]: [f64; 5]| {
        format!(
            "coordinate rms={spread:.3e} largest slope={slope:.3e} residual rms={left:.4e} \
             objective={objective:.6} rounds={rounds}"
        )
    };
    let mut cases = Cases::default();
    for scale in [1.0, 0.1, 10.0] {
        eprintln!(
            "RECOVERY slope without a penalty, straight data, start scale {scale}: {}",
            solve(0.0, 0.0, scale).map_or_else(|error| format!("refused: {error}"), show),
        );
        for (name, slope_penalty, bend) in [
            ("slope with a penalty, straight data", 3.0, 0.0),
            ("slope with a penalty, curved data", 3.0, 0.5),
            ("slope without a penalty, curved data", 0.0, 0.5),
        ] {
            cases.check(
                &format!("{name}, start scale {scale}"),
                solve(slope_penalty, bend, 1.0).and_then(|best| {
                    let reached = solve(slope_penalty, bend, scale)?;
                    Ok(((reached[0] / best[0] - 1.0).abs() < 1.0e-3, show(reached)))
                }),
            );
        }
    }
    cases.finish();
}

/// A curved arc drawn by one atom on a line. The fit does not change when the coordinate
/// shrinks and the decoder's linear row grows to match, so only the penalty on that row stops
/// the coordinate prior from shrinking the coordinate towards zero.
#[test]
fn support_term_keeps_the_scale_of_an_arc() {
    let arc = Array2::from_shape_fn((160, 6), |(row, column)| {
        let t = 3.0 * uniform(row, 7) - 1.5;
        let signal = match column {
            0 => t,
            1 => 0.6 * t * t,
            2 => 0.3 * (2.0 * t).sin(),
            _ => 0.0,
        };
        signal + 0.03 * deterministic_circle_noise(row, column)
    });
    let mut cases = Cases::default();
    for seed in SEEDS {
        cases.check(
            &format!("arc seed={seed}"),
            fit(arc.view(), "euclidean", 1, 1, seed).map(|fit| {
                let ev = global_ev(arc.view(), fit.fitted.view());
                let (_, coords) = coordinates(&fit, 0);
                let rms = coords.std_axis(ndarray::Axis(0), 0.0)[0];
                let decoder = fit.outer.term.atoms[0].decoder_coefficients();
                let largest = decoder.iter().fold(0.0_f64, |top, value| top.max(value.abs()));
                (
                    ev > 0.95 && rms > 0.05,
                    format!(
                        "ev={ev:.4} coordinate rms={rms:.3e} largest coefficient={largest:.3e} \
                         precision={:?} smoothing={:?}",
                        fit.outer.ard_precisions[0], fit.outer.lambda_smooth
                    ),
                )
            }),
        );
    }
    cases.finish();
}

fn uniform(row: usize, stream: usize) -> f64 {
    let hash = splitmix64_hash(splitmix64_hash(row as u64) ^ stream as u64);
    (hash >> 11) as f64 / (1_u64 << 53) as f64
}

/// `count` distinct circles of `k` for one row, in ascending order.
fn draw(row: usize, k: usize, count: usize) -> Vec<usize> {
    let mut circles = (0..k).collect::<Vec<_>>();
    circles.sort_by(|&a, &b| uniform(row, 1000 + a).total_cmp(&uniform(row, 1000 + b)));
    circles.truncate(count);
    circles.sort_unstable();
    circles
}

/// Fits a planted dictionary of `k` circles on orthogonal planes of `R^p`, where row `i` holds
/// the circles `supports[i]` at amplitudes in `[0.85, 1.15)` under noise at 4% of the signal.
///
/// The bars are the dense K ladder's: every planted plane is within 0.25 rad of some atom's,
/// and `R² >= 0.85`. Orthogonal planes cannot share an atom at that angle, so the first bar
/// also matches the atoms one to one.
fn check_dictionary(
    cases: &mut Cases,
    name: &str,
    (n, p, k, support_k): (usize, usize, usize, usize),
    supports: &[Vec<usize>],
    seed: u64,
) {
    // Cosines are orthonormal; the column permutation keeps neighbours from being alike.
    let axis = |index: usize| {
        Array1::from_shape_fn(p, |column| {
            let place = (column * 7 % p) as f64 + 0.5;
            (2.0 / p as f64).sqrt() * (PI * place * (index + 1) as f64 / p as f64).cos()
        })
    };
    let planes = (0..k)
        .map(|circle| [axis(2 * circle), axis(2 * circle + 1)])
        .collect::<Vec<_>>();
    let mut z = Array2::<f64>::zeros((n, p));
    for (row, support) in supports.iter().enumerate() {
        for &circle in support {
            let theta = TAU * uniform(row, 2 * circle);
            let amplitude = 0.85 + 0.3 * uniform(row, 2 * circle + 1);
            z.row_mut(row)
                .scaled_add(amplitude * theta.cos(), &planes[circle][0]);
            z.row_mut(row)
                .scaled_add(amplitude * theta.sin(), &planes[circle][1]);
        }
    }
    let sigma = 0.04 * (z.iter().map(|value| value * value).sum::<f64>() / z.len() as f64).sqrt();
    z += &Array2::from_shape_fn((n, p), |(row, column)| {
        sigma * deterministic_circle_noise(row, column)
    });
    let outcome = fit_sparse(z.view(), "periodic", 1, k, support_k, seed).map(|fit| {
        let term = &fit.outer.term;
        let nearest = planes
            .iter()
            .map(|plane| {
                term.atoms
                    .iter()
                    .map(|atom| plane_angle(atom.decoder_coefficients().view(), plane))
                    .enumerate()
                    .min_by(|(_, a), (_, b)| a.total_cmp(b))
                    .expect("the fit keeps at least one atom")
            })
            .collect::<Vec<(usize, f64)>>();
        let worst = nearest.iter().fold(0.0_f64, |worst, near| worst.max(near.1));
        let found = nearest.iter().filter(|near| near.1 < 0.25).count();
        let held = supports
            .iter()
            .enumerate()
            .flat_map(|(row, support)| support.iter().map(move |&circle| (row, circle)))
            .filter(|&(row, circle)| {
                term.assignment
                    .support_indices(row)
                    .contains(&(nearest[circle].0 as u32))
            })
            .count();
        let planted = supports.iter().map(Vec::len).sum::<usize>();
        let ev = global_ev(z.view(), fit.fitted.view());
        (
            found == k && ev >= 0.85 && term.without_unused_atoms().expect("term").1.len() == k,
            format!(
                "ev={ev:.4} planes found={found}/{k} worst angle={worst:.3} rad \
                 planted memberships held={:.3} atoms kept={} outer iterations={}",
                held as f64 / planted as f64,
                term.atoms.len(),
                fit.outer.outer_iterations
            ),
        )
    });
    cases.check(name, outcome);
}

/// The larger principal angle between a one-harmonic atom's plane and a planted one.
fn plane_angle(decoder: ArrayView2<'_, f64>, plane: &[Array1<f64>; 2]) -> f64 {
    let unit = |vector: Array1<f64>| {
        let norm = vector.dot(&vector).sqrt();
        if norm > 0.0 { vector / norm } else { vector }
    };
    let first = unit(decoder.row(1).to_owned());
    let second = decoder.row(2).to_owned();
    let second = unit(&second - &(&first * first.dot(&second)));
    let [a, b] = [first.dot(&plane[0]), first.dot(&plane[1])];
    let [c, d] = [second.dot(&plane[0]), second.dot(&plane[1])];
    // Half the squared Frobenius norm and the determinant give both squared cosines.
    let half = 0.5 * (a * a + b * b + c * c + d * d);
    let determinant = a * d - b * c;
    let smaller = half - (half * half - determinant * determinant).max(0.0).sqrt();
    smaller.clamp(0.0, 1.0).sqrt().acos()
}

/// Every row holds exactly as many circles as the fit gives it.
#[test]
fn support_term_recovers_circles_at_a_known_support_size() {
    let mut cases = Cases::default();
    let supports = (0..800).map(|row| draw(row, 8, 2)).collect::<Vec<_>>();
    for seed in SEEDS {
        let name = format!("two of eight circles seed={seed}");
        check_dictionary(&mut cases, &name, (800, 24, 8, 2), &supports, seed);
    }
    cases.finish();
}

/// The rows of the dense two-circle fixture: 30% hold only the first circle, 30% only the second
/// and 40% both. Then one to three of eight circles, where the known size is right on average.
#[test]
fn support_term_recovers_circles_at_a_varying_support_size() {
    let mut cases = Cases::default();
    let pair = (0..600)
        .map(|row| match row % 10 {
            0..3 => vec![0],
            3..6 => vec![1],
            _ => vec![0, 1],
        })
        .collect::<Vec<_>>();
    let eight = (0..800)
        .map(|row| draw(row, 8, 1 + (3.0 * uniform(row, 999)) as usize))
        .collect::<Vec<_>>();
    for seed in SEEDS {
        let name = format!("one or two of two circles seed={seed}");
        check_dictionary(&mut cases, &name, (600, 24, 2, 2), &pair, seed);
        let name = format!("one to three of eight circles seed={seed}");
        check_dictionary(&mut cases, &name, (800, 24, 8, 2), &eight, seed);
    }
    cases.finish();
}

/// The dense ladder's first rung: 64 circles in `R^160`, about 13 of them in each row.
#[test]
fn support_term_recovers_the_ladder_of_sixty_four_circles() {
    let mut cases = Cases::default();
    let supports = (0..4000)
        .map(|row| (0..64).filter(|&circle| uniform(row, 1000 + circle) < 0.2).collect())
        .collect::<Vec<Vec<usize>>>();
    check_dictionary(&mut cases, "ladder K=64", (4000, 160, 64, 13), &supports, 0);
    cases.finish();
}
