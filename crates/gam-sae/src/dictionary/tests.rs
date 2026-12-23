use super::fit::State;
use super::*;
use gam_linalg::utils::splitmix64;
use ndarray::Array2;
use std::f32::consts::TAU;

struct Random(u64);

impl Random {
    fn uniform(&mut self) -> f32 {
        ((splitmix64(&mut self.0) >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    fn normal(&mut self) -> f32 {
        (-2.0 * self.uniform().ln()).sqrt() * (TAU * self.uniform()).cos()
    }

    fn below(&mut self, end: usize) -> usize {
        (splitmix64(&mut self.0) % end as u64) as usize
    }
}

/// Orthonormal random blocks, and rows that each use `active` of them.
fn planted(
    n: usize,
    width: usize,
    blocks: usize,
    b: usize,
    active: usize,
    noise: f32,
) -> (Dictionary, Array2<f32>) {
    let mut random = Random(11);
    let mut atoms = Array2::from_shape_simple_fn((blocks * b, width), || random.normal());
    for mut block in atoms.exact_chunks_mut((b, width)) {
        for r in 0..b {
            for q in 0..r {
                let overlap = block.row(r).dot(&block.row(q));
                let other = block.row(q).to_owned();
                block.row_mut(r).scaled_add(-overlap, &other);
            }
            let length = block.row(r).dot(&block.row(r)).sqrt();
            block.row_mut(r).mapv_inplace(|v| v / length);
        }
    }
    let truth = Dictionary {
        mean: Array1::from_shape_simple_fn(width, || random.normal()),
        atoms,
        block_size: b,
        active,
    };
    let mut codes = Codes::empty(n, active, b);
    for row in 0..n {
        for slot in 0..active {
            let block = loop {
                let block = random.below(blocks) as u32;
                if !codes.support.row(row).iter().any(|&other| other == block) {
                    break block;
                }
            };
            codes.support[[row, slot]] = block;
            // A direction that is uniform in the block: points near a few lines would not
            // say which atoms belong together.
            let point: Vec<f32> = (0..b).map(|_| random.normal()).collect();
            let length = point.iter().map(|v| v * v).sum::<f32>().sqrt();
            let radius = 1.0 + random.uniform();
            for (r, value) in point.into_iter().enumerate() {
                codes.values[[row, slot * b + r]] = radius * value / length;
            }
        }
    }
    let mut rows = truth.reconstruct(&codes);
    rows.mapv_inplace(|v| v + noise * random.normal());
    (truth, rows)
}

fn config(blocks: usize, b: usize, active: usize) -> DictionaryConfig {
    DictionaryConfig::new(blocks, b, active)
}

#[test]
fn a_planted_dictionary_is_found() {
    let (truth, rows) = planted(6000, 32, 48, 1, 3, 0.01);
    let fitted = fit(&rows.view(), &config(48, 1, 3)).unwrap();
    assert!(
        fitted.explained_variance() > 0.97,
        "{}",
        fitted.explained_variance()
    );
    let overlaps = truth.atoms.dot(&fitted.dictionary.atoms.t());
    let found = overlaps
        .outer_iter()
        .filter(|row| row.iter().any(|overlap| overlap.abs() > 0.99))
        .count();
    assert!(found >= 44, "found {found} of 48 atoms");
}

/// Planes that share rows, and planes of which a row holds one: there nothing overlaps,
/// so a fit can only go wrong in which atoms it puts together.
#[test]
fn planted_subspaces_are_found() {
    for (rows, width, blocks, active, enough) in [(6000, 32, 24, 2, 22), (600, 8, 4, 1, 4)] {
        let (truth, rows) = planted(rows, width, blocks, 2, active, 0.01);
        for seed in 0..4 {
            let config = DictionaryConfig {
                seed,
                ..config(blocks, 2, active)
            };
            let fitted = fit(&rows.view(), &config).unwrap();
            // Two planes agree when the squared overlaps of their bases sum to two.
            let overlaps = truth.atoms.dot(&fitted.dictionary.atoms.t());
            let found = overlaps
                .exact_chunks((2, 2 * blocks))
                .into_iter()
                .filter(|plane| {
                    plane
                        .exact_chunks((2, 2))
                        .into_iter()
                        .any(|pair| pair.iter().map(|v| v * v).sum::<f32>() > 1.98)
                })
                .count();
            let explained = fitted.explained_variance();
            assert!(
                explained > 0.97 && found >= enough,
                "seed {seed}: explained {explained}, found {found} of {blocks} planes"
            );
        }
    }
}

/// As many atoms as columns explain every row exactly, so nothing is left to start from.
#[test]
fn rows_that_are_explained_exactly_end_the_fit() {
    let (_, rows) = planted(200, 4, 3, 2, 1, 0.0);
    for (blocks, b, active) in [(1, 4, 1), (4, 1, 4), (3, 2, 3)] {
        let fitted = fit(&rows.view(), &config(blocks, b, active)).unwrap();
        let explained = fitted.explained_variance();
        assert!(
            explained > 1.0 - 1.0e-5,
            "{blocks} blocks of {b}: {explained}"
        );
    }
}

#[test]
fn the_error_never_rises_and_is_the_error_of_the_returned_model() {
    let (_, rows) = planted(3000, 24, 40, 2, 3, 0.3);
    let config = config(60, 2, 3);
    let (mean, _) = moments(&rows.view()).unwrap();
    let mut state = State::new(&rows.view(), mean, Array2::zeros((120, 24)), 1, 6, 0);
    state.code(&rows.view()).unwrap();
    for _ in 0..30 {
        let gain = state.turn(&rows.view(), config.tolerance).unwrap();
        assert!(gain >= -1.0e-6 * state.error, "{gain}");
    }
    let fitted = fit(&rows.view(), &config).unwrap();
    let rebuilt = fitted.dictionary.reconstruct(&fitted.codes);
    let error: f64 = (&rows - &rebuilt)
        .iter()
        .map(|&v| f64::from(v) * f64::from(v))
        .sum();
    let reported = fitted.error;
    assert!(
        (error - reported).abs() < 1.0e-4 * reported,
        "{error} {reported}"
    );
    let own = fitted.dictionary.explained_variance(&rows.view()).unwrap();
    assert!(own <= fitted.explained_variance() + 1.0e-6);
}

#[test]
fn codes_leave_nothing_that_the_picked_atoms_could_explain() {
    let (truth, rows) = planted(200, 16, 40, 2, 3, 0.5);
    let codes = truth.encode(&rows.view()).unwrap();
    let residual = &rows - &truth.reconstruct(&codes);
    for (row, support) in residual.outer_iter().zip(codes.support.outer_iter()) {
        for &block in support.iter().filter(|&&block| block != EMPTY) {
            for r in 0..2 {
                let left = truth.atoms.row(block as usize * 2 + r).dot(&row);
                assert!(left.abs() < 2.0e-5, "{left}");
            }
        }
    }
}

#[test]
fn stored_and_computed_inner_products_give_the_same_codes() {
    let (truth, rows) = planted(100, 16, 40, 2, 3, 0.1);
    let together = truth.encode(&rows.view()).unwrap();
    for (row, support) in together.support.outer_iter().enumerate() {
        let alone = truth.encode(&rows.slice(s![row..row + 1, ..])).unwrap();
        assert_eq!(alone.support.row(0), support);
    }
}

#[test]
fn a_block_no_row_uses_is_put_to_work() {
    let (_, rows) = planted(4000, 32, 48, 1, 3, 0.05);
    let fitted = fit(&rows.view(), &config(200, 1, 3)).unwrap();
    let mut used = vec![false; 200];
    for &block in fitted.codes.support.iter().filter(|&&block| block != EMPTY) {
        used[block as usize] = true;
    }
    let used = used.iter().filter(|&&used| used).count();
    assert!(used >= 195, "{used} of 200 blocks are used");
}

#[test]
fn requests_without_an_answer_are_refused() {
    let rows = Array2::<f32>::ones((10, 4));
    assert!(
        fit(&rows.view(), &config(4, 1, 1))
            .unwrap_err()
            .contains("equal")
    );
    let (_, rows) = planted(50, 8, 8, 1, 2, 0.1);
    for wrong in [
        config(60, 1, 2),
        config(4, 9, 1),
        config(4, 1, 5),
        config(4, 1, 0),
    ] {
        assert!(fit(&rows.view(), &wrong).is_err(), "{wrong:?}");
    }
}

// ---------------------------------------------------------------------------
// What the fit itself can say when the start decides.
// ---------------------------------------------------------------------------

/// A uniform number in [0, 1) that depends on `seed` alone, as `tests/planted_circles.rs`
/// draws them.
fn uniform(seed: u64) -> f64 {
    let step = |state: u64| {
        state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
    };
    (step(step(seed)) >> 11) as f64 / (1u64 << 53) as f64
}

/// Circles in planes of their own, planted as `tests/planted_circles.rs` plants them.
/// This copy lives in the module because the question is what the fit itself says about
/// the planes: the module's text (the paragraph on rotations) states that when rows may
/// use a large part of the blocks, "the start decides" whether the blocks are the
/// circles' planes, and that all starts explain the variance alike. [`fit`] returns the
/// error and the codes; [`settle`] also returns what each block explains beyond the
/// runner-up, which `fit` computes and drops. This fixture holds them side by side with
/// the true angles, seed by seed, so that a reader can see which of the numbers can tell
/// the starts apart.
struct Circles {
    count: usize,
    /// Share of the rows that hold each circle.
    share: f64,
    /// Orthonormal rows: two for each circle.
    basis: Array2<f64>,
}

impl Circles {
    fn new(count: usize, share: f64, width: usize) -> Self {
        let mut basis = Array2::<f64>::from_shape_fn((2 * count, width), |(j, i)| {
            let (i, j) = (i as f64, j as f64);
            ((i + 1.0) * 0.37 * (j + 1.0)).sin()
                + 0.5 * (i * 0.11 - j * 0.9).cos()
                + 0.25 * ((i * 0.017 + j * 0.041) * 1.7).sin()
        });
        for j in 0..basis.nrows() {
            for other in 0..j {
                let (before, mut row) = basis.multi_slice_mut((s![other, ..], s![j, ..]));
                let overlap = before.dot(&row);
                row.scaled_add(-overlap, &before);
            }
            let length = basis.row(j).dot(&basis.row(j)).sqrt();
            assert!(
                length > 1.0e-9,
                "direction {j} depends on the ones before it"
            );
            basis.row_mut(j).mapv_inplace(|value| value / length);
        }
        Self { count, share, basis }
    }

    /// Rows, and how many circles each of them holds.
    fn draw(&self, rows: usize, salt: u64) -> (Array2<f32>, Vec<usize>) {
        let seed = |value: usize| salt.wrapping_add(value as u64);
        let mut codes = Array2::<f64>::zeros((rows, self.basis.nrows()));
        let mut held = vec![0; rows];
        for circle in 0..self.count {
            let mut active = vec![false; rows];
            for t in 0..((self.share * rows as f64).round() as usize).max(8) {
                let jitter = (uniform(seed(circle * 131 + t * 17 + 3)) * 5.0) as usize;
                active[(circle * rows / self.count + t * 3 + jitter) % rows] = true;
            }
            let radius = 1.0 + 0.1 * circle as f64 / self.count as f64;
            let phase = uniform(seed(circle).wrapping_mul(7).wrapping_add(11));
            for row in (0..rows).filter(|&row| active[row]) {
                let angle = std::f64::consts::TAU
                    * (row as f64 * (0.045 + 0.0007 * circle as f64) + phase);
                let size = radius * (0.85 + 0.3 * uniform(seed(circle * 977 + row * 2 + 1)));
                codes[[row, 2 * circle]] = size * angle.cos();
                codes[[row, 2 * circle + 1]] = size * angle.sin();
                held[row] += 1;
            }
        }
        let mut data = codes.dot(&self.basis);
        let width = data.ncols();
        let noise = 0.04 * data.iter().map(|v| v * v).sum::<f64>().sqrt();
        let noise = noise / ((rows * width) as f64).sqrt();
        // The first version of this drew each cell from `uniform` of a seed linear in
        // (row, column). `uniform` is two steps of a linear congruence and mixes
        // nothing, so the linearity survives: every column advanced the phase by the
        // same step and every row by another, and the "noise" was a travelling wave on
        // the (row, column) torus — one plane held most of it, another none (measured:
        // 0 to 1,849 of 4,000 argmax wins over the true planes, where a fair draw
        // gives 500 each). A stream drawn through `splitmix64` mixes, so each cell is
        // its own draw. The 12-19 run's noise-pick counts — 71 to 2,104 where a fair
        // draw predicts ~1,000 ± 30 — were this wave, not the fit.
        let mut random = Random(salt ^ 0x5EED_C0DE);
        for value in data.iter_mut() {
            *value += noise * f64::from(random.normal());
        }
        (data.mapv(|value| value as f32), held)
    }

    /// For each circle, the largest angle between its plane and the closest block.
    fn angles(&self, atoms: ndarray::ArrayView2<'_, f32>) -> Vec<f64> {
        let atoms = atoms.mapv(f64::from);
        (0..self.count)
            .map(|circle| {
                let plane = self.basis.slice(s![2 * circle..2 * circle + 2, ..]);
                let overlaps = plane.dot(&atoms.t());
                let cosines = overlaps.exact_chunks((2, 2)).into_iter().map(|m| {
                    let size = m.iter().map(|v| v * v).sum::<f64>();
                    let area = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
                    let spread = (size * size - 4.0 * area * area).max(0.0).sqrt();
                    ((size - spread) / 2.0).max(0.0).sqrt()
                });
                cosines.fold(0.0, f64::max).min(1.0).acos()
            })
            .collect()
    }
}

/// The largest angle between the planes of two blocks of two orthonormal rows each.
fn plane_angle(a: ndarray::ArrayView2<'_, f64>, b: ndarray::ArrayView2<'_, f64>) -> f64 {
    let overlaps = a.dot(&b.t());
    let size = overlaps.iter().map(|v| v * v).sum::<f64>();
    let area = overlaps[[0, 0]] * overlaps[[1, 1]] - overlaps[[0, 1]] * overlaps[[1, 0]];
    let spread = (size * size - 4.0 * area * area).max(0.0).sqrt();
    (((size - spread) / 2.0).max(0.0)).sqrt().min(1.0).acos()
}

/// For each block of `atoms`, the smallest angle to a block of `other`.
fn closest_angles(
    atoms: ndarray::ArrayView2<'_, f32>,
    other: ndarray::ArrayView2<'_, f32>,
    blocks: usize,
) -> Vec<f64> {
    let (atoms, other) = (atoms.mapv(f64::from), other.mapv(f64::from));
    (0..blocks)
        .map(|block| {
            let plane = atoms.slice(s![2 * block..2 * block + 2, ..]);
            (0..blocks)
                .map(|rest| plane_angle(plane, other.slice(s![2 * rest..2 * rest + 2, ..])))
                .fold(f64::INFINITY, f64::min)
        })
        .collect()
}

/// The module's text: "8 circles, 4 allowed: the start decides. Of eight starts three
/// find all planes and one finds a single one, and all explain 99.8% of the variance."
/// The error cannot tell the starts apart, and neither can the share of the variance it
/// explains, in the rows it was fitted to or in held-out ones. What else does the fit
/// have? Its margins: what each block explains beyond the runner-up, summed over the
/// rows that picked it — the numbers [`settle`] returns and [`fit`] drops, the ones the
/// support blocks prune by. This runs the eight starts and prints, for each, the angles
/// against the truth beside everything the fit reports or computes, in a sparser regime
/// where every start finds the planes and a denser one where the start decides. The last
/// lines ask the one instrument left: the starts themselves, and how few blocks of one
/// another start leaves unmatched. A measurement, not a promise: nothing below pins what
/// the starts give, only that the wiring holds.
#[test]
fn what_the_fit_says_when_the_start_decides() {
    for share in [0.25, 0.4] {
        let (count, width, rows) = (8, 24, 4000);
        let circles = Circles::new(count, share, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let (other, _) = circles.draw(rows, 0x1026_BEEF);
        let average = held.iter().sum::<usize>() as f64 / rows as f64;
        println!(
            "{count} circles, at most {most} in a row ({average:.1} on average), share {share}"
        );
        let mut fits = Vec::new();
        for seed in 0..8 {
            let config = DictionaryConfig {
                seed,
                ..config(count, 2, most)
            };
            let fitted = fit(&data.view(), &config).unwrap();
            let angles = circles.angles(fitted.dictionary.atoms.view());
            let found = angles.iter().filter(|&&angle| angle < 0.25).count();
            let worst = angles.iter().copied().fold(0.0, f64::max);
            let explained = fitted.explained_variance();
            let held_out = fitted
                .dictionary
                .explained_variance(&other.view())
                .unwrap();
            let dead = (0..count)
                .filter(|&block| {
                    !fitted
                        .codes
                        .support
                        .iter()
                        .any(|&picked| picked as usize == block)
                })
                .count();
            let (_, margins) =
                settle(&data.view(), &config, fitted.dictionary.atoms.clone()).unwrap();
            assert_eq!(margins.len(), count, "one margin per block");
            let sum: f64 = margins.iter().sum();
            let weakest = margins.iter().copied().fold(f64::INFINITY, f64::min);
            let strongest = margins.iter().copied().fold(0.0, f64::max);
            println!(
                "seed {seed}: found {found} of {count}, worst angle {worst:.4}, explained \
                 {explained:.6}, held out {held_out:.6}, dead {dead}, margins sum {sum:.2} \
                 [{weakest:.3} .. {strongest:.3}], {} passes",
                fitted.passes
            );
            fits.push(fitted.dictionary.atoms.clone());
        }
        println!("unmatched blocks between starts (rows: the fit's own blocks):");
        let unmatched = |own: &Array2<f32>, other: &Array2<f32>| -> usize {
            closest_angles(own.view(), other.view(), count)
                .into_iter()
                .filter(|&angle| angle >= 0.25)
                .count()
        };
        for (seed, own) in fits.iter().enumerate() {
            let row: Vec<usize> = (0..8)
                .map(|other| {
                    if other == seed {
                        usize::MAX
                    } else {
                        unmatched(own, &fits[other])
                    }
                })
                .collect();
            let least = row
                .iter()
                .copied()
                .filter(|&count| count != usize::MAX)
                .fold(usize::MAX, usize::min);
            println!("seed {seed}: {row:?} (least unmatched by another start: {least})");
        }
    }
}

// ---------------------------------------------------------------------------
// Do the shapes of the codes see what the fit's numbers cannot?
// ---------------------------------------------------------------------------

/// The module's text states the rotation paragraph, and the fixture above shows that
/// nothing the fit reports — error, variance, margins, dead blocks — tells the starts
/// apart when the start decides. [`block_shapes`] judges each block's code cloud against
/// a selection-corrected Gaussian null: a block whose plane is a circle's should hold a
/// ring of codes, while a block that rotates several circles' content into one plane
/// holds their superposition. This fixture asks, seed by seed, whether that verdict
/// follows the truth: for every block, the smallest angle to a planted circle's plane
/// beside the shape the codes trace. In the sparser regime every start finds the planes,
/// so every block should be named a ring; in the regime where the start decides, the
/// aligned blocks are the question. A measurement, not a promise: the test asserts only
/// the wiring, and prints the angles beside the verdicts.
///
/// Measured on the mixer-drawn noise (the run after the travelling wave was taken out):
/// the verdict is a constant. Of 128 blocks, 118 are named `ray` with share 0.29–0.47,
/// size 0.006–0.026 and `p = 0.010` — the α floor, the smallest value 99 comparison
/// clouds can give — and the other 10 are `none`; not one block in either regime is
/// named a ring, and no verdict separates the 61 aligned blocks from the 3 misaligned
/// ones. The first run of this fixture, on the wave, named 4 of 64 sparse blocks rings;
/// those four were the blocks the wave had starved of noise picks, and they no longer
/// exist. The constant has the composition algebra behind it: a row that holds two
/// co-fired circles gives the first-picked one a deselection floor at the runner-up's
/// energy, collapsing its cloud point to the centre, while the second keeps near full
/// radius and the noise picks add centre mass — every block's corrected cloud is the
/// same centre-heavy mixture, so every block gets the same verdict. The verdict reads
/// the fixture's co-occurrence, not the blocks' geometry. The gain column alone varies;
/// its top values land on the co-absorber and a superposition (the same blocks the
/// radial report flags), while a misaligned single tilt sits with the healthy ones.
#[test]
fn the_shapes_of_the_blocks_see_what_the_start_decided() {
    use crate::shape::ShapeKind;
    use crate::shape::block_shapes;

    for share in [0.25, 0.4] {
        let (count, width, rows) = (8, 24, 4000);
        let circles = Circles::new(count, share, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let truth = circles.basis.mapv(|value| value as f32);
        println!(
            "{count} circles, at most {most} in a row, share {share}: \
             the shape of each block's codes, beside its angle to the truth"
        );
        for seed in 0..8 {
            let config = DictionaryConfig {
                seed,
                ..config(count, 2, most)
            };
            let fitted = fit(&data.view(), &config).unwrap();
            let angles = closest_angles(fitted.dictionary.atoms.view(), truth.view(), count);
            // The codes the dictionary's own pursuit gives the rows, in the order of its
            // picks: what `block_shapes` takes.
            let codes = fitted.dictionary.encode(&data.view()).unwrap();
            assert_eq!(codes.support.dim(), (rows, most));
            assert_eq!(codes.values.dim(), (rows, most * 2));
            let values = codes
                .values
                .view()
                .into_shape_with_order((rows, most, 2))
                .expect("the codes are contiguous");
            let shapes = block_shapes(
                data.view(),
                fitted.dictionary.mean.view(),
                fitted.dictionary.atoms.view(),
                codes.support.view(),
                values,
                0.01,
                seed as u64 * 977 + 5,
            )
            .unwrap();
            assert_eq!(shapes.len(), count, "one verdict per block");
            // The raw lengths of the same codes, before the selection is taken out: the
            // difference between these and the verdict's size is what the correction does.
            let mut picked = vec![0_usize; count];
            let mut lengths = vec![0.0_f64; count];
            for (row, support) in codes.support.outer_iter().enumerate() {
                for (slot, &block) in support.iter().enumerate() {
                    if block == EMPTY {
                        break;
                    }
                    let code = codes.values.slice(s![row, slot * 2..slot * 2 + 2]);
                    let length: f64 = code.dot(&code).sqrt().into();
                    picked[block as usize] += 1;
                    lengths[block as usize] += length;
                }
            }
            for (block, shape) in shapes.iter().enumerate() {
                let verdict = match shape {
                    Some(shape) => format!(
                        "{:<8} share {:.2} size {:.3} noise {:.3} gain {:>7.3} p {:.3}",
                        shape.kind.name(),
                        shape.share,
                        shape.size,
                        shape.noise,
                        shape.gain,
                        shape.p_value
                    ),
                    None => "unjudged".to_string(),
                };
                println!(
                    "seed {seed} block {block}: angle {:>6.3} |z| {:>5.3} ({} rows) — {verdict}",
                    angles[block],
                    if picked[block] > 0 {
                        lengths[block] / picked[block] as f64
                    } else {
                        0.0
                    },
                    picked[block]
                );
            }
            let ring = |block: usize| {
                shapes[block]
                    .as_ref()
                    .is_some_and(|shape| shape.kind == ShapeKind::Ring)
            };
            let aligned = angles.iter().filter(|&&angle| angle < 0.25).count();
            let rings = (0..count).filter(|&block| ring(block)).count();
            let both = (0..count)
                .filter(|&block| angles[block] < 0.25 && ring(block))
                .count();
            let stray = (0..count)
                .filter(|&block| angles[block] >= 0.25 && ring(block))
                .count();
            println!(
                "seed {seed}: {aligned} of {count} blocks within 0.25 rad of a circle, \
                 {rings} named rings, {both} of those aligned, {stray} named rings that are not"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Does the raw radial law of the codes see what the shapes could not?
// ---------------------------------------------------------------------------

/// The fixture above showed [`block_shapes`] cannot tell the starts apart either, and
/// the reason is in its own algebra: the selection-corrected length is
/// `sqrt(r² − low²)`, the energy in excess of the row's runner-up, so the correction
/// removes exactly the radial concentration a ring carries. This fixture asks what is
/// left to ask: does the raw radial law — the lengths themselves, selection bias and
/// all — separate the blocks the start put on the circles' planes from the ones it
/// did not? A ring's held picks concentrate near the planted radius, so the spread of
/// their squared lengths is small; a block that rotates several circles into one plane
/// holds their superposition, whose length is a sum at random phases and spreads far
/// more (for `k` of them, the squared length is `χ²` with `2k` degrees of freedom up
/// to scale, whose relative spread `1/sqrt(k)` is several times a ring's). The run
/// also prints what the 12-19 fixture left unexplained: how many near-zero picks each
/// block absorbs and at which slots, beside the atoms' own cross-correlations —
/// `fill` orthonormalizes within a block, and nothing in the fit orthonormalizes
/// between blocks. A measurement, not a promise: the test asserts only
/// the wiring, and prints the numbers.
#[test]
fn the_radial_law_of_the_raw_codes_sees_what_the_shapes_could_not() {
    // Well above the noise a code carries (~0.02) and well below the smallest radius
    // a planted circle gives a pick (0.85).
    let below = 0.25;
    for share in [0.25, 0.4] {
        let (count, width, rows) = (8, 24, 4000);
        let circles = Circles::new(count, share, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let truth = circles.basis.mapv(|value| value as f32);
        println!(
            "{count} circles, at most {most} in a row, share {share}: \
             the raw radial law of each block's codes, beside its angle to the truth"
        );
        // [within 0.25 rad of a circle][cv2 below 0.25], for the regime's summary.
        let mut split = [[0_usize; 2]; 2];
        let mut range = [[(f64::INFINITY, f64::NEG_INFINITY); 2]; 2];
        for seed in 0..8 {
            let config = DictionaryConfig {
                seed,
                ..config(count, 2, most)
            };
            let fitted = fit(&data.view(), &config).unwrap();
            let angles = closest_angles(fitted.dictionary.atoms.view(), truth.view(), count);
            // The codes the dictionary's own pursuit gives the rows, in the order of
            // its picks: the same wiring the fixture above judged.
            let codes = fitted.dictionary.encode(&data.view()).unwrap();
            assert_eq!(codes.support.dim(), (rows, most));
            assert_eq!(codes.values.dim(), (rows, most * 2));
            let mut lengths: Vec<Vec<f64>> = (0..count).map(|_| Vec::new()).collect();
            let mut slots = vec![[0_usize; 4]; count];
            for (row, support) in codes.support.outer_iter().enumerate() {
                for (slot, &block) in support.iter().enumerate() {
                    if block == EMPTY {
                        break;
                    }
                    let code = codes.values.slice(s![row, slot * 2..slot * 2 + 2]);
                    let length: f64 = code.dot(&code).sqrt().into();
                    lengths[block as usize].push(length);
                    slots[block as usize][slot.min(3)] += 1;
                }
            }
            // The atoms' own Gram. Within a block the fit keeps it the identity; between
            // blocks it is whatever the turns left, and nothing constrains it.
            let gram = fitted.dictionary.atoms.dot(&fitted.dictionary.atoms.t());
            for block in 0..count {
                let own = gram.slice(s![block * 2..block * 2 + 2, block * 2..block * 2 + 2]);
                assert!(
                    own.iter()
                        .zip([1.0, 0.0, 0.0, 1.0])
                        .all(|(&v, want)| (f64::from(v) - want).abs() < 1.0e-2),
                    "block {block} is not orthonormal: {own:?}"
                );
            }
            let cross: Vec<f64> = (0..count)
                .map(|block| {
                    (0..count)
                        .filter(|&other| other != block)
                        .map(|other| {
                            gram.slice(s![block * 2..block * 2 + 2, other * 2..other * 2 + 2])
                                .iter()
                                .map(|v| f64::from(*v).abs())
                                .fold(0.0, f64::max)
                        })
                        .fold(0.0, f64::max)
                })
                .collect();
            let atoms = fitted.dictionary.atoms.mapv(f64::from);
            let nearest: Vec<f64> = (0..count)
                .map(|block| {
                    (0..count)
                        .filter(|&other| other != block)
                        .map(|other| {
                            plane_angle(
                                atoms.slice(s![block * 2..block * 2 + 2, ..]),
                                atoms.slice(s![other * 2..other * 2 + 2, ..]),
                            )
                        })
                        .fold(f64::INFINITY, f64::min)
                })
                .collect();
            // (n, mean, cv of the lengths, cv of the squared lengths) over held picks.
            let stats = |values: &[f64]| -> (usize, f64, f64, f64) {
                let n = values.len();
                if n < 2 {
                    return (n, f64::NAN, f64::NAN, f64::NAN);
                }
                let mean = values.iter().sum::<f64>() / n as f64;
                let var = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>()
                    / (n - 1) as f64;
                let squares: Vec<f64> = values.iter().map(|v| v * v).collect();
                let square_mean = squares.iter().sum::<f64>() / n as f64;
                let square_var = squares
                    .iter()
                    .map(|v| (v - square_mean).powi(2))
                    .sum::<f64>()
                    / (n - 1) as f64;
                (
                    n,
                    mean,
                    var.sqrt() / mean,
                    square_var.sqrt() / square_mean,
                )
            };
            let mut cv2s = vec![f64::NAN; count];
            let mut blobs = vec![0_usize; count];
            for block in 0..count {
                let held_pick: Vec<f64> = lengths[block]
                    .iter()
                    .copied()
                    .filter(|&z| z >= below)
                    .collect();
                let (held_n, held_mean, cv, cv2) = stats(&held_pick);
                blobs[block] = lengths[block].len().saturating_sub(held_n);
                cv2s[block] = cv2;
                let (_, all_mean, _, _) = stats(&lengths[block]);
                println!(
                    "seed {seed} block {block}: angle {:>6.3} picks {:>5} slots {:?} \
                     blob {:>4} held {:>4} |z| {:>5.3} held |z| {:>5.3} cv {:>5.3} \
                     cv2 {:>5.3} — nearest {:>5.3} cross {:>4.3}",
                    angles[block],
                    lengths[block].len(),
                    slots[block],
                    blobs[block],
                    held_n,
                    all_mean,
                    held_mean,
                    cv,
                    cv2,
                    nearest[block],
                    cross[block]
                );
                if cv2.is_finite() {
                    let aligned = angles[block] < 0.25;
                    split[aligned as usize][(cv2 < 0.25) as usize] += 1;
                    let entry = &mut range[aligned as usize][(cv2 < 0.25) as usize];
                    entry.0 = entry.0.min(cv2);
                    entry.1 = entry.1.max(cv2);
                }
            }
            // The Pearson correlation between the near-zero picks a block absorbs and
            // the geometry of the fitted atoms, over this fit's eight blocks.
            let pearson = |xs: &[f64], ys: &[f64]| -> f64 {
                if xs.len() < 3 || xs.len() != ys.len() {
                    return f64::NAN;
                }
                let n = xs.len() as f64;
                let (mean_x, mean_y) = (
                    xs.iter().sum::<f64>() / n,
                    ys.iter().sum::<f64>() / n,
                );
                let mut num = 0.0;
                let (mut vx, mut vy) = (0.0, 0.0);
                for (x, y) in xs.iter().zip(ys) {
                    num += (x - mean_x) * (y - mean_y);
                    vx += (x - mean_x).powi(2);
                    vy += (y - mean_y).powi(2);
                }
                if vx <= 0.0 || vy <= 0.0 {
                    return f64::NAN;
                }
                num / (vx * vy).sqrt()
            };
            let blob_counts: Vec<f64> = blobs.iter().map(|&n| n as f64).collect();
            let aligned = (0..count).filter(|&b| angles[b] < 0.25).collect::<Vec<_>>();
            let misaligned = (0..count).filter(|&b| angles[b] >= 0.25).collect::<Vec<_>>();
            let bounds = |blocks: &[usize]| -> (f64, f64) {
                let values: Vec<f64> = blocks
                    .iter()
                    .map(|&b| cv2s[b])
                    .filter(|v| v.is_finite())
                    .collect();
                if values.is_empty() {
                    return (f64::NAN, f64::NAN);
                }
                (
                    values.iter().copied().fold(f64::INFINITY, f64::min),
                    values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                )
            };
            let (aligned_low, aligned_high) = bounds(&aligned);
            let (mis_low, mis_high) = bounds(&misaligned);
            println!(
                "seed {seed}: {} aligned blocks cv2 [{:.3}..{:.3}], {} misaligned \
                 cv2 [{:.3}..{:.3}]; blob-vs-cross {:+.2}, blob-vs-nearest {:+.2}",
                aligned.len(),
                aligned_low,
                aligned_high,
                misaligned.len(),
                mis_low,
                mis_high,
                pearson(&blob_counts, &cross),
                pearson(&blob_counts, &nearest)
            );
        }
        println!(
            "share {share}: cv2 below {below} — aligned {}/{} (worst {:.3}), \
             misaligned {}/{} (best {:.3})",
            split[1][1],
            split[1][0] + split[1][1],
            range[1][1].1,
            split[0][1],
            split[0][0] + split[0][1],
            range[0][1].0,
        );
    }
}

// ---------------------------------------------------------------------------
// Can the radial report set its own cut and threshold?
// ---------------------------------------------------------------------------

/// The fixtures above measured the radial law with numbers the library cannot know on
/// real data: the cut at 0.25, set between the fixture's noise and its radii, and the
/// reading of cv2 beside it. [`block_radial`] is the library's own version of that
/// measurement: the cut comes from two lognormal parts fitted to each block's own
/// lengths, and each block's cv2 is read against the median and median absolute
/// deviation of the fit's other blocks. This fixture asks whether those self-set numbers
/// find what the hand-set ones did — the superpositions and the co-absorber — without
/// the fit's scale. A measurement, not a promise: the test asserts only the wiring, and
/// prints the report beside each block's angle to the truth.
///
/// Measured: the report needs none of the fixture's numbers. The cut the blocks set for
/// themselves — 0.40–0.51 on the healthy ones, 0.12–0.15 on the mixed ones — leaves
/// exactly the 1,000 planted picks of each circle held in the sparse regime and
/// 1,498–1,515 of their 1,600 in the degenerate one (the rest went to the mixed blocks),
/// the same work the hand-set 0.25 did only because the fixture's scale was known. The
/// calibration flags 4 of the 64 degenerate blocks and none of the 64 sparse ones: the
/// two superpositions (seed 0, blocks 6 and 7, cv2 0.690 and 0.694, z ≈ 321 and 323,
/// about 500 picks beyond the median each), the co-absorber (seed 4, block 7, aligned at
/// 0.008 rad and still the farthest out at cv2 0.705, z 350, excess +469) and the single
/// tilt (seed 4, block 0, 0.645 rad, cv2 0.236, z 40). Those are the four blocks the
/// 12-20 analysis had to identify by hand, and the tilt is the one the hand-set
/// threshold missed: the healthy population is tight enough (cv2 0.173–0.176) that its
/// median absolute deviation puts 0.236 forty units out, so the blind zone the 12-20
/// cut reported was an artifact of the constant, not of the instrument. No healthy
/// block is flagged; their |z| stays under 2.8. The z > 3 the fixture prints is a
/// reading, not a guarantee — the shape test above carries a false-positive rate, and
/// this report carries only the calibration: how far a block sits from its population.
#[test]
fn the_radial_report_sets_its_own_cut_and_threshold() {
    use crate::shape::block_radial;

    for share in [0.25, 0.4] {
        let (count, width, rows) = (8, 24, 4000);
        let circles = Circles::new(count, share, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let truth = circles.basis.mapv(|value| value as f32);
        println!(
            "{count} circles, at most {most} in a row, share {share}: \
             the radial report of each block, beside its angle to the truth"
        );
        let mut flagged = 0_usize;
        let mut judged = 0_usize;
        for seed in 0..8 {
            let config = DictionaryConfig {
                seed,
                ..config(count, 2, most)
            };
            let fitted = fit(&data.view(), &config).unwrap();
            let angles = closest_angles(fitted.dictionary.atoms.view(), truth.view(), count);
            let codes = fitted.dictionary.encode(&data.view()).unwrap();
            let values = codes
                .values
                .view()
                .into_shape_with_order((rows, most, 2))
                .expect("the codes are contiguous");
            let report =
                block_radial(fitted.dictionary.atoms.view(), codes.support.view(), values)
                    .unwrap();
            assert_eq!(report.len(), count, "one report per block");
            for (block, radial) in report.iter().enumerate() {
                let Some(radial) = radial else {
                    println!("seed {seed} block {block}: unjudged");
                    continue;
                };
                judged += 1;
                let flag = if radial.z > 3.0 { "  <-- flagged" } else { "" };
                println!(
                    "seed {seed} block {block}: angle {:>6.3} picks {:>5} held {:>5} \
                     cut {:>5.3} |z| {:>5.3} cv2 {:>5.3} excess {:+6.1} z {:>7.2}{flag}",
                    angles[block],
                    radial.picks,
                    radial.held,
                    radial.cut,
                    radial.mean,
                    radial.cv2,
                    radial.excess,
                    radial.z
                );
                flagged += (radial.z > 3.0) as usize;
            }
            let flags: Vec<f64> = report
                .iter()
                .enumerate()
                .filter(|(_, radial)| radial.as_ref().is_some_and(|radial| radial.z > 3.0))
                .map(|(block, _)| angles[block])
                .collect();
            println!(
                "seed {seed}: {} blocks flagged (z > 3), at angles {flags:?}",
                flags.len()
            );
        }
        println!(
            "share {share}: {flagged} of {judged} judged blocks flagged across 8 seeds"
        );
    }
}

// ---------------------------------------------------------------------------
// The ladder's last rung: the blocks that hold only noise.
// ---------------------------------------------------------------------------

/// A diagnostic probe for the blown picks the fixture above found: for the
/// worst blocks of one fit per width, the picked sets of the longest picks
/// with the smallest Cholesky pivot of each set's Gram — the number the least
/// squares solve divides by — beside the law of the picks below the report's
/// cut, the blob the noise rung was predicted from. Measured: within-block
/// Grams stay orthonormal to 1e-8 (the fit is not at fault there); the blown
/// picks' sets read smallest pivots of 2e-3–4e-2 where clean sets read ~1,
/// with codes canceling at magnitudes of tens to hundreds; the blobs below
/// the low cuts sit at the noise scale with cv2 0.54–0.79. Printed numbers
/// only, no assertions beyond the wiring.
#[test]
fn probe_the_blown_picks_of_one_fit() {
    use crate::shape::block_radial;

    let (count, extra, rows) = (8, 4, 4000);
    for (width, seed) in [(24, 2), (48, 7)] {
        let circles = Circles::new(count, 0.25, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let config = DictionaryConfig {
            seed,
            ..config(count + extra, 2, most)
        };
        let fitted = fit(&data.view(), &config).unwrap();
        let atoms = fitted.dictionary.atoms.mapv(f64::from);
        let gram = atoms.dot(&atoms.t());
        println!("width {width}, seed {seed}: within-block Gram deviations from the identity:");
        for block in 0..count + extra {
            let own = gram.slice(s![2 * block..2 * block + 2, 2 * block..2 * block + 2]);
            println!(
                "block {block:>2}: |g00−1| {:.2e} |g11−1| {:.2e} |g01| {:.2e}",
                (own[[0, 0]] - 1.0).abs(),
                (own[[1, 1]] - 1.0).abs(),
                own[[0, 1]].abs()
            );
        }
        let codes = fitted.dictionary.encode(&data.view()).unwrap();
        let values = codes
            .values
            .view()
            .into_shape_with_order((rows, most, 2))
            .expect("the codes are contiguous");
        let report =
            block_radial(fitted.dictionary.atoms.view(), codes.support.view(), values).unwrap();
        // For each block, its lengths with the row, split at the report's cut.
        let mut picks: Vec<Vec<(f64, usize)>> = (0..count + extra).map(|_| Vec::new()).collect();
        for (row, support) in codes.support.outer_iter().enumerate() {
            for (slot, &block) in support.iter().enumerate() {
                if block == EMPTY {
                    break;
                }
                let code = codes.values.slice(s![row, slot * 2..slot * 2 + 2]);
                let length: f64 = code.dot(&code).sqrt().into();
                picks[block as usize].push((length, row));
            }
        }
        let stats = |values: &[f64]| -> (f64, f64) {
            if values.len() < 2 {
                return (f64::NAN, f64::NAN);
            }
            let squares: Vec<f64> = values.iter().map(|v| v * v).collect();
            let mean = squares.iter().sum::<f64>() / squares.len() as f64;
            let spread = (squares
                .iter()
                .map(|v| (v - mean).powi(2))
                .sum::<f64>()
                / (squares.len() - 1) as f64)
                .sqrt();
            (
                values.iter().sum::<f64>() / values.len() as f64,
                spread / mean,
            )
        };
        println!("the law of the picks below the report's cut, beside the held ones:");
        for (block, picks) in picks.iter().enumerate() {
            let cut = report[block].as_ref().map(|radial| radial.cut);
            let Some(cut) = cut else {
                println!("block {block:>2}: unjudged");
                continue;
            };
            let blob: Vec<f64> = picks.iter().map(|p| p.0).filter(|&l| l < cut).collect();
            let held: Vec<f64> = picks.iter().map(|p| p.0).filter(|&l| l >= cut).collect();
            let (blob_mean, blob_cv2) = stats(&blob);
            let (held_mean, held_cv2) = stats(&held);
            let max = picks.iter().map(|p| p.0).fold(0.0, f64::max);
            println!(
                "block {block:>2}: cut {cut:.3} | blob {} picks, mean {:.3}, cv2 {:.3} \
                 | held {} picks, mean {:.3}, cv2 {:.3} | max {:.2}",
                blob.len(),
                blob_mean,
                blob_cv2,
                held.len(),
                held_mean,
                held_cv2,
                max
            );
        }
        println!("the five longest picks of every block, with the smallest Cholesky pivot of the picked set's Gram:");
        for (block, picks) in picks.iter().enumerate() {
            let mut picks = picks.clone();
            picks.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (length, row) in picks.into_iter().take(5) {
                let support: Vec<usize> = codes
                    .support
                    .row(row)
                    .iter()
                    .take_while(|&&block| block != EMPTY)
                    .map(|&block| block as usize)
                    .collect();
                // The Cholesky pivots of the picked atoms' Gram, in slot order —
                // what [`LeastSquares`] divides by. DEPENDENT is 1e-6.
                let flat: Vec<usize> = support
                    .iter()
                    .flat_map(|&block| [2 * block, 2 * block + 1])
                    .collect();
                let size = flat.len();
                let mut factor = vec![0.0_f64; size * size];
                let mut smallest = f64::INFINITY;
                for i in 0..size {
                    for j in 0..=i {
                        let mut value = gram[[flat[i], flat[j]]];
                        let length = value;
                        for m in 0..j {
                            value -= factor[i * size + m] * factor[j * size + m];
                        }
                        let pivot = if i != j {
                            if factor[j * size + j] > 0.0 {
                                value / factor[j * size + j]
                            } else {
                                0.0
                            }
                        } else if value > 1.0e-6 * length {
                            value.sqrt()
                        } else {
                            0.0
                        };
                        factor[i * size + j] = pivot;
                        if i == j {
                            smallest = smallest.min(pivot);
                        }
                    }
                }
                println!(
                    "block {block:>2}: length {length:>8.3} row {row:>5} picked {support:?} \
                     smallest pivot {smallest:.2e}"
                );
            }
        }
    }
}

/// The report's ladder reads: a ring's held picks concentrate (cv2 at the
/// jitter law), a superposition spreads (1/sqrt(k)), and the noise picks the
/// pursuit hands a block spread like the largest of the block's rivals' noise
/// energies — the last rung was a prediction until this fixture. It plants the
/// sparse 8-circle fixture and fits 12 blocks instead of 8: the pursuit fills
/// every row's slots (its floor is the rounding of the row's energy, which
/// noise clears by orders of magnitude), so the blocks the circles leave over
/// hold what is left. Measured, at row widths 24 and 48, 8 seeds each:
///
/// * **The leftovers do not hold only noise.** The pursuit's late picks land
///   on blocks whose atoms span one another jointly — the fit settles spare
///   blocks into clusters inside one another's span, at width 48 as at 24,
///   where the 24 atoms have 24 spare dimensions — and the least squares
///   solve on the near-dependent picked sets amplifies: the smallest Cholesky
///   pivots of the picked sets fall to 2e-3–4e-2 where clean sets read ~1,
///   and the codes run to 37–386 against rows of norm ~2.5. Those picks sit
///   above the cut and own the block's cv2: 2–23, a rung no law of the
///   ladder reaches. The same rows blow up several blocks of a cluster at
///   once, and an aligned block that a cluster absorbs reads the same.
/// * **The blob below the cut is the noise rung, and it is not an
///   exponential.** The picks below the low cuts (0.04–0.07) sit at the noise
///   scale (mean 0.017–0.025) with cv2 0.54–0.79 — the argmax over rivals
///   compresses the draw's spread 1 into the order statistic's 0.46–0.75.
///   The `block_radial` doc states the law; this fixture is its measurement.
/// * **Both instruments go blind on the blown population.** The shapes
///   verdict, a constant `ray` on the 8-block fit, becomes a constant `none`
///   (noise 0.4–24 per block), and the median/MAD calibration flags almost
///   nothing (4 of 96 blocks at width 24, scattered, including an aligned
///   one): a population of blown cv2s has no population to read against.
///   Neither instrument refuses a block here — the report's intersection
///   loses nothing on this fixture.
///
/// A measurement, not a promise: the test asserts only the wiring, prints the
/// report and the verdict of every block, and counts what the two instruments
/// each refuse.
#[test]
fn what_the_leftover_blocks_of_an_overcomplete_fit_hold() {
    use crate::shape::{ShapeKind, block_radial, block_shapes};

    let (count, extra, rows) = (8, 4, 4000);
    for width in [24, 48] {
        let circles = Circles::new(count, 0.25, width);
        let (data, held) = circles.draw(rows, 0);
        let most = held.iter().copied().max().expect("there are rows");
        let truth = circles.basis.mapv(|value| value as f64);
        println!(
            "{count} circles, {rows} rows of width {width}, fitted with {} blocks of 2: \
             the {extra} the circles leave over hold what is left",
            count + extra
        );
        for seed in 0..8 {
            let config = DictionaryConfig {
                seed,
                ..config(count + extra, 2, most)
            };
            let fitted = fit(&data.view(), &config).unwrap();
            let atoms = fitted.dictionary.atoms.mapv(f64::from);
            // For each fitted block, the smallest angle to a planted circle's
            // plane: the blocks the circles leave over are far from all of them.
            let nearest: Vec<f64> = (0..count + extra)
                .map(|block| {
                    (0..count)
                        .map(|circle| {
                            plane_angle(
                                atoms.slice(s![2 * block..2 * block + 2, ..]),
                                truth.slice(s![2 * circle..2 * circle + 2, ..]),
                            )
                        })
                        .fold(f64::INFINITY, f64::min)
                })
                .collect();
            let codes = fitted.dictionary.encode(&data.view()).unwrap();
            assert_eq!(codes.support.dim(), (rows, most));
            assert_eq!(codes.values.dim(), (rows, most * 2));
            // The raw lengths, for the largest one a block holds: the planted
            // radii are near 1 and the noise a pick carries is near 0.02, so a
            // held length of tens is a solve amplified by near-dependence.
            let mut lengths: Vec<Vec<f64>> = (0..count + extra).map(|_| Vec::new()).collect();
            for (row, support) in codes.support.outer_iter().enumerate() {
                for (slot, &block) in support.iter().enumerate() {
                    if block == EMPTY {
                        break;
                    }
                    let code = codes.values.slice(s![row, slot * 2..slot * 2 + 2]);
                    let length: f64 = code.dot(&code).sqrt().into();
                    lengths[block as usize].push(length);
                }
            }
            // The largest inner product between the atoms of different blocks:
            // within a block the fit keeps the identity, between blocks nothing
            // constrains it.
            let gram = atoms.dot(&atoms.t());
            let cross: Vec<f64> = (0..count + extra)
                .map(|block| {
                    (0..count + extra)
                        .filter(|&other| other != block)
                        .map(|other| {
                            gram.slice(s![2 * block..2 * block + 2, 2 * other..2 * other + 2])
                                .iter()
                                .map(|v| v.abs())
                                .fold(0.0, f64::max)
                        })
                        .fold(0.0, f64::max)
                })
                .collect();
            let values = codes
                .values
                .view()
                .into_shape_with_order((rows, most, 2))
                .expect("the codes are contiguous");
            let report =
                block_radial(fitted.dictionary.atoms.view(), codes.support.view(), values).unwrap();
            assert_eq!(report.len(), count + extra, "one report per block");
            let shapes = block_shapes(
                data.view(),
                fitted.dictionary.mean.view(),
                fitted.dictionary.atoms.view(),
                codes.support.view(),
                values,
                0.01,
                seed as u64 * 977 + 5,
            )
            .unwrap();
            assert_eq!(shapes.len(), count + extra, "one verdict per block");
            for block in 0..count + extra {
                let verdict = match &shapes[block] {
                    Some(shape) => format!(
                        "{:<8} share {:.2} size {:.3} noise {:>6.3} gain {:>7.3} p {:.3}",
                        shape.kind.name(),
                        shape.share,
                        shape.size,
                        shape.noise,
                        shape.gain,
                        shape.p_value
                    ),
                    None => "unjudged".to_string(),
                };
                let flag = report[block]
                    .as_ref()
                    .is_some_and(|radial| radial.z > 3.0)
                    .then(|| "  <-- flagged")
                    .unwrap_or("");
                match &report[block] {
                    Some(radial) => println!(
                        "seed {seed} block {block:>2}: angle {:>6.3} picks {:>5} held {:>5} \
                         cut {:>5.3} |z| {:>6.3} cv2 {:>6.3} max {:>7.2} cross {:>4.2} \
                         excess {:+6.1} z {:>7.2} — {verdict}{flag}",
                        nearest[block],
                        radial.picks,
                        radial.held,
                        radial.cut,
                        radial.mean,
                        radial.cv2,
                        lengths[block].iter().copied().fold(0.0, f64::max),
                        cross[block],
                        radial.excess,
                        radial.z
                    ),
                    None => println!(
                        "seed {seed} block {block:>2}: angle {:>6.3} unjudged — {verdict}",
                        nearest[block]
                    ),
                }
            }
            // What each instrument refuses, and the report's intersection with it.
            let (aligned, leftover) = (0..count + extra)
                .partition::<Vec<_>, _>(|&block| nearest[block] < 0.25);
            let reading = |blocks: &[usize]| -> (f64, f64, f64, usize) {
                let values: Vec<f64> = blocks
                    .iter()
                    .filter_map(|&block| report[block].as_ref().map(|radial| radial.cv2))
                    .collect();
                let z: Vec<f64> = blocks
                    .iter()
                    .filter_map(|&block| report[block].as_ref().map(|radial| radial.z))
                    .collect();
                (
                    values.iter().copied().fold(f64::INFINITY, f64::min),
                    values.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    z.iter().copied().fold(f64::NEG_INFINITY, f64::max),
                    z.iter().filter(|&&z| z > 3.0).count(),
                )
            };
            let (aligned_low, aligned_high, _, aligned_flags) = reading(&aligned);
            let (leftover_low, leftover_high, leftover_z, leftover_flags) = reading(&leftover);
            let shapes_refuse = (0..count + extra)
                .filter(|&block| shapes[block].is_none() && report[block].is_some())
                .count();
            let radial_refuses = (0..count + extra)
                .filter(|&block| shapes[block].is_some() && report[block].is_none())
                .count();
            let rings = (0..count + extra)
                .filter(|&block| {
                    shapes[block]
                        .as_ref()
                        .is_some_and(|shape| shape.kind == ShapeKind::Ring)
                })
                .count();
            // The Pearson correlation, over this fit's blocks, between the
            // spread the report reads and the collinearity the atoms carry.
            let pearson = |xs: &[f64], ys: &[f64]| -> f64 {
                let n = xs.len() as f64;
                let (mean_x, mean_y) = (xs.iter().sum::<f64>() / n, ys.iter().sum::<f64>() / n);
                let mut num = 0.0;
                let (mut vx, mut vy) = (0.0, 0.0);
                for (x, y) in xs.iter().zip(ys) {
                    num += (x - mean_x) * (y - mean_y);
                    vx += (x - mean_x).powi(2);
                    vy += (y - mean_y).powi(2);
                }
                if vx <= 0.0 || vy <= 0.0 {
                    return f64::NAN;
                }
                num / (vx * vy).sqrt()
            };
            let cv2s: Vec<f64> = (0..count + extra)
                .filter_map(|block| report[block].as_ref().map(|radial| radial.cv2))
                .collect();
            let crosses: Vec<f64> = (0..count + extra)
                .filter(|&block| report[block].is_some())
                .map(|block| cross[block])
                .collect();
            println!(
                "seed {seed}: {} blocks on the circles (cv2 {:.3}..{:.3}, {} flagged), \
                 {} left over (cv2 {:.3}..{:.3}, z {:.1}, {} flagged); shapes refuse {}, \
                 radial refuses {}, {} rings, cv2-vs-cross {:+.2}",
                aligned.len(),
                aligned_low,
                aligned_high,
                aligned_flags,
                leftover.len(),
                leftover_low,
                leftover_high,
                leftover_z,
                leftover_flags,
                shapes_refuse,
                radial_refuses,
                rings,
                pearson(&cv2s, &crosses)
            );
        }
    }
}
