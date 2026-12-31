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

/// Blocks beyond the planted ones cannot raise the error, unless they are made of atoms that the
/// planted ones have to spare: then blocks of one row share a direction, and their codes, which
/// cancel, run to hundreds.
#[test]
fn spare_blocks_raise_neither_the_error_nor_the_codes() {
    for (width, b, blocks, more) in [(32, 2, 24, 32), (48, 3, 16, 24)] {
        let (_, rows) = planted(6000, width, blocks, b, 2, 0.01);
        let enough = fit(&rows.view(), &config(blocks, b, 2)).unwrap().error;
        for seed in 0..4 {
            let config = DictionaryConfig {
                seed,
                ..config(more, b, 2)
            };
            let fitted = fit(&rows.view(), &config).unwrap();
            let codes = fitted.dictionary.encode(&rows.view()).unwrap();
            let largest = codes
                .values
                .iter()
                .fold(0.0f32, |most, code| most.max(code.abs()));
            let error = fitted.error;
            assert!(
                error < 1.01 * enough && largest < 20.0,
                "{more} blocks of {b}, seed {seed}: error {error}, but {enough} with {blocks} \
                 blocks; codes up to {largest}"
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
