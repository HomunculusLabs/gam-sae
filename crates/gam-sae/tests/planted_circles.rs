//! Circles hidden in many columns: the dictionary finds the plane of each from nothing.
//!
//! Every feature is a circle in a plane of its own. A row holds some of them, each with
//! its own angle and amplitude, and 4% noise. The fit sees only the rows.

use gam_sae::dictionary::{DictionaryConfig, fit};
use ndarray::{Array2, ArrayView2, s};
use std::f64::consts::TAU;

/// Draws rows that no fit has seen.
const HELD_OUT: u64 = 0x1026_BEEF;

/// A uniform number in [0, 1) that depends on `seed` alone.
fn uniform(seed: u64) -> f64 {
    let step = |state: u64| {
        state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407)
    };
    (step(step(seed)) >> 11) as f64 / (1u64 << 53) as f64
}

struct Circles {
    count: usize,
    /// Share of the rows that hold a circle.
    share: f64,
    /// Straight features beside the circles, with random coefficients.
    lines: usize,
    /// Orthonormal rows: two for each circle, then one for each line.
    basis: Array2<f64>,
}

impl Circles {
    fn new(count: usize, share: f64, lines: usize, width: usize) -> Self {
        let mut basis = Array2::<f64>::from_shape_fn((2 * count + lines, width), |(j, i)| {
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
        Self {
            count,
            share,
            lines,
            basis,
        }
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
                let angle = TAU * (row as f64 * (0.045 + 0.0007 * circle as f64) + phase);
                let size = radius * (0.85 + 0.3 * uniform(seed(circle * 977 + row * 2 + 1)));
                codes[[row, 2 * circle]] = size * angle.cos();
                codes[[row, 2 * circle + 1]] = size * angle.sin();
                held[row] += 1;
            }
        }
        for line in 0..self.lines {
            for row in 0..rows {
                if uniform(seed(line * 5003 + row * 9 + 7)) <= self.share {
                    let size = 2.0 * uniform(seed(line * 41 + row * 3 + 2)) - 1.0;
                    codes[[row, 2 * self.count + line]] = 0.6 * size;
                }
            }
        }
        let mut data = codes.dot(&self.basis);
        let width = data.ncols();
        let noise = 0.04 * data.iter().map(|v| v * v).sum::<f64>().sqrt();
        let noise = noise / ((rows * width) as f64).sqrt();
        for ((row, column), value) in data.indexed_iter_mut() {
            let at = (row * width + column) * 7;
            let (u, v) = (uniform(seed(at + 3)), uniform(seed(at + 5)));
            *value += noise * (-2.0 * u.max(1.0e-12).ln()).sqrt() * (TAU * v).cos();
        }
        (data.mapv(|value| value as f32), held)
    }

    /// For each circle, the largest angle between its plane and the closest block.
    fn angles(&self, atoms: ArrayView2<'_, f32>) -> Vec<f64> {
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

/// Fit blocks of two to circles, and check the planes and what is explained, also in
/// rows that the fit did not see.
fn planes_are_found(count: usize, share: f64, width: usize, rows: usize) {
    let circles = Circles::new(count, share, 0, width);
    let (data, held) = circles.draw(rows, 0);
    let most = held.iter().copied().max().expect("there are rows");
    let fitted = fit(&data.view(), &DictionaryConfig::new(count, 2, most)).unwrap();
    let angles = circles.angles(fitted.dictionary.atoms.view());
    let found = angles.iter().filter(|&&angle| angle < 0.25).count();
    let worst = angles.iter().copied().fold(0.0, f64::max);
    let explained = fitted.explained_variance();
    let (other, _) = circles.draw(rows, HELD_OUT);
    let held_out = fitted.dictionary.explained_variance(&other.view()).unwrap();
    let summary = format!(
        "{count} circles, at most {most} in a row ({:.1} on average): found {found}, worst \
         angle {worst:.4}, explained {explained:.6}, held out {held_out:.6}, {} passes",
        held.iter().sum::<usize>() as f64 / rows as f64,
        fitted.passes
    );
    println!("{summary}");
    assert_eq!(found, count, "{summary}");
    assert!(explained > 0.99 && held_out > 0.98, "{summary}");
}

#[test]
fn two_circles_that_share_rows() {
    planes_are_found(2, 0.6, 24, 600);
}

#[test]
fn eight_circles() {
    planes_are_found(8, 0.25, 48, 2400);
}

#[test]
fn sixty_four_circles_thirteen_in_a_row() {
    planes_are_found(64, 0.2, 160, 4000);
}

/// Four blocks hold the four circles, which are 92% of the variance. Four more blocks
/// have room for the three straight features beside them.
#[test]
fn circles_beside_lines_on_held_out_rows() {
    let circles = Circles::new(4, 0.25, 3, 40);
    let (train, held) = circles.draw(1800, 0x1026_0001);
    let (test, _) = circles.draw(1200, HELD_OUT);
    let most = held.into_iter().max().expect("there are rows");
    for (blocks, least) in [(4, 0.9), (8, 0.97)] {
        let fitted = fit(&train.view(), &DictionaryConfig::new(blocks, 2, most)).unwrap();
        let explained = fitted.dictionary.explained_variance(&test.view()).unwrap();
        println!("{blocks} blocks, {most} in a row: held out {explained:.6}");
        assert!(explained > least, "{blocks} blocks: {explained}");
    }
}
