//! Which rows start on which atom of a support-sparse fit.
//!
//! A curved atom lies in the span of its linear image, so the rows that use it share a subspace
//! of as many directions as its embedded coordinates have. A sparse dictionary of such blocks
//! ([`crate::dictionary`]) finds them by turns of coding and refitting, but only from a start
//! near them: a block that holds one direction of each of two circles is a local optimum.
//!
//! So the blocks start from what sparse use leaves in the rows. A row that does without an atom
//! has nothing along the atom's directions, and [`emptiest`] looks for the directions in which
//! the most rows have next to nothing. Which rows use a block at all is read from the lengths of
//! their codes in it ([`users`]).
//!
//! Where every row may use every atom, there may be no such rows. Atoms that do not depend on each
//! other can then still be told apart by their fourth moments ([`independent`]).

use crate::dictionary::{self, DictionaryConfig, DictionaryFit, EMPTY};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ata};
use gam_linalg::utils::splitmix64_hash;
use ndarray::{Array1, Array2, ArrayView2, Axis, concatenate, s};
use rayon::prelude::*;

/// Searches from different rows, of which the best end counts, and rounds of [`learn`] without
/// success after which it ends. More of them only take longer.
const SEARCHES: u64 = 8;

/// Widths of the unused rows' codes that [`users`] starts from and [`emptiest`] looks at, each
/// half the one before.
const WIDTHS: i32 = 4;

/// The rows that start on each atom.
pub(super) struct Routes {
    /// Each atom's rows, ascending.
    pub(super) rows: Vec<Vec<usize>>,
    /// Their codes on the atom's block, `block_size` for each row.
    pub(super) codes: Vec<Vec<f64>>,
    pub(super) block_size: usize,
}

/// The rows of `target` that each of `atoms` starts with: one to `active` atoms for a row.
///
/// `width` is the number of directions an atom needs. The rows are scaled to unit variance, so
/// the units of the target do not change what is found.
pub(super) fn route(
    target: ArrayView2<'_, f64>,
    atoms: usize,
    width: usize,
    active: usize,
    seed: u64,
) -> Result<Routes, String> {
    let (n, p) = target.dim();
    let mean = target.sum_axis(Axis(0)) / n as f64;
    let mut rows = &target - &mean;
    let energy = rows.iter().map(|value| value * value).sum::<f64>();
    let scale = (energy / rows.len() as f64).sqrt();
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!(
            "build_sae_support_seed: the target must be finite and vary between rows; its \
             standard deviation is {scale}"
        ));
    }
    rows /= scale;
    let blocks = atoms.min(n);
    let block_size = width.min(p).min(n / blocks);
    let config = DictionaryConfig {
        seed,
        ..DictionaryConfig::new(blocks, block_size, active.min(blocks))
    };
    let codes = learn(&rows, &config)?.codes;
    let code = |row: usize, slot: usize| {
        codes
            .values
            .slice(s![row, slot * block_size..(slot + 1) * block_size])
            .mapv(f64::from)
    };
    let size = |row: usize, slot: usize| code(row, slot).mapv(|value| value * value).sum();
    let mut picks = vec![Vec::<(usize, usize)>::new(); atoms];
    let mut strongest = vec![0_usize; n];
    for (row, support) in codes.support.outer_iter().enumerate() {
        let used = support.iter().take_while(|&&block| block != EMPTY).count();
        for slot in 0..used {
            picks[support[slot] as usize].push((row, slot));
            if size(row, slot) > size(row, strongest[row]) {
                strongest[row] = slot;
            }
        }
        if used == 0 {
            // The mean explains this row. It must be on some atom, and its codes are zero.
            let least = (0..blocks).min_by_key(|&block| picks[block].len());
            picks[least.unwrap_or(0)].push((row, 0));
        }
    }
    let mut routes = Routes {
        rows: vec![Vec::new(); atoms],
        codes: vec![Vec::new(); atoms],
        block_size,
    };
    for (atom, picks) in picks.iter().enumerate() {
        let sizes = picks.iter().map(|&(row, slot)| size(row, slot)).collect::<Vec<_>>();
        for (&(row, slot), used) in picks.iter().zip(users(&sizes, block_size).1) {
            if used || strongest[row] == slot {
                routes.rows[atom].push(row);
                routes.codes[atom].extend(code(row, slot));
            }
        }
    }
    Ok(routes)
}

/// Fit the dictionary of blocks to centred rows.
///
/// Turns of coding and refitting end where some blocks share a shape and others hold parts of
/// two. So once they have settled, as many blocks again start from what is left of badly
/// explained rows, and all settle together. Then the blocks that the others could replace best
/// go, half of the surplus at a time: two blocks on one shape can each be spared, but not both.
/// This counts if it takes at least one block's even share of the error away. A shape that had
/// no block of its own is worth that much, and less can be had by bending blocks towards shapes
/// that rows hold beyond the `active` they may use.
fn learn(rows: &Array2<f64>, config: &DictionaryConfig) -> Result<DictionaryFit, String> {
    let single = rows.mapv(|value| value as f32);
    let (blocks, b) = (config.blocks, config.block_size);
    let settle = |atoms: Array2<f32>| {
        let blocks = atoms.nrows() / b;
        dictionary::settle(&single.view(), &DictionaryConfig { blocks, ..*config }, atoms)
    };
    let (mut fit, _) = settle(first_blocks(rows, config)?)?;
    let first = fit.explained_variance();
    let room = (blocks * b).min(rows.nrows() - blocks * b);
    let (mut tried, mut failed) = (0_u64, 0);
    while failed < SEARCHES && fit.error > f64::from(f32::EPSILON) * fit.total {
        tried += 1;
        let left = &single - &fit.dictionary.reconstruct(&fit.codes);
        let losses = left.outer_iter().map(|row| f64::from(row.dot(&row))).collect::<Vec<_>>();
        let seed = splitmix64_hash(config.seed ^ splitmix64_hash(tried));
        let from = dictionary::draw(&losses, room, seed);
        let fresh = left.select(Axis(0), &from[..from.len() / b * b]);
        let (mut other, mut margins) =
            settle(concatenate![Axis(0), fit.dictionary.atoms, fresh])?;
        while margins.len() > blocks {
            let mut kept = (0..margins.len()).collect::<Vec<_>>();
            kept.sort_by(|&i, &j| margins[j].total_cmp(&margins[i]));
            kept.truncate(blocks + (margins.len() - blocks) / 2);
            let kept = kept.iter().flat_map(|&block| block * b..(block + 1) * b);
            let kept = kept.collect::<Vec<_>>();
            (other, margins) = settle(other.dictionary.atoms.select(Axis(0), &kept))?;
        }
        if other.error < (1.0 - 1.0 / blocks as f64) * fit.error {
            (fit, failed) = (other, 0);
        } else {
            failed += 1;
        }
    }
    log::info!(
        "support seed: {blocks} blocks of {b} explain {first:.4} of the variance, and {:.4} \
         after {tried} rounds of adding and removing blocks",
        fit.explained_variance()
    );
    Ok(fit)
}

/// Blocks to start the dictionary from, each looked for apart from the earlier ones. A block for
/// which these leave no room is zero, and the dictionary starts it from rows.
fn first_blocks(rows: &Array2<f64>, config: &DictionaryConfig) -> Result<Array2<f32>, String> {
    let (blocks, b) = (config.blocks, config.block_size);
    let white = whiten(rows, blocks * b)?;
    let mut codes = Vec::with_capacity(blocks);
    let mut left = white.clone();
    while codes.len() < blocks && left.ncols() >= b {
        let seed = splitmix64_hash(config.seed ^ splitmix64_hash(!(codes.len() as u64)));
        let directions = emptiest(&left, b, config.tolerance, seed)?;
        codes.push(left.dot(&directions));
        let (_, axes) = eigen(&directions.dot(&directions.t()))?;
        left = left.dot(&axes.slice(s![.., ..left.ncols() - b]));
    }
    if config.active == blocks && codes.len() == blocks {
        let apart = independent(&white, b, config.tolerance);
        let tell = |codes: &[Array2<f64>]| codes.iter().map(telling).sum::<f64>();
        if tell(&apart) > tell(&codes) {
            codes = apart;
        }
    }
    let mut atoms = Array2::<f32>::zeros((blocks * b, rows.ncols()));
    for (mut block, codes) in atoms.axis_chunks_iter_mut(Axis(0), b).zip(&codes) {
        block.assign(&image(rows, codes)?);
    }
    Ok(atoms)
}

/// How much likelier the lengths of `codes` are if their squares follow the gamma law that suits
/// them best, rather than the one of normal codes. Codes that keep their length, as on a circle,
/// gain by this, and so do codes that are next to nothing in many rows.
fn telling(codes: &Array2<f64>) -> f64 {
    let (n, normal) = (codes.nrows() as f64, 0.5 * codes.ncols() as f64);
    let sizes = codes.map_axis(Axis(1), |code| code.dot(&code));
    let mean = sizes.sum() / n;
    if !(mean > 0.0) {
        return 0.0;
    }
    let logs = sizes.mapv(|size| size.max(f64::EPSILON * mean).ln()).sum() / n;
    let spread = (mean.ln() - logs).max(f64::EPSILON.sqrt());
    // The likeliest shape, to a hundredth or two. The likelihood is flat there.
    let shape = (3.0 - spread + ((spread - 3.0).powi(2) + 24.0 * spread).sqrt()) / (12.0 * spread);
    let height = |shape: f64| shape * shape.ln() - shape - libm::lgamma(shape);
    n * (height(shape) - height(normal) - (shape - normal) * spread)
}

/// The codes of whitened rows `x` in blocks of `width` directions that do not depend on each
/// other, as far as fourth moments tell. There are none if the rows hold fewer numbers than the
/// moments that are asked for.
///
/// Between independent parts of `x` the matrix `E[(xᵀMx) xxᵀ] − tr(M) I − 2M` is zero for every
/// `M`. So two axes at a time are turned until these matrices are as close to diagonal together as
/// they get (Cardoso and Souloumiac 1993). An axis then lies within one part, and those that still
/// depend on each other most make up a block. A turn that gains less than the share `tolerance` is
/// not taken: within a circle's plane none gains.
fn independent(white: &Array2<f64>, width: usize, tolerance: f64) -> Vec<Array2<f64>> {
    let (n, m) = white.dim();
    if m * m * m * (m + 1) / 2 > n * m {
        return Vec::new();
    }
    let mut moments = Vec::with_capacity(m * (m + 1) / 2);
    for i in 0..m {
        for j in i..m {
            let weights = (&white.column(i) * &white.column(j)).insert_axis(Axis(1));
            let mut own = (white * &weights).t().dot(white) / n as f64;
            own[[i, j]] -= 1.0;
            own[[j, i]] -= 1.0;
            if i == j {
                own.diag_mut().mapv_inplace(|value| value - 1.0);
            } else {
                // This one stands for `M = e_i e_jᵀ` and its transpose.
                own *= std::f64::consts::SQRT_2;
            }
            moments.push(own);
        }
    }
    let whole = moments.iter().flatten().map(|value| value * value).sum::<f64>();
    let turn = |matrix: &mut Array2<f64>, i: usize, j: usize, (sin, cos): (f64, f64)| {
        for mut line in matrix.outer_iter_mut() {
            (line[i], line[j]) = (cos * line[i] + sin * line[j], cos * line[j] - sin * line[i]);
        }
    };
    let mut codes = white.clone();
    let mut turned = true;
    while turned {
        turned = false;
        for i in 0..m {
            for j in i + 1..m {
                let (mut along, mut across) = (0.0_f64, 0.0_f64);
                for own in &moments {
                    let (apart, shared) = (own[[i, i]] - own[[j, j]], 2.0 * own[[i, j]]);
                    along += apart * apart - shared * shared;
                    across += 2.0 * apart * shared;
                }
                if !(along.hypot(across) - along > tolerance * whole) {
                    continue;
                }
                turned = true;
                let angle = (0.25 * across.atan2(along)).sin_cos();
                for own in &mut moments {
                    turn(own, i, j, angle);
                    own.swap_axes(0, 1);
                    turn(own, i, j, angle);
                }
                turn(&mut codes, i, j, angle);
            }
        }
    }
    let squares = codes.mapv(|value| value * value);
    let ties = (fast_ata(&squares) / n as f64).mapv(|value| (value - 1.0).powi(2));
    let mut left = (0..m).collect::<Vec<_>>();
    let mut blocks = Vec::with_capacity(m / width);
    while left.len() >= width {
        // The axis with the strongest tie to another one, and then those most tied to the block.
        let strongest = |own: &[usize], left: &[usize]| {
            let tie = |axis: usize| {
                let others = left.iter().filter(|&&other| other != axis);
                if own.is_empty() {
                    others.map(|&other| ties[[axis, other]]).fold(0.0, f64::max)
                } else {
                    own.iter().map(|&other| ties[[axis, other]]).sum::<f64>()
                }
            };
            (0..left.len()).max_by(|&a, &b| tie(left[a]).total_cmp(&tie(left[b])))
        };
        let mut own = Vec::with_capacity(width);
        while own.len() < width
            && let Some(next) = strongest(&own, &left)
        {
            own.push(left.swap_remove(next));
        }
        blocks.push(codes.select(Axis(1), &own));
    }
    blocks
}

/// The `width` orthonormal directions `W` of whitened rows `x` in which the most rows have next
/// to nothing: those that raise the mean of `exp(−c|Wᵀx|²/2)` most.
///
/// This is a convex function of `|Wᵀx|²`, so it grows at least as much as its tangent when the
/// rows, weighted by their own terms, are given the directions in which they vary least. A step
/// that gains less than the share `tolerance` is the last.
///
/// One direction is looked for first and then widened. It ends within one shape, while two
/// directions looked for together can stay in one shape each. A large `c` sets the right second
/// direction further apart from the others, but a search that starts with it sees few rows. So
/// each search goes on from one `c` to the next. Of all ends, the one counts whose codes are
/// described best by two variances rather than one ([`users`]).
fn emptiest(
    white: &Array2<f64>,
    width: usize,
    tolerance: f64,
    seed: u64,
) -> Result<Array2<f64>, String> {
    let lowest = |weights: &Array1<f64>, count: usize| -> Result<Array2<f64>, String> {
        let roots = weights.mapv(f64::sqrt).insert_axis(Axis(1));
        let (_, axes) = eigen(&fast_ata(&(white * &roots)))?;
        Ok(axes.slice(s![.., ..count]).to_owned())
    };
    let rise = |mut directions: Array2<f64>, c: f64| -> Result<_, String> {
        let mut reached = 0.0_f64;
        loop {
            let codes = white.dot(&directions);
            let weights = codes.map_axis(Axis(1), |code| (-0.5 * c * code.dot(&code)).exp());
            let value = weights.sum();
            if !(value > reached * (1.0 + tolerance)) {
                return Ok((directions, weights));
            }
            reached = value;
            directions = lowest(&weights, directions.ncols())?;
        }
    };
    let ends = (0..SEARCHES)
        .into_par_iter()
        .map(|search| -> Result<Vec<(f64, Array2<f64>)>, String> {
            let hash = splitmix64_hash(seed ^ splitmix64_hash(search));
            let row = white.row((hash % white.nrows() as u64) as usize);
            let length = row.dot(&row).sqrt();
            let mut one = row.to_owned().insert_axis(Axis(1));
            if length > 0.0 {
                one /= length;
            }
            (0..WIDTHS)
                .map(|quarterings| {
                    let c = 4_f64.powi(quarterings);
                    let (directions, weights) = rise(one.clone(), c)?;
                    one = directions;
                    let (wide, _) = rise(lowest(&weights, width)?, c)?;
                    let codes = white.dot(&wide);
                    let sizes = codes.map_axis(Axis(1), |code| code.dot(&code)).to_vec();
                    Ok((users(&sizes, width).0, wide))
                })
                .collect()
        })
        .collect::<Result<Vec<_>, String>>()?;
    ends.into_iter()
        .flatten()
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, directions)| directions)
        .ok_or_else(|| "support seed: no search for a block was asked for".to_string())
}

/// Orthonormal rows that span what the columns of `codes` pick out of `rows`.
fn image(rows: &Array2<f64>, codes: &Array2<f64>) -> Result<Array2<f32>, String> {
    let image = codes.t().dot(rows);
    let (squares, axes) = eigen(&image.dot(&image.t()))?;
    let mut spanned = axes.t().dot(&image);
    for (mut direction, &square) in spanned.outer_iter_mut().zip(&squares) {
        if square > 0.0 {
            direction /= square.sqrt();
        }
    }
    Ok(spanned.mapv(|value| value as f32))
}

/// Which rows use a block, from the squared lengths of their `width` codes in it, and how much
/// likelier the codes are if some do not.
///
/// The codes are normal with one variance in the rows that use the block, and with a smaller one,
/// of noise and of what other blocks leak, in the rest. The likeliest variances and share are
/// found by expectation maximization. All rows use the block if one variance is as good, by the
/// Bayesian information criterion.
fn users(sizes: &[f64], width: usize) -> (f64, Vec<bool>) {
    let (n, width) = (sizes.len() as f64, width as f64);
    let whole = sizes.iter().sum::<f64>() / (n * width);
    if sizes.len() < 2 || !(whole > 0.0) {
        return (0.0, vec![true; sizes.len()]);
    }
    let log_density = |size: f64, variance: f64| -0.5 * (size / variance + width * variance.ln());
    let alone = n.ln() + sizes.iter().map(|&size| log_density(size, whole)).sum::<f64>();
    let mut best = (0.0, vec![true; sizes.len()]);
    for halvings in 1..=WIDTHS {
        let (mut unused, mut used) = (whole * 0.25_f64.powi(halvings), whole);
        let mut share = 0.5_f64;
        let mut last = f64::NEG_INFINITY;
        loop {
            let (mut likelihood, mut count, mut energy) = (0.0_f64, 0.0_f64, 0.0_f64);
            let mut uses = Vec::with_capacity(sizes.len());
            for &size in sizes {
                let without = share.ln() + log_density(size, unused);
                let with = (1.0 - share).ln() + log_density(size, used);
                let most = without.max(with);
                let sum = (without - most).exp() + (with - most).exp();
                let chance = (without - most).exp() / sum;
                likelihood += most + sum.ln();
                count += chance;
                energy += chance * size;
                uses.push(with >= without);
            }
            if !(likelihood - last > f64::EPSILON.sqrt() * n) {
                if likelihood - alone > best.0 {
                    best = (likelihood - alone, uses);
                }
                break;
            }
            last = likelihood;
            share = (count / n).clamp(n.recip(), 1.0 - n.recip());
            let floor = whole * f64::EPSILON;
            unused = (energy / (width * count)).max(floor);
            used = ((whole * n * width - energy) / (width * (n - count))).max(floor);
        }
    }
    best
}

/// The eigenvalues of a symmetric matrix, ascending, and its eigenvectors in columns.
pub(super) fn eigen(matrix: &Array2<f64>) -> Result<(Array1<f64>, Array2<f64>), String> {
    matrix
        .eigh(Side::Lower)
        .map_err(|error| format!("support seed eigensystem: {error}"))
}

/// The parts of centred rows along their `most` strongest principal axes, each scaled to unit
/// variance. There are fewer columns if the rows span fewer directions.
pub(super) fn whiten(own: &Array2<f64>, most: usize) -> Result<Array2<f64>, String> {
    let (n, p) = own.dim();
    let wide = p > n;
    let gram = if wide { own.dot(&own.t()) } else { fast_ata(own) };
    let (values, vectors) = eigen(&gram)?;
    let largest = values.iter().fold(0.0_f64, |largest, value| largest.max(*value));
    let floor = largest * f64::EPSILON * (n + p) as f64;
    let kept = (0..values.len())
        .rev()
        .take(most)
        .filter(|&index| values[index] > floor)
        .collect::<Vec<_>>();
    let mut axes = vectors.select(Axis(1), &kept);
    for (mut axis, &index) in axes.columns_mut().into_iter().zip(&kept) {
        axis *= if wide { (n as f64).sqrt() } else { (n as f64 / values[index]).sqrt() };
    }
    Ok(if wide { axes } else { own.dot(&axes) })
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::utils::splitmix64;
    use std::f64::consts::TAU;

    /// Uniform numbers in `[0, 1)`.
    struct Uniform(u64);

    impl Uniform {
        fn next(&mut self) -> f64 {
            (splitmix64(&mut self.0) >> 11) as f64 / (1_u64 << 53) as f64
        }

        fn below(&mut self, count: usize) -> usize {
            (self.next() * count as f64) as usize
        }
    }

    /// `n` rows of unit circles in random planes of `p` columns, orthogonal if there is room, and
    /// noise. `held` says which circles each row holds.
    fn circles(
        random: &mut Uniform,
        p: usize,
        count: usize,
        held: &[Vec<usize>],
    ) -> Array2<f64> {
        let mut axes = Array2::<f64>::from_shape_simple_fn((2 * count, p), || random.next() - 0.5);
        for index in 0..2 * count {
            let first = if 2 * count <= p { 0 } else { index - index % 2 };
            for other in first..index {
                let overlap = axes.row(index).dot(&axes.row(other));
                let other = axes.row(other).to_owned();
                axes.row_mut(index).scaled_add(-overlap, &other);
            }
            let length = axes.row(index).dot(&axes.row(index)).sqrt();
            axes.row_mut(index).mapv_inplace(|value| value / length);
        }
        let mut rows =
            Array2::<f64>::from_shape_simple_fn((held.len(), p), || 0.03 * (random.next() - 0.5));
        for (mut row, held) in rows.outer_iter_mut().zip(held) {
            for &circle in held {
                let (sine, cosine) = (TAU * random.next()).sin_cos();
                row.scaled_add(cosine, &axes.row(2 * circle));
                row.scaled_add(sine, &axes.row(2 * circle + 1));
            }
        }
        rows
    }

    /// Every circle's rows must be those of one atom of its own, but for the share `wrong`.
    fn check(name: &str, routes: &Routes, count: usize, held: &[Vec<usize>], wrong: f64) {
        let mut taken = vec![false; routes.rows.len()];
        for circle in 0..count {
            let own = (0..held.len())
                .filter(|&row| held[row].contains(&circle))
                .collect::<Vec<_>>();
            let differing = |rows: &[usize]| {
                let shared = rows.iter().filter(|row| own.binary_search(row).is_ok()).count();
                rows.len() + own.len() - 2 * shared
            };
            let atom = (0..routes.rows.len())
                .min_by_key(|&atom| differing(&routes.rows[atom]))
                .expect("atoms");
            let differ = differing(&routes.rows[atom]);
            assert!(
                differ as f64 <= wrong * own.len() as f64,
                "{name}: circle {circle} has {} rows, its best atom {}, and {differ} differ",
                own.len(),
                routes.rows[atom].len(),
            );
            assert!(!taken[atom], "{name}: atom {atom} has two circles");
            taken[atom] = true;
        }
    }

    /// Two of eight circles in every row, so that each is alone in none.
    #[test]
    fn circles_of_which_every_row_holds_two_get_an_atom_each() {
        for seed in 0..3 {
            let mut random = Uniform(seed);
            let held = (0..800)
                .map(|_| {
                    let first = random.below(8);
                    vec![first, (first + 1 + random.below(7)) % 8]
                })
                .collect::<Vec<_>>();
            let rows = circles(&mut random, 24, 8, &held);
            let routes = route(rows.view(), 8, 2, 2, seed).expect("routes");
            check(&format!("seed {seed}"), &routes, 8, &held, 0.0);
        }
    }

    /// Rows that hold only one of two circles must not start on the other. Any two blocks of the
    /// four directions explain all rows equally well.
    #[test]
    fn a_row_starts_only_on_the_circles_it_holds() {
        for seed in 0..10 {
            let mut random = Uniform(seed);
            let held = (0..600)
                .map(|row| match row % 10 {
                    0..3 => vec![0],
                    3..6 => vec![1],
                    _ => vec![0, 1],
                })
                .collect::<Vec<_>>();
            let rows = circles(&mut random, 24, 2, &held);
            let routes = route(rows.view(), 2, 2, 2, seed).expect("routes");
            check(&format!("seed {seed}"), &routes, 2, &held, 0.02);
        }
    }

    /// Every row holds every circle, so no row does without a plane, and the covariance says
    /// nothing about which directions belong together. On the right plane all codes are as long.
    #[test]
    fn circles_that_every_row_holds_get_an_atom_each() {
        for (n, count) in [(100, 2), (300, 3), (600, 4)] {
            for seed in 0..5 {
                let mut random = Uniform(seed);
                let held = vec![(0..count).collect::<Vec<_>>(); n];
                let rows = circles(&mut random, 24, count, &held);
                let routes = route(rows.view(), count, 2, count, seed).expect("routes");
                for (atom, codes) in routes.codes.iter().enumerate() {
                    let sizes = codes.chunks(2).map(|code| code[0] * code[0] + code[1] * code[1]);
                    let sizes = sizes.collect::<Vec<_>>();
                    let mean = sizes.iter().sum::<f64>() / sizes.len() as f64;
                    let apart = sizes.iter().map(|size| (size / mean - 1.0).abs());
                    let apart = apart.fold(0.0_f64, f64::max);
                    assert!(
                        sizes.len() == n && apart < 0.6,
                        "{count} circles, seed {seed}: atom {atom} has {} of {n} rows, and squared \
                         lengths up to {apart:.3} off their mean",
                        sizes.len(),
                    );
                }
            }
        }
    }

    /// Twelve circles in eight columns, one in each row, and 24 in 16 columns, two in each. So
    /// whitening cannot set them apart.
    #[test]
    fn more_circles_than_the_columns_have_room_for_get_an_atom_each() {
        for seed in 0..3 {
            let mut random = Uniform(seed);
            let held = (0..1200).map(|_| vec![random.below(12)]).collect::<Vec<_>>();
            let rows = circles(&mut random, 8, 12, &held);
            let routes = route(rows.view(), 12, 2, 1, seed).expect("routes");
            // Planes that nearly cross share the rows at the crossing.
            check(&format!("one of 12, seed {seed}"), &routes, 12, &held, 0.05);

            let held = (0..2000)
                .map(|_| {
                    let first = random.below(24);
                    vec![first, (first + 1 + random.below(23)) % 24]
                })
                .collect::<Vec<_>>();
            let rows = circles(&mut random, 16, 24, &held);
            let routes = route(rows.view(), 24, 2, 2, seed).expect("routes");
            // Even on the true planes one circle in six is explained as well by others.
            check(&format!("two of 24, seed {seed}"), &routes, 24, &held, 0.5);
        }
    }

    #[test]
    fn a_block_is_used_by_the_rows_whose_codes_are_longer_than_the_rest() {
        let mut random = Uniform(5);
        let mut sizes = |count: usize, scale: f64| {
            (0..count)
                .map(|_| -2.0 * scale * (1.0 - random.next()).ln())
                .collect::<Vec<_>>()
        };
        let (quiet, loud) = (sizes(300, 1.0e-4), sizes(100, 1.0));
        let both = [quiet.as_slice(), loud.as_slice()].concat();
        let (gain, used) = users(&both, 2);
        let wrong = used.iter().enumerate().filter(|&(row, &used)| used != (row >= 300)).count();
        assert!(gain > 0.0 && wrong <= 4, "{wrong} of 400 rows are wrong");
        assert!(users(&loud, 2).1.iter().all(|&used| used), "one variance is enough");
        assert!(users(&[0.0; 5], 2).1.iter().all(|&used| used));
        assert_eq!(users(&[1.0], 2), (0.0, vec![true]), "one row uses its block");
    }
}
