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

use crate::dictionary::{self, Codes, Dictionary, DictionaryConfig, DictionaryFit, EMPTY};
use faer::Side;
use gam_linalg::faer_ndarray::{FaerEigh, fast_ata};
use gam_linalg::utils::splitmix64_hash;
use ndarray::{Array1, Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

/// Searches from different rows for each block of the start, of which the best end counts. More
/// of them only take longer.
const SEARCHES: u64 = 8;

/// Widths of the unused rows' codes that [`users`] starts from, each half the one before.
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
        for (&(row, slot), used) in picks.iter().zip(users(&sizes, block_size)) {
            if used || strongest[row] == slot {
                routes.rows[atom].push(row);
                routes.codes[atom].extend(code(row, slot));
            }
        }
    }
    Ok(routes)
}

/// Fit the dictionary of blocks to centred rows. Once it has settled, the block that the others
/// could replace best is given up for the emptiest directions of what is left unexplained, as
/// long as that explains more. Each block is tried before the fit ends.
fn learn(rows: &Array2<f64>, config: &DictionaryConfig) -> Result<DictionaryFit, String> {
    let single = rows.mapv(|value| value as f32);
    let b = config.block_size;
    let (mut fit, mut margins) =
        dictionary::settle(&single.view(), config, first_blocks(rows, &single, config)?)?;
    let first = fit.explained_variance();
    let (mut tried, mut failed) = (0_u64, 0);
    while failed < config.blocks && fit.error > f64::from(f32::EPSILON) * fit.total {
        tried += 1;
        let left = unexplained(&single, &fit.dictionary, &fit.codes);
        let white = whiten(&left, config.blocks * b)?;
        if white.ncols() < b {
            break;
        }
        let seed = splitmix64_hash(config.seed ^ splitmix64_hash(tried));
        let directions = emptiest(&white, b, config.tolerance, 1, seed)?;
        let mut order = (0..config.blocks).collect::<Vec<_>>();
        order.sort_by(|&i, &j| margins[i].total_cmp(&margins[j]));
        let place = order[failed] * b;
        let mut atoms = fit.dictionary.atoms.clone();
        atoms
            .slice_mut(s![place..place + b, ..])
            .assign(&image(&left, &white.dot(&directions))?);
        let (other, others) = dictionary::settle(&single.view(), config, atoms)?;
        if other.error < (1.0 - config.tolerance) * fit.error {
            (fit, margins, failed) = (other, others, 0);
        } else {
            failed += 1;
        }
    }
    log::info!(
        "support seed: {} blocks of {b} explain {first:.4} of the variance, and {:.4} after \
         {tried} exchanges were tried",
        config.blocks,
        fit.explained_variance()
    );
    Ok(fit)
}

/// Blocks to start the dictionary from. Each is looked for apart from the earlier ones; when
/// these leave no room, the rest are looked for in what they leave unexplained. A block that is
/// not found is zero.
fn first_blocks(
    rows: &Array2<f64>,
    single: &Array2<f32>,
    config: &DictionaryConfig,
) -> Result<Array2<f32>, String> {
    let (blocks, b) = (config.blocks, config.block_size);
    let mut atoms = Array2::<f32>::zeros((blocks * b, rows.ncols()));
    let mut found = 0;
    let mut left = rows.clone();
    loop {
        let mut white = whiten(&left, blocks * b)?;
        if white.ncols() < b {
            return Ok(atoms);
        }
        while white.ncols() >= b {
            let seed = splitmix64_hash(config.seed ^ splitmix64_hash(!(found as u64)));
            let directions = emptiest(&white, b, config.tolerance, SEARCHES, seed)?;
            atoms
                .slice_mut(s![found * b..(found + 1) * b, ..])
                .assign(&image(&left, &white.dot(&directions))?);
            found += 1;
            if found == blocks {
                return Ok(atoms);
            }
            let (_, axes) = eigen(&directions.dot(&directions.t()))?;
            white = white.dot(&axes.slice(s![.., ..white.ncols() - b]));
        }
        let dictionary = Dictionary {
            mean: Array1::zeros(rows.ncols()),
            atoms: atoms.slice(s![..found * b, ..]).to_owned(),
            block_size: b,
            active: config.active.min(found),
        };
        left = unexplained(single, &dictionary, &dictionary.encode(&single.view())?);
    }
}

fn unexplained(rows: &Array2<f32>, dictionary: &Dictionary, codes: &Codes) -> Array2<f64> {
    (rows - &dictionary.reconstruct(codes)).mapv(f64::from)
}

/// The `width` orthonormal directions `W` of whitened rows `x` in which the most rows have next
/// to nothing: those that raise the mean of `exp(−½|Wᵀx|²)` most.
///
/// This is a convex function of `|Wᵀx|²`, so it grows at least as much as its tangent when the
/// rows, weighted by their own terms, are given the directions in which they vary least. One
/// direction is looked for first and then widened. It ends within one shape, while two
/// directions looked for together can stay in one shape each.
///
/// The best end of `searches` counts. A step that gains less than the share `tolerance` is the
/// last.
fn emptiest(
    white: &Array2<f64>,
    width: usize,
    tolerance: f64,
    searches: u64,
    seed: u64,
) -> Result<Array2<f64>, String> {
    let n = white.nrows();
    let ends = (0..searches)
        .into_par_iter()
        .map(|search| -> Result<(f64, Array2<f64>), String> {
            let hash = splitmix64_hash(seed ^ splitmix64_hash(search));
            let row = white.row((hash % n as u64) as usize);
            let length = row.dot(&row).sqrt();
            let mut directions = row.to_owned().insert_axis(Axis(1));
            if length > 0.0 {
                directions /= length;
            }
            let mut reached = 0.0_f64;
            loop {
                let terms = white
                    .dot(&directions)
                    .map_axis(Axis(1), |codes| (-0.5 * codes.dot(&codes)).exp());
                let value = terms.sum() / n as f64;
                let mut wide = directions.ncols();
                if value > reached * (1.0 + tolerance) {
                    reached = value;
                } else if wide == width {
                    return Ok((value, directions));
                } else {
                    (wide, reached) = (width, 0.0);
                }
                let weights = terms.mapv(f64::sqrt).insert_axis(Axis(1));
                let (_, axes) = eigen(&fast_ata(&(white * &weights)))?;
                directions = axes.slice(s![.., ..wide]).to_owned();
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    ends.into_iter()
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

/// Which rows use a block, from the squared lengths of their `width` codes in it.
///
/// The codes are normal with one variance in the rows that use the block, and with a smaller one,
/// of noise and of what other blocks leak, in the rest. The likeliest variances and share are
/// found by expectation maximization. All rows use the block if one variance is as good, by the
/// Bayesian information criterion.
fn users(sizes: &[f64], width: usize) -> Vec<bool> {
    let (n, width) = (sizes.len() as f64, width as f64);
    let whole = sizes.iter().sum::<f64>() / (n * width);
    if !(whole > 0.0) {
        return vec![true; sizes.len()];
    }
    let log_density = |size: f64, variance: f64| -0.5 * (size / variance + width * variance.ln());
    let alone = sizes.iter().map(|&size| log_density(size, whole)).sum::<f64>();
    let mut best = (alone + n.ln(), vec![true; sizes.len()]);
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
                if likelihood > best.0 {
                    best = (likelihood, uses);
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
    best.1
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
        for seed in 0..3 {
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

    /// Twelve circles in eight columns, so that whitening cannot set them apart.
    #[test]
    fn more_circles_than_the_columns_have_room_for_get_an_atom_each() {
        for seed in 0..3 {
            let mut random = Uniform(seed);
            let held = (0..1200).map(|_| vec![random.below(12)]).collect::<Vec<_>>();
            let rows = circles(&mut random, 8, 12, &held);
            let routes = route(rows.view(), 12, 2, 1, seed).expect("routes");
            // Planes that nearly cross share the rows at the crossing.
            check(&format!("seed {seed}"), &routes, 12, &held, 0.05);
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
        let used = users(&both, 2);
        let wrong = used.iter().enumerate().filter(|&(row, &used)| used != (row >= 300)).count();
        assert!(wrong <= 4, "{wrong} of 400 rows are wrong");
        assert!(users(&loud, 2).iter().all(|&used| used), "one variance is enough");
        assert!(users(&[0.0; 5], 2).iter().all(|&used| used));
    }
}
