use super::decoder::{Uses, update};
use super::{Codes, Dictionary, code_rows, moments};
use crate::rows::Rows;
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use ndarray::{Array2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use std::ops::Range;

/// What to fit. Everything else follows from the data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DictionaryConfig {
    /// Number of blocks.
    pub blocks: usize,
    /// Atoms in one block.
    pub block_size: usize,
    /// Most blocks one row may use.
    pub active: usize,
    /// The fit ends when one turn lowers the error by no more than this share.
    pub tolerance: f64,
    /// Chooses the rows that blocks start from.
    pub seed: u64,
}

impl DictionaryConfig {
    pub fn new(blocks: usize, block_size: usize, active: usize) -> Self {
        Self {
            blocks,
            block_size,
            active,
            tolerance: 1.0e-4,
            seed: 0,
        }
    }

    fn check(&self, rows: usize, width: usize) -> Result<(), String> {
        let Self {
            blocks,
            block_size,
            active,
            tolerance,
            ..
        } = *self;
        if block_size == 0 || block_size > width {
            return Err(format!(
                "block_size must be 1 to {width}, the row width; got {block_size}"
            ));
        }
        if active == 0 || active > blocks {
            return Err(format!(
                "active must be 1 to {blocks}, the number of blocks; got {active}"
            ));
        }
        if blocks.saturating_mul(block_size) > rows || blocks >= u32::MAX as usize {
            return Err(format!(
                "{blocks} blocks of {block_size} atoms need at least as many rows; got {rows}"
            ));
        }
        if !(tolerance > 0.0 && tolerance < 1.0) {
            return Err(format!(
                "tolerance must lie between 0 and 1; got {tolerance}"
            ));
        }
        Ok(())
    }
}

/// A converged fit.
#[derive(Clone, Debug)]
pub struct DictionaryFit {
    pub dictionary: Dictionary,
    /// Codes of the rows it was fitted to.
    pub codes: Codes,
    /// Squared error after each coding pass. It never rises.
    pub errors: Vec<f64>,
    /// Sum of squares of the rows about their mean.
    pub total: f64,
}

impl DictionaryFit {
    /// Share of the variance explained in the rows it was fitted to.
    pub fn explained_variance(&self) -> f64 {
        1.0 - self.errors[self.errors.len() - 1] / self.total
    }
}

/// Fit a dictionary to `rows`.
pub fn fit(rows: &impl Rows, config: &DictionaryConfig) -> Result<DictionaryFit, String> {
    let (n, width) = (rows.len(), rows.width());
    config.check(n, width)?;
    let (blocks, b) = (config.blocks, config.block_size);
    let (mean, total) = moments(rows)?;
    let mut dictionary = Dictionary {
        mean,
        atoms: Array2::zeros((blocks * b, width)),
        block_size: b,
        active: config.active,
    };
    let mut codes = Codes::empty(n, config.active, b);
    // Before the first pass nothing is explained: every block is free, and a row's
    // loss is its squared length.
    let mut losses = lengths(rows, &dictionary);
    let mut errors: Vec<f64> = Vec::new();
    fill_blocks(rows, &mut dictionary, &codes, &losses, config.seed);
    loop {
        let mut cross = Array2::<f64>::zeros((blocks * b, width));
        code_rows(rows, &dictionary, &mut codes, &mut losses, Some(&mut cross));
        let error = losses.iter().sum::<f64>();
        if !error.is_finite() {
            return Err("the error is not finite".to_string());
        }
        let gain = errors.last().map(|last| last - error);
        errors.push(error);
        log::info!(
            "dictionary pass {}: explained {}",
            errors.len(),
            1.0 - error / total
        );
        if gain.is_some_and(|gain| gain <= config.tolerance * error) || error <= 0.0 {
            return Ok(DictionaryFit {
                dictionary,
                codes,
                errors,
                total,
            });
        }
        let uses = Uses::of(codes.support.view(), blocks);
        update(
            &mut dictionary.atoms,
            codes.support.view(),
            codes.values.view(),
            &uses,
            &cross,
            config.tolerance * error,
        );
        for block in (0..blocks).filter(|&block| uses.block(block).is_empty()) {
            dictionary
                .atoms
                .slice_mut(s![block * b..(block + 1) * b, ..])
                .fill(0.0);
        }
        let seed = splitmix64_hash(config.seed ^ errors.len() as u64);
        fill_blocks(rows, &mut dictionary, &codes, &losses, seed);
    }
}

fn lengths(rows: &impl Rows, dictionary: &Dictionary) -> Vec<f64> {
    let n = rows.len();
    let mut lengths = Vec::with_capacity(n);
    let mut part = Array2::<f32>::zeros((n.min(4096), rows.width()));
    for start in (0..n).step_by(part.nrows()) {
        let mut part = part.slice_mut(s![..(n - start).min(4096), ..]);
        rows.read(start, part.view_mut());
        part -= &dictionary.mean;
        lengths.extend(part.outer_iter().map(|row| {
            row.iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
        }));
    }
    lengths
}

/// Make every block orthonormal. A row of zeros, or one that the block's earlier atoms
/// already span, is replaced by what is left of a badly explained data row.
fn fill_blocks(
    rows: &impl Rows,
    dictionary: &mut Dictionary,
    codes: &Codes,
    losses: &[f64],
    seed: u64,
) {
    let (b, width) = (dictionary.block_size, dictionary.atoms.ncols());
    let before = dictionary.atoms.clone();
    let vacant: Vec<usize> = dictionary
        .atoms
        .axis_chunks_iter_mut(Axis(0), b)
        .into_par_iter()
        .enumerate()
        .flat_map_iter(|(block, mut atoms)| {
            let empty: Vec<usize> = (0..b)
                .filter(|&r| !orthonormalize(&mut atoms, r, 0..r))
                .collect();
            empty.into_iter().map(move |r| block * b + r)
        })
        .collect();
    let mut from = draw(losses, vacant.len(), seed).into_iter();
    let mut start = Array2::<f32>::zeros((1, width));
    for atom in vacant {
        let (block, r) = (atom / b, atom % b);
        let mut atoms = dictionary
            .atoms
            .slice_mut(s![block * b..(block + 1) * b, ..]);
        if let Some(row) = from.next() {
            rows.read(row, start.view_mut());
            start -= &dictionary.mean;
            codes.add_to(row, before.view(), -1.0, start.row_mut(0));
            atoms.row_mut(r).assign(&start.row(0));
        }
        // A row that is explained exactly leaves nothing to start from: draw signs.
        let mut state = splitmix64_hash(seed ^ atom as u64);
        while !orthonormalize(&mut atoms, r, 0..b) {
            for value in atoms.row_mut(r) {
                *value = if splitmix64(&mut state) & 1 == 0 {
                    1.0
                } else {
                    -1.0
                };
            }
        }
    }
}

/// Make row `r` a unit vector orthogonal to the rows `others`, which are orthonormal or
/// zero. Says whether enough of it was left; if not, it is set to zero.
fn orthonormalize(atoms: &mut ArrayViewMut2<'_, f32>, r: usize, others: Range<usize>) -> bool {
    let mut own: Vec<f64> = atoms.row(r).iter().map(|&v| f64::from(v)).collect();
    let length = own.iter().map(|v| v * v).sum::<f64>().sqrt();
    // The second round removes what rounding left behind in the first.
    for other in others.clone().chain(others).filter(|&other| other != r) {
        let row = atoms.row(other);
        let overlap = row
            .iter()
            .zip(&own)
            .map(|(&a, b)| f64::from(a) * b)
            .sum::<f64>();
        for (value, &other) in own.iter_mut().zip(row) {
            *value -= overlap * f64::from(other);
        }
    }
    let left = own.iter().map(|v| v * v).sum::<f64>().sqrt();
    let enough = left > 1.0e-5 * length;
    for (value, own) in atoms.row_mut(r).iter_mut().zip(own) {
        *value = if enough { (own / left) as f32 } else { 0.0 };
    }
    enough
}

/// `count` different rows, drawn with chances in proportion to their losses.
fn draw(losses: &[f64], count: usize, seed: u64) -> Vec<usize> {
    let mut keys: Vec<(f64, usize)> = losses
        .par_iter()
        .enumerate()
        .filter(|(_, loss)| **loss > 0.0)
        .map(|(row, loss)| {
            let hash = splitmix64_hash(seed ^ splitmix64_hash(row as u64));
            let uniform = ((hash >> 11) as f64 + 0.5) / (1u64 << 53) as f64;
            (-uniform.ln() / loss, row)
        })
        .collect();
    keys.par_sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    keys.into_iter().take(count).map(|(_, row)| row).collect()
}
