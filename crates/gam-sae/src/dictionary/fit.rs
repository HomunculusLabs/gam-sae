use super::decoder::{Uses, update};
use super::{Codes, Dictionary, batch_rows, code_rows, moments, multiply_transposed};
use crate::rows::Rows;
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, s};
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
    /// Squared error of these rows.
    pub error: f64,
    /// Sum of squares of the rows about their mean.
    pub total: f64,
    /// Coding passes over the rows.
    pub passes: usize,
}

impl DictionaryFit {
    /// Share of the variance explained in the rows it was fitted to.
    pub fn explained_variance(&self) -> f64 {
        1.0 - self.error / self.total
    }
}

/// Fit a dictionary to `rows`.
pub fn fit(rows: &impl Rows, config: &DictionaryConfig) -> Result<DictionaryFit, String> {
    config.check(rows.len(), rows.width())?;
    let (mean, total) = moments(rows)?;
    let atoms = Array2::zeros((config.blocks * config.block_size, rows.width()));
    let mut state = State::new(rows, config, mean, atoms);
    let mut passes = state.settle(rows, config)?.len();
    loop {
        let mut other = state.clone();
        if !other.exchange(rows, splitmix64_hash(config.seed ^ passes as u64)) {
            break;
        }
        passes += other.settle(rows, config)?.len();
        if other.error >= (1.0 - config.tolerance) * state.error {
            break;
        }
        state = other;
    }
    Ok(state.finish(total, passes))
}

/// Settle from the blocks `atoms` and exchange none. Also says what each block explains beyond
/// the runner-up, summed over the rows that picked it.
pub(crate) fn settle(
    rows: &impl Rows,
    config: &DictionaryConfig,
    atoms: Array2<f32>,
) -> Result<(DictionaryFit, Vec<f64>), String> {
    config.check(rows.len(), rows.width())?;
    let (mean, total) = moments(rows)?;
    let mut state = State::new(rows, config, mean, atoms);
    let passes = state.settle(rows, config)?.len();
    let margins = std::mem::take(&mut state.margins);
    Ok((state.finish(total, passes), margins))
}

/// A dictionary with the codes that go with it.
#[derive(Clone)]
pub(super) struct State {
    dictionary: Dictionary,
    codes: Codes,
    /// Squared error of each row, and their sum.
    losses: Vec<f64>,
    error: f64,
    /// What each block explains beyond the runner-up, summed over the rows that picked it.
    margins: Vec<f64>,
}

impl State {
    /// The blocks `atoms`, with rows in place of those that are zero. Nothing is explained
    /// yet, so a row's error is its squared length.
    pub(super) fn new(
        rows: &impl Rows,
        config: &DictionaryConfig,
        mean: Array1<f32>,
        atoms: Array2<f32>,
    ) -> Self {
        let (blocks, b) = (config.blocks, config.block_size);
        let dictionary = Dictionary {
            mean,
            atoms: atoms.clone(),
            block_size: b,
            active: config.active,
        };
        let losses = lengths(rows, &dictionary);
        let mut state = Self {
            dictionary,
            codes: Codes::empty(rows.len(), config.active, b),
            error: losses.iter().sum(),
            losses,
            margins: vec![0.0; blocks],
        };
        state.fill(rows, atoms, config.seed);
        state
    }

    fn finish(self, total: f64, passes: usize) -> DictionaryFit {
        DictionaryFit {
            error: self.error,
            dictionary: self.dictionary,
            codes: self.codes,
            total,
            passes,
        }
    }

    /// Alternate until one turn no longer lowers the error by more than the stated
    /// share. Returns the error after each coding pass; it never rises.
    pub(super) fn settle(
        &mut self,
        rows: &impl Rows,
        config: &DictionaryConfig,
    ) -> Result<Vec<f64>, String> {
        let (blocks, b) = (config.blocks, config.block_size);
        let mut errors: Vec<f64> = Vec::new();
        loop {
            let mut cross = Array2::<f64>::zeros((blocks * b, rows.width()));
            self.margins.fill(0.0);
            code_rows(
                rows,
                &self.dictionary,
                &mut self.codes,
                &mut self.losses,
                &mut self.margins,
                Some(&mut cross),
            );
            self.error = self.losses.iter().sum();
            if !self.error.is_finite() {
                return Err("the error is not finite".to_string());
            }
            log::info!("dictionary pass: squared error {}", self.error);
            let gain = errors.last().map(|last| last - self.error);
            errors.push(self.error);
            let enough = config.tolerance * self.error;
            if gain.is_some_and(|gain| gain <= enough) || self.error <= 0.0 {
                return Ok(errors);
            }
            let uses = Uses::of(self.codes.support.view(), blocks);
            let atoms = &mut self.dictionary.atoms;
            update(
                atoms,
                self.codes.support.view(),
                self.codes.values.view(),
                &uses,
                &cross,
                enough,
            );
            for (block, mut atoms) in atoms.axis_chunks_iter_mut(Axis(0), b).enumerate() {
                if uses.block(block).is_empty() {
                    atoms.fill(0.0);
                }
            }
            let atoms = atoms.clone();
            let turn = errors.len() as u64;
            self.fill(rows, atoms, splitmix64_hash(config.seed ^ turn));
        }
    }

    /// Give up blocks that the runner-up could almost replace, for directions that
    /// would explain more. The error can rise at first. Says whether any block was
    /// exchanged.
    fn exchange(&mut self, rows: &impl Rows, seed: u64) -> bool {
        let (b, width) = (self.dictionary.block_size, rows.width());
        let from = draw(&self.losses, self.margins.len(), seed);
        let mut directions = Array2::<f32>::zeros((from.len(), width));
        for (&row, mut direction) in from.iter().zip(directions.outer_iter_mut()) {
            self.residual(rows, row, direction.view_mut().insert_axis(Axis(0)));
            let length = direction.dot(&direction).sqrt();
            direction /= length.max(f32::MIN_POSITIVE);
        }
        let mut gains = self.gains(rows, directions.view());
        let mut blocks: Vec<usize> = (0..self.margins.len()).collect();
        blocks.sort_by(|&i, &j| self.margins[i].total_cmp(&self.margins[j]));
        let before = self.dictionary.atoms.clone();
        let mut exchanged = false;
        for block in blocks {
            let best = (0..gains.len()).max_by(|&i, &j| gains[i].total_cmp(&gains[j]));
            let Some(best) = best.filter(|&best| gains[best] > self.margins[block]) else {
                break;
            };
            // A direction like this one would mostly explain the same rows.
            let (taken, direction) = (gains[best], directions.row(best));
            gains
                .par_iter_mut()
                .zip(directions.outer_iter())
                .for_each(|(gain, other)| {
                    *gain -= taken * f64::from(other.dot(&direction)).powi(2);
                });
            gains[best] = 0.0;
            let mut atoms = self
                .dictionary
                .atoms
                .slice_mut(s![block * b..(block + 1) * b, ..]);
            atoms.fill(0.0);
            atoms.row_mut(0).assign(&direction);
            exchanged = true;
        }
        if exchanged {
            self.fill(rows, before, splitmix64_hash(seed));
        }
        exchanged
    }

    /// What each direction would explain if every row had a free slot for it.
    fn gains(&self, rows: &impl Rows, directions: ArrayView2<'_, f32>) -> Vec<f64> {
        let n = rows.len();
        let mut gains = vec![0.0; directions.nrows()];
        let batch = batch_rows(directions.nrows(), n);
        let mut part = Array2::<f32>::zeros((batch, rows.width()));
        let mut along = Array2::<f32>::zeros((batch, directions.nrows()));
        for start in (0..n).step_by(batch) {
            let size = batch.min(n - start);
            let mut part = part.slice_mut(s![..size, ..]);
            self.residual(rows, start, part.view_mut());
            let mut along = along.slice_mut(s![..size, ..]);
            multiply_transposed(along.view_mut(), part.view(), directions);
            for row in along.outer_iter() {
                for (gain, &value) in gains.iter_mut().zip(row) {
                    *gain += f64::from(value) * f64::from(value);
                }
            }
        }
        gains
    }

    /// What the codes leave unexplained of the rows from `start`.
    fn residual(&self, rows: &impl Rows, start: usize, mut out: ArrayViewMut2<'_, f32>) {
        rows.read(start, out.view_mut());
        out -= &self.dictionary.mean;
        let atoms = self.dictionary.atoms.view();
        out.outer_iter_mut()
            .into_par_iter()
            .enumerate()
            .for_each(|(row, out)| self.codes.add_to(start + row, atoms, -1.0, out));
    }

    /// Make every block orthonormal. A row of zeros, or one that the block's earlier
    /// atoms already span, is replaced by what the codes leave unexplained of a data row
    /// with the atoms `before`.
    fn fill(&mut self, rows: &impl Rows, before: Array2<f32>, seed: u64) {
        let b = self.dictionary.block_size;
        let vacant: Vec<usize> = self
            .dictionary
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
        let mut from = draw(&self.losses, vacant.len(), seed).into_iter();
        let mut start = Array2::<f32>::zeros((1, rows.width()));
        for atom in vacant {
            let (block, r) = (atom / b, atom % b);
            let mut atoms = self
                .dictionary
                .atoms
                .slice_mut(s![block * b..(block + 1) * b, ..]);
            if let Some(row) = from.next() {
                rows.read(row, start.view_mut());
                start -= &self.dictionary.mean;
                self.codes
                    .add_to(row, before.view(), -1.0, start.row_mut(0));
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
pub(crate) fn draw(losses: &[f64], count: usize, seed: u64) -> Vec<usize> {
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
