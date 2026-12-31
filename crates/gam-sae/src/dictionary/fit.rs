use super::decoder::{Uses, update};
use super::group::group;
use super::pursuit::Pursuit;
use super::{Codes, Dictionary, EMPTY, batch_rows, code_rows, moments, multiply_transposed};
use crate::rows::Rows;
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut2, Axis, s};
use rayon::prelude::*;
use std::ops::Range;

/// An atom is spare if other blocks leave less than this share of its squared length. The third
/// atom of a plane, tilted by the noise in the rows, is left about a hundredth of that. In fits to
/// activations of GPT-2 small, no block comes this close to a single other one.
const SPARE: f64 = 0.01;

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
        let atoms = blocks.saturating_mul(block_size);
        if atoms > rows || atoms >= u32::MAX as usize {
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
    let b = config.block_size;
    let active = config.active * b;
    let atoms = Array2::zeros((config.blocks * b, rows.width()));
    let mut state = State::new(rows, mean, atoms, 1, b, config.seed);
    state.improve(rows, config.tolerance)?;
    while state.dictionary.active < active {
        state.widen(active.min(2 * state.dictionary.active));
        state.improve(rows, config.tolerance)?;
    }
    if b > 1 {
        state.group(rows, b);
        state.settle(rows, config.tolerance)?;
        loop {
            let mut trial = state.clone();
            trial.ungroup(rows);
            trial.improve(rows, config.tolerance)?;
            trial.group(rows, b);
            trial.settle(rows, config.tolerance)?;
            // A round costs many passes, and each of them has to pay for itself.
            let due = config.tolerance * (trial.passes - state.passes) as f64;
            let paid = trial.error < (1.0 - due) * state.error;
            if trial.error < state.error {
                state = trial;
            } else {
                state.passes = trial.passes;
            }
            if !paid {
                break;
            }
        }
    }
    Ok(state.finish(total))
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
    let (b, active) = (config.block_size, config.active);
    let mut state = State::new(rows, mean, atoms, b, active, config.seed);
    state.settle(rows, config.tolerance)?;
    let margins = std::mem::take(&mut state.margins);
    Ok((state.finish(total), margins))
}

/// A dictionary with the codes that go with it.
#[derive(Clone)]
pub(super) struct State {
    dictionary: Dictionary,
    codes: Codes,
    /// Squared error of each row, and their sum.
    losses: Vec<f64>,
    pub(super) error: f64,
    /// What each block explains beyond the runner-up, summed over the rows that picked it.
    margins: Vec<f64>,
    /// `Σ c xᵀ` over the centred rows.
    cross: Array2<f64>,
    /// The best atoms for the codes that the last turn started from.
    last: Array2<f32>,
    /// Turns in a row that lowered the error without a restart.
    run: usize,
    /// Coding passes so far.
    passes: usize,
    seed: u64,
}

impl State {
    /// The blocks `atoms`, with rows in place of atoms that are zero. Nothing is explained
    /// yet, so a row's error is its squared length.
    pub(super) fn new(
        rows: &impl Rows,
        mean: Array1<f32>,
        atoms: Array2<f32>,
        block_size: usize,
        active: usize,
        seed: u64,
    ) -> Self {
        let shape = atoms.dim();
        let dictionary = Dictionary {
            mean,
            atoms,
            block_size,
            active,
        };
        let losses = lengths(rows, &dictionary);
        let mut state = Self {
            dictionary,
            codes: Codes::empty(rows.len(), active, block_size),
            error: losses.iter().sum(),
            losses,
            margins: vec![0.0; shape.0 / block_size],
            cross: Array2::zeros(shape),
            last: Array2::zeros(shape),
            run: 0,
            passes: 0,
            seed,
        };
        state.fill(rows);
        state
    }

    fn finish(self, total: f64) -> DictionaryFit {
        DictionaryFit {
            error: self.error,
            dictionary: self.dictionary,
            codes: self.codes,
            total,
            passes: self.passes,
        }
    }

    /// Code the rows with the atoms as they are.
    pub(super) fn code(&mut self, rows: &impl Rows) -> Result<(), String> {
        self.margins.fill(0.0);
        self.cross.fill(0.0);
        code_rows(
            rows,
            &self.dictionary,
            &mut self.codes,
            &mut self.losses,
            &mut self.margins,
            Some(&mut self.cross),
        );
        self.passes += 1;
        self.error = self.losses.iter().sum();
        if !self.error.is_finite() {
            return Err("the error is not finite".to_string());
        }
        log::info!("pass {}: squared error {}", self.passes, self.error);
        Ok(())
    }

    /// Fit the atoms to the codes, put unused blocks to work, and code the rows again.
    /// Returns by how much the error fell; it cannot rise.
    ///
    /// Many turns in a row move the atoms the same way, each a little. So a turn first goes
    /// beyond the best atoms by a share of what they moved since the last turn, a larger one
    /// the longer this works (Nesterov's k / (k + 3)). If the error does not fall that way,
    /// the rows are coded again with the best atoms.
    pub(super) fn turn(&mut self, rows: &impl Rows, tolerance: f64) -> Result<f64, String> {
        let b = self.dictionary.block_size;
        let uses = Uses::of(self.codes.support.view(), self.margins.len());
        let mut best = self.dictionary.atoms.clone();
        update(
            &mut best,
            self.codes.support.view(),
            self.codes.values.view(),
            &uses,
            &self.cross,
            tolerance * self.error,
        );
        let blocks = best.axis_chunks_iter_mut(Axis(0), b);
        let blocks = blocks.zip(self.last.axis_chunks_iter_mut(Axis(0), b));
        for (block, (mut best, mut last)) in blocks.enumerate() {
            if uses.block(block).is_empty() {
                best.fill(0.0);
                last.fill(0.0);
            }
        }
        let before = self.error;
        let last = std::mem::replace(&mut self.last, best);
        if self.run > 0 {
            let share = self.run as f32 / (self.run + 3) as f32;
            let kept = (self.codes.clone(), self.losses.clone());
            self.dictionary.atoms = &self.last + &((&self.last - &last) * share);
            self.fill(rows);
            self.code(rows)?;
            if self.error < before {
                self.run += 1;
                return Ok(before - self.error);
            }
            (self.codes, self.losses) = kept;
        }
        self.run = 1;
        self.dictionary.atoms.assign(&self.last);
        self.fill(rows);
        self.code(rows)?;
        Ok(before - self.error)
    }

    /// Take turns until one lowers the error by no more than the share `tolerance`.
    pub(super) fn settle(&mut self, rows: &impl Rows, tolerance: f64) -> Result<(), String> {
        self.run = 0;
        self.code(rows)?;
        while self.turn(rows, tolerance)? > tolerance * self.error {}
        Ok(())
    }

    /// Settle, and exchange single atoms for as long as that lowers the error. When it does
    /// not, half as many are tried.
    fn improve(&mut self, rows: &impl Rows, tolerance: f64) -> Result<(), String> {
        self.settle(rows, tolerance)?;
        let mut most = self.margins.len();
        while most > 0 {
            let enough = tolerance * self.error;
            let mut trial = self.clone();
            most = trial.exchange(rows, most);
            if most > 0 && trial.reaches(self.error - enough, rows, tolerance)? {
                *self = trial;
            } else {
                self.passes = trial.passes;
                self.seed = trial.seed;
                most /= 2;
            }
        }
        Ok(())
    }

    /// Take turns until the error is below `target`, or until it is clear that it will
    /// not get there: gains that go on to fall as they just did have a finite sum.
    fn reaches(&mut self, target: f64, rows: &impl Rows, tolerance: f64) -> Result<bool, String> {
        self.run = 0;
        self.code(rows)?;
        let mut last = 0.0;
        while self.error >= target {
            let gain = self.turn(rows, tolerance)?;
            let left = if gain < last {
                gain * gain / (last - gain)
            } else {
                f64::INFINITY
            };
            if gain <= tolerance * self.error || self.error - left >= target {
                break;
            }
            last = gain;
        }
        Ok(self.error < target)
    }

    /// Make blocks of `b` of the single atoms that go together. Atoms that the blocks have to
    /// spare start again from what the single atoms leave unexplained of a data row.
    fn group(&mut self, rows: &impl Rows, b: usize) {
        let atoms = self.margins.len();
        let order = group(&self.codes, atoms, b);
        let mut blocks = self.dictionary.atoms.select(Axis(0), &order);
        let spare = spare(blocks.view(), b, self.dictionary.active / b);
        if !spare.is_empty() {
            let seed = splitmix64(&mut self.seed);
            let from = draw(&self.losses, spare.len(), seed);
            for (atom, row) in spare.into_iter().zip(from) {
                let mut start = blocks.slice_mut(s![atom..=atom, ..]);
                rows.read(row, start.view_mut());
                start -= &self.dictionary.mean;
                let single = self.dictionary.atoms.view();
                self.codes.add_to(row, single, -1.0, start.row_mut(0));
            }
        }
        self.dictionary.atoms = blocks;
        self.dictionary.block_size = b;
        self.dictionary.active /= b;
        self.codes = Codes::empty(rows.len(), self.dictionary.active, b);
        self.margins = vec![0.0; atoms / b];
        self.fill(rows);
    }

    /// Let a row use up to `active` blocks. What it uses now stays.
    fn widen(&mut self, active: usize) {
        let (rows, used) = self.codes.support.dim();
        let b = self.dictionary.block_size;
        let mut codes = Codes::empty(rows, active, b);
        let (mut support, mut values) = (codes.support.view_mut(), codes.values.view_mut());
        support
            .slice_mut(s![.., ..used])
            .assign(&self.codes.support);
        values
            .slice_mut(s![.., ..used * b])
            .assign(&self.codes.values);
        self.codes = codes;
        self.dictionary.active = active;
    }

    /// Let every atom stand for itself again.
    fn ungroup(&mut self, rows: &impl Rows) {
        self.dictionary.active *= self.dictionary.block_size;
        self.dictionary.block_size = 1;
        self.codes = Codes::empty(rows.len(), self.dictionary.active, 1);
        self.margins = vec![0.0; self.dictionary.atoms.nrows()];
    }

    /// Give up single atoms that the runner-up could almost replace for directions that
    /// would explain more, at most `most` of them. Returns how many.
    fn exchange(&mut self, rows: &impl Rows, most: usize) -> usize {
        let seed = splitmix64(&mut self.seed);
        let from = draw(&self.losses, self.margins.len(), seed);
        if from.is_empty() {
            return 0;
        }
        let mut directions = Array2::<f32>::zeros((from.len(), rows.width()));
        for (&row, mut direction) in from.iter().zip(directions.outer_iter_mut()) {
            self.without_least(rows, row, direction.view_mut().insert_axis(Axis(0)));
            let length = direction.dot(&direction).sqrt();
            direction /= length.max(f32::MIN_POSITIVE);
        }
        let mut gains = self.gains(rows, directions.view());
        let mut weakest: Vec<usize> = (0..self.margins.len()).collect();
        weakest.sort_by(|&i, &j| self.margins[i].total_cmp(&self.margins[j]));
        let mut exchanged = 0;
        for atom in weakest.into_iter().take(most) {
            let best = (0..gains.len()).max_by(|&i, &j| gains[i].total_cmp(&gains[j]));
            let Some(best) = best else { break };
            // The lead over the runner-up says which atom is weakest, but it is more than
            // the atom's worth: two others may span it. So one is tried in any case.
            if exchanged > 0 && gains[best] <= self.margins[atom] {
                break;
            }
            // A direction like this one would mostly explain the same rows.
            let (taken, direction) = (gains[best], directions.row(best));
            gains
                .par_iter_mut()
                .zip(directions.outer_iter())
                .for_each(|(gain, other)| {
                    *gain -= taken * f64::from(other.dot(&direction)).powi(2);
                });
            gains[best] = 0.0;
            self.dictionary.atoms.row_mut(atom).assign(&direction);
            exchanged += 1;
        }
        exchanged
    }

    /// What each direction would explain beyond the smallest pick of a row, summed over
    /// the rows that would give that pick up for it.
    fn gains(&self, rows: &impl Rows, directions: ArrayView2<'_, f32>) -> Vec<f64> {
        let n = rows.len();
        let mut gains = vec![0.0; directions.nrows()];
        let batch = batch_rows(directions.nrows(), n);
        let mut part = Array2::<f32>::zeros((batch, rows.width()));
        let mut along = Array2::<f32>::zeros((batch, directions.nrows()));
        for start in (0..n).step_by(batch) {
            let size = batch.min(n - start);
            let mut part = part.slice_mut(s![..size, ..]);
            self.without_least(rows, start, part.view_mut());
            let mut along = along.slice_mut(s![..size, ..]);
            multiply_transposed(along.view_mut(), part.view(), directions);
            let least: Vec<f32> = (start..start + size).map(|row| self.least(row).1).collect();
            gains
                .par_chunks_mut(256)
                .zip(along.axis_chunks_iter(Axis(1), 256))
                .for_each(|(gains, along)| {
                    for (row, least) in along.outer_iter().zip(&least) {
                        for (gain, &value) in gains.iter_mut().zip(row) {
                            *gain += f64::from((value * value - least * least).max(0.0));
                        }
                    }
                });
        }
        gains
    }

    /// The slot with the smallest code of a row, and that code.
    fn least(&self, row: usize) -> (usize, f32) {
        let codes = self.codes.values.row(row).into_iter().copied().enumerate();
        codes
            .min_by(|x, y| x.1.abs().total_cmp(&y.1.abs()))
            .expect("a row has at least one slot")
    }

    /// What the rows from `start` would leave unexplained without their smallest pick.
    fn without_least(&self, rows: &impl Rows, start: usize, mut out: ArrayViewMut2<'_, f32>) {
        rows.read(start, out.view_mut());
        out -= &self.dictionary.mean;
        let atoms = self.dictionary.atoms.view();
        out.outer_iter_mut()
            .into_par_iter()
            .enumerate()
            .for_each(|(index, mut out)| {
                let row = start + index;
                self.codes.add_to(row, atoms, -1.0, out.view_mut());
                let (slot, code) = self.least(row);
                if code != 0.0 {
                    let atom = self.codes.support[[row, slot]] as usize;
                    out.scaled_add(code, &atoms.row(atom));
                }
            });
    }

    /// Make every block orthonormal. A row of zeros, or one that the block's earlier
    /// atoms already span, is replaced by the unexplained part of a data row.
    fn fill(&mut self, rows: &impl Rows) {
        let seed = splitmix64(&mut self.seed);
        let b = self.dictionary.block_size;
        let before = self.dictionary.atoms.clone();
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

/// The atoms of which blocks before their own, at most `active` of them, leave less than the
/// share [`SPARE`].
///
/// With atoms to spare, a feature gets more of them than its block holds: a third in a plane of
/// two, or one between the planes of two features. Those that are left over fill the last blocks.
/// Such a block shares a direction with the blocks of the features, and rows use them together. A
/// pick asks how much a block explains, not along which of its directions, so least squares then
/// tells two nearly equal atoms apart: with codes that cancel, the larger the closer they are.
///
/// A block that lies as a whole in one other is a copy. A row that uses the one has nothing left
/// for the other, so it may stay.
fn spare(atoms: ArrayView2<'_, f32>, b: usize, active: usize) -> Vec<usize> {
    let mut before = atoms.to_owned();
    for mut block in before.axis_chunks_iter_mut(Axis(0), b) {
        for r in 0..b {
            orthonormalize(&mut block, r, 0..r);
        }
    }
    (1..atoms.nrows() / b)
        .into_par_iter()
        .flat_map_iter(|block| {
            let own = atoms.slice(s![block * b..(block + 1) * b, ..]);
            let pursuit = Pursuit::new(before.slice(s![..block * b, ..]), b, 0);
            // For each atom of the block that at most `active` earlier ones span, the first of these.
            let spanned = |active: usize| -> Vec<Option<u32>> {
                let mut support = Array2::from_elem((b, active), EMPTY);
                let mut losses = vec![0.0; b];
                pursuit.code(
                    own,
                    support.view_mut(),
                    Array2::zeros((b, active * b)).view_mut(),
                    &mut losses,
                    &mut vec![0.0; block],
                    Array2::zeros((b, block * b)).view_mut(),
                );
                let atoms = own.outer_iter().zip(&losses).zip(support.column(0));
                atoms
                    .map(|((atom, &loss), &first)| {
                        (loss < SPARE * f64::from(atom.dot(&atom))).then_some(first)
                    })
                    .collect()
            };
            let one = spanned(1);
            let copy = one[0].is_some() && one.iter().all(|first| *first == one[0]);
            let spare = if copy {
                Vec::new()
            } else {
                spanned(active.min(block))
            };
            let atoms = (block * b..).zip(spare);
            atoms.filter_map(|(atom, first)| first.map(|_| atom))
        })
        .collect()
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
