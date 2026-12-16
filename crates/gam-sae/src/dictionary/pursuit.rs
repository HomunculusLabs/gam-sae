//! Sparse coding: block orthogonal matching pursuit.
//!
//! Each pick takes the block that holds the most energy of what the picked blocks
//! leave unexplained. The codes are the least-squares coefficients on the picked
//! atoms, so two picked blocks that overlap do not count the overlap twice.

use super::{CONTIGUOUS, EMPTY, multiply_transposed};
use gam_runtime::resource::process_memory_availability;
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use pulp::Arch;
use rayon::prelude::*;

/// Below this share of its own squared length, what an atom adds to the atoms
/// already picked is lost in single precision.
const DEPENDENT: f64 = 1.0e-6;

/// Atoms whose correlations are brought up to date together, unless one block has more.
const TILE: usize = 32;

/// Numbers in one step of a loop. It is fixed, so every processor adds in the same order
/// and gets the same bits.
const LANES: usize = 16;

pub(super) struct Pursuit<'a> {
    atoms: ArrayView2<'a, f32>,
    block_size: usize,
    table: Option<Table>,
    arch: Arch,
}

/// The atoms' inner products.
struct Table {
    products: Array2<f32>,
    /// Atoms in one tile: whole blocks.
    tile: usize,
    /// For each atom and tile, the largest norm of the atom's products with one block.
    peaks: Array2<f32>,
}

impl Table {
    fn new(atoms: ArrayView2<'_, f32>, b: usize) -> Self {
        let count = atoms.nrows();
        let mut products = Array2::zeros((count, count));
        multiply_transposed(products.view_mut(), atoms, atoms);
        let tile = b * (TILE / b).max(1);
        let mut peaks = Array2::zeros((count, count.div_ceil(tile)));
        (
            peaks.outer_iter_mut().into_par_iter(),
            products.outer_iter().into_par_iter(),
        )
            .into_par_iter()
            .for_each(|(mut peaks, products)| {
                let products = products.as_slice().expect(CONTIGUOUS);
                for (peak, part) in peaks.iter_mut().zip(products.chunks(tile)) {
                    let energies = part
                        .chunks_exact(b)
                        .map(|block| block.iter().map(|v| v * v).sum::<f32>());
                    *peak = energies.fold(0.0, f32::max).sqrt();
                }
            });
        Self {
            products,
            tile,
            peaks,
        }
    }
}

impl<'a> Pursuit<'a> {
    /// The table of inner products is stored if `uses` look-ups repay it and it takes
    /// no more than a quarter of this process's memory.
    pub(super) fn new(atoms: ArrayView2<'a, f32>, block_size: usize, uses: usize) -> Self {
        let count = atoms.nrows();
        let bytes = (count as u64)
            .saturating_mul(count as u64)
            .saturating_mul(4);
        let stored = uses >= count && bytes <= process_memory_availability().capacity_bytes() / 4;
        let table = stored.then(|| Table::new(atoms, block_size));
        Self {
            atoms,
            block_size,
            table,
            arch: Arch::new(),
        }
    }

    /// Code `rows`. `support` and `codes` hold each row's current support, or [`EMPTY`]
    /// slots, and receive the new one. The current support stays unless the pursuit's
    /// explains more by a margin that rounding cannot produce, so coding a row never
    /// raises its loss. `losses` receives that loss, the squared norm of the
    /// unexplained part. `margins` receives what each picked block took off the loss
    /// beyond what the runner-up would have, summed over the rows. `work` holds one
    /// number per row and atom.
    pub(super) fn code(
        &self,
        rows: ArrayView2<'_, f32>,
        mut support: ArrayViewMut2<'_, u32>,
        mut codes: ArrayViewMut2<'_, f32>,
        losses: &mut [f64],
        margins: &mut [f64],
        work: ArrayViewMut2<'_, f32>,
    ) {
        let energies: Vec<f64> = rows
            .outer_iter()
            .into_par_iter()
            .map(|row| {
                let row = row.as_slice().expect(CONTIGUOUS);
                self.arch.dispatch(|| dot(row, row))
            })
            .collect();
        let mut picked = Array2::from_elem(support.dim(), (EMPTY, 0.0));
        match &self.table {
            Some(table) => self.pick(table, rows, &energies, picked.view_mut(), work),
            None => self.pick_without_table(rows, &energies, picked.view_mut(), work),
        }
        for &(block, margin) in picked.iter().filter(|(block, _)| *block != EMPTY) {
            margins[block as usize] += f64::from(margin);
        }
        let picked = picked.mapv(|(block, _)| block);
        (
            rows.outer_iter().into_par_iter(),
            &energies,
            picked.outer_iter().into_par_iter(),
            support.outer_iter_mut().into_par_iter(),
            codes.outer_iter_mut().into_par_iter(),
            losses,
        )
            .into_par_iter()
            .with_min_len(16)
            .for_each_init(
                || (LeastSquares::default(), LeastSquares::default()),
                |(fresh, kept), (row, &energy, picked, mut support, mut codes, loss)| {
                    let row = row.as_slice().expect(CONTIGUOUS);
                    let picked = picked.as_slice().expect(CONTIGUOUS);
                    let support = support.as_slice_mut().expect(CONTIGUOUS);
                    let new = self.solve(fresh, row, picked);
                    let old = self.solve(kept, row, support);
                    let (explained, solution) = if new > old + 4.0 * rounding(energy) {
                        support.copy_from_slice(picked);
                        (new, &fresh.solution)
                    } else {
                        (old, &kept.solution)
                    };
                    codes.fill(0.0);
                    for (code, value) in codes.iter_mut().zip(solution) {
                        *code = *value as f32;
                    }
                    *loss = (energy - explained).max(0.0);
                },
            );
    }

    /// Pick from the rows' correlations with the atoms and the atoms' inner products.
    fn pick(
        &self,
        table: &Table,
        rows: ArrayView2<'_, f32>,
        energies: &[f64],
        mut picked: ArrayViewMut2<'_, (u32, f32)>,
        mut correlations: ArrayViewMut2<'_, f32>,
    ) {
        multiply_transposed(correlations.view_mut(), rows, self.atoms);
        (
            correlations.outer_iter().into_par_iter(),
            energies,
            picked.outer_iter_mut().into_par_iter(),
        )
            .into_par_iter()
            .for_each_init(
                Search::default,
                |search, (correlations, &energy, mut picked)| {
                    let correlations = correlations.as_slice().expect(CONTIGUOUS);
                    let picked = picked.as_slice_mut().expect(CONTIGUOUS);
                    let floor = rounding(energy) as f32;
                    self.arch.dispatch(|| {
                        search.pick(table, self.block_size, floor, correlations, picked)
                    });
                },
            );
    }

    /// Pick by correlating the unexplained parts of all rows with all atoms, once a slot.
    fn pick_without_table(
        &self,
        rows: ArrayView2<'_, f32>,
        energies: &[f64],
        mut picked: ArrayViewMut2<'_, (u32, f32)>,
        mut correlations: ArrayViewMut2<'_, f32>,
    ) {
        let b = self.block_size;
        let mut left = rows.to_owned();
        for slot in 0..picked.ncols() {
            multiply_transposed(correlations.view_mut(), left.view(), self.atoms);
            (
                rows.outer_iter().into_par_iter(),
                left.outer_iter_mut().into_par_iter(),
                correlations.outer_iter().into_par_iter(),
                energies,
                picked.outer_iter_mut().into_par_iter(),
            )
                .into_par_iter()
                .for_each_init(
                    LeastSquares::default,
                    |squares, (row, mut left, correlations, &energy, mut picked)| {
                        let correlations = correlations.as_slice().expect(CONTIGUOUS);
                        let picked = picked.as_slice_mut().expect(CONTIGUOUS);
                        let floor = rounding(energy) as f32;
                        picked[slot] = self.arch.dispatch(|| {
                            let mut lead = Lead::new(floor);
                            for (part, values) in correlations.chunks(TILE * b).enumerate() {
                                lead.enter(part * TILE, values, b, &picked[..slot]);
                            }
                            lead.pick()
                        });
                        if picked[slot].0 == EMPTY {
                            return;
                        }
                        let support: Vec<u32> = picked[..=slot].iter().map(|pick| pick.0).collect();
                        self.solve(squares, row.as_slice().expect(CONTIGUOUS), &support);
                        left.assign(&row);
                        for (index, &code) in squares.solution.iter().enumerate() {
                            let atom = self.atoms.row(support[index / b] as usize * b + index % b);
                            left.scaled_add(-(code as f32), &atom);
                        }
                    },
                );
        }
    }

    fn atom(&self, atom: usize) -> &[f32] {
        let width = self.atoms.ncols();
        &self.atoms.to_slice().expect(CONTIGUOUS)[atom * width..][..width]
    }

    fn product(&self, i: usize, j: usize) -> f64 {
        match &self.table {
            Some(table) => f64::from(table.products[[i, j]]),
            None => self.arch.dispatch(|| dot(self.atom(i), self.atom(j))),
        }
    }

    /// Solve for the codes of `row` on `support`, in slot order, and return the squared
    /// norm they explain.
    fn solve(&self, squares: &mut LeastSquares, row: &[f32], support: &[u32]) -> f64 {
        let b = self.block_size;
        let size = support.iter().take_while(|&&block| block != EMPTY).count() * b;
        let atom = |i: usize| support[i / b] as usize * b + i % b;
        squares.clear();
        for i in 0..size {
            squares.add(
                |j| self.product(atom(i), atom(j)),
                || self.arch.dispatch(|| dot(row, self.atom(atom(i)))),
            );
        }
        squares.solve();
        squares.forward.iter().map(|part| part * part).sum()
    }
}

/// What rounding can add to a sum of squares that is `energy` in single precision.
fn rounding(energy: f64) -> f64 {
    f64::from(f32::EPSILON) * energy
}

/// The blocks of one row that the pursuit picks.
///
/// Most tiles never come near the best block. So each has a bound that no block in it
/// can exceed, and only tiles whose bound is above the runner-up are brought up to date.
/// When the codes change, a bound grows by the changes times the table's peaks.
#[derive(Default)]
struct Search {
    /// For each tile, a bound on the norm of any block's correlations with the
    /// unexplained part of the row.
    bounds: Vec<f32>,
    squares: LeastSquares,
    /// The codes that the bounds take into account.
    codes: Vec<f64>,
    /// The correlations of one tile with the unexplained part.
    left: Vec<f32>,
}

impl Search {
    /// Fill `picked` from the row's `correlations` with the atoms.
    #[inline(always)]
    fn pick(
        &mut self,
        table: &Table,
        b: usize,
        floor: f32,
        correlations: &[f32],
        picked: &mut [(u32, f32)],
    ) {
        let Self {
            bounds,
            squares,
            codes,
            left,
        } = self;
        let count = correlations.len();
        let products = table.products.as_slice().expect(CONTIGUOUS);
        let peaks = table.peaks.as_slice().expect(CONTIGUOUS);
        let tiles = count.div_ceil(table.tile);
        bounds.clear();
        bounds.resize(tiles, f32::INFINITY);
        squares.clear();
        codes.clear();
        for slot in 0..picked.len() {
            let atom = |picked: &[(u32, f32)], i: usize| picked[i / b].0 as usize * b + i % b;
            let mut lead = Lead::new(floor);
            // The tiles that promise most come first, so that the others can be skipped.
            let first = highest(bounds, None);
            let second = highest(bounds, first);
            let others = (0..tiles).filter(|&tile| Some(tile) != first && Some(tile) != second);
            for tile in first.into_iter().chain(second).chain(others) {
                if bounds[tile] * bounds[tile] <= lead.next {
                    continue;
                }
                let start = tile * table.tile;
                let end = (start + table.tile).min(count);
                left.clear();
                left.extend_from_slice(&correlations[start..end]);
                for (i, &code) in codes.iter().enumerate() {
                    let row = atom(picked, i) * count;
                    subtract(left, code as f32, &products[row + start..row + end]);
                }
                bounds[tile] = lead.enter(start / b, left, b, &picked[..slot]).sqrt();
            }
            picked[slot] = lead.pick();
            if picked[slot].0 == EMPTY || slot + 1 == picked.len() {
                return;
            }
            for i in slot * b..(slot + 1) * b {
                let row = atom(picked, i);
                squares.add(
                    |j| f64::from(products[row * count + atom(picked, j)]),
                    || f64::from(correlations[row]),
                );
            }
            squares.solve();
            codes.resize(squares.solution.len(), 0.0);
            for (i, (code, &solved)) in codes.iter_mut().zip(&squares.solution).enumerate() {
                let change = (solved - *code).abs() as f32;
                let peaks = &peaks[atom(picked, i) * tiles..][..tiles];
                for (bound, peak) in bounds.iter_mut().zip(peaks) {
                    *bound += change * peak;
                }
                *code = solved;
            }
        }
    }
}

/// The position of the largest number, leaving out `except`.
#[inline(always)]
fn highest(values: &[f32], except: Option<usize>) -> Option<usize> {
    let mut best = (f32::NEG_INFINITY, None);
    for (place, &value) in values.iter().enumerate() {
        if value > best.0 && Some(place) != except {
            best = (value, Some(place));
        }
    }
    best.1
}

/// `values -= factor · other`.
#[inline(always)]
fn subtract(values: &mut [f32], factor: f32, other: &[f32]) {
    let ((values, rest), (other, other_rest)) =
        (values.as_chunks_mut::<LANES>(), other.as_chunks::<LANES>());
    for (values, other) in values.iter_mut().zip(other) {
        for lane in 0..LANES {
            values[lane] -= factor * other[lane];
        }
    }
    for (value, other) in rest.iter_mut().zip(other_rest) {
        *value -= factor * other;
    }
}

/// The block with the most energy so far, and the energy of the next one.
struct Lead {
    block: u32,
    energy: f32,
    next: f32,
}

impl Lead {
    /// Only blocks with more than `floor` count.
    fn new(floor: f32) -> Self {
        Self {
            block: EMPTY,
            energy: floor,
            next: floor,
        }
    }

    /// Enter blocks numbered from `first`, at most [`TILE`], with their correlations
    /// `values`. Those in `taken` do not count. Returns the most energy one of them has.
    #[inline(always)]
    fn enter(&mut self, first: usize, values: &[f32], b: usize, taken: &[(u32, f32)]) -> f32 {
        let mut energies = [0.0f32; TILE];
        match b {
            1 => sum_squares::<1>(&mut energies, values),
            2 => sum_squares::<2>(&mut energies, values),
            _ => {
                for (energy, block) in energies.iter_mut().zip(values.chunks_exact(b)) {
                    *energy = block.iter().map(|v| v * v).sum();
                }
            }
        }
        let mut most = [0.0f32; LANES];
        for energies in energies.as_chunks::<LANES>().0 {
            for lane in 0..LANES {
                most[lane] = most[lane].max(energies[lane]);
            }
        }
        let most = most.into_iter().fold(0.0, f32::max);
        if most > self.next {
            for (block, &energy) in (first as u32..).zip(&energies) {
                if energy > self.next && !taken.iter().any(|pick| pick.0 == block) {
                    if energy > self.energy {
                        self.next = self.energy;
                        self.energy = energy;
                        self.block = block;
                    } else {
                        self.next = energy;
                    }
                }
            }
        }
        most
    }

    /// The block, or [`EMPTY`], and how much more energy it has than the next one.
    fn pick(self) -> (u32, f32) {
        (self.block, self.energy - self.next)
    }
}

/// The squared norms of blocks of `B`.
#[inline(always)]
fn sum_squares<const B: usize>(energies: &mut [f32; TILE], values: &[f32]) {
    for (energy, block) in energies.iter_mut().zip(values.as_chunks::<B>().0) {
        *energy = block.iter().map(|v| v * v).sum();
    }
}

/// The inner product of two rows.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f64 {
    let ((a, a_rest), (b, b_rest)) = (a.as_chunks::<LANES>(), b.as_chunks::<LANES>());
    let mut sums = [0.0f64; LANES];
    for (a, b) in a.iter().zip(b) {
        for lane in 0..LANES {
            sums[lane] += f64::from(a[lane]) * f64::from(b[lane]);
        }
    }
    let rest = a_rest
        .iter()
        .zip(b_rest)
        .map(|(&a, &b)| f64::from(a) * f64::from(b));
    sums.into_iter().chain(rest).sum()
}

/// Least squares on a growing list of atoms, by Cholesky on their inner products.
#[derive(Default)]
struct LeastSquares {
    /// The lower triangle, row by row.
    factor: Vec<f64>,
    /// The part of the row along each step of the factor.
    forward: Vec<f64>,
    solution: Vec<f64>,
}

impl LeastSquares {
    fn clear(&mut self) {
        self.factor.clear();
        self.forward.clear();
    }

    /// Add an atom, given its inner products with the atoms so far and with itself, and
    /// with the row. An atom that the earlier ones already span gets the code zero.
    #[inline(always)]
    fn add(&mut self, product: impl Fn(usize) -> f64, correlation: impl FnOnce() -> f64) {
        let own = self.forward.len();
        let start = self.factor.len();
        for j in 0..=own {
            let length = product(j);
            let other = j * (j + 1) / 2;
            let mut value = length;
            for m in 0..j {
                value -= self.factor[start + m] * self.factor[other + m];
            }
            self.factor.push(if j == own {
                if value > DEPENDENT * length { value.sqrt() } else { 0.0 }
            } else {
                let pivot = self.factor[other + j];
                if pivot > 0.0 { value / pivot } else { 0.0 }
            });
        }
        let pivot = self.factor[start + own];
        self.forward.push(if pivot > 0.0 {
            let row = &self.factor[start..start + own];
            let known: f64 = row.iter().zip(&self.forward).map(|(a, b)| a * b).sum();
            (correlation() - known) / pivot
        } else {
            0.0
        });
    }

    /// Bring `solution` up to date.
    #[inline(always)]
    fn solve(&mut self) {
        self.solution.clone_from(&self.forward);
        for i in (0..self.solution.len()).rev() {
            let row = &self.factor[i * (i + 1) / 2..][..=i];
            let (earlier, rest) = self.solution.split_at_mut(i);
            let pivot = row[i];
            rest[0] = if pivot > 0.0 { rest[0] / pivot } else { 0.0 };
            for (value, factor) in earlier.iter_mut().zip(row) {
                *value -= factor * rest[0];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::utils::splitmix64;

    fn random(state: &mut u64) -> f32 {
        (splitmix64(state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }

    #[test]
    fn the_strongest_block_is_found_at_every_size() {
        let mut state = 3;
        for b in 1..4 {
            for blocks in [1, 15, 32, 65, 200] {
                let values: Vec<f32> = (0..blocks * b).map(|_| random(&mut state)).collect();
                let mut order: Vec<(f32, u32)> = values
                    .chunks_exact(b)
                    .zip(0..)
                    .map(|(part, block)| (part.iter().map(|v| v * v).sum(), block))
                    .collect();
                order.sort_by(|a, b| b.0.total_cmp(&a.0));
                let find = |taken: &[(u32, f32)], floor: f32| {
                    let mut lead = Lead::new(floor);
                    for (part, values) in values.chunks(TILE * b).enumerate() {
                        lead.enter(part * TILE, values, b, taken);
                    }
                    lead.pick()
                };
                let taken: Vec<(u32, f32)> = order
                    .iter()
                    .take(3)
                    .map(|&(_, block)| (block, 0.0))
                    .collect();
                let energy = |place: usize| order.get(place).map_or(0.0, |pick| pick.0);
                let block = order.get(3).map_or(EMPTY, |pick| pick.1);
                assert_eq!(find(&taken, 0.0), (block, energy(3) - energy(4)));
                assert_eq!(find(&[], order[0].0), (EMPTY, 0.0));
            }
        }
    }

    /// Skipping tiles must not change a pick or a margin: without the table, every
    /// correlation is computed anew for every slot. The atoms come in near copies, so
    /// one pick moves the correlations of many others.
    #[test]
    fn the_table_picks_what_full_correlations_pick() {
        let (width, active, n) = (24, 5, 200);
        let mut state = 5;
        for (b, blocks) in [(1, 150), (2, 90), (3, 50), (40, 7)] {
            let width = width.max(6 * b);
            let count = b * blocks;
            let mut atoms = Array2::<f32>::zeros((count, width));
            for atom in 0..count {
                for column in 0..width {
                    let near = if atom >= 7 * b { atoms[[atom - 7 * b, column]] } else { 0.0 };
                    atoms[[atom, column]] = near + 0.3 * random(&mut state);
                }
                let length = atoms.row(atom).dot(&atoms.row(atom)).sqrt();
                atoms.row_mut(atom).mapv_inplace(|v| v / length);
            }
            let rows = Array2::from_shape_simple_fn((n, width), || random(&mut state));
            let code = |uses: usize| {
                let pursuit = Pursuit::new(atoms.view(), b, uses);
                assert_eq!(pursuit.table.is_some(), uses > 0);
                let mut support = Array2::from_elem((n, active), EMPTY);
                let mut codes = Array2::zeros((n, active * b));
                let mut losses = vec![0.0; n];
                let mut margins = vec![0.0; blocks];
                pursuit.code(
                    rows.view(),
                    support.view_mut(),
                    codes.view_mut(),
                    &mut losses,
                    &mut margins,
                    Array2::zeros((n, count)).view_mut(),
                );
                (support, losses, margins)
            };
            let (table, full) = (code(usize::MAX), code(0));
            assert_eq!(table.0, full.0, "blocks of {b}");
            let pairs = |a: &[f64], b: &[f64]| {
                a.iter().zip(b).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max)
            };
            assert!(pairs(&table.1, &full.1) < 1.0e-4, "blocks of {b}");
            assert!(pairs(&table.2, &full.2) < 1.0e-2, "blocks of {b}");
        }
    }
}
