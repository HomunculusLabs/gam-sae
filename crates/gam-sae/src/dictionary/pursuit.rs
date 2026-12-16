//! Sparse coding: block orthogonal matching pursuit.
//!
//! Each pick takes the block that holds the most energy of what the picked blocks
//! leave unexplained. The codes are the least-squares coefficients on the picked
//! atoms, so two picked blocks that overlap do not count the overlap twice.

use super::{CONTIGUOUS, EMPTY, multiply_transposed, wide};
use gam_runtime::resource::process_memory_availability;
use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use pulp::Arch;
use rayon::prelude::*;

/// Below this share of its own squared length, what an atom adds to the atoms
/// already picked is lost in single precision.
pub(crate) const DEPENDENT: f64 = 1.0e-6;

/// Numbers handled together, so that they stay in the first-level cache.
const CACHED: usize = 4096;

pub(super) struct Pursuit<'a> {
    atoms: ArrayView2<'a, f32>,
    block_size: usize,
    /// The atoms' inner products.
    table: Option<Array2<f32>>,
    arch: Arch,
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
        let table = stored.then(|| {
            let mut table = Array2::zeros((count, count));
            multiply_transposed(table.view_mut(), atoms, atoms);
            table
        });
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
                wide!(self.arch, dot(row, row))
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
                    let new = fresh.solve(self, row, picked);
                    let old = kept.solve(self, row, support);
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

    /// Pick by updating every atom's correlation with the unexplained part of the row.
    fn pick(
        &self,
        table: &Array2<f32>,
        rows: ArrayView2<'_, f32>,
        energies: &[f64],
        mut picked: ArrayViewMut2<'_, (u32, f32)>,
        mut residuals: ArrayViewMut2<'_, f32>,
    ) {
        multiply_transposed(residuals.view_mut(), rows, self.atoms);
        let directions = self.atoms.nrows() * self.block_size * picked.ncols();
        (
            residuals.outer_iter_mut().into_par_iter(),
            energies,
            picked.outer_iter_mut().into_par_iter(),
        )
            .into_par_iter()
            .for_each_init(
                || vec![0.0f32; directions],
                |directions, (mut residual, &energy, mut picked)| {
                    let residual = residual.as_slice_mut().expect(CONTIGUOUS);
                    let picked = picked.as_slice_mut().expect(CONTIGUOUS);
                    let floor = rounding(energy) as f32;
                    wide!(
                        self.arch,
                        pick_row(table, self.block_size, floor, residual, directions, picked)
                    );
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
                        picked[slot] = wide!(
                            self.arch,
                            strongest(correlations, b, &picked[..slot], floor)
                        );
                        if picked[slot].0 == EMPTY {
                            return;
                        }
                        let support: Vec<u32> = picked[..=slot].iter().map(|pick| pick.0).collect();
                        squares.solve(self, row.as_slice().expect(CONTIGUOUS), &support);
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
            Some(table) => f64::from(table[[i, j]]),
            None => wide!(self.arch, dot(self.atom(i), self.atom(j))),
        }
    }
}

/// What rounding can add to a sum of squares that is `energy` in single precision.
fn rounding(energy: f64) -> f64 {
    f64::from(f32::EPSILON) * energy
}

/// Fill `picked`. `residual` starts as the row's correlations with the atoms.
#[inline(always)]
fn pick_row(
    table: &Array2<f32>,
    b: usize,
    floor: f32,
    residual: &mut [f32],
    directions: &mut [f32],
    picked: &mut [(u32, f32)],
) {
    let atoms = residual.len();
    let mut rank = 0;
    for slot in 0..picked.len() {
        picked[slot] = strongest(residual, b, &picked[..slot], floor);
        let block = picked[slot].0;
        if block == EMPTY {
            return;
        }
        for atom in block as usize * b..(block as usize + 1) * b {
            // Correlations of all atoms with the part of `atom` that is orthogonal to
            // the directions picked so far.
            let (earlier, rest) = directions.split_at_mut(rank * atoms);
            let direction = &mut rest[..atoms];
            let row = table.row(atom);
            direction.copy_from_slice(row.as_slice().expect(CONTIGUOUS));
            let length = f64::from(direction[atom]);
            for (part, direction) in direction.chunks_mut(CACHED).enumerate() {
                for earlier in earlier.chunks_exact(atoms) {
                    let overlap = earlier[atom];
                    for (value, other) in direction.iter_mut().zip(&earlier[part * CACHED..]) {
                        *value -= overlap * other;
                    }
                }
            }
            let left = direction[atom];
            if f64::from(left) <= DEPENDENT * length {
                continue;
            }
            let scale = left.sqrt().recip();
            let amount = residual[atom] * scale;
            for (value, residual) in direction.iter_mut().zip(residual.iter_mut()) {
                *value *= scale;
                *residual -= amount * *value;
            }
            rank += 1;
        }
    }
}

/// The block outside `taken` with the most energy in `residual`, or [`EMPTY`] if none
/// has more than `floor`; and how much more that is than the next block has.
#[inline(always)]
fn strongest(residual: &[f32], b: usize, taken: &[(u32, f32)], floor: f32) -> (u32, f32) {
    const BLOCKS: usize = 64;
    const LANES: usize = 16;
    let (mut best, mut next) = ((floor, EMPTY), floor);
    for (chunk, part) in residual.chunks(BLOCKS * b).enumerate() {
        let (whole, rest) = part.as_chunks::<LANES>();
        let mut most = [0.0f32; LANES];
        for values in whole {
            for lane in 0..LANES {
                most[lane] = most[lane].max(values[lane] * values[lane]);
            }
        }
        let most = rest.iter().map(|v| v * v).chain(most).fold(0.0, f32::max);
        // A block's energy is at most `b` times its largest square.
        if b as f32 * most <= next {
            continue;
        }
        for (index, part) in part.chunks_exact(b).enumerate() {
            let gain = part.iter().map(|v| v * v).sum::<f32>();
            let block = (chunk * BLOCKS + index) as u32;
            if gain > next && !taken.iter().any(|pick| pick.0 == block) {
                if gain > best.0 {
                    next = best.0;
                    best = (gain, block);
                } else {
                    next = gain;
                }
            }
        }
    }
    (best.1, best.0 - next)
}

/// The inner product of two rows. The number of lanes is fixed, so every processor adds
/// in the same order and gets the same bits.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f64 {
    const LANES: usize = 16;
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

/// Least squares on the atoms of a support, by Cholesky on their inner products.
#[derive(Default)]
struct LeastSquares {
    factor: Vec<f64>,
    solution: Vec<f64>,
}

impl LeastSquares {
    /// Solve for the codes of `row`, in slot order, and return the squared norm they
    /// explain. An atom the earlier ones already span gets the code zero.
    fn solve(&mut self, pursuit: &Pursuit<'_>, row: &[f32], support: &[u32]) -> f64 {
        let b = pursuit.block_size;
        let size = support.iter().take_while(|&&block| block != EMPTY).count() * b;
        let atom = |i: usize| support[i / b] as usize * b + i % b;
        self.factor.clear();
        self.factor.resize(size * size, 0.0);
        self.solution.clear();
        self.solution.resize(size, 0.0);
        let (factor, solution) = (&mut self.factor, &mut self.solution);
        let mut explained = 0.0;
        for i in 0..size {
            for j in 0..=i {
                let mut value = pursuit.product(atom(i), atom(j));
                let length = value;
                for m in 0..j {
                    value -= factor[i * size + m] * factor[j * size + m];
                }
                factor[i * size + j] = if i != j {
                    let pivot = factor[j * size + j];
                    if pivot > 0.0 { value / pivot } else { 0.0 }
                } else if value > DEPENDENT * length {
                    value.sqrt()
                } else {
                    0.0
                };
            }
            let pivot = factor[i * size + i];
            if pivot > 0.0 {
                let mut value = wide!(pursuit.arch, dot(row, pursuit.atom(atom(i))));
                for m in 0..i {
                    value -= factor[i * size + m] * solution[m];
                }
                solution[i] = value / pivot;
                explained += solution[i] * solution[i];
            }
        }
        for i in (0..size).rev() {
            let pivot = factor[i * size + i];
            if pivot > 0.0 {
                let mut value = solution[i];
                for m in i + 1..size {
                    value -= factor[m * size + i] * solution[m];
                }
                solution[i] = value / pivot;
            }
        }
        explained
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
            for blocks in [1, 15, 64, 65, 200] {
                let residual: Vec<f32> = (0..blocks * b)
                    .map(|_| random(&mut state))
                    .collect();
                let mut order: Vec<(f32, u32)> = residual
                    .chunks_exact(b)
                    .zip(0..)
                    .map(|(part, block)| (part.iter().map(|v| v * v).sum(), block))
                    .collect();
                order.sort_by(|a, b| b.0.total_cmp(&a.0));
                let taken: Vec<(u32, f32)> = order
                    .iter()
                    .take(3)
                    .map(|&(_, block)| (block, 0.0))
                    .collect();
                let energy = |place: usize| order.get(place).map_or(0.0, |pick| pick.0);
                let block = order.get(3).map_or(EMPTY, |pick| pick.1);
                let margin = energy(3) - energy(4);
                assert_eq!(strongest(&residual, b, &taken, 0.0), (block, margin));
                assert_eq!(strongest(&residual, b, &[], order[0].0), (EMPTY, 0.0));
            }
        }
    }

    /// Without the table, every correlation is computed anew for every slot. The atoms
    /// come in near copies, so one pick moves the correlations of many others.
    #[test]
    fn the_table_picks_what_full_correlations_pick() {
        let (width, active, n) = (24, 5, 200);
        let mut state = 5;
        for (b, blocks) in [(1, 150), (2, 90), (3, 50)] {
            let count = b * blocks;
            let mut atoms = Array2::<f32>::zeros((count, width));
            for atom in 0..count {
                for column in 0..width {
                    let near = atom.checked_sub(7 * b).map_or(0.0, |other| atoms[[other, column]]);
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
