//! The dictionary that fits fixed codes best.
//!
//! At fixed codes the loss is quadratic in the atoms, and the columns do not interact.
//! So each group of columns is solved on its own thread by exact descent in one atom at
//! a time, starting from the current atoms. The rows enter only through `Σ c xᵀ`: the
//! descent keeps what the atoms rebuild of each row, never the row.

use super::{CONTIGUOUS, EMPTY, wide};
use gam_runtime::resource::process_memory_availability;
use ndarray::{Array2, ArrayView2, Axis};
use pulp::Arch;
use rayon::prelude::*;

/// Columns solved together: one cache line of each rebuilt row.
const COLUMNS: usize = 8;

type Lane = [f64; COLUMNS];

/// Where each block is used: `slots[starts[g]..starts[g + 1]]` are the positions of
/// block `g` in a flat support table, in increasing order.
pub(super) struct Uses {
    starts: Vec<usize>,
    slots: Vec<usize>,
}

impl Uses {
    pub(super) fn of(support: ArrayView2<'_, u32>, blocks: usize) -> Self {
        let mut starts = vec![0usize; blocks + 1];
        for &block in support.iter().filter(|&&block| block != EMPTY) {
            starts[block as usize + 1] += 1;
        }
        for block in 0..blocks {
            starts[block + 1] += starts[block];
        }
        let mut next = starts.clone();
        let mut slots = vec![0usize; starts[blocks]];
        for (slot, &block) in support.iter().enumerate() {
            if block != EMPTY {
                slots[next[block as usize]] = slot;
                next[block as usize] += 1;
            }
        }
        Self { starts, slots }
    }

    pub(super) fn block(&self, block: usize) -> &[usize] {
        &self.slots[self.starts[block]..self.starts[block + 1]]
    }
}

/// Add `Σ c xᵀ` over these rows to `cross`.
pub(super) fn correlate(
    rows: ArrayView2<'_, f32>,
    support: ArrayView2<'_, u32>,
    codes: ArrayView2<'_, f32>,
    cross: &mut Array2<f64>,
) {
    let active = support.ncols();
    let b = codes.ncols() / active;
    let uses = Uses::of(support, cross.nrows() / b);
    let arch = Arch::new();
    cross
        .axis_chunks_iter_mut(Axis(0), b)
        .into_par_iter()
        .enumerate()
        .for_each(|(block, mut sums)| {
            for &slot in uses.block(block) {
                let row = rows.row(slot / active);
                let row = row.as_slice().expect(CONTIGUOUS);
                for (r, mut sums) in sums.outer_iter_mut().enumerate() {
                    let code = f64::from(codes[[slot / active, slot % active * b + r]]);
                    let sums = sums.as_slice_mut().expect(CONTIGUOUS);
                    wide!(
                        arch,
                        for (sum, &value) in sums.iter_mut().zip(row) {
                            *sum += code * f64::from(value);
                        }
                    );
                }
            }
        });
}

/// The codes by atom: one atom's are contiguous.
struct ByAtom {
    /// First entry of each atom, then the total.
    starts: Vec<usize>,
    entries: Vec<(usize, f32)>,
    /// `Σ c²` of each atom.
    energies: Vec<f64>,
}

impl ByAtom {
    fn of(uses: &Uses, codes: &[f32], active: usize, b: usize) -> Self {
        let blocks = uses.starts.len() - 1;
        let mut starts = Vec::with_capacity(blocks * b + 1);
        for block in 0..blocks {
            let count = uses.block(block).len();
            starts.extend((0..b).map(|r| uses.starts[block] * b + r * count));
        }
        starts.push(uses.slots.len() * b);
        let entries: Vec<(usize, f32)> = (0..blocks * b)
            .into_par_iter()
            .flat_map_iter(|atom| {
                uses.block(atom / b)
                    .iter()
                    .map(move |&slot| (slot / active, codes[slot * b + atom % b]))
            })
            .collect();
        let energies = (0..blocks * b)
            .into_par_iter()
            .map(|atom| {
                let own = &entries[starts[atom]..starts[atom + 1]];
                own.iter()
                    .map(|&(_, code)| f64::from(code) * f64::from(code))
                    .sum()
            })
            .collect();
        Self {
            starts,
            entries,
            energies,
        }
    }

    fn atom(&self, atom: usize) -> &[(usize, f32)] {
        &self.entries[self.starts[atom]..self.starts[atom + 1]]
    }
}

/// Replace `atoms` by atoms with a lower loss at these codes. Sweeps stop once one
/// lowers the loss by no more than `enough`, or by no more than storing the atoms in
/// single precision changes it. An atom without a code is not touched.
pub(super) fn update(
    atoms: &mut Array2<f32>,
    support: ArrayView2<'_, u32>,
    codes: ArrayView2<'_, f32>,
    uses: &Uses,
    cross: &Array2<f64>,
    enough: f64,
) {
    let width = atoms.ncols();
    let (rows, active) = support.dim();
    let b = codes.ncols() / active;
    let codes = ByAtom::of(uses, codes.as_slice().expect(CONTIGUOUS), active, b);
    let arch = Arch::new();
    // Every group in work holds its columns of all rows. Those together get at most a
    // quarter of this process's memory.
    let memory = process_memory_availability().capacity_bytes() / 4;
    let affordable = (memory / (rows * size_of::<Lane>()) as u64).max(1);
    let groups: Vec<usize> = (0..width).step_by(COLUMNS).collect();
    let at_once = if affordable < rayon::current_num_threads() as u64 {
        affordable as usize
    } else {
        groups.len()
    };
    for groups in groups.chunks(at_once) {
        let solved: Vec<Vec<Lane>> = groups
            .par_iter()
            .map(|&first| {
                let size = COLUMNS.min(width - first);
                let mut part: Vec<Lane> = atoms
                    .outer_iter()
                    .map(|atom| lane(size, |c| f64::from(atom[first + c])))
                    .collect();
                let cross: Vec<Lane> = cross
                    .outer_iter()
                    .map(|sums| lane(size, |c| sums[first + c]))
                    .collect();
                let enough = enough * size as f64 / width as f64;
                wide!(arch, descend(&mut part, &cross, &codes, rows, enough));
                part
            })
            .collect();
        for (&first, part) in groups.iter().zip(solved) {
            for (mut atom, part) in atoms.outer_iter_mut().zip(part) {
                for (value, solved) in atom.iter_mut().skip(first).zip(part) {
                    *value = solved as f32;
                }
            }
        }
    }
}

fn lane(size: usize, value: impl Fn(usize) -> f64) -> Lane {
    std::array::from_fn(|c| if c < size { value(c) } else { 0.0 })
}

#[inline(always)]
fn descend(part: &mut [Lane], cross: &[Lane], codes: &ByAtom, rows: usize, enough: f64) {
    let mut rebuilt = vec![[0.0f64; COLUMNS]; rows];
    let mut squares = 0.0;
    for (atom, value) in part.iter().enumerate() {
        add(&mut rebuilt, codes.atom(atom), value);
        squares += codes.energies[atom] * value.iter().map(|v| v * v).sum::<f64>();
    }
    let enough = enough.max((f64::from(f32::EPSILON) / 2.0).powi(2) * squares);
    loop {
        let mut gain = 0.0;
        for (atom, (value, given)) in part.iter_mut().zip(cross).enumerate() {
            let energy = codes.energies[atom];
            if energy <= 0.0 {
                continue;
            }
            let mut step = *given;
            for &(row, code) in codes.atom(atom) {
                let row = &rebuilt[row];
                for c in 0..COLUMNS {
                    step[c] -= f64::from(code) * row[c];
                }
            }
            for c in 0..COLUMNS {
                step[c] /= energy;
                gain += energy * step[c] * step[c];
                value[c] += step[c];
            }
            add(&mut rebuilt, codes.atom(atom), &step);
        }
        if !(gain > enough) {
            return;
        }
    }
}

/// Add an atom's columns `value`, times its codes, to the rebuilt rows.
#[inline(always)]
fn add(rebuilt: &mut [Lane], codes: &[(usize, f32)], value: &Lane) {
    for &(row, code) in codes {
        let row = &mut rebuilt[row];
        for c in 0..COLUMNS {
            row[c] += f64::from(code) * value[c];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use gam_linalg::utils::splitmix64;
    use ndarray::s;

    /// `C D` must meet the rows at right angles to every code column, also in the last
    /// group of columns, which is not full, and with slots that hold no block. The
    /// sweeps must end although no gain is called enough.
    #[test]
    fn the_update_solves_the_least_squares_problem() {
        let (rows, blocks, b, active, width) = (400, 12, 2, 3, COLUMNS + 3);
        let mut state = 5;
        let mut random = || (splitmix64(&mut state) >> 40) as f32 / (1u64 << 23) as f32 - 1.0;
        let x = Array2::from_shape_simple_fn((rows, width), &mut random);
        let codes = Array2::from_shape_simple_fn((rows, active * b), &mut random);
        let support = Array2::from_shape_fn((rows, active), |(row, slot)| {
            if slot == 2 && row % 3 == 0 {
                EMPTY
            } else {
                ((row * (slot + 1) + slot * 5) % blocks) as u32
            }
        });
        let mut atoms = Array2::from_shape_simple_fn((blocks * b, width), &mut random);
        let mut cross = Array2::zeros((blocks * b, width));
        for part in [0..150, 150..rows] {
            correlate(
                x.slice(s![part.clone(), ..]),
                support.slice(s![part.clone(), ..]),
                codes.slice(s![part, ..]),
                &mut cross,
            );
        }
        let uses = Uses::of(support.view(), blocks);
        update(
            &mut atoms,
            support.view(),
            codes.view(),
            &uses,
            &cross,
            0.0,
        );
        let mut design = Array2::<f64>::zeros((rows, blocks * b));
        for ((row, slot), &block) in support.indexed_iter().filter(|(_, block)| **block != EMPTY) {
            for r in 0..b {
                design[[row, block as usize * b + r]] += f64::from(codes[[row, slot * b + r]]);
            }
        }
        let left = x.mapv(f64::from) - design.dot(&atoms.mapv(f64::from));
        let gradient = design.t().dot(&left);
        let largest = gradient.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(largest < 1.0e-4, "{largest}");
    }
}
