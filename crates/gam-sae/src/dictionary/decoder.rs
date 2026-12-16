//! The dictionary that fits fixed codes best.
//!
//! At fixed codes the loss is quadratic in the atoms, with normal equations
//! `A D = B`, where `A = Σ c cᵀ` counts how codes occur together and `B = Σ c xᵀ`
//! correlates them with the rows. `A` is sparse, and the columns of `D` do not
//! interact. So each group of columns is solved on its own thread by exact descent
//! in one atom at a time, starting from the current atoms.

use super::EMPTY;
use ndarray::{Array2, ArrayView2, Axis, s};
use rayon::prelude::*;

/// Columns solved together: few enough to stay in cache, enough to use the vector unit.
const COLUMNS: usize = 32;

/// Where each block is used: `slots[starts[g]..starts[g + 1]]` are the positions of
/// block `g` in a flat support table, in increasing order.
pub(super) struct Uses {
    pub(super) starts: Vec<usize>,
    pub(super) slots: Vec<usize>,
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
    cross
        .axis_chunks_iter_mut(Axis(0), b)
        .into_par_iter()
        .enumerate()
        .for_each(|(block, mut sums)| {
            for &slot in uses.block(block) {
                let (row, own) = (slot / active, slot % active);
                for (r, mut sums) in sums.outer_iter_mut().enumerate() {
                    let code = f64::from(codes[[row, own * b + r]]);
                    for (sum, &value) in sums.iter_mut().zip(rows.row(row)) {
                        *sum += code * f64::from(value);
                    }
                }
            }
        });
}

/// One block's row of `A`: the blocks it occurs with, and a `b × b` product for each.
struct Together {
    blocks: Vec<u32>,
    products: Vec<f32>,
}

fn together(
    support: ArrayView2<'_, u32>,
    codes: ArrayView2<'_, f32>,
    uses: &Uses,
) -> Vec<Together> {
    let (active, blocks) = (support.ncols(), uses.starts.len() - 1);
    let b = codes.ncols() / active;
    let table = || (vec![0.0f64; blocks * b * b], vec![false; blocks]);
    (0..blocks)
        .into_par_iter()
        .map_init(table, |(sums, seen), block| {
            let mut found = Vec::new();
            for &slot in uses.block(block) {
                let (row, own) = (slot / active, slot % active);
                let codes = codes.row(row);
                for (other, &with) in support.row(row).iter().enumerate() {
                    if with == EMPTY {
                        break;
                    }
                    let with = with as usize;
                    if !seen[with] {
                        seen[with] = true;
                        found.push(with as u32);
                    }
                    let sums = &mut sums[with * b * b..(with + 1) * b * b];
                    for r in 0..b {
                        for q in 0..b {
                            sums[r * b + q] +=
                                f64::from(codes[own * b + r]) * f64::from(codes[other * b + q]);
                        }
                    }
                }
            }
            found.sort_unstable();
            let mut products = Vec::with_capacity(found.len() * b * b);
            for &with in &found {
                let with = with as usize;
                seen[with] = false;
                for sum in &mut sums[with * b * b..(with + 1) * b * b] {
                    products.push(*sum as f32);
                    *sum = 0.0;
                }
            }
            Together {
                blocks: found,
                products,
            }
        })
        .collect()
}

/// Replace `atoms` by atoms with a lower loss at these codes. Sweeps stop once one
/// lowers the loss by no more than `enough`. An atom without a code is not touched.
pub(super) fn update(
    atoms: &mut Array2<f32>,
    support: ArrayView2<'_, u32>,
    codes: ArrayView2<'_, f32>,
    uses: &Uses,
    cross: &Array2<f64>,
    enough: f64,
) {
    let (count, width) = atoms.dim();
    let b = codes.ncols() / support.ncols();
    let together = together(support, codes, uses);
    let solved: Vec<(usize, Vec<f64>)> = (0..width)
        .into_par_iter()
        .step_by(COLUMNS)
        .map(|first| {
            let columns = first..(first + COLUMNS).min(width);
            let size = columns.len();
            let mut part: Vec<f64> = atoms
                .slice(s![.., columns.clone()])
                .iter()
                .map(|&value| f64::from(value))
                .collect();
            let mut target = vec![0.0f64; size];
            loop {
                let mut gain = 0.0;
                for atom in 0..count {
                    let row = &together[atom / b];
                    let mut own = 0.0;
                    let given = cross.slice(s![atom, columns.clone()]);
                    for (target, value) in target.iter_mut().zip(given) {
                        *target = *value;
                    }
                    for (index, &with) in row.blocks.iter().enumerate() {
                        let products = &row.products[(index * b + atom % b) * b..][..b];
                        for (q, &product) in products.iter().enumerate() {
                            let (other, product) = (with as usize * b + q, f64::from(product));
                            if other == atom {
                                own = product;
                                continue;
                            }
                            let values = &part[other * size..(other + 1) * size];
                            for (target, value) in target.iter_mut().zip(values) {
                                *target -= product * value;
                            }
                        }
                    }
                    if own > 0.0 {
                        for (value, target) in part[atom * size..].iter_mut().zip(&target) {
                            let step = target / own - *value;
                            gain += own * step * step;
                            *value += step;
                        }
                    }
                }
                if !(gain > enough * size as f64 / width as f64) {
                    return (first, part);
                }
            }
        })
        .collect();
    for (first, part) in solved {
        let last = (first + COLUMNS).min(width);
        for (value, solved) in atoms.slice_mut(s![.., first..last]).iter_mut().zip(part) {
            *value = solved as f32;
        }
    }
}
