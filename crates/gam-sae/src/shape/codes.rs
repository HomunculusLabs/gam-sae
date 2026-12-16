//! What the codes of a dictionary's blocks trace.
//!
//! A dictionary uses a block only on the rows where it explains more than other blocks. That empties the centre of its
//! code cloud, and on pure noise leaves a ring. [`block_shapes`] takes this selection out. Its reference is Gaussian
//! activations with the covariance `Σ` of the given ones:
//!
//! With the blocks of a row given, the code of one of them is linear in the activation `x`: `z = L x`. For Gaussian `x`
//! the part `w = x − Σ Lᵀ (L Σ Lᵀ)⁻¹ z` is independent of `z`. So given `w` and the direction of `z`, the squared length
//! `r²` is exponential with a known rate `λ`, restricted to the lengths at which the row gets the same blocks. The
//! interval of such lengths around `r` is found by following the pursuit along the line, from one change in the order of
//! its picks to the next. With `P` for the share of the interval's mass that lies beyond `r`, `λ⁻¹ ln(1 / P)` has the law
//! of a squared length without selection. If the interval has no upper end, this is `r²` less the square of the lower end.
//!
//! The directions keep a trace of the selection, because a block wins more often where its codes are long. So the
//! comparison clouds of a block have the axes of its own codes, with new signs and new lengths. For Gaussian activations
//! around the dictionary's mean, these clouds and the block's own are exchangeable, whatever `Σ` and the dictionary are.

use super::{CHUNK, Shape, check, comparisons, judge};
use crate::dictionary::{DEPENDENT, multiply_transposed};
use faer::Side;
use gam_linalg::faer_ndarray::FaerCholesky;
use gam_linalg::utils::splitmix64;
use ndarray::{Array1, Array2, ArrayView1, ArrayView2, ArrayView3, array, s};
use rayon::prelude::*;
use std::collections::HashMap;
use std::rc::Rc;

/// The shape that the codes of each block of two atoms trace, with the effect of the selection taken out. `None` for a
/// block that cannot be judged: used by fewer than 12 rows, or with all codes on one line.
///
/// `atoms` hold two orthonormal rows for each block. `blocks` and `values` are the codes that the dictionary's pursuit
/// gives `rows` less `mean`, in the order of its picks. On Gaussian activations around `mean`, a block is given a shape
/// with probability at most `false_positive_rate`.
pub fn block_shapes(
    rows: ArrayView2<'_, f32>,
    mean: ArrayView1<'_, f32>,
    atoms: ArrayView2<'_, f32>,
    blocks: ArrayView2<'_, u32>,
    values: ArrayView3<'_, f32>,
    false_positive_rate: f64,
    seed: u64,
) -> Result<Vec<Option<Shape>>, String> {
    let draws = comparisons(false_positive_rate)?;
    let codes = without_selection(rows, mean, atoms, blocks, values)?;
    Ok(codes
        .into_par_iter()
        .map(|codes| {
            let cloud: Vec<[f64; 2]> = codes.iter().map(|code| code.of(code.excess)).collect();
            let cloud = Array2::from(cloud);
            check(cloud.view()).ok()?;
            judge(cloud.view(), draws, f64::INFINITY, seed, |state| {
                let redrawn: Vec<[f64; 2]> = codes
                    .iter()
                    .map(|code| {
                        let sign = if splitmix64(state) >> 63 == 0 {
                            1.0
                        } else {
                            -1.0
                        };
                        let uniform =
                            ((splitmix64(state) >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
                        code.of(-uniform.ln()).map(|value| sign * value)
                    })
                    .collect();
                Ok(Array2::from(redrawn))
            })
            .ok()
        })
        .collect())
}

/// The code of a block on one row, with its selection taken out.
struct Code {
    /// The direction, of length one.
    axis: [f64; 2],
    rate: f64,
    /// `rate` times the squared length. Exponential with mean one for Gaussian activations.
    excess: f64,
}

impl Code {
    fn of(&self, excess: f64) -> [f64; 2] {
        self.axis.map(|value| value * (excess / self.rate).sqrt())
    }
}

/// The codes of each block. See [`block_shapes`] for the arguments.
fn without_selection(
    rows: ArrayView2<'_, f32>,
    mean: ArrayView1<'_, f32>,
    atoms: ArrayView2<'_, f32>,
    blocks: ArrayView2<'_, u32>,
    values: ArrayView3<'_, f32>,
) -> Result<Vec<Vec<Code>>, String> {
    let (n, slots, size) = values.dim();
    if size != 2 {
        return Err(format!(
            "shapes are defined for blocks of two atoms; these have {size}"
        ));
    }
    let (count, width) = atoms.dim();
    if blocks.dim() != (n, slots)
        || rows.dim() != (n, width)
        || mean.len() != width
        || count % 2 != 0
    {
        return Err("rows, atoms and codes do not belong together".to_string());
    }
    let mut picked = vec![Vec::with_capacity(slots); n];
    for ((row, slot), &block) in blocks.indexed_iter() {
        if values
            .slice(s![row, slot, ..])
            .iter()
            .any(|&value| value != 0.0)
        {
            if block as usize >= count / 2 {
                return Err(format!("there is no block {block}"));
            }
            picked[row].push(block as usize);
        }
    }
    let batch = CHUNK.max(count);
    let reach = |start: usize| {
        let centred = &rows.slice(s![start..(start + batch).min(n), ..]) - &mean;
        let mut reach = Array2::<f32>::zeros((centred.nrows(), count));
        multiply_transposed(reach.view_mut(), centred.view(), atoms);
        reach
    };
    let mut table = Array2::<f32>::zeros((count, count));
    let mut spread = Array2::<f64>::zeros((count, count));
    for start in (0..n).step_by(batch) {
        let reach = reach(start);
        multiply_transposed(table.view_mut(), reach.t(), reach.t());
        spread.zip_mut_with(&table, |sum, &part| *sum += f64::from(part) / n as f64);
    }
    multiply_transposed(table.view_mut(), atoms, atoms);
    let selection = Selection {
        products: table,
        spread: spread.mapv(|value| value as f32),
    };
    let mut codes: Vec<Vec<Code>> = (0..count / 2).map(|_| Vec::new()).collect();
    for start in (0..n).step_by(batch) {
        let reach = reach(start);
        let part: Vec<Vec<(usize, Code)>> = reach
            .outer_iter()
            .into_par_iter()
            .zip(&picked[start..])
            .map(|(reach, picked)| selection.codes(picked, &reach.to_vec()).unwrap_or_default())
            .collect();
        for (block, code) in part.into_iter().flatten() {
            codes[block].push(code);
        }
    }
    Ok(codes)
}

/// What decides which blocks a row gets. The reach of a vector `v` is its inner products `D v` with all atoms `D`.
struct Selection {
    /// `D Dᵀ`.
    products: Array2<f32>,
    /// `D Σ Dᵀ`.
    spread: Array2<f32>,
}

/// A direction that a pick takes out of what is left of a row.
struct Direction {
    atom: usize,
    /// The inverse length of what `atom` adds to the earlier picks. 0 if they span it.
    scale: f32,
    reach: Vec<f32>,
}

/// The directions of a block after others. The key lists those in increasing order, then the block.
type Directions = HashMap<Vec<usize>, Rc<[Direction; 2]>>;

impl Selection {
    /// The codes of a row, whose blocks are listed in the order they were picked.
    fn codes(&self, picked: &[usize], reach: &[f32]) -> Option<Vec<(usize, Code)>> {
        let atoms: Vec<usize> = picked
            .iter()
            .flat_map(|&block| [2 * block, 2 * block + 1])
            .collect();
        let size = atoms.len();
        let among = |table: &Array2<f32>| {
            Array2::from_shape_fn((size, size), |(i, j)| {
                f64::from(table[[atoms[i], atoms[j]]])
            })
        };
        let solve = among(&self.products)
            .cholesky(Side::Lower)
            .ok()?
            .solve_mat(&Array2::eye(size));
        let code = solve.dot(
            &atoms
                .iter()
                .map(|&atom| f64::from(reach[atom]))
                .collect::<Array1<f64>>(),
        );
        let covariance = solve.dot(&among(&self.spread)).dot(&solve);
        let mut directions = Directions::new();
        let codes = picked.iter().enumerate().filter_map(|(slot, &block)| {
            let own = s![2 * slot..2 * slot + 2, 2 * slot..2 * slot + 2];
            let precision = inverse(&covariance.slice(own).to_owned())?;
            let code = code.slice(s![2 * slot..2 * slot + 2]);
            let length = code.dot(&code).sqrt();
            let axis = &code / length;
            let pull = precision.dot(&axis);
            let rate = 0.5 * axis.dot(&pull);
            // The reach of `Σ Lᵀ (L Σ Lᵀ)⁻¹ axis`, by which the row changes for one unit of length.
            let mut step = vec![0.0; reach.len()];
            for (index, &atom) in atoms.iter().enumerate() {
                let weight =
                    solve[[index, 2 * slot]] * pull[0] + solve[[index, 2 * slot + 1]] * pull[1];
                add(&mut step, weight as f32, self.spread.row(atom).to_slice()?);
            }
            let mut start = reach.to_vec();
            add(&mut start, -length as f32, &step);
            let high = self.end(
                &mut directions,
                picked,
                &start,
                &step,
                length,
                f64::INFINITY,
            );
            step.iter_mut().for_each(|value| *value = -*value);
            let low = self.end(&mut directions, picked, &start, &step, -length, 0.0);
            let below = rate * (length * length - low * low);
            let above = rate * (high * high - length * length);
            let excess = below - (-(-above).exp()).ln_1p() + (-(-below - above).exp()).ln_1p();
            let code = Code {
                axis: [axis[0], axis[1]],
                rate,
                excess,
            };
            (excess > 0.0 && excess.is_finite()).then_some((block, code))
        });
        Some(codes.collect())
    }

    /// Follow the rows of reach `start + t · step` from `t = from` upwards. Return where they no longer get the blocks
    /// `picked`, in any order, or `limit` if that comes first.
    fn end(
        &self,
        directions: &mut Directions,
        picked: &[usize],
        start: &[f32],
        step: &[f32],
        from: f64,
        limit: f64,
    ) -> f64 {
        let mut order = picked.to_vec();
        let mut at = from;
        loop {
            // What the picks so far leave of the rows.
            let (mut start, mut step) = (start.to_vec(), step.to_vec());
            let mut basis: Vec<Rc<[Direction; 2]>> = Vec::with_capacity(picked.len());
            // Where the order changes first, at which pick, and in favour of which block.
            let mut change = (limit, None);
            for rank in 0..picked.len() {
                if rank == order.len() {
                    let block = strongest(&start, &step, at as f32, &order);
                    if !picked.contains(&block) {
                        return at;
                    }
                    order.push(block);
                }
                let own = explained(&start, &step, order[rank]);
                for rival in 0..start.len() / 2 {
                    let other = explained(&start, &step, rival);
                    let (a, h, c) = (own.0 - other.0, own.1 - other.1, own.2 - other.2);
                    // The root of `a t² + 2 h t + c` at which it falls. NaN if there is none.
                    let root = (h * h - a * c).sqrt();
                    let t = if h >= 0.0 {
                        -(h + root) / a
                    } else {
                        c / (root - h)
                    };
                    if t > at && t < change.0 && !order[..=rank].contains(&rival) {
                        change = (t, Some((rank, rival)));
                    }
                }
                let mut key = order[..rank].to_vec();
                key.sort_unstable();
                key.push(order[rank]);
                let pair = directions
                    .entry(key)
                    .or_insert_with(|| Rc::new(self.directions(order[rank], &basis)));
                for direction in pair.iter() {
                    for left in [&mut start, &mut step] {
                        let amount = left[direction.atom] * direction.scale;
                        add(left, -amount, &direction.reach);
                    }
                }
                basis.push(Rc::clone(pair));
            }
            match change {
                (end, Some((rank, rival))) if picked.contains(&rival) => {
                    order.truncate(rank);
                    order.push(rival);
                    at = end;
                }
                (end, _) => return end,
            }
        }
    }

    /// The orthonormal directions that `block` adds to those of `basis`.
    fn directions(&self, block: usize, basis: &[Rc<[Direction; 2]>]) -> [Direction; 2] {
        let beyond = |atom: usize, first: Option<&Direction>| {
            let mut reach = self.products.row(atom).to_vec();
            let length = reach[atom];
            for earlier in basis.iter().flat_map(|pair| pair.iter()).chain(first) {
                let overlap = earlier.reach[atom];
                add(&mut reach, -overlap, &earlier.reach);
            }
            let left = reach[atom];
            let scale = if f64::from(left) > DEPENDENT * f64::from(length) {
                left.sqrt().recip()
            } else {
                0.0
            };
            reach.iter_mut().for_each(|value| *value *= scale);
            Direction { atom, scale, reach }
        };
        let first = beyond(2 * block, None);
        let second = beyond(2 * block + 1, Some(&first));
        [first, second]
    }
}

/// `(a, h, c)` such that `block` explains `a t² + 2 h t + c` of what is left at `t`.
#[inline(always)]
fn explained(start: &[f32], step: &[f32], block: usize) -> (f64, f64, f64) {
    let part = |of: &[f32]| (f64::from(of[2 * block]), f64::from(of[2 * block + 1]));
    let ((c0, c1), (a0, a1)) = (part(start), part(step));
    (a0 * a0 + a1 * a1, a0 * c0 + a1 * c1, c0 * c0 + c1 * c1)
}

/// The block outside `taken` that explains the most of what is left at `t`.
fn strongest(start: &[f32], step: &[f32], t: f32, taken: &[usize]) -> usize {
    let energy = |block: usize| {
        let left = |atom: usize| start[atom] + t * step[atom];
        left(2 * block).powi(2) + left(2 * block + 1).powi(2)
    };
    let free = (0..start.len() / 2).filter(|block| !taken.contains(block));
    free.max_by(|&left, &right| energy(left).total_cmp(&energy(right)))
        .unwrap_or(usize::MAX)
}

/// `sum += weight · values`.
fn add(sum: &mut [f32], weight: f32, values: &[f32]) {
    for (sum, value) in sum.iter_mut().zip(values) {
        *sum += weight * value;
    }
}

/// The inverse of a matrix of two rows and columns.
fn inverse(m: &Array2<f64>) -> Option<Array2<f64>> {
    let determinant = m[[0, 0]] * m[[1, 1]] - m[[0, 1]] * m[[1, 0]];
    (determinant > 0.0)
        .then(|| array![[m[[1, 1]], -m[[0, 1]]], [-m[[1, 0]], m[[0, 0]]]] / determinant)
}

#[cfg(test)]
mod tests;
