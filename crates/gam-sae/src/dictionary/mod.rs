//! A sparse dictionary of small subspaces.
//!
//! ```text
//! x ≈ μ + Σ_{g ∈ S(x)} D_gᵀ c_g,     |S(x)| ≤ k
//! ```
//!
//! Each block `D_g` holds `b` orthonormal atoms, and a row uses at most `k` blocks.
//! With `b = 1` this is the usual flat TopK dictionary. A block of two holds a curved
//! feature: `c_1 U + c_2 V` is an amplitude times a point that moves along a line, and
//! the codes of a block show what shape its rows trace.
//!
//! [`fit`] lowers one number, the squared error of the rows, by turns:
//!
//! 1. code every row by block matching pursuit with least-squares codes, and keep the
//!    row's old support if the new one is not better;
//! 2. put the atoms at the least-squares solution for these codes;
//! 3. give a block that no row uses to rows that are explained badly.
//!
//! No step can raise the error, so the fit ends when one turn no longer lowers it by
//! more than the stated share.

mod decoder;
mod fit;
mod pursuit;
#[cfg(test)]
mod tests;

pub use fit::{DictionaryConfig, DictionaryFit, fit};

use crate::rows::Rows;
use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, get_global_parallelism};
use ndarray::{Array1, Array2, ArrayView2, ArrayViewMut1, ArrayViewMut2, s};
use pursuit::{Gram, Pursuit, Scratch};
use rayon::prelude::*;

/// Marks a slot of [`Codes::support`] that holds no block. Such slots come last.
pub const EMPTY: u32 = u32::MAX;

/// Most row-by-atom correlations held at once (256 MiB).
const CORRELATIONS: usize = 1 << 26;

/// Sparse codes of `n` rows.
#[derive(Clone, Debug, PartialEq)]
pub struct Codes {
    /// `n × k` block numbers.
    pub support: Array2<u32>,
    /// `n × (k·b)` coefficients: slot `j` owns columns `j·b..(j + 1)·b`.
    pub values: Array2<f32>,
}

impl Codes {
    fn empty(rows: usize, active: usize, block_size: usize) -> Self {
        Self {
            support: Array2::from_elem((rows, active), EMPTY),
            values: Array2::zeros((rows, active * block_size)),
        }
    }

    /// Add row `row`'s reconstruction from `atoms`, times `sign`, to `out`.
    fn add_to(
        &self,
        row: usize,
        atoms: ArrayView2<'_, f32>,
        sign: f32,
        mut out: ArrayViewMut1<'_, f32>,
    ) {
        let b = self.values.ncols() / self.support.ncols();
        for (slot, &block) in self.support.row(row).iter().enumerate() {
            if block == EMPTY {
                break;
            }
            for r in 0..b {
                let code = sign * self.values[[row, slot * b + r]];
                for (out, atom) in out.iter_mut().zip(atoms.row(block as usize * b + r)) {
                    *out += code * atom;
                }
            }
        }
    }
}

/// A fitted dictionary.
#[derive(Clone, Debug, PartialEq)]
pub struct Dictionary {
    pub mean: Array1<f32>,
    /// `(blocks · block_size) × width`, orthonormal within each block.
    pub atoms: Array2<f32>,
    pub block_size: usize,
    /// Most blocks one row may use.
    pub active: usize,
}

impl Dictionary {
    /// Codes of new rows.
    pub fn encode(&self, rows: &impl Rows) -> Result<Codes, String> {
        Ok(self.code(rows)?.0)
    }

    /// Codes of new rows, and the squared error each row keeps.
    fn code(&self, rows: &impl Rows) -> Result<(Codes, Vec<f64>), String> {
        if rows.width() != self.atoms.ncols() {
            return Err(format!(
                "the rows have {} columns, but the dictionary has {}",
                rows.width(),
                self.atoms.ncols()
            ));
        }
        let mut codes = Codes::empty(rows.len(), self.active, self.block_size);
        let mut losses = vec![0.0; rows.len()];
        code_rows(rows, self, &mut codes, &mut losses, None);
        Ok((codes, losses))
    }

    /// Rows from codes.
    pub fn reconstruct(&self, codes: &Codes) -> Array2<f32> {
        let mut out = Array2::zeros((codes.support.nrows(), self.atoms.ncols()));
        out.outer_iter_mut()
            .into_par_iter()
            .enumerate()
            .for_each(|(row, mut out)| {
                out.assign(&self.mean);
                codes.add_to(row, self.atoms.view(), 1.0, out.view_mut());
            });
        out
    }

    /// Share of the variance of `rows`, about their own mean, that this dictionary explains.
    pub fn explained_variance(&self, rows: &impl Rows) -> Result<f64, String> {
        let (_, losses) = self.code(rows)?;
        let (_, total) = moments(rows)?;
        Ok(1.0 - losses.iter().sum::<f64>() / total)
    }
}

/// Mean of the rows, and the sum of their squared distances from it.
fn moments(rows: &impl Rows) -> Result<(Array1<f32>, f64), String> {
    let (n, width) = (rows.len(), rows.width());
    if n == 0 || width == 0 {
        return Err("there are no rows to fit".to_string());
    }
    let (mut sum, mut squares) = (Array1::<f64>::zeros(width), Array1::<f64>::zeros(width));
    let mut block = Array2::zeros((n.min(4096), width));
    for start in (0..n).step_by(block.nrows()) {
        let mut part = block.slice_mut(s![..(n - start).min(4096), ..]);
        rows.read(start, part.view_mut());
        for row in part.outer_iter() {
            for ((sum, square), &value) in sum.iter_mut().zip(&mut squares).zip(row) {
                *sum += f64::from(value);
                *square += f64::from(value) * f64::from(value);
            }
        }
    }
    let total = (&squares - &(&sum * &sum / n as f64)).sum();
    if !total.is_finite() {
        return Err("the rows hold a value that is not finite".to_string());
    }
    if total <= 0.0 {
        return Err("all rows are equal, so there is nothing to explain".to_string());
    }
    Ok((sum.mapv(|value| (value / n as f64) as f32), total))
}

/// The atoms' inner products: stored if `uses` look-ups repay the table and it takes
/// no more than a quarter of this process's memory.
fn gram(atoms: ArrayView2<'_, f32>, uses: usize) -> Gram<'_> {
    let count = atoms.nrows();
    let bytes = (count as u64)
        .saturating_mul(count as u64)
        .saturating_mul(4);
    let memory = gam_runtime::resource::process_memory_availability().capacity_bytes();
    if uses < count || bytes > memory / 4 {
        return Gram::Computed(atoms);
    }
    let mut table = Array2::zeros((count, count));
    multiply_transposed(table.view_mut(), atoms, atoms);
    Gram::Stored(table)
}

/// `out = left · rightᵀ`.
fn multiply_transposed(
    mut out: ArrayViewMut2<'_, f32>,
    left: ArrayView2<'_, f32>,
    right: ArrayView2<'_, f32>,
) {
    let (rows, inner) = left.dim();
    let columns = right.nrows();
    let left = left.as_standard_layout();
    let right = right.as_standard_layout();
    matmul(
        MatMut::from_row_major_slice_mut(out.as_slice_mut().expect(CONTIGUOUS), rows, columns),
        Accum::Replace,
        MatRef::from_row_major_slice(left.as_slice().expect(CONTIGUOUS), rows, inner),
        MatRef::from_row_major_slice(right.as_slice().expect(CONTIGUOUS), columns, inner)
            .transpose(),
        1.0,
        get_global_parallelism(),
    );
}

const CONTIGUOUS: &str = "a row-major array without gaps";

/// Code all rows against `dictionary`, starting from the supports in `codes`, and add
/// `Σ c xᵀ` over the centred rows to `cross`.
fn code_rows(
    rows: &impl Rows,
    dictionary: &Dictionary,
    codes: &mut Codes,
    losses: &mut [f64],
    mut cross: Option<&mut Array2<f64>>,
) {
    let (n, width) = (rows.len(), rows.width());
    let (count, b, active) = (
        dictionary.atoms.nrows(),
        dictionary.block_size,
        dictionary.active,
    );
    let gram = gram(dictionary.atoms.view(), n * active * b);
    let pursuit = Pursuit {
        gram: &gram,
        block_size: b,
    };
    let batch = (CORRELATIONS / count).clamp(64, 8192).min(n.max(1));
    let mut centred = Array2::<f32>::zeros((batch, width));
    let mut correlations = Array2::<f32>::zeros((batch, count));
    for start in (0..n).step_by(batch) {
        let taken = start..(start + batch).min(n);
        let mut part = centred.slice_mut(s![..taken.len(), ..]);
        rows.read(start, part.view_mut());
        part -= &dictionary.mean;
        let part = part.view();
        let mut correlations = correlations.slice_mut(s![..taken.len(), ..]);
        multiply_transposed(correlations.view_mut(), part, dictionary.atoms.view());
        let mut support = codes.support.slice_mut(s![taken.clone(), ..]);
        let mut values = codes.values.slice_mut(s![taken.clone(), ..]);
        (
            part.outer_iter().into_par_iter(),
            correlations.outer_iter().into_par_iter(),
            support.outer_iter_mut().into_par_iter(),
            values.outer_iter_mut().into_par_iter(),
            &mut losses[taken.clone()],
        )
            .into_par_iter()
            .with_min_len(16)
            .for_each_init(
                || Scratch::new(count, b, active),
                |scratch, (row, correlations, mut support, mut values, loss)| {
                    *loss = pursuit.code(
                        correlations.as_slice().expect(CONTIGUOUS),
                        row.iter().map(|&v| f64::from(v) * f64::from(v)).sum(),
                        support.as_slice_mut().expect(CONTIGUOUS),
                        values.as_slice_mut().expect(CONTIGUOUS),
                        scratch,
                    );
                },
            );
        if let Some(cross) = cross.as_deref_mut() {
            decoder::correlate(part, support.view(), values.view(), cross);
        }
    }
}
