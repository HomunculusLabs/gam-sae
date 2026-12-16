//! Sparse coding of one row: block orthogonal matching pursuit.
//!
//! Each pick takes the block that holds the most energy of what the picked blocks
//! leave unexplained. The codes are the least-squares coefficients on the picked
//! atoms, so two picked blocks that overlap do not count the overlap twice.
//!
//! Everything is computed from the row's correlations with the atoms and from the
//! atoms' inner products. The row itself is not read again.

use super::{CONTIGUOUS, EMPTY};
use ndarray::{Array2, ArrayView2};

/// Below this share of its own squared length, what an atom adds to the atoms
/// already picked is lost in single precision.
const DEPENDENT: f64 = 1.0e-6;

/// Inner products of the atoms.
pub(super) enum Gram<'a> {
    Stored(Array2<f32>),
    /// Computed when asked for: for a few rows, or for a dictionary whose table
    /// does not fit in memory.
    Computed(ArrayView2<'a, f32>),
}

impl Gram<'_> {
    fn row_into(&self, atom: usize, out: &mut [f32]) {
        match self {
            Self::Stored(table) => {
                let row = table.row(atom);
                out.copy_from_slice(row.as_slice().expect(CONTIGUOUS));
            }
            Self::Computed(atoms) => {
                let picked = atoms.row(atom);
                for (out, other) in out.iter_mut().zip(atoms.outer_iter()) {
                    *out = other.dot(&picked);
                }
            }
        }
    }

    fn entry(&self, i: usize, j: usize) -> f64 {
        f64::from(match self {
            Self::Stored(table) => table[[i, j]],
            Self::Computed(atoms) => atoms.row(i).dot(&atoms.row(j)),
        })
    }
}

/// Work space for one thread.
pub(super) struct Scratch {
    residual: Vec<f32>,
    /// Correlations of every atom with each orthonormal direction picked so far.
    directions: Vec<f32>,
    picked: Vec<u32>,
    fresh: LeastSquares,
    kept: LeastSquares,
}

impl Scratch {
    pub(super) fn new(atoms: usize, block_size: usize, active: usize) -> Self {
        Self {
            residual: vec![0.0; atoms],
            directions: vec![0.0; atoms * block_size * active],
            picked: vec![EMPTY; active],
            fresh: LeastSquares::default(),
            kept: LeastSquares::default(),
        }
    }
}

pub(super) struct Pursuit<'a> {
    pub(super) gram: &'a Gram<'a>,
    pub(super) block_size: usize,
}

impl Pursuit<'_> {
    /// Code one row. `support` and `codes` hold the row's current support, or
    /// [`EMPTY`] slots, and receive the new one. The current support stays unless
    /// the pursuit's explains more by a margin that rounding cannot produce, so
    /// coding a row never raises its loss. Returns that loss, the squared norm of
    /// the unexplained part.
    pub(super) fn code(
        &self,
        correlations: &[f32],
        energy: f64,
        support: &mut [u32],
        codes: &mut [f32],
        scratch: &mut Scratch,
    ) -> f64 {
        let rounding = f64::from(f32::EPSILON) * energy;
        self.pick(correlations, rounding, scratch);
        let fresh = scratch.fresh.solve(self, correlations, &scratch.picked);
        let kept = scratch.kept.solve(self, correlations, support);
        let (explained, solution) = if fresh > kept + 4.0 * rounding {
            support.copy_from_slice(&scratch.picked);
            (fresh, &scratch.fresh.solution)
        } else {
            (kept, &scratch.kept.solution)
        };
        codes.fill(0.0);
        for (code, value) in codes.iter_mut().zip(solution) {
            *code = *value as f32;
        }
        (energy - explained).max(0.0)
    }

    fn pick(&self, correlations: &[f32], rounding: f64, scratch: &mut Scratch) {
        let (atoms, b) = (correlations.len(), self.block_size);
        scratch.residual.copy_from_slice(correlations);
        scratch.picked.fill(EMPTY);
        let mut rank = 0;
        for slot in 0..scratch.picked.len() {
            let mut best = (rounding as f32, EMPTY);
            for (block, part) in scratch.residual.chunks_exact(b).enumerate() {
                let gain = part.iter().map(|v| v * v).sum::<f32>();
                if gain > best.0 && !scratch.picked[..slot].contains(&(block as u32)) {
                    best = (gain, block as u32);
                }
            }
            if best.1 == EMPTY {
                break;
            }
            scratch.picked[slot] = best.1;
            for atom in best.1 as usize * b..(best.1 as usize + 1) * b {
                let (earlier, rest) = scratch.directions.split_at_mut(rank * atoms);
                let direction = &mut rest[..atoms];
                self.gram.row_into(atom, direction);
                let length = f64::from(direction[atom]);
                for previous in earlier.chunks_exact(atoms) {
                    let overlap = previous[atom];
                    for (value, other) in direction.iter_mut().zip(previous) {
                        *value -= overlap * other;
                    }
                }
                let left = direction[atom];
                if f64::from(left) <= DEPENDENT * length {
                    continue;
                }
                let scale = left.sqrt().recip();
                let amount = scratch.residual[atom] * scale;
                for (value, residual) in direction.iter_mut().zip(&mut scratch.residual) {
                    *value *= scale;
                    *residual -= amount * *value;
                }
                rank += 1;
            }
        }
    }
}

/// Least squares on the atoms of a support, by Cholesky on their inner products.
#[derive(Default)]
struct LeastSquares {
    factor: Vec<f64>,
    solution: Vec<f64>,
}

impl LeastSquares {
    /// Solve for the codes, in slot order, and return the squared norm they
    /// explain. An atom the earlier ones already span gets the code zero.
    fn solve(&mut self, pursuit: &Pursuit<'_>, correlations: &[f32], support: &[u32]) -> f64 {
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
                let mut value = pursuit.gram.entry(atom(i), atom(j));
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
                let mut value = f64::from(correlations[atom(i)]);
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
