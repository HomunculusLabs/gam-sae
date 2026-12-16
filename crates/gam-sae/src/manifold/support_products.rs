//! The decoders' reduced curvature `S` for a fit too wide to hold it, from products with a few
//! vectors.
//!
//! `S` is `G ⊗ I` less what the coordinates of each row can follow, and that is little of it: a
//! row has a few coordinates and many outputs. So with `LLᵀ = G` the matrix
//!
//! ```text
//! M = (L⁻¹ ⊗ I) S (L⁻ᵀ ⊗ I)
//! ```
//!
//! is close to one but for a few directions, and a few products with it answer everything that is
//! asked. A decoder vector is a matrix here, basis function by output.

use super::linearized::Linearized;
use super::*;
use ndarray::{Axis, s};

fn inner(a: &Array2<f64>, b: &Array2<f64>) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

/// `L⁻¹`, where `LLᵀ` is `G` with some more curvature.
pub(super) struct Whitener {
    pub(super) inverse: Array2<f64>,
    /// Orthonormal directions in which `G` is zero. Nothing that is asked has a part there, so
    /// they are given a curvature of one.
    idle: Vec<Array1<f64>>,
    /// More curvature for each basis function.
    extra: Array1<f64>,
}

impl Whitener {
    pub(super) fn new(
        at: &Linearized,
        idle: Vec<Array1<f64>>,
        extra: Array1<f64>,
    ) -> Result<Self, String> {
        let mut gram = at.gram.clone();
        for direction in &idle {
            for (mut line, &value) in gram.outer_iter_mut().zip(direction) {
                line.scaled_add(value, direction);
            }
        }
        let mut diagonal = gram.diag_mut();
        diagonal += &extra;
        let factor = gram
            .cholesky(Side::Lower)
            .map_err(|error| format!("the curvature of the decoders at fixed rows: {error}"))?;
        let inverse = factor.solve_mat(&Array2::eye(gram.nrows()));
        Ok(Self {
            inverse: fast_atb(&factor.lower_triangular(), &inverse),
            idle,
            extra,
        })
    }

    /// `M v`, for `S` with the terms that hold the residual if `exact`. `inverses` holds `T⁻¹`.
    pub(super) fn times(
        &self,
        at: &Linearized,
        inverses: &[Array2<f64>],
        exact: bool,
        vector: &Array2<f64>,
    ) -> Array2<f64> {
        let vector = fast_atb(&self.inverse, vector);
        let follows = at
            .coupled(vector.view(), exact)
            .iter()
            .zip(inverses)
            .map(|(coupled, inverse)| inverse.dot(coupled))
            .collect::<Vec<_>>();
        let mut out = fast_ab(&at.gram, &vector) - at.coupled_transpose(&follows, exact);
        out += &(&vector * &self.extra.view().insert_axis(Axis(1)));
        for direction in &self.idle {
            let along = direction.dot(&vector);
            for (mut line, &value) in out.outer_iter_mut().zip(direction) {
                line.scaled_add(value, &along);
            }
        }
        fast_ab(&self.inverse, &out)
    }
}

/// A symmetric matrix `M` on the space that `v, Mv, M²v, …` span, where it is tridiagonal.
/// Every new direction is made orthogonal to all before it, so rounding costs no products.
pub(super) struct Krylov {
    /// `|v|`.
    size: f64,
    /// Orthonormal, from `v/|v|` on.
    basis: Vec<Array2<f64>>,
    /// The eigenvalues of `M` on the space, and their vectors on the basis.
    pub(super) values: Array1<f64>,
    vectors: Array2<f64>,
    /// The part outside the space of `M` times the last basis vector.
    outside: Array2<f64>,
}

impl Krylov {
    /// Adds directions until the space is `enough`, or `M` does not lead out of it.
    pub(super) fn grow(
        start: &Array2<f64>,
        times: impl Fn(&Array2<f64>) -> Array2<f64>,
        mut enough: impl FnMut(&Self) -> bool,
    ) -> Result<Self, String> {
        let size = inner(start, start).sqrt();
        let mut space = Self {
            size,
            basis: vec![start / size],
            values: Array1::zeros(0),
            vectors: Array2::zeros((0, 0)),
            outside: Array2::zeros((0, 0)),
        };
        let mut inside = Array2::<f64>::zeros((0, 0));
        let mut step = 0.0_f64;
        loop {
            let last = space.basis.len() - 1;
            let mut outside = times(&space.basis[last]);
            let mut wider = Array2::<f64>::zeros((last + 1, last + 1));
            wider.slice_mut(s![..last, ..last]).assign(&inside);
            wider[[last, last]] = inner(&space.basis[last], &outside);
            if last > 0 {
                wider[[last, last - 1]] = step;
                wider[[last - 1, last]] = step;
            }
            inside = wider;
            // The second pass removes what rounding left of the first.
            for _ in 0..2 {
                for basis in &space.basis {
                    let along = inner(basis, &outside);
                    outside.scaled_add(-along, basis);
                }
            }
            step = inner(&outside, &outside).sqrt();
            if !step.is_finite() || inside.iter().any(|value| !value.is_finite()) {
                return Err("a product with the curvature of the decoders is not finite".to_string());
            }
            (space.values, space.vectors) = inside
                .eigh(Side::Lower)
                .map_err(|error| format!("the curvature of the decoders: {error}"))?;
            space.outside = outside;
            let largest = space.values.fold(0.0_f64, |largest, value| largest.max(value.abs()));
            let closed = step <= start.len() as f64 * f64::EPSILON * largest
                || space.basis.len() == start.len();
            if closed || enough(&space) {
                return Ok(space);
            }
            space.basis.push(&space.outside / step);
        }
    }

    fn combine(&self, coefficients: ArrayView1<'_, f64>) -> Array2<f64> {
        let mut out = Array2::<f64>::zeros(self.basis[0].dim());
        for (basis, &coefficient) in self.basis.iter().zip(coefficients) {
            out.scaled_add(coefficient, basis);
        }
        out
    }

    /// `M⁻¹v` on the basis.
    fn solved(&self) -> Array1<f64> {
        let parts = &self.vectors.row(0) / &self.values;
        self.vectors.dot(&parts) * self.size
    }

    /// `M⁻¹v` as far as the space holds it.
    pub(super) fn solution(&self) -> Array2<f64> {
        self.combine(self.solved().view())
    }

    /// Whether `M` times [`Self::solution`] is `v`, to `tolerance` of the terms it is the sum of.
    pub(super) fn solves(&self, tolerance: f64) -> bool {
        let solved = self.solved();
        let left = solved[solved.len() - 1].abs() * inner(&self.outside, &self.outside).sqrt();
        let largest = self.values.fold(0.0_f64, |largest, value| largest.max(value.abs()));
        left <= tolerance * (self.size + largest * solved.dot(&solved).sqrt())
    }

    /// The lowest eigenvalue on the space, and how far it can be from one of `M`.
    pub(super) fn lowest(&self) -> (f64, f64) {
        let at = self.lowest_index();
        let last = self.vectors[[self.values.len() - 1, at]];
        (self.values[at], last.abs() * inner(&self.outside, &self.outside).sqrt())
    }

    pub(super) fn lowest_direction(&self) -> Array2<f64> {
        self.combine(self.vectors.column(self.lowest_index()))
    }

    fn lowest_index(&self) -> usize {
        let values = self.values.iter().enumerate();
        values.min_by(|a, b| a.1.total_cmp(b.1)).map_or(0, |(index, _)| index)
    }

    /// `vᵀ log(M + floor) v`.
    pub(super) fn logarithm(&self, floor: f64) -> f64 {
        let shares = self.vectors.row(0).into_iter().zip(&self.values);
        let sum = shares.map(|(share, value)| share * share * (value + floor).ln());
        self.size * self.size * sum.sum::<f64>()
    }

    /// Columns `X` such that [`Self::logarithm`] moves by `tr(XᵀdM X)` with `M`, and `M X`. The
    /// outputs of each basis function follow each other.
    pub(super) fn logarithm_slope(&self, floor: f64) -> Result<(Array2<f64>, Array2<f64>), String> {
        // The derivative is `∫ yyᵀ dt` over `y = (M + floor + t)⁻¹v`. In the eigenvectors that is
        // `log(a/b)/(a − b)` for each two eigenvalues.
        let count = self.values.len();
        let table = Array2::from_shape_fn((count, count), |(a, b)| {
            let (a, b) = (self.values[a] + floor, self.values[b] + floor);
            let apart = (a - b) / (a + b);
            let ratio = if apart == 0.0 { 1.0 } else { apart.atanh() / apart };
            2.0 * ratio / (a + b)
        });
        let shares = &self.vectors * &self.vectors.row(0).insert_axis(Axis(0)) * self.size;
        let (strengths, turn) = shares
            .dot(&table)
            .dot(&shares.t())
            .eigh(Side::Lower)
            .map_err(|error| format!("the slope of the decoders' log determinant: {error}"))?;
        let largest = strengths.fold(0.0_f64, |largest, &value| largest.max(value));
        let kept = (0..count)
            .filter(|&index| strengths[index] > f64::EPSILON * largest)
            .collect::<Vec<_>>();
        let columns = turn.select(Axis(1), &kept)
            * &strengths
                .select(Axis(0), &kept)
                .mapv(f64::sqrt)
                .insert_axis(Axis(0));
        let mut basis = Array2::<f64>::zeros((self.outside.len(), count));
        for (mut column, own) in basis.columns_mut().into_iter().zip(&self.basis) {
            column.iter_mut().zip(own).for_each(|(value, &own)| *value = own);
        }
        let turned = self.vectors.t().dot(&columns) * &self.values.view().insert_axis(Axis(1));
        let mut moved = fast_ab(&basis, &self.vectors.dot(&turned));
        for (mut line, &value) in moved.outer_iter_mut().zip(&self.outside) {
            line.scaled_add(value, &columns.row(count - 1));
        }
        Ok((fast_ab(&basis, &columns), moved))
    }
}
