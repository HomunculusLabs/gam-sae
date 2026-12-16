//! The exact stationarity Hessian of a support-sparse state, factored by eliminating its rows.
//!
//! ```text
//! A = [ T  C ; Cᵀ  D ],     S = D − Cᵀ T⁻¹ C
//! ```
//!
//! `T` holds one small coordinate block per row and `D` the decoders, so `A` is positive
//! definite exactly when every row block and `S` are. One factorization decides that, solves
//! against `A`, and needs memory for the decoders only, however many rows there are.
//!
//! An exact symmetry of the fit makes `A` singular, so what is factored is `A + σM`, with `M`
//! the diagonal of the majorizer and `σ` half of [`support_outer_curvature_floor`]. A direction
//! `v` with `vᵀAv > −σ·vᵀMv` counts as not curving down. Solves are refined against `A` itself
//! and leave out the directions along which `A` does not curve.

use super::*;
use ndarray::linalg::general_mat_mul;
use ndarray::{Axis, s};

/// One row of the arrow.
struct RowBlock {
    /// Inverse of the row's shifted coordinate block.
    inverse: Array2<f64>,
    /// Coupling to the decoders of the row's atoms, side by side in slot order.
    coupling: Array2<f64>,
    /// Each slot's columns in `coupling`, and their place among all decoders.
    columns: Vec<(Range<usize>, Range<usize>)>,
}

impl RowBlock {
    /// `C v` for a vector over all decoders.
    fn forward(&self, border: &Array1<f64>) -> Array1<f64> {
        let mut out = Array1::<f64>::zeros(self.inverse.nrows());
        for (local, place) in &self.columns {
            out += &self
                .coupling
                .slice(s![.., local.clone()])
                .dot(&border.slice(s![place.clone()]));
        }
        out
    }

    /// Subtract `Cᵀ v` from `border`.
    fn take_transpose(&self, local: &Array1<f64>, border: &mut Array1<f64>) {
        for (columns, place) in &self.columns {
            let part = self.coupling.slice(s![.., columns.clone()]).t().dot(local);
            let mut border = border.slice_mut(s![place.clone()]);
            border -= &part;
        }
    }
}

pub(super) struct ExactArrow<'a> {
    term: &'a SaeSupportSparseTerm,
    system: &'a ArrowSchurSystem,
    rows: &'a [SupportOuterDifferentialRow],
    metric: SaeArrowVector,
    blocks: Vec<RowBlock>,
    /// The factor of `S` after scaling its rows and columns by `scale`.
    scale: Array1<f64>,
    border: FaerCholeskyFactor,
}

/// The diagonal curvatures that measure a direction. A value that is not resolved against the
/// largest one takes its place.
fn stiffness(diagonal: Array1<f64>) -> Array1<f64> {
    let largest = diagonal.iter().fold(0.0_f64, |largest, &value| largest.max(value));
    let largest = if largest > 0.0 { largest } else { 1.0 };
    diagonal.mapv(|value| {
        if value > support_outer_curvature_floor() * largest {
            value
        } else {
            largest
        }
    })
}

fn metric_square(vector: &SaeArrowVector, metric: &SaeArrowVector) -> f64 {
    let part = |vector: &Array1<f64>, metric: &Array1<f64>| {
        vector
            .iter()
            .zip(metric)
            .map(|(value, weight)| weight * value * value)
            .sum::<f64>()
    };
    part(&vector.t, &metric.t) + part(&vector.beta, &metric.beta)
}

impl SaeSupportSparseTerm {
    /// Factor the exact Hessian, or return a direction along which it curves down.
    pub(super) fn exact_curvature<'a>(
        &'a self,
        system: &'a ArrowSchurSystem,
        rows: &'a [SupportOuterDifferentialRow],
    ) -> Result<Result<ExactArrow<'a>, SupportNegativeCurvatureMode>, String> {
        let bytes = 3 * (system.k as u128).pow(2) * std::mem::size_of::<f64>() as u128;
        let budget = crate::manifold::sae_host_in_core_budget_bytes().0 as u128;
        if bytes > budget {
            return Err(format!(
                "the exact curvature of {} decoder coefficients needs {bytes} bytes of the \
                 {budget} that may be used",
                system.k
            ));
        }
        let decoders = system
            .penalty_op
            .as_ref()
            .ok_or("the arrow system has no decoder operator")?
            .to_dense();
        let coordinates = system
            .rows
            .iter()
            .flat_map(|row| row.htt.diag().to_vec())
            .collect::<Array1<f64>>();
        let metric = SaeArrowVector {
            t: stiffness(coordinates),
            beta: stiffness(decoders.diag().to_owned()),
        };
        let mut shift = 0.5 * support_outer_curvature_floor();
        while shift < 1.0 {
            let mut direction =
                match self.eliminate_rows(system, rows, &decoders, &metric, shift)? {
                    Ok(arrow) => return Ok(Ok(arrow)),
                    Err(direction) => direction,
                };
            let length = metric_square(&direction, &metric).sqrt();
            direction.t /= length;
            direction.beta /= length;
            let applied = self.support_outer_exact_hessian_apply(system, rows, &direction)?;
            let curvature = sae_inner(&applied, &direction);
            if !curvature.is_finite() {
                return Err("the exact curvature is not finite".to_string());
            }
            if curvature < -0.5 * shift {
                return Ok(Err(SupportNegativeCurvatureMode {
                    curvature,
                    resolution: shift,
                    direction,
                }));
            }
            // Rounding refused the factorization, not curvature: resolve less.
            shift *= 2.0;
        }
        Err("the exact curvature is lost to rounding".to_string())
    }

    /// Factor `A + shift·M`, or return a direction along which it does not curve up.
    fn eliminate_rows<'a>(
        &'a self,
        system: &'a ArrowSchurSystem,
        rows: &'a [SupportOuterDifferentialRow],
        decoders: &Array2<f64>,
        metric: &SaeArrowVector,
        shift: f64,
    ) -> Result<Result<ExactArrow<'a>, SaeArrowVector>, String> {
        let eliminated = rows
            .par_iter()
            .enumerate()
            .map(|(index, row)| self.eliminate_row(system, index, row, metric, shift))
            .collect::<Result<Vec<_>, String>>()?;
        // Rows do not couple to each other, so all that curve down can move together.
        if eliminated.iter().any(|(_, falls)| falls.is_some()) {
            let mut direction = SaeArrowVector {
                t: Array1::zeros(metric.t.len()),
                beta: Array1::zeros(system.k),
            };
            for (index, (_, falls)) in eliminated.iter().enumerate() {
                if let Some(falls) = falls {
                    let place = system.row_offsets[index]..system.row_offsets[index + 1];
                    direction.t.slice_mut(s![place]).assign(falls);
                }
            }
            return Ok(Err(direction));
        }
        let blocks = eliminated
            .into_iter()
            .map(|(block, _)| block)
            .collect::<Vec<_>>();

        let mut schur = decoders.clone();
        let mut strips = Vec::with_capacity(self.k_atoms());
        let mut rest = schur.view_mut();
        for atom in &self.atoms {
            let (strip, below) = rest.split_at(Axis(0), atom.basis_size() * self.output_dim);
            strips.push(strip);
            rest = below;
        }
        strips
            .into_par_iter()
            .enumerate()
            .for_each(|(atom, mut strip)| {
                for &(row, slot) in &self.atom_rows[atom] {
                    let block = &blocks[row];
                    let (local, own) = &block.columns[slot];
                    let left = block
                        .inverse
                        .dot(&block.coupling.slice(s![.., local.clone()]));
                    for (local, place) in &block.columns {
                        if place.start <= own.start {
                            general_mat_mul(
                                -1.0,
                                &left.t(),
                                &block.coupling.slice(s![.., local.clone()]),
                                1.0,
                                &mut strip.slice_mut(s![.., place.clone()]),
                            );
                        }
                    }
                }
            });
        let scale = metric.beta.mapv(|value| value.sqrt().recip());
        for row in 0..system.k {
            for column in 0..=row {
                let value = schur[[row, column]] * scale[row] * scale[column];
                schur[[row, column]] = value;
                schur[[column, row]] = value;
            }
            schur[[row, row]] += shift;
        }
        if schur.iter().any(|value| !value.is_finite()) {
            return Err("the exact curvature of the decoders is not finite".to_string());
        }
        if let Ok(border) = schur.cholesky(Side::Lower) {
            return Ok(Ok(ExactArrow {
                term: self,
                system,
                rows,
                metric: metric.clone(),
                blocks,
                scale,
                border,
            }));
        }
        let (values, vectors) = schur
            .eigh(Side::Lower)
            .map_err(|error| format!("exact curvature of the decoders: {error}"))?;
        let lowest = (0..values.len())
            .min_by(|&a, &b| values[a].total_cmp(&values[b]))
            .ok_or("the arrow system has no decoders")?;
        let beta = &vectors.column(lowest) * &scale;
        let mut t = Array1::<f64>::zeros(metric.t.len());
        for (index, block) in blocks.iter().enumerate() {
            let place = system.row_offsets[index]..system.row_offsets[index + 1];
            let follows = block.inverse.dot(&block.forward(&beta));
            t.slice_mut(s![place]).assign(&-follows);
        }
        Ok(Err(SaeArrowVector { t, beta }))
    }

    /// One row's inverse and coupling, and its lowest direction if that does not curve up.
    fn eliminate_row(
        &self,
        system: &ArrowSchurSystem,
        index: usize,
        row: &SupportOuterDifferentialRow,
        metric: &SaeArrowVector,
        shift: f64,
    ) -> Result<(RowBlock, Option<Array1<f64>>), String> {
        let q = row.jacobian.nrows();
        let p = self.output_dim;
        let start = system.row_offsets[index];
        let mut exact = system.rows[index].htt.clone();
        let mut columns = Vec::with_capacity(row.slots.len());
        let mut width = 0;
        for slot in &row.slots {
            let offset = slot.coordinate_offset;
            for a in 0..slot.jet.ncols() {
                for b in 0..slot.jet.ncols() {
                    exact[[offset + a, offset + b]] +=
                        self.exact_coordinate_excess(row, slot, a, b);
                }
            }
            let own = slot.phi.len() * p;
            columns.push((width..width + own, slot.beta_offset..slot.beta_offset + own));
            width += own;
        }
        let scale = metric
            .t
            .slice(s![start..start + q])
            .mapv(|value| value.sqrt().recip());
        let scaled = Array2::from_shape_fn((q, q), |(a, b)| {
            0.5 * (exact[[a, b]] + exact[[b, a]]) * scale[a] * scale[b]
        });
        if scaled.iter().any(|value| !value.is_finite()) {
            return Err(format!("the exact curvature of row {index} is not finite"));
        }
        if q == 0 {
            let block = RowBlock {
                inverse: scaled,
                coupling: Array2::zeros((0, width)),
                columns,
            };
            return Ok((block, None));
        }
        let (values, mut frame) = scaled
            .eigh(Side::Lower)
            .map_err(|error| format!("exact curvature of row {index}: {error}"))?;
        for (mut line, scale) in frame.outer_iter_mut().zip(&scale) {
            line *= *scale;
        }
        let falls = (0..q)
            .min_by(|&a, &b| values[a].total_cmp(&values[b]))
            .filter(|&lowest| values[lowest] + shift <= 0.0)
            .map(|lowest| frame.column(lowest).to_owned());
        let inverse = (&frame / &values.mapv(|value| value + shift)).dot(&frame.t());

        let mut coupling = Array2::<f64>::zeros((q, width));
        for (slot, (local, _)) in row.slots.iter().zip(&columns) {
            for (basis, &phi) in slot.phi.iter().enumerate() {
                for output in 0..p {
                    let column = local.start + basis * p + output;
                    for a in 0..q {
                        coupling[[a, column]] = phi * row.jacobian[[a, output]];
                    }
                    for a in 0..slot.jet.ncols() {
                        coupling[[slot.coordinate_offset + a, column]] -=
                            slot.jet[[basis, a]] * row.residual[output];
                    }
                }
            }
        }
        Ok((
            RowBlock {
                inverse,
                coupling,
                columns,
            },
            falls,
        ))
    }
}

impl ExactArrow<'_> {
    /// `A⁻¹ rhs`, refined until the residual stops halving, and zero along exact symmetries.
    pub(super) fn solve(&self, rhs: &SaeArrowVector) -> Result<SaeArrowVector, String> {
        let dual = SaeArrowVector {
            t: self.metric.t.mapv(f64::recip),
            beta: self.metric.beta.mapv(f64::recip),
        };
        let mut solution = SaeArrowVector {
            t: Array1::zeros(rhs.t.len()),
            beta: Array1::zeros(rhs.beta.len()),
        };
        let mut left = rhs.clone();
        let mut size = metric_square(&left, &dual).sqrt();
        while size > 0.0 {
            // `(A + σM)⁻¹ A (A + σM)⁻¹` is `A⁻¹` where `A` curves and nothing where it does not.
            let step = self.shifted_solve(&self.apply(&self.shifted_solve(&left))?);
            let next = SaeArrowVector {
                t: &solution.t + &step.t,
                beta: &solution.beta + &step.beta,
            };
            let applied = self.apply(&next)?;
            left = SaeArrowVector {
                t: &rhs.t - &applied.t,
                beta: &rhs.beta - &applied.beta,
            };
            let next_size = metric_square(&left, &dual).sqrt();
            if !next_size.is_finite() {
                return Err("the solve against the exact Hessian is not finite".to_string());
            }
            if next_size < size {
                solution = next;
            }
            if next_size > 0.5 * size {
                break;
            }
            size = next_size;
        }
        Ok(solution)
    }

    fn apply(&self, vector: &SaeArrowVector) -> Result<SaeArrowVector, String> {
        self.term
            .support_outer_exact_hessian_apply(self.system, self.rows, vector)
    }

    /// `(A + σM)⁻¹ rhs`.
    fn shifted_solve(&self, rhs: &SaeArrowVector) -> SaeArrowVector {
        let mut t = rhs.t.clone();
        let mut border = rhs.beta.clone();
        for (index, block) in self.blocks.iter().enumerate() {
            let place = self.system.row_offsets[index]..self.system.row_offsets[index + 1];
            let mut own = t.slice_mut(s![place]);
            let solved = block.inverse.dot(&own);
            block.take_transpose(&solved, &mut border);
            own.assign(&solved);
        }
        let beta = self.border.solvevec(&(&border * &self.scale)) * &self.scale;
        for (index, block) in self.blocks.iter().enumerate() {
            let place = self.system.row_offsets[index]..self.system.row_offsets[index + 1];
            let mut own = t.slice_mut(s![place]);
            own -= &block.inverse.dot(&block.forward(&beta));
        }
        SaeArrowVector { t, beta }
    }
}
