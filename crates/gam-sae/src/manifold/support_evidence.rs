//! The log determinant of the support term's Gauss–Newton Hessian, and what moves it.
//!
//! ```text
//! H = [ T  C ; Cᵀ  D ],     log|H| = Σ log|Tᵢ| + log|S|,     S = D − Cᵀ T⁻¹ C
//! ```
//!
//! `H` is the sum of the priors and of one small matrix `GᵢᵀGᵢ` per row, where `Gᵢ` is the
//! derivative of the row's fit by its coordinates and by the decoders it uses. So
//! `∂log|H| = tr(H⁻¹ ∂H)` needs `H⁻¹` only where a row or a prior has entries, and `S⁻¹` gives it
//! there. All of it is exact, and one factorization of `S` serves every derivative.

use super::exact_arrow::{ExactHessian, decoder_block, decoder_uses, eliminate_rows, least_shift};
use super::*;
use ndarray::{Axis, s};

pub(crate) struct SupportEvidence {
    /// `Σ log|Tᵢ|`.
    pub(crate) row_log_det: f64,
    /// `log|S|` over the atoms that have rows. The prior of an atom without rows is all that is
    /// known about its decoder, so its determinant and its normalizer cancel.
    pub(crate) reduced_log_det: f64,
    /// `∂log|H|` by the log strength of each atom's penalty.
    pub(crate) smoothing: Vec<f64>,
    /// `∂log|H|` by the prior curvature of each coordinate: the diagonal of `H⁻¹` there.
    pub(crate) variances: Array1<f64>,
    /// `∂log|H|` by the coordinates and decoders.
    pub(crate) state: SaeArrowVector,
    /// `A⁻¹ state` with `A` the exact Hessian of the penalized objective. The state moves by
    /// `−A⁻¹∂g` when something moves the objective's gradient by `∂g`, and `log|H|` moves with
    /// it by `−⟨adjoint, ∂g⟩`.
    pub(crate) adjoint: SaeArrowVector,
}

/// How one row moves `log|H|`.
struct RowSlope {
    variances: Array1<f64>,
    coordinates: Array1<f64>,
    /// Slot by slot, basis function by output.
    decoders: Vec<Array2<f64>>,
}

/// The inverse and the log determinant of a symmetric matrix that curves down nowhere, given by
/// its lower triangle. Directions in which it is zero to rounding are left out of both.
fn invert(mut matrix: Array2<f64>) -> Result<(Array2<f64>, f64), String> {
    let size = matrix.nrows();
    let scale = matrix.diag().mapv(|value| {
        if value > 0.0 {
            value.sqrt().recip()
        } else {
            1.0
        }
    });
    for row in 0..size {
        for column in 0..=row {
            let value = matrix[[row, column]] * scale[row] * scale[column];
            matrix[[row, column]] = value;
            matrix[[column, row]] = value;
        }
    }
    if matrix.iter().any(|value| !value.is_finite()) {
        return Err("the Gauss–Newton Hessian is not finite".to_string());
    }
    let (mut inverse, log_det) = match matrix.cholesky(Side::Lower) {
        Ok(factor) => {
            let mut inverse = Array2::eye(size);
            factor.solve_mat_in_place(&mut inverse);
            (inverse, 2.0 * factor.diag().mapv(f64::ln).sum())
        }
        Err(_) => {
            let (values, vectors) = matrix
                .eigh(Side::Lower)
                .map_err(|error| format!("Gauss–Newton curvature: {error}"))?;
            let largest = values.iter().fold(0.0_f64, |largest, &value| largest.max(value));
            let zero = size as f64 * f64::EPSILON * largest;
            let resolved = values.mapv(|value| if value > zero { value } else { f64::INFINITY });
            let log_det = resolved
                .iter()
                .filter(|value| value.is_finite())
                .map(|value| value.ln())
                .sum::<f64>();
            ((&vectors / &resolved).dot(&vectors.t()), log_det)
        }
    };
    for ((row, column), value) in inverse.indexed_iter_mut() {
        *value *= scale[row] * scale[column];
    }
    Ok((inverse, log_det - 2.0 * scale.mapv(f64::ln).sum()))
}

impl SaeSupportSparseTerm {
    /// The evidence at this state, where `system` was assembled.
    pub(crate) fn evidence(
        &self,
        system: &ArrowSchurSystem,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<SupportEvidence, String> {
        let (offsets, width) = self.beta_layout()?;
        let rows = self.support_outer_differential_rows(target, ard_precisions, &offsets)?;
        let atoms = decoder_uses(self);
        let mut border = decoder_block(system)?;
        let (inverses, row_log_dets): (Vec<_>, Vec<_>) = system
            .rows
            .par_iter()
            .map(|row| invert(row.htt.clone()))
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .unzip();
        eliminate_rows(
            &mut border,
            &rows,
            &atoms,
            &inverses,
            SupportOuterDifferentialRow::flat_coupling,
        );
        for (place, uses) in &atoms {
            if uses.is_empty() {
                border
                    .slice_mut(s![place.clone(), place.clone()])
                    .assign(&Array2::eye(place.len()));
            }
        }
        let (covariance, reduced_log_det) = invert(border)?;
        let outputs = self.output_dim;
        let smoothing = self
            .atoms
            .iter()
            .zip(&atoms)
            .zip(lambda_smooth)
            .map(|((atom, (place, uses)), lambda)| {
                if uses.is_empty() {
                    return 0.0;
                }
                let own = covariance.slice(s![place.clone(), place.clone()]);
                let trace = |a: usize, b: usize| {
                    (0..outputs)
                        .map(|output| own[[a * outputs + output, b * outputs + output]])
                        .sum::<f64>()
                };
                let moved = atom
                    .smooth_penalty()
                    .indexed_iter()
                    .map(|((a, b), weight)| weight * trace(a, b))
                    .sum::<f64>();
                lambda * moved
            })
            .collect();
        let slopes = rows
            .par_iter()
            .zip(&inverses)
            .map(|(row, inverse)| self.row_slope(row, inverse, &covariance))
            .collect::<Vec<_>>();
        // The exact Hessian needs its room.
        drop(covariance);
        let mut variances = Vec::new();
        let mut coordinates = Vec::new();
        let mut beta = Array1::<f64>::zeros(width);
        for (row, slope) in rows.iter().zip(slopes) {
            variances.extend(slope.variances);
            coordinates.extend(slope.coordinates);
            for (slot, decoder) in row.slots.iter().zip(slope.decoders) {
                let mut own = beta.slice_mut(s![slot.decoder(outputs)]);
                for (sum, value) in own.iter_mut().zip(decoder) {
                    *sum += value;
                }
            }
        }
        let state = SaeArrowVector {
            t: coordinates.into(),
            beta,
        };
        let hessian = ExactHessian::new(self, system, &rows)?;
        let (_, factor) = hessian.damp(least_shift(), 0.0)?;
        Ok(SupportEvidence {
            row_log_det: row_log_dets.iter().sum(),
            reduced_log_det,
            smoothing,
            variances: variances.into(),
            adjoint: factor.solve(&state)?,
            state,
        })
    }

    /// With `J` the derivative of the row's fit by its coordinates and `Φ` that by the decoders,
    /// the row's part of `H` is `[J; Φ][J; Φ]ᵀ`, and `C = JΦᵀ`. `inverse` is `T⁻¹` and
    /// `covariance` is `S⁻¹`.
    fn row_slope(
        &self,
        row: &SupportOuterDifferentialRow,
        inverse: &Array2<f64>,
        covariance: &Array2<f64>,
    ) -> RowSlope {
        let outputs = self.output_dim;
        let solved = inverse.dot(&row.jacobian);
        // `ΦᵀS⁻¹` on each slot's decoder, and `ΦᵀS⁻¹Φ`.
        let mut spread = Array2::<f64>::zeros((outputs, outputs));
        let reaches = row
            .slots
            .iter()
            .map(|slot| {
                let mut reach = Array2::<f64>::zeros((outputs, slot.phi.len() * outputs));
                for other in &row.slots {
                    let block = covariance.slice(s![other.decoder(outputs), slot.decoder(outputs)]);
                    for (part, &phi) in block.axis_chunks_iter(Axis(0), outputs).zip(&other.phi) {
                        reach.scaled_add(phi, &part);
                    }
                }
                for (part, &phi) in reach.axis_chunks_iter(Axis(1), outputs).zip(&slot.phi) {
                    spread.scaled_add(phi, &part);
                }
                reach
            })
            .collect::<Vec<_>>();
        // `H⁻¹` on the coordinates, and `H⁻¹` times the fit's derivative there.
        let followed = solved.dot(&spread);
        let within = inverse + &followed.dot(&solved.t());
        let pull = within.dot(&row.jacobian) - &followed;
        let rest = Array2::<f64>::eye(outputs) - row.jacobian.t().dot(&solved);
        let mut coordinates = &within.diag() * &row.prior_majorizer_derivative;
        let mut decoders = Vec::with_capacity(row.slots.len());
        for (slot, reach) in row.slots.iter().zip(&reaches) {
            let axes = slot.coordinate_offset..slot.coordinate_offset + slot.jet.ncols();
            let pull = pull.slice(s![axes.clone(), ..]);
            // The same product for the decoders, summed over the outputs of each basis function.
            let shared = reach
                .axis_chunks_iter(Axis(1), outputs)
                .map(|part| (&part * &rest).sum())
                .collect::<Array1<f64>>();
            let bent = self.atoms[slot.atom].decoder_coefficients().dot(&pull.t());
            for (axis, coordinate) in axes.enumerate() {
                let curve = slot.second_jet.slice(s![.., .., axis]);
                coordinates[coordinate] +=
                    2.0 * ((&bent * &curve).sum() + shared.dot(&slot.jet.column(axis)));
            }
            decoders.push(slot.jet.dot(&pull) * 2.0);
        }
        RowSlope {
            variances: within.diag().to_owned(),
            coordinates,
            decoders,
        }
    }
}
