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

use super::exact_arrow::{ExactHessian, least_shift};
use super::linearized::{LinearRow, Linearized, Modes};
use super::*;
use ndarray::{Axis, s};

/// How the log strength of a penalty or a prior moves the criterion.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CriterionSlope {
    /// The derivative of the penalized objective. The fitted state is its minimum, so the move of
    /// the state adds nothing.
    pub(crate) energy: f64,
    /// `∂log|H|` where the state is.
    pub(crate) log_det: f64,
    /// `∂log|H|` through the move of the state: `−⟨adjoint, ∂g⟩`.
    pub(crate) response: f64,
}

impl std::ops::AddAssign for CriterionSlope {
    fn add_assign(&mut self, other: Self) {
        self.energy += other.energy;
        self.log_det += other.log_det;
        self.response += other.response;
    }
}

pub(crate) struct SupportEvidence {
    /// `Σ log|Tᵢ|`.
    pub(crate) row_log_det: f64,
    /// `log|S|` over the decoder directions that change a fit or a penalty.
    pub(crate) reduced_log_det: f64,
    /// The number of the others. Atoms that share all their rows can trade constants, and nothing
    /// shows the constant of an atom without rows.
    pub(crate) idle: usize,
    /// By the log strength of each atom's penalty.
    pub(crate) penalties: Vec<CriterionSlope>,
    /// By the log precision of the prior on each axis of each atom. A prior and all its
    /// derivatives are proportional to the precision, so each is its own derivative.
    pub(crate) priors: Vec<Vec<CriterionSlope>>,
    /// `∂log|H|` by the coordinates and decoders.
    pub(crate) state: SaeArrowVector,
    /// `A⁻¹ state` with `A` the exact Hessian of the penalized objective. The state moves by
    /// `−A⁻¹∂g` when something moves the objective's gradient by `∂g`, and `log|H|` moves with
    /// it by `−⟨adjoint, ∂g⟩`.
    pub(crate) adjoint: SaeArrowVector,
    /// The exact Newton step that is left at this state.
    pub(crate) left: SaeSupportNewtonDisplacement,
}

/// How one row moves `log|H|`.
struct RowSlope {
    /// By the prior curvature of each coordinate: the diagonal of `H⁻¹` there.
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
    /// The evidence at this state, where the fit was linearized.
    pub(crate) fn evidence(
        &self,
        at: &Linearized,
        lambda_smooth: &[f64],
    ) -> Result<SupportEvidence, String> {
        let outputs = self.output_dim;
        let (inverses, row_log_dets): (Vec<_>, Vec<_>) = at
            .rows
            .par_iter()
            .map(|row| invert(row.majorizer.clone()))
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .unzip();
        let mut border = at.reduced(&inverses, LinearRow::flat_coupling);
        // `S` is zero along an idle direction. With a curvature of one there it can be inverted.
        // That adds nothing to the logarithm, nor to a derivative, as no part of `H` moves there.
        let idle = Modes::of(&at.gram, at.rows.len())?.zero_directions();
        for direction in &idle {
            for output in 0..outputs {
                let every = outputs as isize;
                let mut own = border.slice_mut(s![output..;every, output..;every]);
                for (mut line, &value) in own.outer_iter_mut().zip(direction) {
                    line.scaled_add(value, direction);
                }
            }
        }
        let (covariance, reduced_log_det) = invert(border)?;
        let mut penalties = self
            .atoms
            .iter()
            .zip(&at.atoms)
            .zip(lambda_smooth)
            .map(|((atom, (basis, _)), lambda)| {
                let trace = |a: usize, b: usize| {
                    let (a, b) = (outputs * (basis.start + a), outputs * (basis.start + b));
                    (0..outputs)
                        .map(|output| covariance[[a + output, b + output]])
                        .sum::<f64>()
                };
                let moved = atom
                    .smooth_penalty()
                    .indexed_iter()
                    .map(|((a, b), weight)| weight * trace(a, b))
                    .sum::<f64>();
                let force = at
                    .roughness
                    .slice(s![outputs * basis.start..outputs * basis.end]);
                let energy = atom.decoder_coefficients().iter().zip(&force);
                CriterionSlope {
                    energy: 0.5 * energy.map(|(value, force)| value * force).sum::<f64>(),
                    log_det: lambda * moved,
                    response: 0.0,
                }
            })
            .collect::<Vec<_>>();
        let slopes = at
            .rows
            .par_iter()
            .zip(&inverses)
            .map(|(row, inverse)| self.row_slope(row, inverse, &covariance))
            .collect::<Vec<_>>();
        // The exact Hessian needs its room.
        drop(covariance);
        let mut priors = self
            .atoms
            .iter()
            .map(|atom| vec![CriterionSlope::default(); atom.latent_dim()])
            .collect::<Vec<_>>();
        let mut coordinates = Vec::new();
        let mut beta = Array1::<f64>::zeros(outputs * at.gram.nrows());
        for (row, slope) in at.rows.iter().zip(slopes) {
            coordinates.extend(slope.coordinates);
            for slot in &row.slots {
                for (sum, own) in priors[slot.atom].iter_mut().zip(slot.axes.clone()) {
                    let prior = &row.priors[own];
                    sum.energy += prior.value;
                    sum.log_det += slope.variances[own] * prior.psd_majorizer_hess();
                }
            }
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
        let hessian = ExactHessian::new(at)?;
        let (_, factor) = hessian.damp(least_shift(), 0.0)?;
        let adjoint = factor.solve(&state)?;
        let gradient = at.gradient();
        let left = factor.solve(&gradient)?;
        for (slope, (basis, _)) in penalties.iter_mut().zip(&at.atoms) {
            let own = outputs * basis.start..outputs * basis.end;
            let force = at.roughness.slice(s![own.clone()]);
            slope.response = -force.dot(&adjoint.beta.slice(s![own]));
        }
        for row in &at.rows {
            let moved = adjoint.t.slice(s![row.place.clone()]);
            for slot in &row.slots {
                for (sum, own) in priors[slot.atom].iter_mut().zip(slot.axes.clone()) {
                    sum.response -= moved[own] * row.prior_gradient[own];
                }
            }
        }
        Ok(SupportEvidence {
            row_log_det: row_log_dets.iter().sum(),
            reduced_log_det,
            idle: idle.len() * outputs,
            penalties,
            priors,
            adjoint,
            state,
            left: SaeSupportNewtonDisplacement {
                decrement_sq: sae_inner(&gradient, &left),
                coordinates: left.t,
                decoder: left.beta,
            },
        })
    }

    /// With `J` the derivative of the row's fit by its coordinates and `Φ` that by the decoders,
    /// the row's part of `H` is `[J; Φ][J; Φ]ᵀ`, and `C = JΦᵀ`. `inverse` is `T⁻¹` and
    /// `covariance` is `S⁻¹`.
    fn row_slope(
        &self,
        row: &LinearRow,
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
            let pull = pull.slice(s![slot.axes.clone(), ..]);
            // The same product for the decoders, summed over the outputs of each basis function.
            let shared = reach
                .axis_chunks_iter(Axis(1), outputs)
                .map(|part| (&part * &rest).sum())
                .collect::<Array1<f64>>();
            let bent = self.atoms[slot.atom].decoder_coefficients().dot(&pull.t());
            for (axis, coordinate) in slot.axes.clone().enumerate() {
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
