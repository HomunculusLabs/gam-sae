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
//!
//! For many decoders `S` is not held, and `log|S|` is the mean of `vᵀ log(M) v` over a few
//! vectors `v` of random signs, with `M` from [`super::products`]. The vectors are the same at
//! every state, so this is a function of the state too, and the slopes are its own.

use super::exact_arrow::{ExactHessian, curvature_resolution, is_held, least_shift, probe};
use super::linearized::{LinearRow, LinearSlot, Linearized, Modes};
use super::products::{Krylov, Whitener};
use super::*;
use ndarray::{Axis, s};

/// The vectors that `log|S|` is measured with. The error they leave in its slope and the
/// curvature of the criterion both grow with the number of decoders. In a separate trial on
/// planted circles, with 288 to 1920 coefficients, eight of them moved the best log smoothing
/// strength by about a twentieth of its statistical width.
const PROBES: u64 = 8;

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

/// What takes the place of `S⁻¹` in the derivatives of `log|S|`.
enum Covariance {
    /// `S⁻¹`.
    Held(Array2<f64>),
    /// `XXᵀ`, and a matrix by which `log|S|` moves with `G` alone, basis function by basis
    /// function: the scaling of `M` moves with it.
    Probed { columns: Array2<f64>, gram: Array2<f64> },
}

impl Covariance {
    /// How `log|S|` moves with `G` where `S` moves as `G ⊗ I`.
    fn by_gram(&self, a: usize, b: usize, outputs: usize) -> f64 {
        let (first, second) = (outputs * a, outputs * b);
        match self {
            Self::Held(inverse) => (0..outputs)
                .map(|output| inverse[[first + output, second + output]])
                .sum(),
            Self::Probed { columns, gram } => {
                let lines = |start: usize| columns.slice(s![start..start + outputs, ..]);
                gram[[a, b]] + (&lines(first) * &lines(second)).sum()
            }
        }
    }

    /// `ΦᵀS⁻¹` on each slot's decoder.
    fn reaches(&self, row: &LinearRow, outputs: usize) -> Vec<Array2<f64>> {
        let sum = |target: &mut Array2<f64>, part: ArrayView2<'_, f64>, phi: &Array1<f64>| {
            for (part, &phi) in part.axis_chunks_iter(Axis(0), outputs).zip(phi) {
                target.scaled_add(phi, &part);
            }
        };
        match self {
            Self::Held(inverse) => {
                let of_slot = |slot: &LinearSlot| {
                    let own = slot.decoder(outputs);
                    let mut reach = Array2::<f64>::zeros((outputs, own.len()));
                    for other in &row.slots {
                        let block = inverse.slice(s![other.decoder(outputs), own.clone()]);
                        sum(&mut reach, block, &other.phi);
                    }
                    reach
                };
                row.slots.iter().map(of_slot).collect()
            }
            Self::Probed { columns, .. } => {
                let own = |slot: &LinearSlot| columns.slice(s![slot.decoder(outputs), ..]);
                let mut fit = Array2::<f64>::zeros((outputs, columns.ncols()));
                for slot in &row.slots {
                    sum(&mut fit, own(slot), &slot.phi);
                }
                row.slots.iter().map(|slot| fit.dot(&own(slot).t())).collect()
            }
        }
    }

    /// What the row's basis functions add to the slope by each of the slot's.
    fn bends(&self, row: &LinearRow, slot: &LinearSlot) -> Option<Array1<f64>> {
        let Self::Probed { gram, .. } = self else {
            return None;
        };
        let mut out = Array1::<f64>::zeros(slot.phi.len());
        for other in &row.slots {
            let block = gram.slice(s![slot.basis.clone(), other.basis.clone()]);
            out += &block.dot(&other.phi);
        }
        Some(out)
    }
}

/// `log|S|` for `S` with a curvature of one along the directions `idle`, from the vectors
/// `starts`, each as long as if all its entries were one.
fn probed(
    at: &Linearized,
    inverses: &[Array2<f64>],
    idle: Vec<Array1<f64>>,
    starts: &[Array2<f64>],
) -> Result<(Covariance, f64), String> {
    let (functions, outputs) = (at.gram.nrows(), at.outputs);
    let width = (functions * outputs) as f64;
    // An exact symmetry leaves `M` a zero, and with this much curvature there a constant.
    let floor = curvature_resolution();
    // The slope's error is about the root of the value's.
    let tolerance = width * f64::EPSILON.powf(0.75);
    let whitener = Whitener::new(at, idle, Array1::zeros(functions))?;
    let times = |vector: &Array2<f64>| whitener.times(at, inverses, false, vector);
    let found = starts
        .par_iter()
        .map(|start| {
            let mut value = f64::INFINITY;
            let space = Krylov::grow(start, times, |space| {
                let last = std::mem::replace(&mut value, space.logarithm(floor));
                (value - last).abs() <= tolerance
            })?;
            Ok((space.logarithm(floor), space.values.len(), space.logarithm_slope(floor)?))
        })
        .collect::<Result<Vec<_>, String>>()?;
    let values = found.iter().map(|(value, ..)| *value).collect::<Vec<_>>();
    let count = values.len() as f64;
    log::debug!(
        "support LAML evidence: log|S| of {width} decoders from {count} probes, up to {} products \
         each, standard error {:.3e}",
        found.iter().map(|(_, products, _)| *products).max().unwrap_or(0),
        hutchinson_standard_error(&values).unwrap_or(f64::NAN),
    );
    // All columns side by side, with those of the outputs of one basis function in one line.
    let lines = |part: fn(&(Array2<f64>, Array2<f64>)) -> &Array2<f64>| {
        let parts = found.iter().map(|(.., slope)| part(slope).view()).collect::<Vec<_>>();
        let all = ndarray::concatenate(Axis(1), &parts).map_err(|error| error.to_string())?;
        let shape = (functions, all.len() / functions);
        let all = all.to_shape(shape).map_err(|error| error.to_string())?;
        Ok::<_, String>(all.into_owned() / count.sqrt())
    };
    let (columns, moved) = (lines(|slope| &slope.0)?, lines(|slope| &slope.1)?);
    // `L⁻¹` moves by `−Λ L⁻¹`, with `Λ` the lower triangle of `L⁻¹ dG L⁻ᵀ` and half its diagonal.
    let turned = moved.dot(&columns.t());
    let upper = Array2::from_shape_fn((functions, functions), |(a, b)| match a.cmp(&b) {
        std::cmp::Ordering::Less => turned[[a, b]],
        std::cmp::Ordering::Equal => 0.5 * turned[[a, b]],
        std::cmp::Ordering::Greater => 0.0,
    });
    let inverse = &whitener.inverse;
    let bent = fast_atb(inverse, &fast_ab(&upper, inverse));
    let gram = fast_atb(inverse, inverse) * outputs as f64 - &bent - &bent.t();
    let columns = fast_atb(inverse, &columns);
    let shape = (functions * outputs, columns.len() / (functions * outputs));
    let columns = columns.to_shape(shape).map_err(|error| error.to_string())?.into_owned();
    let scale = 2.0 * outputs as f64 * inverse.diag().mapv(f64::ln).sum();
    Ok((Covariance::Probed { columns, gram }, values.iter().sum::<f64>() / count - scale))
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
pub(super) fn invert(mut matrix: Array2<f64>) -> Result<(Array2<f64>, f64), String> {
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

/// `S⁻¹` and `log|S|`. `S` is zero along the directions `idle`. With a curvature of one there it
/// can be inverted. That adds nothing to the logarithm, nor to a derivative or a variance, as no
/// part of `H` moves there.
pub(super) fn held_inverse(
    at: &Linearized,
    inverses: &[Array2<f64>],
    idle: &[Array1<f64>],
) -> Result<(Array2<f64>, f64), String> {
    let mut border = at.reduced(inverses, LinearRow::flat_coupling);
    for direction in idle {
        for output in 0..at.outputs {
            let every = at.outputs as isize;
            let mut own = border.slice_mut(s![output..;every, output..;every]);
            for (mut line, &value) in own.outer_iter_mut().zip(direction) {
                line.scaled_add(value, direction);
            }
        }
    }
    invert(border)
}

impl SaeSupportSparseTerm {
    /// The evidence at this state, where the fit was linearized.
    pub(crate) fn evidence(
        &self,
        at: &Linearized,
        lambda_smooth: &[f64],
    ) -> Result<SupportEvidence, String> {
        let shape = (at.gram.nrows(), at.outputs);
        let held = is_held(shape.0 * shape.1);
        let starts = (0..if held { 0 } else { PROBES })
            .map(|index| probe(shape, index))
            .collect::<Vec<_>>();
        self.evidence_from(at, lambda_smooth, &starts)
    }

    /// The evidence with `log|S|` from the vectors `starts`, or from `S` itself if there are none.
    pub(super) fn evidence_from(
        &self,
        at: &Linearized,
        lambda_smooth: &[f64],
        starts: &[Array2<f64>],
    ) -> Result<SupportEvidence, String> {
        let outputs = self.output_dim;
        let (inverses, row_log_dets): (Vec<_>, Vec<_>) = at
            .rows
            .par_iter()
            .map(|row| invert(row.majorizer.clone()))
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .unzip();
        let directions = Modes::of(&at.gram, at.rows.len())?.zero_directions();
        let idle = directions.len() * outputs;
        let (covariance, reduced_log_det) = if starts.is_empty() {
            let (inverse, log_det) = held_inverse(at, &inverses, &directions)?;
            (Covariance::Held(inverse), log_det)
        } else {
            probed(at, &inverses, directions, starts)?
        };
        let mut penalties = self
            .atoms
            .iter()
            .zip(&at.atoms)
            .zip(lambda_smooth)
            .map(|((atom, (basis, _)), lambda)| {
                let trace = |a: usize, b: usize| {
                    covariance.by_gram(basis.start + a, basis.start + b, outputs)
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
        let hessian = ExactHessian::new(at, starts.is_empty())?;
        // The fit follows even directions that hardly curve, so its response does too.
        let (_, factor) = hessian.damp(hessian.finest_shift(), 0.0)?;
        let adjoint = factor.solve(&state)?;
        drop(factor);
        let gradient = at.gradient();
        let (_, factor) = hessian.damp(least_shift(), 0.0)?;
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
            idle,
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
    /// the row's part of `H` is `[J; Φ][J; Φ]ᵀ`, and `C = JΦᵀ`. `inverse` is `T⁻¹`.
    fn row_slope(
        &self,
        row: &LinearRow,
        inverse: &Array2<f64>,
        covariance: &Covariance,
    ) -> RowSlope {
        let outputs = self.output_dim;
        let solved = inverse.dot(&row.jacobian);
        // `ΦᵀS⁻¹` on each slot's decoder, and `ΦᵀS⁻¹Φ`.
        let mut spread = Array2::<f64>::zeros((outputs, outputs));
        let reaches = covariance.reaches(row, outputs);
        for (slot, reach) in row.slots.iter().zip(&reaches) {
            for (part, &phi) in reach.axis_chunks_iter(Axis(1), outputs).zip(&slot.phi) {
                spread.scaled_add(phi, &part);
            }
        }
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
            let mut shared = reach
                .axis_chunks_iter(Axis(1), outputs)
                .map(|part| (&part * &rest).sum())
                .collect::<Array1<f64>>();
            if let Some(bends) = covariance.bends(row, slot) {
                shared += &bends;
            }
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
