//! The exact Hessian of a support-sparse state, factored by eliminating its rows.
//!
//! ```text
//! A = [ T  C ; Cᵀ  D ],     S = D − Cᵀ T⁻¹ C
//! ```
//!
//! `T` holds one small coordinate block per row and `D` the decoders, so `A` is positive
//! definite exactly when every row block and `S` are. One factorization decides that, solves
//! against `A`, and needs memory for the decoders only, however many rows there are.
//!
//! What is factored is `A + σM`, with `M` the diagonal of the majorizer. An exact symmetry of
//! the fit makes `A` singular, so `σ` is at least [`least_shift`]: a direction `v` with
//! `vᵀAv > −σ·vᵀMv` there counts as not curving down. A larger `σ` damps a Newton step.

use super::*;
use ndarray::linalg::general_mat_mul;
use ndarray::{Axis, s};

/// The smallest relative change of the Hessian that its assembly in f64 resolves.
fn curvature_resolution() -> f64 {
    f64::EPSILON.sqrt()
}

/// The shift that stands for none.
pub(super) fn least_shift() -> f64 {
    0.5 * curvature_resolution()
}

/// A direction along which the Hessian curves down, of unit length in the metric `M`.
#[derive(Debug)]
pub(super) struct FallingDirection {
    pub(super) curvature: f64,
    pub(super) direction: SaeArrowVector,
}

pub(super) struct ExactHessian<'a> {
    system: &'a ArrowSchurSystem,
    rows: &'a [SupportOuterDifferentialRow],
    /// `T`.
    coordinates: Vec<Array2<f64>>,
    /// `D`.
    decoders: Array2<f64>,
    /// For each atom, its place in `D` and the rows and slots that use it.
    atoms: Vec<(Range<usize>, Vec<(usize, usize)>)>,
    metric: SaeArrowVector,
}

pub(super) struct Factor<'a> {
    hessian: &'a ExactHessian<'a>,
    /// `T⁻¹`, shifted.
    inverses: Vec<Array2<f64>>,
    /// The factor of `S` after dividing its rows and columns by the root of the metric.
    border: FaerCholeskyFactor,
}

/// The diagonal curvatures that measure a direction. A value that is not resolved against the
/// largest one takes its place.
fn stiffness(diagonal: Array1<f64>) -> Array1<f64> {
    let largest = diagonal.iter().fold(0.0_f64, |largest, &value| largest.max(value));
    let largest = if largest > 0.0 { largest } else { 1.0 };
    diagonal.mapv(|value| {
        if value > curvature_resolution() * largest {
            value
        } else {
            largest
        }
    })
}

fn square(vector: &SaeArrowVector, weights: &SaeArrowVector) -> f64 {
    let part = |vector: &Array1<f64>, weights: &Array1<f64>| {
        vector
            .iter()
            .zip(weights)
            .map(|(value, weight)| weight * value * value)
            .sum::<f64>()
    };
    part(&vector.t, &weights.t) + part(&vector.beta, &weights.beta)
}

impl SupportOuterDifferentialSlot {
    /// The slot's decoder among all decoders.
    pub(super) fn decoder(&self, outputs: usize) -> Range<usize> {
        self.beta_offset..self.beta_offset + self.phi.len() * outputs
    }
}

/// The row's part of `C`. For basis function `m` and output `p` of a slot it is
/// `φ_m·J_p − ∂φ_m·r_p`, the last term on the slot's own coordinates.
impl SupportOuterDifferentialRow {
    /// `C v` for a vector over all decoders.
    fn coupled(&self, border: &Array1<f64>) -> Array1<f64> {
        let outputs = self.residual.len();
        let mut fit = Array1::<f64>::zeros(outputs);
        let mut out = Array1::<f64>::zeros(self.jacobian.nrows());
        for slot in &self.slots {
            let own = border.slice(s![slot.decoder(outputs)]);
            for (basis, part) in own.exact_chunks(outputs).into_iter().enumerate() {
                fit.scaled_add(slot.phi[basis], &part);
                let pull = part.dot(&self.residual);
                for (axis, slope) in slot.jet.row(basis).iter().enumerate() {
                    out[slot.coordinate_offset + axis] -= slope * pull;
                }
            }
        }
        out + self.jacobian.dot(&fit)
    }

    /// Add `sign·Cᵀ v` to `border`.
    fn add_coupled_transpose(&self, local: ArrayView1<'_, f64>, sign: f64, border: &mut Array1<f64>) {
        let outputs = self.residual.len();
        let fit = self.jacobian.t().dot(&local);
        for slot in &self.slots {
            let mut own = border.slice_mut(s![slot.decoder(outputs)]);
            for (basis, mut part) in own.exact_chunks_mut(outputs).into_iter().enumerate() {
                let slope = slot
                    .jet
                    .row(basis)
                    .iter()
                    .enumerate()
                    .map(|(axis, slope)| slope * local[slot.coordinate_offset + axis])
                    .sum::<f64>();
                part.scaled_add(sign * slot.phi[basis], &fit);
                part.scaled_add(-sign * slope, &self.residual);
            }
        }
    }

    /// The slot's columns of `C` where the fit is exact: `φ_m·J_p`.
    pub(super) fn flat_coupling(&self, slot: &SupportOuterDifferentialSlot) -> Array2<f64> {
        let outputs = self.residual.len();
        let mut out = Array2::<f64>::zeros((self.jacobian.nrows(), slot.phi.len() * outputs));
        for (mut part, &phi) in out.axis_chunks_iter_mut(Axis(1), outputs).zip(&slot.phi) {
            part.scaled_add(phi, &self.jacobian);
        }
        out
    }

    /// The slot's columns of `C`.
    fn coupling(&self, slot: &SupportOuterDifferentialSlot) -> Array2<f64> {
        let mut out = self.flat_coupling(slot);
        let parts = out.axis_chunks_iter_mut(Axis(1), self.residual.len());
        for (mut part, slopes) in parts.zip(slot.jet.outer_iter()) {
            for (axis, &slope) in slopes.iter().enumerate() {
                part.row_mut(slot.coordinate_offset + axis)
                    .scaled_add(-slope, &self.residual);
            }
        }
        out
    }
}

/// For each atom, its place among all decoders and the rows and slots that use it.
pub(super) fn decoder_uses(term: &SaeSupportSparseTerm) -> Vec<(Range<usize>, Vec<(usize, usize)>)> {
    let mut place = 0;
    term.atoms
        .iter()
        .zip(&term.atom_rows)
        .map(|(atom, uses)| {
            let start = place;
            place += atom.basis_size() * term.output_dim;
            (start..place, uses.clone())
        })
        .collect()
}

/// `D`.
pub(super) fn decoder_block(system: &ArrowSchurSystem) -> Result<Array2<f64>, String> {
    let operator = system.penalty_op.as_ref();
    Ok(operator.ok_or("the arrow system has no decoder operator")?.to_dense())
}

/// Turn the lower triangle of `D` into that of `D − Cᵀ T⁻¹ C`, with `inverses` holding `T⁻¹` and
/// `coupling` giving a slot's columns of `C`.
pub(super) fn eliminate_rows(
    decoders: &mut Array2<f64>,
    rows: &[SupportOuterDifferentialRow],
    atoms: &[(Range<usize>, Vec<(usize, usize)>)],
    inverses: &[Array2<f64>],
    coupling: impl Fn(&SupportOuterDifferentialRow, &SupportOuterDifferentialSlot) -> Array2<f64> + Sync,
) {
    let outputs = rows.first().map_or(0, |row| row.residual.len());
    let mut strips = Vec::with_capacity(atoms.len());
    let mut rest = decoders.view_mut();
    for (place, uses) in atoms {
        let (strip, below) = rest.split_at(Axis(0), place.len());
        strips.push((strip, uses));
        rest = below;
    }
    strips.into_par_iter().for_each(|(mut strip, uses)| {
        for &(index, slot) in uses {
            let row = &rows[index];
            let own = &row.slots[slot];
            let left = inverses[index].dot(&coupling(row, own));
            for other in &row.slots {
                if other.beta_offset <= own.beta_offset {
                    general_mat_mul(
                        -1.0,
                        &left.t(),
                        &coupling(row, other),
                        1.0,
                        &mut strip.slice_mut(s![.., other.decoder(outputs)]),
                    );
                }
            }
        }
    });
}

impl<'a> ExactHessian<'a> {
    /// The Hessian of `term` at the state `system` and `rows` were assembled in.
    pub(super) fn new(
        term: &SaeSupportSparseTerm,
        system: &'a ArrowSchurSystem,
        rows: &'a [SupportOuterDifferentialRow],
    ) -> Result<Self, String> {
        let bytes = 3 * (system.k as u128).pow(2) * std::mem::size_of::<f64>() as u128;
        let budget = crate::manifold::sae_host_in_core_budget_bytes().0 as u128;
        if bytes > budget {
            return Err(format!(
                "the exact curvature of {} decoder coefficients needs {bytes} bytes of the \
                 {budget} that may be used",
                system.k
            ));
        }
        let decoders = decoder_block(system)?;
        let coordinates = rows
            .par_iter()
            .zip(&system.rows)
            .map(|(row, block)| {
                let mut exact = block.htt.clone();
                for slot in &row.slots {
                    let offset = slot.coordinate_offset;
                    for a in 0..slot.jet.ncols() {
                        for b in 0..slot.jet.ncols() {
                            exact[[offset + a, offset + b]] +=
                                term.exact_coordinate_excess(row, slot, a, b);
                        }
                    }
                }
                (&exact + &exact.t()) * 0.5
            })
            .collect::<Vec<_>>();
        if decoders
            .iter()
            .chain(coordinates.iter().flatten())
            .any(|value| !value.is_finite())
        {
            return Err("the exact Hessian is not finite".to_string());
        }
        let metric = SaeArrowVector {
            t: stiffness(
                system
                    .rows
                    .iter()
                    .flat_map(|row| row.htt.diag().to_vec())
                    .collect(),
            ),
            beta: stiffness(decoders.diag().to_owned()),
        };
        Ok(Self {
            system,
            rows,
            coordinates,
            decoders,
            atoms: decoder_uses(term),
            metric,
        })
    }

    /// The gradient of the penalized objective at the same state.
    pub(super) fn gradient(&self) -> SaeArrowVector {
        SaeArrowVector {
            t: self
                .system
                .rows
                .iter()
                .flat_map(|row| row.gt.iter().copied())
                .collect(),
            beta: self.system.gb.clone(),
        }
    }

    /// `vᵀMv`.
    pub(super) fn metric_square(&self, vector: &SaeArrowVector) -> f64 {
        square(vector, &self.metric)
    }

    /// `A v`.
    pub(super) fn apply(&self, vector: &SaeArrowVector) -> SaeArrowVector {
        let mut t = Array1::<f64>::zeros(vector.t.len());
        let mut beta = self.decoders.dot(&vector.beta);
        for (index, row) in self.rows.iter().enumerate() {
            let local = vector.t.slice(s![self.place(index)]);
            let own = row.coupled(&vector.beta) + self.coordinates[index].dot(&local);
            t.slice_mut(s![self.place(index)]).assign(&own);
            row.add_coupled_transpose(local, 1.0, &mut beta);
        }
        SaeArrowVector { t, beta }
    }

    fn place(&self, row: usize) -> Range<usize> {
        self.system.row_offsets[row]..self.system.row_offsets[row + 1]
    }

    /// Factor `A + shift·M`, or `None` when it does not curve up everywhere.
    pub(super) fn factor(&self, shift: f64) -> Result<Option<Factor<'_>>, String> {
        let Ok(inverses) = self.eliminate(shift)? else {
            return Ok(None);
        };
        Ok(self
            .reduce(&inverses, shift)?
            .cholesky(Side::Lower)
            .ok()
            .map(|border| Factor {
                hessian: self,
                inverses,
                border,
            }))
    }

    /// The first shift from `shift` up at which [`Self::factor`] succeeds. `known` is a shift
    /// that is expected to be enough.
    pub(super) fn damp(&self, mut shift: f64, mut known: f64) -> Result<(f64, Factor<'_>), String> {
        let mut growth = 2.0;
        while shift.is_finite() {
            if let Some(factor) = self.factor(shift)? {
                return Ok((shift, factor));
            }
            shift = (growth * shift).max(known);
            known = 0.0;
            growth *= 2.0;
        }
        Err("no finite shift makes the exact Hessian curve up".to_string())
    }

    /// The direction along which `A + least_shift·M` curves down most, if `A` itself does.
    pub(super) fn falling(&self) -> Result<Option<FallingDirection>, String> {
        let shift = least_shift();
        let mut direction = match self.eliminate(shift)? {
            Err(direction) => direction,
            Ok(inverses) => {
                let (values, vectors) = self
                    .reduce(&inverses, shift)?
                    .eigh(Side::Lower)
                    .map_err(|error| format!("exact curvature of the decoders: {error}"))?;
                let lowest = (0..values.len())
                    .min_by(|&a, &b| values[a].total_cmp(&values[b]))
                    .ok_or("the arrow system has no decoders")?;
                let beta = &vectors.column(lowest) / &self.metric.beta.mapv(f64::sqrt);
                let mut t = Array1::<f64>::zeros(self.metric.t.len());
                for (index, row) in self.rows.iter().enumerate() {
                    let follows = inverses[index].dot(&row.coupled(&beta));
                    t.slice_mut(s![self.place(index)]).assign(&-follows);
                }
                SaeArrowVector { t, beta }
            }
        };
        let length = self.metric_square(&direction).sqrt();
        direction.t /= length;
        direction.beta /= length;
        let curvature = sae_inner(&self.apply(&direction), &direction);
        // Anything less is the rounding of the factorization.
        Ok((curvature < -0.5 * shift).then_some(FallingDirection {
            curvature,
            direction,
        }))
    }

    /// `(T + shift·M)⁻¹`. Rows do not couple to each other, so if some do not curve up, all
    /// their lowest directions together are one direction that does not.
    fn eliminate(&self, shift: f64) -> Result<Result<Vec<Array2<f64>>, SaeArrowVector>, String> {
        let eliminated = self
            .coordinates
            .par_iter()
            .enumerate()
            .map(|(index, block)| self.eliminate_row(index, block, shift))
            .collect::<Result<Vec<_>, String>>()?;
        if eliminated.iter().all(|(_, falls)| falls.is_none()) {
            return Ok(Ok(eliminated.into_iter().map(|(inverse, _)| inverse).collect()));
        }
        let mut direction = SaeArrowVector {
            t: Array1::zeros(self.metric.t.len()),
            beta: Array1::zeros(self.metric.beta.len()),
        };
        for (index, (_, falls)) in eliminated.iter().enumerate() {
            if let Some(falls) = falls {
                direction.t.slice_mut(s![self.place(index)]).assign(falls);
            }
        }
        Ok(Err(direction))
    }

    /// One row's inverse, and its lowest direction if that does not curve up.
    fn eliminate_row(
        &self,
        index: usize,
        block: &Array2<f64>,
        shift: f64,
    ) -> Result<(Array2<f64>, Option<Array1<f64>>), String> {
        if block.is_empty() {
            return Ok((block.clone(), None));
        }
        let scale = self
            .metric
            .t
            .slice(s![self.place(index)])
            .mapv(|value| value.sqrt().recip());
        let scaled =
            Array2::from_shape_fn(block.dim(), |(a, b)| block[[a, b]] * scale[a] * scale[b]);
        let (values, mut frame) = scaled
            .eigh(Side::Lower)
            .map_err(|error| format!("exact curvature of row {index}: {error}"))?;
        for (mut line, scale) in frame.outer_iter_mut().zip(&scale) {
            line *= *scale;
        }
        let falls = (0..values.len())
            .min_by(|&a, &b| values[a].total_cmp(&values[b]))
            .filter(|&lowest| values[lowest] + shift <= 0.0)
            .map(|lowest| frame.column(lowest).to_owned());
        let inverse = (&frame / &values.mapv(|value| value + shift)).dot(&frame.t());
        Ok((inverse, falls))
    }

    /// `S`, shifted, with its rows and columns divided by the root of the metric.
    fn reduce(&self, inverses: &[Array2<f64>], shift: f64) -> Result<Array2<f64>, String> {
        let mut schur = self.decoders.clone();
        eliminate_rows(
            &mut schur,
            self.rows,
            &self.atoms,
            inverses,
            SupportOuterDifferentialRow::coupling,
        );
        let scale = self.metric.beta.mapv(|value| value.sqrt().recip());
        for row in 0..scale.len() {
            for column in 0..=row {
                let value = schur[[row, column]] * scale[row] * scale[column];
                schur[[row, column]] = value;
                schur[[column, row]] = value;
            }
            schur[[row, row]] += shift;
        }
        if schur.iter().all(|value| value.is_finite()) {
            Ok(schur)
        } else {
            Err("the exact curvature of the decoders is not finite".to_string())
        }
    }
}

impl Factor<'_> {
    /// `(A + σM)⁻¹ rhs`.
    pub(super) fn shifted_solve(&self, rhs: &SaeArrowVector) -> SaeArrowVector {
        let hessian = self.hessian;
        let mut t = rhs.t.clone();
        let mut border = rhs.beta.clone();
        for (index, row) in hessian.rows.iter().enumerate() {
            let solved = self.inverses[index].dot(&t.slice(s![hessian.place(index)]));
            row.add_coupled_transpose(solved.view(), -1.0, &mut border);
            t.slice_mut(s![hessian.place(index)]).assign(&solved);
        }
        let root = hessian.metric.beta.mapv(f64::sqrt);
        let beta = self.border.solvevec(&(&border / &root)) / &root;
        for (index, row) in hessian.rows.iter().enumerate() {
            let follows = self.inverses[index].dot(&row.coupled(&beta));
            let mut own = t.slice_mut(s![hessian.place(index)]);
            own -= &follows;
        }
        SaeArrowVector { t, beta }
    }

    /// `A⁻¹ rhs`, refined until the residual stops halving, and zero along exact symmetries.
    pub(super) fn solve(&self, rhs: &SaeArrowVector) -> Result<SaeArrowVector, String> {
        let hessian = self.hessian;
        let dual = SaeArrowVector {
            t: hessian.metric.t.mapv(f64::recip),
            beta: hessian.metric.beta.mapv(f64::recip),
        };
        let mut solution = SaeArrowVector {
            t: Array1::zeros(rhs.t.len()),
            beta: Array1::zeros(rhs.beta.len()),
        };
        let mut left = rhs.clone();
        let mut size = square(&left, &dual).sqrt();
        while size > 0.0 {
            // `(A + σM)⁻¹ A (A + σM)⁻¹` is `A⁻¹` where `A` curves and nothing where it does not.
            let step = self.shifted_solve(&hessian.apply(&self.shifted_solve(&left)));
            let next = SaeArrowVector {
                t: &solution.t + &step.t,
                beta: &solution.beta + &step.beta,
            };
            let applied = hessian.apply(&next);
            left = SaeArrowVector {
                t: &rhs.t - &applied.t,
                beta: &rhs.beta - &applied.beta,
            };
            let next_size = square(&left, &dual).sqrt();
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
}
