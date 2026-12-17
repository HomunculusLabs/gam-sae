//! The exact Hessian of a support-sparse state, factored by eliminating its rows.
//!
//! ```text
//! A = [ T  C ; Cᵀ  D ],     S = D − Cᵀ T⁻¹ C
//! ```
//!
//! `T` holds one small coordinate block per row and `D` the decoders, so `A` is positive
//! definite exactly when every row block and `S` are. One factorization decides that, solves
//! against `A`, and needs memory for the decoders only, however many rows there are. For many
//! decoders even that is too much, and products with `S` answer the same questions.
//!
//! What is factored is `A + σM`, with `M` the diagonal of the majorizer. An exact symmetry of
//! the fit makes `A` singular, so `σ` is at least [`least_shift`]: a direction `v` with
//! `vᵀAv > −σ·vᵀMv` there counts as not curving down. A larger `σ` damps a Newton step.

use super::linearized::{LinearRow, LinearSlot, Linearized, Modes};
use super::products::{Krylov, Whitener};
use super::*;
use gam_linalg::utils::{splitmix64, splitmix64_hash};
use ndarray::{Axis, s};

/// The smallest relative change of the Hessian that its assembly in f64 resolves.
pub(super) fn curvature_resolution() -> f64 {
    f64::EPSILON.sqrt()
}

/// The most decoder coefficients whose curvature is held as a matrix. A factorization takes
/// their cube, and Newton steps from products were sixteen times slower at 7,680, the most that was
/// measured. There one matrix takes 0.5 GB, and the whole fit took 1.65 GB.
const MOST_HELD: usize = 8192;

/// Whether the curvature of `width` decoder coefficients is held as a matrix.
pub(super) fn is_held(width: usize) -> bool {
    width <= MOST_HELD
}

/// A vector with a part along every direction, for all that is asked.
pub(super) fn probe(shape: (usize, usize), index: u64) -> Array2<f64> {
    let mut state = splitmix64_hash(index);
    Array2::from_shape_fn(shape, |_| if splitmix64(&mut state) >> 63 == 0 { 1.0 } else { -1.0 })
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
    pub(super) at: &'a Linearized,
    metric: SaeArrowVector,
    held: bool,
}

enum Border {
    /// The factor of `S` after dividing its rows and columns by the root of the metric.
    Held(FaerCholeskyFactor),
    Products(Whitener),
}

pub(super) struct Factor<'a> {
    hessian: &'a ExactHessian<'a>,
    /// `T⁻¹`, shifted.
    inverses: Vec<Array2<f64>>,
    border: Border,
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

impl LinearRow {
    /// The slot's columns of `C`.
    fn coupling(&self, slot: &LinearSlot) -> Array2<f64> {
        let mut out = self.flat_coupling(slot);
        let parts = out.axis_chunks_iter_mut(Axis(1), self.residual.len());
        for (mut part, slopes) in parts.zip(slot.jet.outer_iter()) {
            for (axis, &slope) in slopes.iter().enumerate() {
                part.row_mut(slot.axes.start + axis)
                    .scaled_add(-slope, &self.residual);
            }
        }
        out
    }
}

impl<'a> ExactHessian<'a> {
    /// The Hessian of the penalized objective where the fit was linearized. Its decoder part is
    /// a matrix if `held`.
    pub(super) fn new(at: &'a Linearized, held: bool) -> Result<Self, String> {
        let width = at.gram.nrows() * at.outputs;
        let curvatures = at.rows.iter().flat_map(|row| &row.exact);
        if curvatures.chain(&at.gram).any(|value| !value.is_finite()) {
            return Err("the exact Hessian is not finite".to_string());
        }
        let coordinates = at.rows.iter().flat_map(|row| row.majorizer.diag().to_vec());
        let decoders = Array1::from_shape_fn(width, |index| {
            at.gram[[index / at.outputs, index / at.outputs]]
        });
        Ok(Self {
            at,
            metric: SaeArrowVector {
                t: stiffness(coordinates.collect()),
                beta: stiffness(decoders),
            },
            held,
        })
    }

    /// One vector for each row, as the coordinates of all rows.
    fn joined(rows: Vec<Array1<f64>>) -> Array1<f64> {
        rows.into_iter().flatten().collect()
    }

    fn row_parts(&self, t: &Array1<f64>) -> Vec<Array1<f64>> {
        let rows = self.at.rows.iter();
        rows.map(|row| t.slice(s![row.place.clone()]).to_owned()).collect()
    }

    /// The shift that rounding of the Hessian needs. Directions that curve so little cannot be told
    /// from symmetries, but a step that is tried on the objective may still follow them.
    pub(super) fn finest_shift(&self) -> f64 {
        (self.at.rows.len() + self.metric.beta.len()) as f64 * f64::EPSILON
    }

    /// `vᵀMv`.
    pub(super) fn metric_square(&self, vector: &SaeArrowVector) -> f64 {
        square(vector, &self.metric)
    }

    /// `A v`.
    pub(super) fn apply(&self, vector: &SaeArrowVector) -> SaeArrowVector {
        let decoders = self.at.folded(&vector.beta);
        let moves = self.row_parts(&vector.t);
        let coupled = self.at.coupled(decoders, true);
        let rows = self.at.rows.iter().zip(&moves).zip(coupled);
        SaeArrowVector {
            t: Self::joined(rows.map(|((row, own), coupled)| coupled + row.exact.dot(own)).collect()),
            beta: (self.at.gram.dot(&decoders) + self.at.coupled_transpose(&moves, true))
                .into_iter()
                .collect(),
        }
    }

    /// Factor `A + shift·M`, or `None` when it does not curve up everywhere.
    pub(super) fn factor(&self, shift: f64) -> Result<Option<Factor<'_>>, String> {
        let Ok(inverses) = self.eliminate(shift)? else {
            return Ok(None);
        };
        let border = if self.held {
            let border = self.reduce(&inverses, shift)?.cholesky(Side::Lower);
            border.ok().map(Border::Held)
        } else {
            let whitener = self.whitener(shift)?;
            let curves_up = self.explore(&whitener, &inverses)?.lowest().0 > 0.0;
            curves_up.then_some(Border::Products(whitener))
        };
        Ok(border.map(|border| Factor {
            hessian: self,
            inverses,
            border,
        }))
    }

    /// The step `(A + σM)⁻¹g` for the least shift `σ` that makes the Hessian curve up and keeps
    /// the step within `radius`, in the metric `M`. A step of at least half that length is as good.
    /// `shift` is where the search starts, and then the shift that was found.
    pub(super) fn step_within(
        &self,
        gradient: &SaeArrowVector,
        radius: f64,
        shift: &mut f64,
    ) -> Result<SaeArrowVector, String> {
        let finest = self.finest_shift();
        let (mut low, mut high) = (0.0_f64, f64::INFINITY);
        let mut growth = 16.0;
        *shift = shift.max(finest);
        while shift.is_finite() {
            let mut next = 0.0;
            if let Some(factor) = self.factor(*shift)? {
                let step = factor.shifted_solve(gradient)?;
                let length = self.metric_square(&step).sqrt();
                if length <= radius {
                    high = *shift;
                    let long = length >= 0.5 * radius || length == 0.0;
                    if long || *shift <= finest || high <= 2.0 * low {
                        return Ok(step);
                    }
                } else {
                    low = *shift;
                }
                // The inverse of the length is almost linear in the shift.
                let pull = SaeArrowVector {
                    t: &self.metric.t * &step.t,
                    beta: &self.metric.beta * &step.beta,
                };
                let bend = sae_inner(&pull, &factor.shifted_solve(&pull)?);
                next = *shift + (length / (0.75 * radius) - 1.0) * length * length / bend;
            } else {
                low = *shift;
            }
            next = next.max(finest);
            *shift = if next > low && next < high {
                next
            } else if high.is_finite() {
                (low.max(finest) * high).sqrt()
            } else {
                growth *= growth;
                low * growth.sqrt()
            };
        }
        Err("no finite shift makes the exact Hessian curve up".to_string())
    }

    fn whitener(&self, shift: f64) -> Result<Whitener, String> {
        let idle = Modes::of(&self.at.gram, self.at.rows.len())?.zero_directions();
        let extra = self.at.folded(&self.metric.beta).column(0).mapv(|value| shift * value);
        Whitener::new(self.at, idle, extra)
    }

    /// The space of a vector with a part along every direction, until it has found one that
    /// curves down, or else holds the solution for that vector. A direction that curves less than
    /// the others is a large part of the solution.
    fn explore(&self, whitener: &Whitener, inverses: &[Array2<f64>]) -> Result<Krylov, String> {
        let start = probe((self.at.gram.nrows(), self.at.outputs), 0);
        let times = |vector: &Array2<f64>| whitener.times(self.at, inverses, true, vector);
        Krylov::grow(&start, times, |space| {
            let (lowest, error) = space.lowest();
            if lowest < 0.0 {
                error < 0.5 * lowest.abs()
            } else {
                space.solves(curvature_resolution())
            }
        })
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
                let beta = if self.held {
                    let (values, vectors) = self
                        .reduce(&inverses, shift)?
                        .eigh(Side::Lower)
                        .map_err(|error| format!("exact curvature of the decoders: {error}"))?;
                    let lowest = (0..values.len())
                        .min_by(|&a, &b| values[a].total_cmp(&values[b]))
                        .ok_or("the fit has no decoders")?;
                    &vectors.column(lowest) / &self.metric.beta.mapv(f64::sqrt)
                } else {
                    let whitener = self.whitener(shift)?;
                    let lowest = self.explore(&whitener, &inverses)?.lowest_direction();
                    fast_atb(&whitener.inverse, &lowest).into_iter().collect()
                };
                let coupled = self.at.coupled(self.at.folded(&beta), true);
                let follows = coupled.iter().zip(&inverses);
                SaeArrowVector {
                    t: Self::joined(follows.map(|(coupled, inverse)| -inverse.dot(coupled)).collect()),
                    beta,
                }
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
        let rows = self.at.rows.par_iter();
        let eliminated = rows
            .map(|row| self.eliminate_row(row, shift))
            .collect::<Result<Vec<_>, String>>()?;
        if eliminated.iter().all(|(_, falls)| falls.is_none()) {
            return Ok(Ok(eliminated.into_iter().map(|(inverse, _)| inverse).collect()));
        }
        let mut direction = SaeArrowVector {
            t: Array1::zeros(self.metric.t.len()),
            beta: Array1::zeros(self.metric.beta.len()),
        };
        for (row, (_, falls)) in self.at.rows.iter().zip(&eliminated) {
            if let Some(falls) = falls {
                direction.t.slice_mut(s![row.place.clone()]).assign(falls);
            }
        }
        Ok(Err(direction))
    }

    /// One row's inverse, and its lowest direction if that does not curve up.
    fn eliminate_row(
        &self,
        row: &LinearRow,
        shift: f64,
    ) -> Result<(Array2<f64>, Option<Array1<f64>>), String> {
        let block = &row.exact;
        if block.is_empty() {
            return Ok((block.clone(), None));
        }
        let scale = self
            .metric
            .t
            .slice(s![row.place.clone()])
            .mapv(|value| value.sqrt().recip());
        let scaled =
            Array2::from_shape_fn(block.dim(), |(a, b)| block[[a, b]] * scale[a] * scale[b]);
        let (values, mut frame) = scaled
            .eigh(Side::Lower)
            .map_err(|error| format!("exact curvature of coordinates {:?}: {error}", row.place))?;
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
        let mut schur = self.at.reduced(inverses, LinearRow::coupling);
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
    pub(super) fn shifted_solve(&self, rhs: &SaeArrowVector) -> Result<SaeArrowVector, String> {
        let at = self.hessian.at;
        let times_inverse = |parts: Vec<Array1<f64>>| {
            let parts = parts.iter().zip(&self.inverses);
            parts.map(|(part, inverse)| inverse.dot(part)).collect::<Vec<_>>()
        };
        let alone = times_inverse(self.hessian.row_parts(&rhs.t));
        let border = &at.folded(&rhs.beta) - &at.coupled_transpose(&alone, true);
        let beta = self.solve_border(border)?;
        let follows = times_inverse(at.coupled(at.folded(&beta), true));
        let rows = alone.into_iter().zip(&follows);
        Ok(SaeArrowVector {
            t: ExactHessian::joined(rows.map(|(alone, follows)| alone - follows).collect()),
            beta,
        })
    }

    /// `S⁻¹ rhs`, shifted.
    fn solve_border(&self, rhs: Array2<f64>) -> Result<Array1<f64>, String> {
        match &self.border {
            Border::Held(factor) => {
                let root = self.hessian.metric.beta.mapv(f64::sqrt);
                let rhs = rhs.into_iter().collect::<Array1<f64>>();
                Ok(factor.solvevec(&(&rhs / &root)) / &root)
            }
            Border::Products(whitener) => {
                let start = fast_ab(&whitener.inverse, &rhs);
                if start.iter().all(|&value| value == 0.0) {
                    return Ok(start.into_iter().collect());
                }
                let at = self.hessian.at;
                let times = |vector: &Array2<f64>| whitener.times(at, &self.inverses, true, vector);
                let space = Krylov::grow(&start, times, |space| {
                    space.solves(space.values.len() as f64 * f64::EPSILON)
                })?;
                Ok(fast_atb(&whitener.inverse, &space.solution()).into_iter().collect())
            }
        }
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
            // `(A + σM)⁻¹ [A (A + σM)⁻¹]²` is `A⁻¹` where `A` curves, and nothing where it does not.
            // There rounding leaves a curvature `a`, of which this makes `a²/σ³`. With one factor
            // less it would be `a/σ²`, and that is not small.
            let mut step = self.shifted_solve(&left)?;
            for _ in 0..2 {
                step = self.shifted_solve(&hessian.apply(&step))?;
            }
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
