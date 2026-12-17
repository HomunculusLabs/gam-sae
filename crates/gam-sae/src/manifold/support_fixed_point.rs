//! The inner solve of a support-sparse term: coordinates, decoders and supports at fixed
//! smoothing strengths and prior precisions.
//!
//! One round solves for the decoders given the coordinates, for the coordinates given the
//! decoders, and then takes one Newton step on both together with the exact Hessian. The first
//! two are cheap but cannot move along a direction that couples the two, so on their own they
//! crawl. The step is damped only by curvature its last model turned out to lack. At a minimum
//! the rows may exchange atoms, and the solve goes on if one does.
//!
//! Where the data far outweigh priors and penalties, the fit walks along the floor of a valley
//! that hardly curves against its walls. Turning a closed curve is one such walk. It changes only
//! the priors on its angles, so the best turn is known. The others bend, and a straight step ends
//! on a wall. The solve then first falls back to the floor, or it would take the wall for a reason
//! to go slowly.

use super::exact_arrow::{ExactHessian, FallingDirection, is_held, least_shift};
use super::linearized::Modes;
use super::*;
use ndarray::s;

#[derive(Debug, Clone, PartialEq)]
pub struct SaeSupportFixedPointReport {
    /// Rounds.
    pub iterations: usize,
    pub objective: f64,
    pub newton_displacement: SaeSupportNewtonDisplacement,
}

/// The last step `Δ` a solve looked at, which moves its state to `θ − Δ`. It is the exact Newton
/// step `A⁻¹g` wherever the objective follows its quadratic model that far, and otherwise the
/// longest damped step the model still describes.
#[derive(Debug, Clone, PartialEq)]
pub struct SaeSupportNewtonDisplacement {
    /// `gᵀΔ`. The model promises half of it as a decrease.
    pub decrement_sq: f64,
    /// Row by row, each in the order of its support.
    pub coordinates: Array1<f64>,
    /// In the order of `beta_layout`: `offset(atom) + basis · P + channel`.
    pub decoder: Array1<f64>,
}

impl SaeSupportNewtonDisplacement {
    pub fn max_abs(&self) -> f64 {
        self.coordinates
            .iter()
            .chain(&self.decoder)
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    }
}

/// What one inner solve is given.
#[derive(Clone, Copy)]
pub(super) struct Problem<'a> {
    pub(super) target: ArrayView2<'a, f64>,
    pub(super) lambda_smooth: &'a [f64],
    pub(super) ard_precisions: &'a [Vec<f64>],
    pub(super) tolerance: f64,
}

/// The continuous state of a term.
struct State {
    coordinates: Vec<f64>,
    decoders: Vec<Array2<f64>>,
}

/// What one round learned for the next.
struct Damping {
    /// The curvature the last model lacked.
    lacking: f64,
    /// The last shift that made a Hessian curve up which did not by itself.
    enough: f64,
    /// The decrease that the last step promised.
    promised: f64,
    /// The longest coordinate or decoder move of the last step whose decrease was too small to
    /// measure.
    unmeasured: f64,
}

impl SaeSupportSparseTerm {
    /// Minimize the penalized objective from the current state. The solve ends with a Newton
    /// step within `tolerance` of the iterate's scale, which is still taken, or when no step
    /// promises a decrease the objective can show. So the report's step bounds what is left.
    ///
    /// The loop ends: every round lowers the objective by more than its rounding, or halves the
    /// last step. Along directions that rounding cannot tell from symmetries, what is left may be
    /// worth `tolerance` of the objective.
    pub fn solve_fixed_point(
        &mut self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
        tolerance: f64,
    ) -> Result<SaeSupportFixedPointReport, String> {
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(format!(
                "SaeSupportSparseTerm::solve_fixed_point needs a finite positive tolerance; got \
                 {tolerance}"
            ));
        }
        let problem = Problem {
            target,
            lambda_smooth,
            ard_precisions,
            tolerance,
        };
        let mut damping = Damping {
            lacking: 0.0,
            enough: 0.0,
            promised: f64::INFINITY,
            unmeasured: f64::INFINITY,
        };
        let mut iterations = 0;
        loop {
            iterations += 1;
            self.solve_decoders(&problem)?;
            self.solve_coordinates(target, ard_precisions)?;
            let objective = self.objective(&problem)?;
            let objective = self.turn(&problem, objective)?;
            let Some(newton_displacement) = self.newton_round(&problem, objective, &mut damping)?
            else {
                continue;
            };
            let places = self.places(ard_precisions)?;
            let resolution = self.objective_descent_resolution(objective);
            if self.improve_supports(&places, &problem, resolution)? {
                damping.unmeasured = f64::INFINITY;
                continue;
            }
            log::debug!(
                "support inner solve: {iterations} rounds to objective {objective:.9e}, {:.3e} \
                 left to move",
                newton_displacement.max_abs(),
            );
            return Ok(SaeSupportFixedPointReport {
                iterations,
                objective: self.objective(&problem)?,
                newton_displacement,
            });
        }
    }

    /// Give every atom the decoder that is best where the coordinates are. Together the decoders
    /// solve one linear system, which has one row per basis function. They do not move along a
    /// direction that changes no fit and no penalty.
    fn solve_decoders(&mut self, problem: &Problem<'_>) -> Result<(), String> {
        let at = self.linearize(
            problem.target,
            problem.lambda_smooth,
            problem.ard_precisions,
        )?;
        let outputs = self.output_dim;
        let gradient = at.gradient().beta;
        let gradient = Array2::from_shape_fn((at.gram.nrows(), outputs), |(basis, output)| {
            gradient[basis * outputs + output]
        });
        let step = Modes::of(&at.gram, at.rows.len())?.solve(&gradient);
        for (atom, (basis, _)) in self.atoms.iter_mut().zip(&at.atoms) {
            let decoder = atom.decoder_coefficients() - &step.slice(s![basis.clone(), ..]);
            atom.set_decoder_coefficients(decoder)?;
        }
        Ok(())
    }

    /// Solve every row's coordinates on fixed decoders, and return what is then left of each
    /// row's own part of the objective.
    pub(super) fn solve_coordinates(
        &mut self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
    ) -> Result<Vec<f64>, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "the target is {:?}, the fit ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        self.validate_ard(ard_precisions)?;
        let bases = self.bases();
        let solved = (0..self.n_obs())
            .into_par_iter()
            .map_init(ActiveAtomScratch::default, |scratch, row| {
                self.solve_row(target.row(row), ard_precisions, &bases, row, scratch)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut objectives = Vec::with_capacity(solved.len());
        for (row, (coordinates, objective)) in solved.into_iter().enumerate() {
            if self.assignment.coords_row(row) != coordinates.as_slice() {
                self.assignment.set_row_coords(row, &coordinates)?;
            }
            objectives.push(objective);
        }
        Ok(objectives)
    }

    /// The coordinates that are best for one row near those it has, and its objective there.
    ///
    /// A step is halved until the objective falls by more than its rounding. The row rests when
    /// no step promises that. The objective is bounded below, so it does.
    fn solve_row(
        &self,
        target: ArrayView1<'_, f64>,
        ard_precisions: &[Vec<f64>],
        bases: &[Range<usize>],
        row: usize,
        scratch: &mut ActiveAtomScratch,
    ) -> Result<(Vec<f64>, f64), String> {
        let mut linear = |coordinates: &[f64]| {
            let place = 0..coordinates.len();
            self.linear_row(target, ard_precisions, bases, row, place, coordinates, scratch)
        };
        let mut coordinates = self.assignment.coords_row(row).to_vec();
        let mut at = linear(&coordinates)?;
        loop {
            let (step, promised) = at.step()?;
            let mut scale = 1.0;
            (coordinates, at) = loop {
                // Not a number promises nothing either.
                if !(scale * promised > at.rounding) {
                    return Ok((coordinates, at.objective));
                }
                let part = step.iter().map(|value| -scale * value).collect::<Vec<_>>();
                let mut moved = coordinates.clone();
                self.assignment.retract_row_coords(row, &mut moved, &part)?;
                let reached = linear(&moved)?;
                if at.objective - reached.objective > at.rounding {
                    break (moved, reached);
                }
                scale *= 0.5;
            };
        }
    }

    fn objective(&self, problem: &Problem<'_>) -> Result<f64, String> {
        self.penalized_objective(problem.target, problem.lambda_smooth, problem.ard_precisions)
    }

    /// Turn every periodic axis to where the priors on its angles want it, and return the
    /// objective there. A closed curve is the same from any starting angle, so its decoder follows
    /// and the data see nothing.
    fn turn(&mut self, problem: &Problem<'_>, objective: f64) -> Result<f64, String> {
        let mut promised = 0.0;
        let mut turns = Vec::with_capacity(self.k_atoms());
        for (atom, precisions) in problem.ard_precisions.iter().enumerate() {
            let axes = self.atom_ard_axis_periods(atom).iter().zip(precisions).enumerate();
            let axes = axes.map(|(axis, (period, &precision))| match period {
                Some(period) if precision > 0.0 => {
                    let rate = std::f64::consts::TAU / period;
                    let (mut sin, mut cos) = (0.0_f64, 0.0_f64);
                    for &(row, slot) in &self.atom_rows[atom] {
                        let angle = rate * self.assignment.coords_for_slot(row, slot)[axis];
                        sin += angle.sin();
                        cos += angle.cos();
                    }
                    promised += precision / (rate * rate) * (sin.hypot(cos) - cos);
                    sin.atan2(cos) / rate
                }
                _ => 0.0,
            });
            turns.push(axes.collect::<Vec<_>>());
        }
        let resolution = self.objective_descent_resolution(objective);
        if !(promised > resolution) {
            return Ok(objective);
        }
        let state = self.state();
        let step = SaeArrowVector {
            t: (0..self.n_obs())
                .flat_map(|row| self.assignment.support_indices(row))
                .flat_map(|&atom| turns[atom as usize].iter().copied())
                .collect(),
            beta: Array1::zeros(state.decoders.iter().map(|decoder| decoder.len()).sum::<usize>()),
        };
        let reached = self.try_step(problem, &state, &step, objective, promised, false);
        if objective - reached > resolution {
            return Ok(reached);
        }
        self.move_from(&state, &step, 0.0)?;
        Ok(objective)
    }

    /// Take one step on coordinates and decoders together, and return it if it was the last. A
    /// last step that is longer than the tolerance is not taken: no decrease shows along it.
    fn newton_round(
        &mut self,
        problem: &Problem<'_>,
        objective: f64,
        damping: &mut Damping,
    ) -> Result<Option<SaeSupportNewtonDisplacement>, String> {
        let resolution = self.objective_descent_resolution(objective);
        let at = self.linearize(
            problem.target,
            problem.lambda_smooth,
            problem.ard_precisions,
        )?;
        let gradient = at.gradient();
        let hessian = ExactHessian::new(&at, is_held(gradient.beta.len()))?;
        let state = self.state();

        let finest = hessian.finest_shift();
        let mut wanted = damping.lacking.max(finest);
        let mut growth = 2.0;
        let mut undamped = false;
        loop {
            undamped |= wanted == finest;
            let (shift, factor) = hessian.damp(wanted, 0.5 * damping.enough)?;
            if shift > wanted {
                damping.enough = shift;
            } else if wanted == finest {
                damping.enough = 0.0;
            }
            let step = factor.shifted_solve(&gradient)?;
            let (slope, bend) =
                (sae_inner(&gradient, &step), sae_inner(&step, &hessian.apply(&step)));
            let promised = slope - 0.5 * bend;
            if !promised.is_finite() {
                return Err("the Newton step of the support term is not finite".to_string());
            }
            // Without damping a step takes the slope along it away, unless it lies along directions
            // that rounding cannot tell from symmetries. The fit may have no best place there.
            let blind = shift == finest && bend < 0.5 * slope;
            let enough = if blind { problem.tolerance * objective.abs() } else { 0.0 };
            if promised > resolution.max(enough) {
                // Every Newton step that converges promises less than a quarter of the last.
                let creeps = promised > 0.25 * damping.promised;
                let reached = self.try_step(problem, &state, &step, objective, promised, creeps);
                log::debug!(
                    "support Newton step: shift {shift:.2e}, length {:.3e}, promised \
                     {promised:.3e}, reached {reached:.9e} from {objective:.9e}",
                    largest(&step),
                );
                let fell = objective - reached;
                let lacking = 2.0 * (promised - fell - resolution) / hessian.metric_square(&step);
                if fell > resolution {
                    *damping = Damping {
                        lacking,
                        promised,
                        unmeasured: f64::INFINITY,
                        ..*damping
                    };
                    return Ok(None);
                }
                wanted = (growth * shift).max(if lacking.is_finite() { lacking } else { 0.0 });
                growth *= 2.0;
            } else if undamped {
                break;
            } else {
                // The damping may hide a decrease along a direction that barely curves.
                wanted = finest;
                growth = 2.0;
            }
        }

        // No step promises a decrease the objective can show, unless along falling curvature.
        let (shift, factor) = hessian.damp(least_shift(), 0.0)?;
        let falls = shift > least_shift();
        let step = if falls {
            factor.shifted_solve(&gradient)?
        } else {
            factor.solve(&gradient)?
        };
        let length = largest(&step);
        let short = !falls && length <= problem.tolerance * self.parameter_iterate_scale();
        if !(falls || short) && length <= 0.5 * damping.unmeasured {
            // A Newton step still contracts.
            self.move_from(&state, &step, -1.0)?;
            if self.objective(problem)? - objective <= resolution {
                damping.unmeasured = length;
                return Ok(None);
            }
        }
        if falls
            && let Some(falling) = hessian.falling()?
            && self.leave_saddle(problem, &state, &falling, objective)?
        {
            damping.unmeasured = f64::INFINITY;
            return Ok(None);
        }
        // The objective cannot tell a short step, but the evidence's log determinant moves with it
        // to first order. An exact Newton step leaves only its square.
        self.move_from(&state, &step, if short { -1.0 } else { 0.0 })?;
        Ok(Some(SaeSupportNewtonDisplacement {
            decrement_sq: sae_inner(&gradient, &step),
            coordinates: step.t,
            decoder: step.beta,
        }))
    }

    /// The objective after `state − step`, which the step's model puts `promised` below
    /// `objective`. Infinite where the step leaves nothing that can be evaluated.
    ///
    /// A fit that moves along a valley needs decoders that follow the coordinates' new places, not
    /// their tangent. In a curved valley the step ends on a wall, whose height would stand for a
    /// curvature that the valley does not have, and damp every later step. So a step that `creeps`
    /// or falls short of most of its promise falls back into the valley, while that makes up for
    /// most of what is missing.
    fn try_step(
        &mut self,
        problem: &Problem<'_>,
        state: &State,
        step: &SaeArrowVector,
        objective: f64,
        promised: f64,
        creeps: bool,
    ) -> f64 {
        let resolution = self.objective_descent_resolution(objective);
        let mut follow = || {
            self.move_from(state, step, -1.0)?;
            self.solve_decoders(problem)?;
            let mut reached = self.objective(problem)?;
            let missing = |reached: f64| reached - (objective - promised);
            let mut returns = creeps || missing(reached) > 0.5 * promised;
            while returns {
                let before = self.state();
                self.fall_back(problem)?;
                let next = self.objective(problem)?;
                let gained = reached - next;
                if !(gained > resolution) {
                    self.move_from(&before, step, 0.0)?;
                    break;
                }
                reached = next;
                returns = missing(reached) > 0.5 * promised && gained >= 0.5 * missing(reached);
            }
            Ok::<_, String>(reached)
        };
        follow().unwrap_or_else(|error| {
            log::debug!("support Newton step: {error}");
            f64::INFINITY
        })
    }

    /// One Gauss–Newton step on coordinates and decoders together. It leads down the walls of a
    /// valley, where the curvature that comes with the residual would mislead a Newton step.
    fn fall_back(&mut self, problem: &Problem<'_>) -> Result<(), String> {
        let mut at = self.linearize(
            problem.target,
            problem.lambda_smooth,
            problem.ard_precisions,
        )?;
        let gradient = at.gradient();
        at.flatten();
        let hessian = ExactHessian::new(&at, is_held(gradient.beta.len()))?;
        let (_, factor) = hessian.damp(least_shift(), 0.0)?;
        let step = factor.shifted_solve(&gradient)?;
        self.move_from(&self.state(), &step, -1.0)?;
        self.solve_decoders(problem)
    }

    /// Move along a direction of falling curvature. Its sign means nothing, so both are tried,
    /// from one unit of the metric down to where the curvature can no longer show.
    fn leave_saddle(
        &mut self,
        problem: &Problem<'_>,
        state: &State,
        falling: &FallingDirection,
        objective: f64,
    ) -> Result<bool, String> {
        let resolution = self.objective_descent_resolution(objective);
        let mut radius = 1.0_f64;
        while 0.5 * falling.curvature.abs() * radius * radius > resolution {
            let mut best = (objective - resolution, 0.0);
            for signed in [-radius, radius] {
                self.move_from(state, &falling.direction, signed)?;
                let reached = self.objective(problem)?;
                if reached < best.0 {
                    best = (reached, signed);
                }
            }
            if best.1 != 0.0 {
                log::debug!(
                    "support saddle: curvature {:.3e}, moved {:.3e} to {:.9e} from \
                     {objective:.9e}",
                    falling.curvature,
                    best.1,
                    best.0,
                );
                self.move_from(state, &falling.direction, best.1)?;
                return Ok(true);
            }
            radius *= 0.5;
        }
        Ok(false)
    }

    fn state(&self) -> State {
        State {
            coordinates: (0..self.n_obs())
                .flat_map(|row| self.assignment.coords_row(row).iter().copied())
                .collect(),
            decoders: self
                .atoms
                .iter()
                .map(|atom| atom.decoder_coefficients().clone())
                .collect(),
        }
    }

    /// Install `state + scale·direction`, the coordinates along their manifolds.
    fn move_from(
        &mut self,
        state: &State,
        direction: &SaeArrowVector,
        scale: f64,
    ) -> Result<(), String> {
        let mut start = 0;
        for row in 0..self.n_obs() {
            let end = start + self.assignment.coords_row(row).len();
            let mut own = state.coordinates[start..end].to_vec();
            if scale != 0.0 {
                let step = direction.t.slice(s![start..end]).mapv(|value| scale * value);
                self.assignment
                    .retract_row_coords(row, &mut own, &step.to_vec())?;
            }
            self.assignment.set_row_coords(row, &own)?;
            start = end;
        }
        let mut start = 0;
        for (atom, decoder) in self.atoms.iter_mut().zip(&state.decoders) {
            let end = start + decoder.len();
            let step = direction.beta.slice(s![start..end]);
            let step = step
                .to_shape(decoder.dim())
                .map_err(|error| format!("a decoder step has the wrong shape: {error}"))?;
            atom.set_decoder_coefficients(decoder + &(&step * scale))?;
            start = end;
        }
        Ok(())
    }

    /// The largest coordinate or decoder coefficient, plus one.
    pub(super) fn parameter_iterate_scale(&self) -> f64 {
        let decoders = self
            .atoms
            .iter()
            .flat_map(|atom| atom.decoder_coefficients().iter());
        1.0 + (0..self.n_obs())
            .flat_map(|row| self.assignment.coords_row(row))
            .chain(decoders)
            .fold(0.0_f64, |largest, value| largest.max(value.abs()))
    }
}

fn largest(step: &SaeArrowVector) -> f64 {
    step.t
        .iter()
        .chain(&step.beta)
        .fold(0.0_f64, |largest, value| largest.max(value.abs()))
}

#[cfg(test)]
mod test_support {
    use super::*;

    impl SaeSupportNewtonDisplacement {
        /// Every parameter is within `tolerance` of the iterate scale of where it belongs.
        pub(crate) fn certifies(&self, parameter_scale: f64, tolerance: f64) -> bool {
            self.max_abs() <= tolerance * parameter_scale
        }
    }

    impl SaeSupportSparseTerm {
        /// What `read` finds in the exact Hessian at the installed state.
        pub(in crate::manifold::support_term) fn with_exact_hessian<R>(
            &self,
            target: ArrayView2<'_, f64>,
            lambda_smooth: &[f64],
            ard_precisions: &[Vec<f64>],
            held: bool,
            read: impl FnOnce(&ExactHessian<'_>) -> R,
        ) -> R {
            let at = self
                .linearize(target, lambda_smooth, ard_precisions)
                .expect("linearized fit");
            read(&ExactHessian::new(&at, held).expect("exact Hessian"))
        }

        /// The exact Newton step at the installed state, which must curve up.
        pub(crate) fn newton_displacement(
            &self,
            target: ArrayView2<'_, f64>,
            lambda_smooth: &[f64],
            ard_precisions: &[Vec<f64>],
        ) -> SaeSupportNewtonDisplacement {
            self.with_exact_hessian(target, lambda_smooth, ard_precisions, true, |hessian| {
                let gradient = hessian.at.gradient();
                let step = hessian
                    .factor(least_shift())
                    .expect("factor")
                    .expect("the state must curve up")
                    .solve(&gradient)
                    .expect("Newton step");
                SaeSupportNewtonDisplacement {
                    decrement_sq: sae_inner(&gradient, &step),
                    coordinates: step.t,
                    decoder: step.beta,
                }
            })
        }

        /// This term `scale` along `direction`.
        pub(crate) fn moved(&self, direction: &SaeArrowVector, scale: f64) -> Self {
            let mut moved = self.clone();
            moved
                .move_from(&self.state(), direction, scale)
                .expect("move");
            moved
        }

        /// The penalized objective `scale` along `direction` from where `self` is.
        pub(crate) fn objective_along(
            &self,
            target: ArrayView2<'_, f64>,
            lambda_smooth: &[f64],
            ard_precisions: &[Vec<f64>],
            direction: &SaeArrowVector,
            scale: f64,
        ) -> f64 {
            self.moved(direction, scale)
                .penalized_objective(target, lambda_smooth, ard_precisions)
                .expect("objective")
        }
    }
}
