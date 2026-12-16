//! The inner solve of a support-sparse term: coordinates, decoders and supports at fixed
//! smoothing strengths and prior precisions.
//!
//! One round sweeps the decoders and the coordinates once, each given the other, and then
//! takes one Newton step on both together with the exact Hessian. The sweeps are cheap but
//! cannot move along a direction that couples the two, so on their own they crawl. The step is
//! damped only by curvature its last model turned out to lack. At a minimum every row is
//! offered the support a router picks for it, and the solve goes on if that helps.

use super::exact_arrow::{ExactHessian, FallingDirection, least_shift};
use super::*;
use ndarray::s;

#[derive(Debug, Clone, PartialEq)]
pub struct SaeSupportFixedPointReport {
    /// Rounds.
    pub iterations: usize,
    pub objective: f64,
    pub newton_displacement: SaeSupportNewtonDisplacement,
}

/// The step `Δ` that is left at the returned state, which would move it to `θ − Δ`. It is the
/// exact Newton step `A⁻¹g` wherever the objective follows its quadratic model that far, and
/// otherwise the longest damped step the model still describes.
#[derive(Debug, Clone, PartialEq)]
pub struct SaeSupportNewtonDisplacement {
    /// `gᵀΔ`. The model promises half of it as a decrease.
    pub decrement_sq: f64,
    /// Row by row, in the order of `assemble_arrow_schur`'s `row_offsets`.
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
struct Problem<'a> {
    target: ArrayView2<'a, f64>,
    lambda_smooth: &'a [f64],
    ard_precisions: &'a [Vec<f64>],
    tolerance: f64,
    trust_radius: f64,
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
    /// The longest coordinate or decoder move of the last step whose decrease was too small to
    /// measure.
    unmeasured: f64,
}

impl SaeSupportSparseTerm {
    /// Minimize the penalized objective from the current state. A state is returned when the
    /// Newton step left there is within `tolerance` of the iterate's scale, or when no step
    /// promises a decrease the objective can show. The caller reads how much is left off the
    /// report.
    ///
    /// The loop ends: every round lowers the objective by more than its rounding, or halves the
    /// last step.
    pub fn solve_fixed_point(
        &mut self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
        tolerance: f64,
        trust_radius: f64,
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
            trust_radius,
        };
        let mut damping = Damping {
            lacking: 0.0,
            enough: 0.0,
            unmeasured: f64::INFINITY,
        };
        let mut iterations = 0;
        loop {
            iterations += 1;
            let mut fitted = self.reconstruct()?;
            self.decoder_sweep(target, lambda_smooth, &mut fitted)?;
            self.coordinate_sweep(target, ard_precisions, trust_radius, tolerance, None)?;
            self.profile_periodic_phase_origins(ard_precisions)?;
            self.profile_linear_affine_gauges(lambda_smooth, ard_precisions)?;
            self.profile_euclidean_patch_affine_gauges(lambda_smooth, ard_precisions)?;
            let objective = self.objective(&problem)?;
            let Some(newton_displacement) = self.newton_round(&problem, objective, &mut damping)?
            else {
                continue;
            };
            if self.improve_supports(&problem, objective)? {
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
                objective,
                newton_displacement,
            });
        }
    }

    fn objective(&self, problem: &Problem<'_>) -> Result<f64, String> {
        self.penalized_objective(problem.target, problem.lambda_smooth, problem.ard_precisions)
    }

    /// Take one step on coordinates and decoders together, or return the step that is left when
    /// none is worth taking. In that case the state is as it was found.
    fn newton_round(
        &mut self,
        problem: &Problem<'_>,
        objective: f64,
        damping: &mut Damping,
    ) -> Result<Option<SaeSupportNewtonDisplacement>, String> {
        let resolution = self.objective_descent_resolution(objective);
        let bound = problem.tolerance * self.parameter_iterate_scale();
        let system = self.assemble_arrow_schur(
            problem.target,
            problem.lambda_smooth,
            problem.ard_precisions,
        )?;
        let (offsets, _) = self.beta_layout()?;
        let rows =
            self.support_outer_differential_rows(problem.target, problem.ard_precisions, &offsets)?;
        let hessian = ExactHessian::new(self, &system, &rows)?;
        let gradient = hessian.gradient();
        let state = self.state();

        let mut wanted = damping.lacking.max(least_shift());
        let mut growth = 2.0;
        // Whether the Hessian itself has been tried, and whether it then failed to curve up.
        let (mut undamped, mut falls) = (false, false);
        let step = loop {
            let (shift, factor) = hessian.damp(wanted, 0.5 * damping.enough)?;
            if shift > wanted {
                damping.enough = shift;
            }
            if wanted == least_shift() {
                (undamped, falls) = (true, shift > wanted);
                if !falls {
                    damping.enough = 0.0;
                }
            }
            let exact = shift == least_shift();
            let step = if exact {
                factor.solve(&gradient)?
            } else {
                factor.shifted_solve(&gradient)
            };
            let length = largest(&step);
            let promised =
                sae_inner(&gradient, &step) - 0.5 * sae_inner(&step, &hessian.apply(&step));
            if !promised.is_finite() {
                return Err("the Newton step of the support term is not finite".to_string());
            }
            let shows = promised > resolution;
            // Near a minimum the decrease no longer shows, but a Newton step still contracts.
            let contracts = exact && length <= 0.5 * damping.unmeasured;
            if (shows || contracts) && !(exact && length <= bound) {
                let reached = self.try_step(problem, &state, &step);
                log::debug!(
                    "support Newton step: shift {shift:.2e}, length {length:.3e}, promised \
                     {promised:.3e}, reached {reached:.9e} from {objective:.9e}"
                );
                let lacking = 2.0 * (reached - objective + promised - resolution)
                    / hessian.metric_square(&step);
                if objective - reached > resolution {
                    damping.lacking = lacking;
                    damping.unmeasured = f64::INFINITY;
                    return Ok(None);
                }
                if contracts && reached - objective <= resolution {
                    damping.lacking = 0.0;
                    damping.unmeasured = length;
                    return Ok(None);
                }
                if shows {
                    wanted = (growth * shift).max(if lacking.is_finite() { lacking } else { 0.0 });
                    growth *= 2.0;
                    continue;
                }
            }
            if undamped {
                break step;
            }
            // The damping may hide a decrease along a direction that barely curves.
            wanted = least_shift();
            growth = 2.0;
        };

        // No step promises a decrease the objective can show, unless along falling curvature.
        if falls
            && let Some(falling) = hessian.falling()?
            && self.leave_saddle(problem, &state, &falling, objective)?
        {
            damping.unmeasured = f64::INFINITY;
            return Ok(None);
        }
        self.move_from(&state, &step, 0.0)?;
        Ok(Some(SaeSupportNewtonDisplacement {
            decrement_sq: sae_inner(&gradient, &step),
            coordinates: step.t,
            decoder: step.beta,
        }))
    }

    /// The objective at `state − step`, with the decoders swept once more: a fit that moves
    /// along a valley needs decoders that follow the coordinates' new places, not their tangent.
    /// Infinite where the step leaves nothing that can be evaluated.
    fn try_step(&mut self, problem: &Problem<'_>, state: &State, step: &SaeArrowVector) -> f64 {
        self.move_from(state, step, -1.0)
            .and_then(|()| self.reconstruct())
            .and_then(|mut fitted| {
                self.decoder_sweep(problem.target, problem.lambda_smooth, &mut fitted)
            })
            .and_then(|_| self.objective(problem))
            .unwrap_or_else(|error| {
                log::debug!("support Newton step: {error}");
                f64::INFINITY
            })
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

    /// Offer every row the support the router picks for it on these decoders, and keep the
    /// offers that lower the row's own part of the objective by more than its rounding.
    fn improve_supports(&mut self, problem: &Problem<'_>, objective: f64) -> Result<bool, String> {
        let AssignmentMode::TopK { k } = self.assignment.mode() else {
            return Ok(false);
        };
        let mut offered =
            self.reroute_fixed_decoder_ard(problem.target, k, 0, problem.ard_precisions)?;
        // The router places a row on a grid. A solve that stops early is still an offer.
        if let Err(error) = offered.solve_coordinates_near_unit_scale(
            problem.target,
            problem.ard_precisions,
            problem.tolerance,
            problem.trust_radius,
        ) {
            log::debug!("support offer: {error}");
        }
        let resolution = self.objective_descent_resolution(objective);
        let kept = self.row_objectives(&self.raw_residual(problem.target)?, problem.ard_precisions);
        let new =
            offered.row_objectives(&offered.raw_residual(problem.target)?, problem.ard_precisions);
        let better = kept
            .iter()
            .zip(&new)
            .map(|(kept, new)| kept - new > resolution)
            .collect::<Vec<_>>();
        let count = better.iter().filter(|&&better| better).count();
        log::debug!("support offer: {count} of {} rows take it", better.len());
        if count == 0 {
            return Ok(false);
        }
        let supports = better
            .iter()
            .enumerate()
            .map(|(row, &better)| {
                let from = if better { &offered.assignment } else { &self.assignment };
                (
                    from.support_indices(row).to_vec(),
                    from.gate_params(row).to_vec(),
                    from.coords_row(row).to_vec(),
                )
            })
            .collect();
        *self = self.with_supports(k, supports)?;
        Ok(true)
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
        self.install_coordinates(&state.coordinates)?;
        if scale != 0.0 {
            self.retract_coordinates(&direction.t.mapv(|value| scale * value).to_vec())?;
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
            read: impl FnOnce(&ExactHessian<'_>) -> R,
        ) -> R {
            let system = self
                .assemble_arrow_schur(target, lambda_smooth, ard_precisions)
                .expect("arrow system");
            let (offsets, _) = self.beta_layout().expect("beta layout");
            let rows = self
                .support_outer_differential_rows(target, ard_precisions, &offsets)
                .expect("differential rows");
            read(&ExactHessian::new(self, &system, &rows).expect("exact Hessian"))
        }

        /// The exact Newton step at the installed state, which must curve up.
        pub(crate) fn newton_displacement(
            &self,
            target: ArrayView2<'_, f64>,
            lambda_smooth: &[f64],
            ard_precisions: &[Vec<f64>],
        ) -> SaeSupportNewtonDisplacement {
            self.with_exact_hessian(target, lambda_smooth, ard_precisions, |hessian| {
                let gradient = hessian.gradient();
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

        /// The penalized objective `scale` along `direction` from where `self` is.
        pub(crate) fn objective_along(
            &self,
            target: ArrayView2<'_, f64>,
            lambda_smooth: &[f64],
            ard_precisions: &[Vec<f64>],
            direction: &SaeArrowVector,
            scale: f64,
        ) -> f64 {
            let mut moved = self.clone();
            moved
                .move_from(&self.state(), direction, scale)
                .expect("move");
            moved
                .penalized_objective(target, lambda_smooth, ard_precisions)
                .expect("objective")
        }
    }
}
