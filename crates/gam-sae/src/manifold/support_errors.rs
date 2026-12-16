//! How well a fit knows where each row lies on its atoms.
//!
//! At the fitted strengths `H⁻¹` is the covariance of the coordinates and the decoders, in units
//! of the noise. With `F = T⁻¹C`, two rows' coordinates have
//!
//! ```text
//! cov(tᵢ, tⱼ) = δᵢⱼ Tᵢ⁻¹ + Fᵢ S⁻¹ Fⱼᵀ
//! ```
//!
//! Where zero lies on a circle or a line is a choice that only the prior makes, and the variance
//! of each coordinate contains that of this choice. It says nothing about the rows. So the error
//! stated here is that of `tᵢ − t̄`, with `t̄` the mean over the atom's rows.

use super::evidence::{held_inverse, invert};
use super::exact_arrow::is_held;
use super::linearized::{LinearRow, Linearized, Modes};
use super::*;

/// A row of `F` where it is not zero: places among the decoders, and values.
fn follows(at: &Linearized, row: &LinearRow, solved: ArrayView1<'_, f64>) -> Vec<(usize, f64)> {
    let mut out = Vec::new();
    for slot in &row.slots {
        let start = slot.decoder(at.outputs).start;
        for (basis, &phi) in slot.phi.iter().enumerate() {
            let entries = solved.iter().enumerate();
            out.extend(entries.map(|(p, &value)| (start + basis * at.outputs + p, phi * value)));
        }
    }
    out
}

impl SaeSupportSparseTerm {
    /// The standard error of each row's coordinates relative to the mean over the rows of the
    /// same atom, for the strengths and the noise precision of the fit, and for the atoms that
    /// the rows use. They are in the order of [`SaeAssignmentState::coords_row`].
    ///
    /// There is none for a sphere, whose shared turn is no shift of its coordinates, for an atom
    /// with a single row, and where the decoders are too many for their curvature to be held.
    pub fn coordinate_errors(
        &self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
        noise_precision: f64,
    ) -> Result<Vec<Vec<Option<f64>>>, String> {
        let mut errors = (0..self.n_obs())
            .map(|row| vec![None; self.assignment.coords_row(row).len()])
            .collect::<Vec<_>>();
        let at = self.linearize(target, lambda_smooth, ard_precisions)?;
        if !is_held(at.outputs * at.gram.nrows()) {
            return Ok(errors);
        }
        let inverses = at
            .rows
            .par_iter()
            .map(|row| Ok(invert(row.majorizer.clone())?.0))
            .collect::<Result<Vec<_>, String>>()?;
        let idle = Modes::of(&at.gram, at.rows.len())?.zero_directions();
        let (covariance, _) = held_inverse(&at, &inverses, &idle)?;
        for (atom, (_, uses)) in at.atoms.iter().enumerate() {
            if uses.len() < 2 || !self.assignment.atom_retraction_adds_the_step(atom) {
                continue;
            }
            let share = (uses.len() as f64).recip();
            for axis in 0..self.assignment.atom_coord_dim(atom) {
                // Each use's coordinate, its own part of the variance, and its row of `F`.
                let parts = uses
                    .iter()
                    .map(|&(row, slot)| {
                        let own = at.rows[row].slots[slot].axes.start + axis;
                        let inverse = inverses[row].row(own);
                        let solved = inverse.dot(&at.rows[row].jacobian);
                        (row, own, inverse[own], follows(&at, &at.rows[row], solved.view()))
                    })
                    .collect::<Vec<_>>();
                let mut mean = Array1::<f64>::zeros(covariance.nrows());
                for (_, _, _, follow) in &parts {
                    for &(place, value) in follow {
                        mean[place] += share * value;
                    }
                }
                let moved = covariance.dot(&mean);
                let own = parts.iter().map(|part| part.2).sum::<f64>();
                let shared = share * share * own + mean.dot(&moved);
                let found = parts
                    .par_iter()
                    .map(|(row, place, own, follow)| {
                        let along = follow.iter().map(|&(at, value)| value * moved[at]);
                        let with_mean = share * own + along.sum::<f64>();
                        let pairs = follow.iter().map(|&(a, first)| {
                            let line = covariance.row(a);
                            first * follow.iter().map(|&(b, second)| second * line[b]).sum::<f64>()
                        });
                        let variance = own + pairs.sum::<f64>() - 2.0 * with_mean + shared;
                        (*row, *place, (variance.max(0.0) / noise_precision).sqrt())
                    })
                    .collect::<Vec<_>>();
                for (row, place, error) in found {
                    errors[row][place] = Some(error);
                }
            }
        }
        Ok(errors)
    }
}
