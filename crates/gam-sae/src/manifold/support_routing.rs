//! Which atoms a row uses, given the decoders.
//!
//! The atoms of an overcomplete dictionary overlap, so the atoms that suit a row best one by one
//! are often copies of each other. A new row therefore picks them one after another, each for
//! what the earlier ones leave. Then single exchanges are tried: one atom is taken out, and the
//! best atom for what is unexplained without it takes its place.
//!
//! An atom is tried at the points where its own rows lie. They are on its manifold, where its
//! image is used, whatever its shape and units. A row that takes an atom starts from the best of
//! them, and its coordinates are solved before the exchange is judged.

use super::fixed_point::Problem;
use super::*;
use ndarray::{ArrayView1, Axis};

/// Points on the atoms to try for other rows.
pub(super) struct Places {
    /// Each atom's rows of `images`.
    atoms: Vec<Range<usize>>,
    coordinates: Vec<Vec<f64>>,
    images: Array2<f64>,
    /// `½|image|² + prior`: what a point adds to a row's objective before it explains anything.
    costs: Vec<f64>,
}

impl Places {
    /// The atom and place that lower a row's objective most, and by how much. `overlap` holds
    /// the inner products of all images with what the row leaves unexplained.
    fn best(
        &self,
        overlap: ArrayView1<'_, f64>,
        taken: impl Fn(usize) -> bool,
    ) -> Option<(usize, usize, f64)> {
        let mut best = None::<(usize, usize, f64)>;
        for (atom, places) in self.atoms.iter().enumerate() {
            if taken(atom) {
                continue;
            }
            for place in places.clone() {
                let gain = overlap[place] - self.costs[place];
                if best.is_none_or(|(_, _, most)| gain > most) {
                    best = Some((atom, place, gain));
                }
            }
        }
        best
    }

    /// `support_k` atoms for each row, picked one after another.
    fn pick(&self, target: ArrayView2<'_, f64>, support_k: usize) -> Vec<RowSupport> {
        target
            .axis_chunks_iter(Axis(0), RECONSTRUCT_ROW_CHUNK)
            .into_par_iter()
            .flat_map_iter(|rows| {
                let mut left = rows.to_owned();
                let mut supports: Vec<RowSupport> = vec![Default::default(); rows.nrows()];
                for _ in 0..support_k {
                    let overlap = left.dot(&self.images.t());
                    for (row, (atoms, coordinates)) in supports.iter_mut().enumerate() {
                        let best =
                            self.best(overlap.row(row), |atom| atoms.contains(&(atom as u32)));
                        if let Some((atom, place, _)) = best {
                            atoms.push(atom as u32);
                            coordinates.extend(&self.coordinates[place]);
                            left.row_mut(row)
                                .scaled_add(-1.0, &self.images.row(place));
                        }
                    }
                }
                supports
            })
            .collect()
    }
}

impl SaeSupportSparseTerm {
    /// These atoms with new rows, each on its best support and coordinates.
    ///
    /// `ard_precisions` and `noise_precision` are the fit's. The rows are solved in units of its
    /// noise, as the training rows were, so a row's answer does not depend on the others given
    /// with it.
    pub fn place_rows(
        &self,
        target: ArrayView2<'_, f64>,
        ard_precisions: &[Vec<f64>],
        noise_precision: f64,
        trust_radius: f64,
    ) -> Result<Self, String> {
        if target.ncols() != self.output_dim || target.nrows() == 0 {
            return Err(format!(
                "SaeSupportSparseTerm::place_rows needs rows of {} columns; got {:?}",
                self.output_dim,
                target.dim()
            ));
        }
        let unit = noise_precision.sqrt();
        let target = &target * unit;
        if !(unit > 0.0 && target.iter().all(|value| value.is_finite())) {
            return Err(
                "SaeSupportSparseTerm::place_rows needs finite rows and a positive noise precision"
                    .to_string(),
            );
        }
        let ard_precisions = ard_precisions
            .iter()
            .map(|axes| axes.iter().map(|alpha| alpha * noise_precision).collect())
            .collect::<Vec<Vec<f64>>>();
        let problem = Problem {
            target: target.view(),
            // No decoder is solved here.
            lambda_smooth: &[],
            ard_precisions: &ard_precisions,
            tolerance: self.fixed_point_tolerance(),
            trust_radius,
        };
        let mut fitted = self.clone();
        fitted.scale_decoders(unit);
        let places = fitted.places(&ard_precisions)?;
        let mut placed =
            fitted.with_supports(places.pick(problem.target, self.assignment.support_k()))?;
        placed.solve_coordinates(
            problem.target,
            problem.ard_precisions,
            problem.tolerance,
            problem.trust_radius,
        )?;
        placed.improve_supports(&places, &problem, 0.0)?;
        placed.scale_decoders(unit.recip());
        Ok(placed)
    }

    /// The points where this term's rows lie on its atoms.
    pub(super) fn places(&self, ard_precisions: &[Vec<f64>]) -> Result<Places, String> {
        self.validate_ard(ard_precisions)?;
        let count = self.atom_rows.iter().map(Vec::len).sum::<usize>();
        let mut places = Places {
            atoms: Vec::with_capacity(self.k_atoms()),
            coordinates: Vec::with_capacity(count),
            images: Array2::zeros((count, self.output_dim)),
            costs: Vec::with_capacity(count),
        };
        let mut scratch = ActiveAtomScratch::default();
        for (atom, uses) in self.atom_rows.iter().enumerate() {
            let start = places.costs.len();
            for &(row, slot) in uses {
                self.fill_active(row, slot, &mut scratch)?;
                let point = self.assignment.coords_for_slot(row, slot);
                let image = &scratch.decoded;
                places.images.row_mut(places.costs.len()).assign(image);
                places
                    .costs
                    .push(0.5 * image.dot(image) + self.point_prior(atom, point, ard_precisions));
                places.coordinates.push(point.to_vec());
            }
            places.atoms.push(start..places.costs.len());
        }
        Ok(places)
    }

    /// Exchange atoms on fixed decoders until no exchange lowers a row's own part of the
    /// objective by more than `resolution`, or by more than the tolerance on the row's scale.
    /// Returns whether a row changed.
    pub(super) fn improve_supports(
        &mut self,
        places: &Places,
        problem: &Problem<'_>,
        resolution: f64,
    ) -> Result<bool, String> {
        let mut rows = (0..self.n_obs()).collect::<Vec<_>>();
        let mut changed = false;
        loop {
            let (at, supports): (Vec<usize>, Vec<RowSupport>) =
                self.exchanges(places, problem, &rows)?.into_iter().unzip();
            if at.is_empty() {
                return Ok(changed);
            }
            let own = problem.target.select(Axis(0), &at);
            let mut offered = self.with_supports(supports)?;
            offered.solve_coordinates(
                own.view(),
                problem.ard_precisions,
                problem.tolerance,
                problem.trust_radius,
            )?;
            let new =
                offered.row_objectives(&offered.raw_residual(own.view())?, problem.ard_precisions);
            let kept =
                self.row_objectives(&self.raw_residual(problem.target)?, problem.ard_precisions);
            let mut supports = (0..self.n_obs())
                .map(|row| self.row_support(row))
                .collect::<Vec<_>>();
            rows.clear();
            for (offer, &row) in at.iter().enumerate() {
                let least = resolution.max(problem.tolerance * (1.0 + kept[row]));
                if kept[row] - new[offer] > least {
                    supports[row] = offered.row_support(offer);
                    rows.push(row);
                }
            }
            log::debug!("support exchange: {} of {} rows take it", rows.len(), at.len());
            if rows.is_empty() {
                return Ok(changed);
            }
            *self = self.with_supports(supports)?;
            changed = true;
        }
    }

    fn row_support(&self, row: usize) -> RowSupport {
        (
            self.assignment.support_indices(row).to_vec(),
            self.assignment.coords_row(row).to_vec(),
        )
    }

    /// For each of `rows` the best support that differs in one atom or its place, if a place
    /// promises that there is a better one.
    fn exchanges(
        &self,
        places: &Places,
        problem: &Problem<'_>,
        rows: &[usize],
    ) -> Result<Vec<(usize, RowSupport)>, String> {
        let offers = rows
            .par_chunks(RECONSTRUCT_ROW_CHUNK)
            .map(|rows| -> Result<Vec<(usize, RowSupport)>, String> {
                let shape = (rows.len(), self.output_dim);
                let mut scratch = ActiveAtomScratch::default();
                let mut residual = Array2::<f64>::zeros(shape);
                let mut images = vec![Array2::<f64>::zeros(shape); self.assignment.support_k()];
                for (local, &row) in rows.iter().enumerate() {
                    residual.row_mut(local).assign(&problem.target.row(row));
                    for slot in 0..self.assignment.support_indices(row).len() {
                        self.fill_active(row, slot, &mut scratch)?;
                        images[slot].row_mut(local).assign(&scratch.decoded);
                        residual.row_mut(local).scaled_add(-1.0, &scratch.decoded);
                    }
                }
                // For each row the largest promise so far, and its slot, new atom and place.
                let mut best = vec![(0.0_f64, None::<(usize, usize, usize)>); rows.len()];
                for (slot, images) in images.iter().enumerate() {
                    let left = &residual + images;
                    let overlap = left.dot(&places.images.t());
                    for (local, &row) in rows.iter().enumerate() {
                        let support = self.assignment.support_indices(row);
                        let Some(&own) = support.get(slot) else {
                            continue;
                        };
                        let image = images.row(local);
                        let point = self.assignment.coords_for_slot(row, slot);
                        let gain = left.row(local).dot(&image)
                            - 0.5 * image.dot(&image)
                            - self.point_prior(own as usize, point, problem.ard_precisions);
                        let other = places.best(overlap.row(local), |atom| {
                            atom != own as usize && support.contains(&(atom as u32))
                        });
                        if let Some((atom, place, other)) = other
                            && other - gain > best[local].0
                        {
                            best[local] = (other - gain, Some((slot, atom, place)));
                        }
                    }
                }
                let mut offers = Vec::new();
                for (&row, (_, best)) in rows.iter().zip(best) {
                    let Some((slot, atom, place)) = best else {
                        continue;
                    };
                    let mut atoms = self.assignment.support_indices(row).to_vec();
                    let coordinates = (0..atoms.len())
                        .flat_map(|at| {
                            if at == slot {
                                places.coordinates[place].as_slice()
                            } else {
                                self.assignment.coords_for_slot(row, at)
                            }
                        })
                        .copied()
                        .collect();
                    atoms[slot] = atom as u32;
                    offers.push((row, (atoms, coordinates)));
                }
                Ok(offers)
            })
            .collect::<Result<Vec<_>, String>>()?;
        Ok(offers.into_iter().flatten().collect())
    }
}
