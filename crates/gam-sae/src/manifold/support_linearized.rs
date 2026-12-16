//! A support-sparse fit to second order around one state.
//!
//! With `J` the derivative of a row's fit by its coordinates and `φ` the values of its basis
//! functions, the derivative by the decoders is `φ ⊗ I`. So the penalized objective curves by
//!
//! ```text
//! A = [ T  C ; Cᵀ  D ],     D = G ⊗ I,     G = Σ φφᵀ + λS
//! ```
//!
//! where `T` has one small block per row and `C = J(φ ⊗ I)ᵀ` but for a term with the residual.
//! The Gauss–Newton Hessian `H` leaves out every term with the residual, and the curvature of a
//! prior where that is negative.

use super::*;
use gam_linalg::roundoff::accumulation_growth;
use ndarray::linalg::general_mat_mul;
use ndarray::{ArrayViewMut2, Axis, s};

/// One atom that a row uses.
pub(super) struct LinearSlot {
    pub(super) atom: usize,
    /// Its coordinates among those of the row.
    pub(super) axes: Range<usize>,
    /// Its basis functions among those of all atoms.
    pub(super) basis: Range<usize>,
    /// Their values, their derivatives by the coordinates, and the second derivatives.
    pub(super) phi: Array1<f64>,
    pub(super) jet: Array2<f64>,
    pub(super) second_jet: Array3<f64>,
}

pub(super) struct LinearRow {
    /// The row's coordinates among those of all rows.
    pub(super) place: Range<usize>,
    pub(super) slots: Vec<LinearSlot>,
    /// `J`, coordinate by output.
    pub(super) jacobian: Array2<f64>,
    pub(super) residual: Array1<f64>,
    /// `½|residual|²` and the coordinates' priors, and how far rounding can move that.
    pub(super) objective: f64,
    pub(super) rounding: f64,
    /// The coordinates' priors, and their gradient on the coordinates' manifolds.
    pub(super) priors: Vec<ArdAxisPrior>,
    pub(super) prior_gradient: Array1<f64>,
    /// The row's block of `H`: `JJᵀ` and what the priors curve up.
    pub(super) majorizer: Array2<f64>,
    /// The derivative of its diagonal's prior part, each entry by its own coordinate.
    pub(super) prior_majorizer_derivative: Array1<f64>,
    /// The row's block of `A`.
    pub(super) exact: Array2<f64>,
}

pub(crate) struct Linearized {
    pub(super) outputs: usize,
    pub(super) rows: Vec<LinearRow>,
    /// For each atom, its basis functions among those of all atoms, and the rows and slots that
    /// use it.
    pub(super) atoms: Vec<(Range<usize>, Vec<(usize, usize)>)>,
    /// `G`.
    pub(super) gram: Array2<f64>,
    /// The gradient `λSB` of the decoders' penalties.
    pub(super) roughness: Array1<f64>,
}

/// A symmetric matrix that curves down nowhere, with its rows and columns divided by the root of
/// its diagonal, as eigenvalues and eigenvectors. The division keeps a strong penalty on some
/// coefficients from hiding what the data say about the others.
pub(super) struct Modes {
    root: Array1<f64>,
    /// Zero where the matrix is zero to rounding.
    values: Array1<f64>,
    vectors: Array2<f64>,
}

impl Modes {
    /// `terms` is the number of terms that each entry of `matrix` is the sum of.
    pub(super) fn of(matrix: &Array2<f64>, terms: usize) -> Result<Self, String> {
        let root = matrix
            .diag()
            .mapv(|value| if value > 0.0 { value.sqrt() } else { 1.0 });
        let mut scaled = matrix.clone();
        for ((row, column), value) in scaled.indexed_iter_mut() {
            *value /= root[row] * root[column];
        }
        if scaled.iter().any(|value| !value.is_finite()) {
            return Err("a curvature of the fit is not finite".to_string());
        }
        let (mut values, vectors) = scaled
            .eigh(Side::Lower)
            .map_err(|error| format!("a curvature of the fit: {error}"))?;
        let largest = values.iter().fold(0.0_f64, |largest, &value| largest.max(value));
        let zero = (terms + values.len()) as f64 * f64::EPSILON * largest;
        values.mapv_inplace(|value| if value > zero { value } else { 0.0 });
        Ok(Self {
            root,
            values,
            vectors,
        })
    }

    pub(super) fn all_curve_up(&self) -> bool {
        self.values.iter().all(|&value| value > 0.0)
    }

    /// The solution for each column of `rhs`. It has no part along a zero direction.
    pub(super) fn solve(&self, rhs: &Array2<f64>) -> Array2<f64> {
        let root = self.root.view().insert_axis(Axis(1));
        let mut parts = self.vectors.t().dot(&(rhs / &root));
        for (mut part, &value) in parts.outer_iter_mut().zip(&self.values) {
            part *= if value > 0.0 { value.recip() } else { 0.0 };
        }
        self.vectors.dot(&parts) / &root
    }

    /// An orthonormal basis of the directions in which the matrix is zero.
    pub(super) fn zero_directions(&self) -> Vec<Array1<f64>> {
        let mut basis = Vec::<Array1<f64>>::new();
        for (vector, &value) in self.vectors.columns().into_iter().zip(&self.values) {
            if value > 0.0 {
                continue;
            }
            let mut direction = &vector / &self.root;
            // The second pass removes what rounding left of the first.
            for _ in 0..2 {
                for other in &basis {
                    let along = other.dot(&direction);
                    direction.scaled_add(-along, other);
                }
                let length = direction.dot(&direction).sqrt();
                direction /= length;
            }
            basis.push(direction);
        }
        basis
    }
}

/// The rows of `matrix` that belong to each atom, when a basis function has `outputs` of them.
fn strips<'a>(
    matrix: &'a mut Array2<f64>,
    atoms: &[(Range<usize>, Vec<(usize, usize)>)],
    outputs: usize,
) -> Vec<ArrayViewMut2<'a, f64>> {
    let mut strips = Vec::with_capacity(atoms.len());
    let mut rest = matrix.view_mut();
    for (basis, _) in atoms {
        let (strip, below) = rest.split_at(Axis(0), outputs * basis.len());
        strips.push(strip);
        rest = below;
    }
    strips
}

impl LinearSlot {
    /// The atom's decoder among all decoders.
    pub(super) fn decoder(&self, outputs: usize) -> Range<usize> {
        outputs * self.basis.start..outputs * self.basis.end
    }
}

impl LinearRow {
    /// The step, to be subtracted, down to where a model of the row's objective on fixed
    /// decoders is least, and the decrease that the model promises. The model curves as the
    /// objective does if that is up in every direction, and by the majorizer otherwise.
    pub(super) fn step(&self) -> Result<(Array1<f64>, f64), String> {
        let gradient = &self.prior_gradient - &self.jacobian.dot(&self.residual);
        let mut modes = Modes::of(&self.exact, self.residual.len())?;
        if !modes.all_curve_up() {
            modes = Modes::of(&self.majorizer, self.residual.len())?;
        }
        let step = modes
            .solve(&gradient.clone().insert_axis(Axis(1)))
            .remove_axis(Axis(1));
        let promised = 0.5 * gradient.dot(&step);
        Ok((step, promised))
    }

    /// The slot's columns of `C` in `H`: `φ_m·J_p` for basis function `m` and output `p`.
    pub(super) fn flat_coupling(&self, slot: &LinearSlot) -> Array2<f64> {
        let outputs = self.residual.len();
        let mut out = Array2::<f64>::zeros((self.jacobian.nrows(), slot.phi.len() * outputs));
        for (mut part, &phi) in out.axis_chunks_iter_mut(Axis(1), outputs).zip(&slot.phi) {
            part.scaled_add(phi, &self.jacobian);
        }
        out
    }
}

impl Linearized {
    /// The derivative of the fit, transposed, times one vector of outputs for each row.
    pub(crate) fn pull<'v>(
        &self,
        outputs: impl Fn(usize) -> ArrayView1<'v, f64>,
    ) -> SaeArrowVector {
        let mut t = Vec::new();
        let mut beta = Array1::<f64>::zeros(self.roughness.len());
        for (index, row) in self.rows.iter().enumerate() {
            let own = outputs(index);
            t.extend(row.jacobian.dot(&own));
            for slot in &row.slots {
                let mut decoder = beta.slice_mut(s![slot.decoder(self.outputs)]);
                let parts = decoder.exact_chunks_mut(self.outputs);
                for (mut part, &phi) in parts.into_iter().zip(&slot.phi) {
                    part.scaled_add(phi, &own);
                }
            }
        }
        SaeArrowVector { t: t.into(), beta }
    }

    /// The gradient of the penalized objective.
    pub(super) fn gradient(&self) -> SaeArrowVector {
        let mut gradient = self.pull(|row| self.rows[row].residual.view());
        for row in &self.rows {
            gradient
                .t
                .slice_mut(s![row.place.clone()])
                .zip_mut_with(&row.prior_gradient, |value, prior| *value = prior - *value);
        }
        gradient.beta = &self.roughness - &gradient.beta;
        gradient
    }

    /// Leave the residual out, so that `A` becomes `H`.
    pub(super) fn flatten(&mut self) {
        for row in &mut self.rows {
            row.residual.fill(0.0);
            row.exact.assign(&row.majorizer);
        }
    }

    /// Decoders as a matrix, basis function by output.
    pub(super) fn folded<'v>(&self, decoders: &'v Array1<f64>) -> ArrayView2<'v, f64> {
        decoders
            .view()
            .into_shape_with_order((self.gram.nrows(), self.outputs))
            .expect("decoders have a coefficient for each basis function and output")
    }

    /// `C v` for each row. The terms of `C` that hold the residual are in it if `exact`, as in
    /// `A`: for basis function `m` and output `p` of a slot, `C` is `φ_m·J_p − ∂φ_m·r_p`, the last
    /// term on the slot's own coordinates.
    pub(super) fn coupled(&self, decoders: ArrayView2<'_, f64>, exact: bool) -> Vec<Array1<f64>> {
        let of_row = |row: &LinearRow| {
            let mut fit = Array1::<f64>::zeros(self.outputs);
            let mut out = Array1::<f64>::zeros(row.jacobian.nrows());
            for slot in &row.slots {
                let own = decoders.slice(s![slot.basis.clone(), ..]);
                for (basis, part) in own.outer_iter().enumerate() {
                    fit.scaled_add(slot.phi[basis], &part);
                    if exact {
                        let pull = part.dot(&row.residual);
                        out.slice_mut(s![slot.axes.clone()])
                            .scaled_add(-pull, &slot.jet.row(basis));
                    }
                }
            }
            out + row.jacobian.dot(&fit)
        };
        self.rows.par_iter().map(of_row).collect()
    }

    /// `Cᵀ v` for one vector on the coordinates of each row.
    pub(super) fn coupled_transpose(&self, moves: &[Array1<f64>], exact: bool) -> Array2<f64> {
        let fits = self
            .rows
            .par_iter()
            .zip(moves)
            .map(|(row, own)| row.jacobian.t().dot(own))
            .collect::<Vec<_>>();
        let mut out = Array2::<f64>::zeros((self.gram.nrows(), self.outputs));
        strips(&mut out, &self.atoms, 1)
            .into_par_iter()
            .zip(&self.atoms)
            .for_each(|(mut strip, (_, uses))| {
                for &(index, slot) in uses {
                    let (row, own) = (&self.rows[index], &self.rows[index].slots[slot]);
                    let moved = moves[index].slice(s![own.axes.clone()]);
                    for (basis, mut line) in strip.outer_iter_mut().enumerate() {
                        line.scaled_add(own.phi[basis], &fits[index]);
                        if exact {
                            line.scaled_add(-own.jet.row(basis).dot(&moved), &row.residual);
                        }
                    }
                }
            });
        out
    }

    /// The lower triangle of `S = D − Cᵀ T⁻¹ C`, with `inverses` holding `T⁻¹` and `coupling`
    /// giving a slot's columns of `C`.
    pub(super) fn reduced(
        &self,
        inverses: &[Array2<f64>],
        coupling: impl Fn(&LinearRow, &LinearSlot) -> Array2<f64> + Sync,
    ) -> Array2<f64> {
        let outputs = self.outputs;
        let mut reduced = Array2::<f64>::zeros((self.roughness.len(), self.roughness.len()));
        strips(&mut reduced, &self.atoms, outputs)
            .into_par_iter()
            .zip(&self.atoms)
            .for_each(|(mut strip, (basis, uses))| {
                for (index, mut line) in strip.outer_iter_mut().enumerate() {
                    let (function, output) = (basis.start + index / outputs, index % outputs);
                    line.slice_mut(s![output..outputs * basis.end;outputs as isize])
                        .assign(&self.gram.slice(s![function, ..basis.end]));
                }
                for &(index, slot) in uses {
                    let row = &self.rows[index];
                    let own = &row.slots[slot];
                    let left = inverses[index].dot(&coupling(row, own));
                    for other in &row.slots {
                        if other.basis.start <= own.basis.start {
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
        reduced
    }
}

impl SaeSupportSparseTerm {
    /// The fit to second order at this state.
    pub(crate) fn linearize(
        &self,
        target: ArrayView2<'_, f64>,
        lambda_smooth: &[f64],
        ard_precisions: &[Vec<f64>],
    ) -> Result<Linearized, String> {
        if target.dim() != (self.n_obs(), self.output_dim) {
            return Err(format!(
                "the target is {:?}, the fit ({}, {})",
                target.dim(),
                self.n_obs(),
                self.output_dim
            ));
        }
        self.validate_smoothing(lambda_smooth)?;
        self.validate_ard(ard_precisions)?;
        let bases = self.bases();
        let mut end = 0;
        let mut places = Vec::with_capacity(self.n_obs());
        for row in 0..self.n_obs() {
            let start = end;
            end += self.assignment.coords_row(row).len();
            places.push(start..end);
        }
        let rows = places
            .into_par_iter()
            .enumerate()
            .map_init(ActiveAtomScratch::default, |scratch, (row, place)| {
                let coordinates = self.assignment.coords_row(row);
                let target = target.row(row);
                self.linear_row(target, ard_precisions, &bases, row, place, coordinates, scratch)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let width = bases.last().map_or(0, |basis| basis.end);
        let atoms = bases
            .into_iter()
            .zip(self.atom_rows.iter().cloned())
            .collect::<Vec<_>>();
        let mut gram = Array2::<f64>::zeros((width, width));
        strips(&mut gram, &atoms, 1)
            .into_par_iter()
            .enumerate()
            .for_each(|(atom, mut strip)| {
                let (own, uses) = &atoms[atom];
                for &(row, slot) in uses {
                    let slots = &rows[row].slots;
                    for (mut line, &phi) in strip.outer_iter_mut().zip(&slots[slot].phi) {
                        for other in slots {
                            line.slice_mut(s![other.basis.clone()])
                                .scaled_add(phi, &other.phi);
                        }
                    }
                }
                strip
                    .slice_mut(s![.., own.clone()])
                    .scaled_add(lambda_smooth[atom], self.atoms[atom].smooth_penalty());
            });
        let mut roughness = Vec::with_capacity(width * self.output_dim);
        for (atom, &lambda) in self.atoms.iter().zip(lambda_smooth) {
            let force = atom.smooth_penalty().dot(atom.decoder_coefficients()) * lambda;
            roughness.extend(force);
        }
        Ok(Linearized {
            outputs: self.output_dim,
            rows,
            atoms,
            gram,
            roughness: roughness.into(),
        })
    }

    /// Each atom's basis functions among those of all atoms.
    pub(super) fn bases(&self) -> Vec<Range<usize>> {
        let mut end = 0;
        self.atoms
            .iter()
            .map(|atom| {
                let start = end;
                end += atom.basis_size();
                start..end
            })
            .collect()
    }

    /// One row to second order at `coordinates`, which need not be its own.
    pub(super) fn linear_row(
        &self,
        target: ArrayView1<'_, f64>,
        ard_precisions: &[Vec<f64>],
        bases: &[Range<usize>],
        row: usize,
        place: Range<usize>,
        coordinates: &[f64],
        scratch: &mut ActiveAtomScratch,
    ) -> Result<LinearRow, String> {
        let support = self.assignment.support_indices(row);
        let mut fitted = Array1::<f64>::zeros(self.output_dim);
        // The sizes of the terms of each residual, and how many terms the objective has.
        let mut sizes = target.mapv(f64::abs);
        let mut terms = self.output_dim + place.len();
        let mut objective = 0.0;
        let mut jacobian = Array2::<f64>::zeros((place.len(), self.output_dim));
        let mut prior_gradient = Array1::<f64>::zeros(place.len());
        let mut priors = Vec::with_capacity(place.len());
        let mut prior_majorizer_derivative = Array1::<f64>::zeros(place.len());
        let mut exact = Array2::<f64>::zeros((place.len(), place.len()));
        let mut slots = Vec::with_capacity(support.len());
        let mut end = 0;
        for &atom in support {
            let atom = atom as usize;
            let (m, d) = (self.atoms[atom].basis_size(), self.atoms[atom].latent_dim());
            let axes = end..end + d;
            end += d;
            let coordinates = &coordinates[axes.clone()];
            self.evaluate(atom, coordinates, scratch)?;
            fitted += &scratch.decoded;
            sizes.zip_mut_with(&scratch.decoded, |size, value| *size += value.abs());
            terms += 2 * m;
            jacobian
                .slice_mut(s![axes.clone(), ..])
                .assign(&scratch.jacobian);

            let point = ArrayView2::from_shape((1, d), coordinates)
                .map_err(|error| format!("the coordinates of row {row} on atom {atom}: {error}"))?;
            let second_jet = self.slot_second_jet(atom, point)?.ok_or_else(|| {
                let name = &self.atoms[atom].name;
                format!("atom {atom} ('{name}') has no analytic second derivatives")
            })?;
            if second_jet.dim() != (1, m, d, d) {
                return Err(format!(
                    "the second derivatives of atom {atom} are {:?}, not (1, {m}, {d}, {d})",
                    second_jet.dim(),
                ));
            }

            let precisions = &ard_precisions[atom];
            let periods = self.atom_ard_axis_periods(atom);
            // The prior's exact curvature less the majorizer's.
            let mut excess = Array2::<f64>::zeros((d, d));
            for axis in 0..d {
                let own = axes.start + axis;
                let prior = ArdAxisPrior::eval(precisions[axis], coordinates[axis], periods[axis]);
                objective += prior.value;
                prior_gradient[own] = prior.grad;
                excess[[axis, axis]] = prior.negative_hessian_remainder();
                priors.push(prior);
                if let Some(period) = periods[axis] {
                    let kappa = std::f64::consts::TAU / period;
                    let phase = kappa * coordinates[axis];
                    prior_majorizer_derivative[own] = -precisions[axis]
                        * kappa
                        * phase.sin()
                        * ArdAxisPrior::clamp_slope(phase.cos());
                }
            }
            // On a sphere the gradient is the part along it, and `½Σ αₐtₐ²` curves by
            // `P·diag(α)·P − (tᵀdiag(α)t)P`, which is zero for equal precisions. The outward
            // direction is not a coordinate; it keeps the majorizer's stiffness, which the
            // prior's normalizer cancels. The jets are along the sphere already.
            if let Some(tangent) = self.slot_tangent(atom, coordinates) {
                let along = tangent.dot(&prior_gradient.slice(s![axes.clone()]));
                prior_gradient.slice_mut(s![axes.clone()]).assign(&along);
                let precision = Array2::from_diag(&ArrayView1::from(precisions.as_slice()));
                let outward = coordinates
                    .iter()
                    .zip(precisions)
                    .map(|(t, alpha)| alpha * t * t)
                    .sum::<f64>();
                excess = tangent.dot(&precision).dot(&tangent) - &tangent * (2.0 * outward)
                    + Array2::<f64>::eye(d) * outward
                    - &precision;
            }
            exact
                .slice_mut(s![axes.clone(), axes.clone()])
                .assign(&excess);

            slots.push(LinearSlot {
                atom,
                axes,
                basis: bases[atom].clone(),
                phi: scratch.phi_row().to_owned(),
                jet: scratch.jet.slice(s![0, .., ..]).to_owned(),
                second_jet: second_jet.slice(s![0, .., .., ..]).to_owned(),
            });
        }
        let residual = &target - &fitted;
        objective += 0.5 * residual.dot(&residual);
        let growth = accumulation_growth(terms);
        let mut rounding = growth * objective;
        for (left, size) in residual.iter().zip(&sizes) {
            rounding += growth * size * (left.abs() + growth * size);
        }

        // A coordinate that is pulled outward at the end of its interval stays there. Like the
        // outward direction on a sphere it is then no coordinate, and keeps its prior's stiffness.
        let downhill = jacobian.dot(&residual) - &prior_gradient;
        for slot in &mut slots {
            let point = &coordinates[slot.axes.clone()];
            let pull = downhill.slice(s![slot.axes.clone()]);
            for axis in self.assignment.stopped_axes(slot.atom, point, pull) {
                jacobian.row_mut(slot.axes.start + axis).fill(0.0);
                prior_gradient[slot.axes.start + axis] = 0.0;
                slot.jet.column_mut(axis).fill(0.0);
                slot.second_jet.slice_mut(s![.., axis, ..]).fill(0.0);
                slot.second_jet.slice_mut(s![.., .., axis]).fill(0.0);
            }
        }

        let mut majorizer = jacobian.dot(&jacobian.t());
        for (value, prior) in majorizer.diag_mut().iter_mut().zip(&priors) {
            *value += prior.psd_majorizer_hess();
        }
        exact += &majorizer;
        for slot in &slots {
            let along = self.atoms[slot.atom].decoder_coefficients().dot(&residual);
            let mut own = exact.slice_mut(s![slot.axes.clone(), slot.axes.clone()]);
            for (curve, &along) in slot.second_jet.outer_iter().zip(&along) {
                own.scaled_add(-along, &curve);
            }
        }
        Ok(LinearRow {
            place,
            slots,
            jacobian,
            residual,
            objective,
            rounding,
            priors,
            prior_gradient,
            majorizer,
            prior_majorizer_derivative,
            exact: (&exact + &exact.t()) * 0.5,
        })
    }
}
