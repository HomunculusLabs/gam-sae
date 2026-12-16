//! The support-sparse manifold fit and its model.

use std::fs;
use std::path::PathBuf;

use crate::{ConvergenceError, Matrix, detached, python_log, value_error};
use gam_sae::atom_schema::{basis_kind_for_topology, topologies_for_bases};
use gam_sae::dictionary::EMPTY;
use gam_sae::manifold::{
    SaeSupportOuterReport, SaeSupportRehydrateRequest, SaeSupportSparseFitRequest,
    SaeSupportSparseTerm, fit_sae_support_sparse, rehydrate_sae_support_term,
};
use ndarray::{Array2, Array3, ArrayView1, ArrayView2};
use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, ToPyArray};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Where the smoothing search starts. It selects its own strengths, and a fit is
/// returned only from a certified optimum.
const INITIAL_SMOOTHNESS: f64 = 1.0;

/// Atom indices `(n, active)`, [`EMPTY`] in an unused slot, and their coordinates
/// `(n, active, width)`.
type Codes<'py> = (Bound<'py, PyArray2<u32>>, Bound<'py, PyArray3<f64>>);

/// Everything about a fit that its term does not hold.
#[derive(Clone, Serialize, Deserialize)]
struct Summary {
    basis: Vec<String>,
    dim: Vec<usize>,
    active: usize,
    seed: u64,
    mean: Vec<f64>,
    ard_precisions: Vec<Vec<f64>>,
    noise_precision: f64,
    smoothing: Vec<f64>,
    explained_variance: f64,
    criterion: f64,
    certificate: Value,
    coordinate_errors: Vec<Vec<Option<f64>>>,
}

#[derive(Serialize, Deserialize)]
struct Saved {
    format: String,
    summary: Summary,
    decoders: Vec<Array2<f64>>,
    atoms: Vec<Vec<u32>>,
    coords: Vec<Vec<f64>>,
}

const FORMAT: &str = "gam_sae.ManifoldSAE/2";

#[derive(FromPyObject)]
pub(crate) enum Shapes {
    Every(String),
    PerAtom(Vec<String>),
}

#[pyclass(module = "gam_sae", name = "ManifoldSAE", frozen)]
pub(crate) struct ManifoldSae {
    summary: Summary,
    term: SaeSupportSparseTerm,
}

fn certificate(outer: &SaeSupportOuterReport) -> Result<Value, serde_json::Error> {
    let inner = &outer.fixed_point;
    Ok(json!({
        "inner": {
            "iterations": inner.iterations,
            "objective": inner.objective,
            "tolerance": outer.inner_tolerance,
            "left_to_move": inner.newton_displacement.max_abs(),
        },
        "outer": serde_json::to_value(&outer.outer_certificate)?,
        "outer_iterations": outer.outer_iterations,
    }))
}

#[pyfunction]
#[pyo3(signature = (x, n_atoms, *, active, shape = Shapes::Every("auto".to_string()), dim = 1, seed = 0))]
pub(crate) fn fit_manifold(
    py: Python<'_>,
    x: Matrix<'_, f64>,
    n_atoms: usize,
    active: usize,
    shape: Shapes,
    dim: usize,
    seed: u64,
) -> PyResult<ManifoldSae> {
    python_log::follow_python_level(py)?;
    let shapes = match shape {
        Shapes::Every(shape) => vec![shape; n_atoms],
        Shapes::PerAtom(shapes) if shapes.len() == n_atoms => shapes,
        Shapes::PerAtom(shapes) => {
            return Err(value_error(format!(
                "shape names {} atoms; n_atoms is {n_atoms}",
                shapes.len()
            )));
        }
    };
    let atom_basis = shapes
        .iter()
        .map(|shape| basis_kind_for_topology(shape))
        .collect::<Result<Vec<_>, _>>()
        .map_err(value_error)?;
    let atom_dim = atom_basis
        .iter()
        .map(|basis| match basis.as_str() {
            "sphere" | "torus" | "projective_plane" | "klein_bottle" | "mobius" => 2,
            _ => dim,
        })
        .collect();
    let target = x.as_array();
    if active == 0 || active > n_atoms {
        return Err(value_error(format!(
            "the fit needs 1 <= active <= n_atoms; got active = {active}, n_atoms = {n_atoms}"
        )));
    }
    if target.iter().any(|value| !value.is_finite()) {
        return Err(value_error("X contains a value that is not finite"));
    }
    let fit = detached(py, || {
        fit_sae_support_sparse(SaeSupportSparseFitRequest {
            target,
            atom_basis,
            atom_dim,
            support_k: active,
            initial_smoothness: INITIAL_SMOOTHNESS,
            random_state: seed,
        })
    })
    .map_err(ConvergenceError::new_err)?;
    Ok(ManifoldSae {
        summary: Summary {
            basis: fit.atom_basis,
            dim: fit.atom_dim,
            active: fit.outer.term.assignment.support_k(),
            seed,
            mean: fit.training_mean,
            certificate: certificate(&fit.outer).map_err(value_error)?,
            ard_precisions: fit.outer.ard_precisions,
            noise_precision: fit.outer.noise_precision,
            smoothing: fit.outer.lambda_smooth,
            explained_variance: fit.reconstruction_r2,
            criterion: fit.outer.criterion.value(),
            coordinate_errors: fit.coordinate_errors,
        },
        term: fit.outer.term,
    })
}

fn codes<'py>(py: Python<'py>, term: &SaeSupportSparseTerm) -> Codes<'py> {
    by_slot(py, term, |row| term.assignment.coords_row(row).to_vec())
}

/// The atoms that each row uses, and a row's numbers for all its coordinates in their places.
fn by_slot<'py>(
    py: Python<'py>,
    term: &SaeSupportSparseTerm,
    numbers: impl Fn(usize) -> Vec<f64>,
) -> Codes<'py> {
    let assignment = &term.assignment;
    let (rows, active) = (term.n_obs(), assignment.support_k());
    let width = (0..term.k_atoms())
        .map(|atom| assignment.atom_coord_dim(atom))
        .max()
        .unwrap_or(0);
    let mut atoms = Array2::from_elem((rows, active), EMPTY);
    let mut coords = Array3::from_elem((rows, active, width), f64::NAN);
    for row in 0..rows {
        let mut values = numbers(row).into_iter();
        for (slot, &atom) in assignment.support_indices(row).iter().enumerate() {
            atoms[[row, slot]] = atom;
            for (axis, value) in values
                .by_ref()
                .take(assignment.atom_coord_dim(atom as usize))
                .enumerate()
            {
                coords[[row, slot, axis]] = value;
            }
        }
    }
    (atoms.into_pyarray(py), coords.into_pyarray(py))
}

impl ManifoldSae {
    fn solve(&self, x: ArrayView2<'_, f64>) -> Result<SaeSupportSparseTerm, String> {
        let summary = &self.summary;
        if x.ncols() != summary.mean.len() || x.nrows() == 0 {
            return Err(format!(
                "X must have rows and {} columns; it is {} by {}",
                summary.mean.len(),
                x.nrows(),
                x.ncols()
            ));
        }
        if x.iter().any(|value| !value.is_finite()) {
            return Err("X contains a value that is not finite".to_string());
        }
        let target = &x - &ArrayView1::from(&summary.mean);
        self.term.place_rows(
            target.view(),
            &summary.ard_precisions,
            summary.noise_precision,
        )
    }

    fn saved(&self) -> Saved {
        let assignment = &self.term.assignment;
        let rows = 0..self.term.n_obs();
        Saved {
            format: FORMAT.to_string(),
            summary: self.summary.clone(),
            decoders: self
                .term
                .atoms
                .iter()
                .map(|atom| atom.decoder_coefficients().clone())
                .collect(),
            atoms: rows
                .clone()
                .map(|row| assignment.support_indices(row).to_vec())
                .collect(),
            coords: rows.map(|row| assignment.coords_row(row).to_vec()).collect(),
        }
    }

    fn from_saved(saved: Saved) -> Result<Self, String> {
        if saved.format != FORMAT {
            return Err(format!("not a {FORMAT} file: its format is {:?}", saved.format));
        }
        let summary = saved.summary;
        let term = rehydrate_sae_support_term(SaeSupportRehydrateRequest {
            atom_basis: summary.basis.clone(),
            atom_dim: summary.dim.clone(),
            output_dim: summary.mean.len(),
            support_k: summary.active,
            random_state: summary.seed,
            support_indices: saved.atoms,
            coords: saved.coords,
            decoder_blocks: saved.decoders,
        })?;
        Ok(Self { summary, term })
    }
}

#[pymethods]
impl ManifoldSae {
    fn encode<'py>(&self, py: Python<'py>, x: Matrix<'py, f64>) -> PyResult<Codes<'py>> {
        let x = x.as_array();
        let term = detached(py, || self.solve(x)).map_err(value_error)?;
        Ok(codes(py, &term))
    }

    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        x: Matrix<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let x = x.as_array();
        let rows = detached(py, || self.solve(x)?.reconstruct()).map_err(value_error)?;
        Ok((rows + &ArrayView1::from(&self.summary.mean)).into_pyarray(py))
    }

    /// The atom's points at `coords`, before the training mean is added.
    fn atom_points<'py>(
        &self,
        py: Python<'py>,
        atom: usize,
        coords: Matrix<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        let points = self.term.decode_atom_at(atom, coords.as_array());
        Ok(points.map_err(value_error)?.into_pyarray(py))
    }

    /// The activation change that moves `atom` from coordinates `start` to `end`.
    fn steer<'py>(
        &self,
        py: Python<'py>,
        atom: usize,
        start: Matrix<'py, f64>,
        end: Matrix<'py, f64>,
    ) -> PyResult<Bound<'py, PyArray2<f64>>> {
        if start.as_array().dim() != end.as_array().dim() {
            return Err(value_error("start and end must have the same shape"));
        }
        let points = |at: &Matrix<'py, f64>| self.term.decode_atom_at(atom, at.as_array());
        let from = points(&start).map_err(value_error)?;
        Ok((points(&end).map_err(value_error)? - from).into_pyarray(py))
    }

    fn save(&self, path: PathBuf) -> PyResult<()> {
        let text = serde_json::to_vec(&self.saved()).map_err(value_error)?;
        Ok(fs::write(path, text)?)
    }

    #[staticmethod]
    fn load(path: PathBuf) -> PyResult<Self> {
        let saved = serde_json::from_slice(&fs::read(path)?).map_err(value_error)?;
        Self::from_saved(saved).map_err(value_error)
    }

    /// The codes of the training rows.
    #[getter]
    fn codes<'py>(&self, py: Python<'py>) -> Codes<'py> {
        codes(py, &self.term)
    }

    #[getter]
    fn coordinate_errors<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray3<f64>> {
        let errors = |row: usize| {
            let own = self.summary.coordinate_errors[row].iter();
            own.map(|error| error.unwrap_or(f64::NAN)).collect()
        };
        by_slot(py, &self.term, errors).1
    }

    #[getter]
    fn n_atoms(&self) -> usize {
        self.term.k_atoms()
    }

    #[getter]
    fn active(&self) -> usize {
        self.summary.active
    }

    #[getter]
    fn shapes(&self) -> PyResult<Vec<String>> {
        topologies_for_bases(&self.summary.basis).map_err(value_error)
    }

    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f64>> {
        self.summary.mean.to_pyarray(py)
    }

    #[getter]
    fn explained_variance(&self) -> f64 {
        self.summary.explained_variance
    }

    #[getter]
    fn criterion(&self) -> f64 {
        self.summary.criterion
    }

    #[getter]
    fn noise_level(&self) -> f64 {
        self.summary.noise_precision.recip().sqrt()
    }

    #[getter]
    fn smoothing(&self) -> Vec<f64> {
        self.summary.smoothing.clone()
    }

    /// How well the fit met its stopping rules, as JSON text.
    #[getter]
    fn certificate(&self) -> String {
        self.summary.certificate.to_string()
    }

    fn __repr__(&self) -> String {
        format!(
            "ManifoldSAE(n_atoms={}, active={}, explained_variance={:.4})",
            self.term.k_atoms(),
            self.summary.active,
            self.summary.explained_variance
        )
    }
}
