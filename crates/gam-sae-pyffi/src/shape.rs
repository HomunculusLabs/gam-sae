//! What a two-dimensional block of a dictionary traces.

use std::collections::BTreeMap;

use crate::{Matrix, detached, value_error};
use gam_sae::inference::atom_shape_race::run_atom_shape_race;
use gam_sae::null_battery::covariance_matched_gaussian_null;
use pyo3::prelude::*;

/// Cross-validation folds of the race.
const FOLDS: usize = 5;

#[pyclass(module = "gam_sae", frozen, get_all)]
pub(crate) struct Shape {
    name: String,
    weights: BTreeMap<String, f64>,
    is_ring: bool,
    ring_weight: f64,
    control_ring_weight: f64,
}

#[pymethods]
impl Shape {
    fn __repr__(&self) -> String {
        format!(
            "Shape(name={:?}, ring_weight={:.3}, control_ring_weight={:.3})",
            self.name, self.ring_weight, self.control_ring_weight
        )
    }
}

#[pyfunction]
#[pyo3(signature = (codes, *, seed = 0))]
pub(crate) fn shape_of(py: Python<'_>, codes: Matrix<'_, f64>, seed: u64) -> PyResult<Shape> {
    let codes = codes.as_array();
    let (race, control) = detached(py, || {
        let race = run_atom_shape_race(codes, FOLDS, seed)?;
        let gaussian = covariance_matched_gaussian_null(codes, seed)?;
        Ok((race, run_atom_shape_race(gaussian.view(), FOLDS, seed)?))
    })
    .map_err(|error: String| value_error(error))?;
    Ok(Shape {
        name: race.winner_class,
        weights: race.candidate_names.into_iter().zip(race.stacking_weights).collect(),
        is_ring: race.circle_wins && !control.circle_wins,
        ring_weight: race.circular_stacking_weight,
        control_ring_weight: control.circular_stacking_weight,
    })
}
