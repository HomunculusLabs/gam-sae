//! What a cloud of points traces.

use crate::{Matrix, detached, value_error};
use pyo3::prelude::*;

#[pyclass(module = "gam_sae", frozen, get_all)]
pub(crate) struct Shape {
    name: &'static str,
    count: usize,
    share: f64,
    size: f64,
    noise: f64,
    gain: f64,
    p_value: f64,
}

impl From<gam_sae::shape::Shape> for Shape {
    fn from(shape: gam_sae::shape::Shape) -> Self {
        Self {
            name: shape.kind.name(),
            count: shape.count,
            share: shape.share,
            size: shape.size,
            noise: shape.noise,
            gain: shape.gain,
            p_value: shape.p_value,
        }
    }
}

#[pymethods]
impl Shape {
    fn __repr__(&self) -> String {
        format!(
            "Shape(name={:?}, count={}, share={:.2}, size={:.3}, noise={:.3}, gain={:.3}, p_value={:.3})",
            self.name, self.count, self.share, self.size, self.noise, self.gain, self.p_value
        )
    }
}

#[pyfunction]
#[pyo3(signature = (points, *, false_positive_rate = 0.01, seed = 0))]
pub(crate) fn shape_of(
    py: Python<'_>,
    points: Matrix<'_, f64>,
    false_positive_rate: f64,
    seed: u64,
) -> PyResult<Shape> {
    let points = points.as_array();
    detached(py, || {
        gam_sae::shape::shape_of(points, false_positive_rate, seed)
    })
    .map(Shape::from)
    .map_err(value_error)
}
