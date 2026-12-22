//! What a cloud of points traces.

use crate::{Matrix, detached, value_error};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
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

#[pyclass(module = "gam_sae", frozen, get_all)]
pub(crate) struct Radial {
    picks: usize,
    held: usize,
    cut: f64,
    mean: f64,
    cv: f64,
    cv2: f64,
    excess: f64,
    z: f64,
}

impl From<gam_sae::shape::Radial> for Radial {
    fn from(radial: gam_sae::shape::Radial) -> Self {
        Self {
            picks: radial.picks,
            held: radial.held,
            cut: radial.cut,
            mean: radial.mean,
            cv: radial.cv,
            cv2: radial.cv2,
            excess: radial.excess,
            z: radial.z,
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

#[pymethods]
impl Radial {
    fn __repr__(&self) -> String {
        format!(
            "Radial(picks={}, held={}, cut={:.3}, mean={:.3}, cv={:.3}, cv2={:.3}, excess={:+.1}, z={:.2})",
            self.picks, self.held, self.cut, self.mean, self.cv, self.cv2, self.excess, self.z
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

/// The shape of every block, or `None` where it cannot be judged.
#[pyfunction]
pub(crate) fn block_shapes<'py>(
    py: Python<'py>,
    x: Matrix<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
    false_positive_rate: f64,
    seed: u64,
) -> PyResult<Vec<Option<Shape>>> {
    let (rows, mean, decoder) = (x.as_array(), mean.as_array(), decoder.as_array());
    let (blocks, codes) = (blocks.as_array(), codes.as_array());
    detached(py, || {
        gam_sae::shape::block_shapes(
            rows,
            mean,
            decoder,
            blocks,
            codes,
            false_positive_rate,
            seed,
        )
    })
    .map(|shapes| {
        shapes
            .into_iter()
            .map(|shape| shape.map(Shape::from))
            .collect()
    })
    .map_err(value_error)
}

/// The radial law of every block's raw codes, beside the fit's other blocks, or `None`
/// where it cannot be judged.
#[pyfunction]
pub(crate) fn block_radial<'py>(
    py: Python<'py>,
    decoder: PyReadonlyArray2<'py, f32>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
) -> PyResult<Vec<Option<Radial>>> {
    let (decoder, blocks, codes) = (decoder.as_array(), blocks.as_array(), codes.as_array());
    detached(py, || gam_sae::shape::block_radial(decoder, blocks, codes))
        .map(|report| {
            report
                .into_iter()
                .map(|radial| radial.map(Radial::from))
                .collect()
        })
        .map_err(value_error)
}
