//! The linear algebra behind `gam_sae.torch`. Torch supplies operator products
//! through callbacks, because they are a user's model's own derivatives.

use std::cell::RefCell;

use crate::value_error;
use gam::linalg::randomized_eigen::{deflated_trace, psd_top_eigenpairs_by_subspace_iteration};
use gam_response::kl_rounding::{self, LogitFormat};
use ndarray::ArrayView2;
use numpy::{IntoPyArray, PyArray1, PyArray2, PyReadonlyArray1, PyReadonlyArray2, ToPyArray};
use pyo3::prelude::*;

/// Keeps the exception a callback raised, so that it reaches the caller unchanged
/// instead of as the engine's text about it.
fn keep(raised: &RefCell<Option<PyErr>>, error: PyErr) -> String {
    let message = error.to_string();
    raised.replace(Some(error));
    message
}

/// The top `rank` eigenpairs of the positive semidefinite operator `product`,
/// largest first. `product` maps a float64 `(dim, m)` array to the operator applied
/// to its columns.
#[pyfunction]
pub(crate) fn psd_top_eigenpairs<'py>(
    py: Python<'py>,
    product: Bound<'py, PyAny>,
    dim: usize,
    rank: usize,
    oversample: usize,
    power_steps: usize,
    seed: u64,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray2<f64>>)> {
    let apply = |block: ArrayView2<'_, f64>| {
        let image = product.call1((block.to_pyarray(py),))?;
        Ok(image.extract::<PyReadonlyArray2<f64>>()?.as_array().to_owned())
    };
    let raised = RefCell::new(None);
    let pairs = psd_top_eigenpairs_by_subspace_iteration(
        dim,
        rank,
        oversample,
        power_steps,
        seed,
        |block| apply(block).map_err(|error| keep(&raised, error)),
    )
    .map_err(|message| raised.take().unwrap_or_else(|| value_error(message)))?;
    Ok((pairs.values.into_pyarray(py), pairs.vectors.into_pyarray(py)))
}

/// The operator's trace outside the span of the orthonormal columns of `basis`:
/// exact with at least as many probes as dimensions, otherwise a Hutchinson
/// estimate. `forms` maps a float64 `(dim, m)` array to its `m` quadratic forms.
#[pyfunction]
pub(crate) fn psd_deflated_trace<'py>(
    py: Python<'py>,
    forms: Bound<'py, PyAny>,
    basis: PyReadonlyArray2<'py, f64>,
    probes: usize,
    seed: u64,
) -> PyResult<f64> {
    let apply = |block: ArrayView2<'_, f64>| {
        let values = forms.call1((block.to_pyarray(py),))?;
        Ok(values.extract::<PyReadonlyArray1<f64>>()?.as_array().to_owned())
    };
    let raised = RefCell::new(None);
    deflated_trace(basis.as_array(), probes, seed, |block| {
        apply(block).map_err(|error| keep(&raised, error))
    })
    .map_err(|message| raised.take().unwrap_or_else(|| value_error(message)))
}

/// The KL divergence, in nats, that rounding alone can produce between two logit
/// vectors of `vocab_size` entries stored as `logit_format`, when the largest
/// absolute logit is `max_abs` and the largest change is `max_change`.
#[pyfunction]
pub(crate) fn kl_rounding_band(
    logit_format: &str,
    vocab_size: usize,
    max_abs: f64,
    max_change: f64,
) -> PyResult<f64> {
    let format = logit_format.parse::<LogitFormat>().map_err(value_error)?;
    Ok(kl_rounding::kl_rounding_band(format, vocab_size, max_abs, max_change))
}
