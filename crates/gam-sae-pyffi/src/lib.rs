//! The `gam_sae._rust` extension: the two fits, their models, the shape test, and
//! the operators behind `gam_sae.torch`.

mod dictionary;
mod manifold;
mod operators;
mod python_log;
mod shape;

use numpy::{AllowTypeChange, PyArrayLike2};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pyo3::create_exception!(
    gam_sae,
    ConvergenceError,
    PyRuntimeError,
    "The fit did not reach its stopping rule, so there is no model to return."
);

/// Any two-dimensional array-like, converted to `T` when it holds another type.
type Matrix<'py, T> = PyArrayLike2<'py, T, AllowTypeChange>;

fn value_error(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

/// Run engine work on gam's worker pool with the interpreter released.
fn detached<R: Send>(py: Python<'_>, work: impl FnOnce() -> R + Send) -> R {
    py.detach(|| gam::parallel::install(work))
}

#[pymodule(name = "_rust", gil_used = false)]
fn rust_extension(module: &Bound<'_, PyModule>) -> PyResult<()> {
    gam::init_parallelism();
    module.add("ConvergenceError", module.py().get_type::<ConvergenceError>())?;
    module.add_class::<manifold::ManifoldSae>()?;
    module.add_function(wrap_pyfunction!(manifold::fit_manifold, module)?)?;
    module.add_function(wrap_pyfunction!(dictionary::fit_dictionary, module)?)?;
    module.add_function(wrap_pyfunction!(dictionary::encode_dictionary, module)?)?;
    module.add_function(wrap_pyfunction!(dictionary::decode_dictionary, module)?)?;
    module.add_class::<shape::Shape>()?;
    module.add_class::<shape::Radial>()?;
    module.add_function(wrap_pyfunction!(shape::shape_of, module)?)?;
    module.add_function(wrap_pyfunction!(shape::block_shapes, module)?)?;
    module.add_function(wrap_pyfunction!(shape::block_radial, module)?)?;
    module.add_function(wrap_pyfunction!(operators::psd_top_eigenpairs, module)?)?;
    module.add_function(wrap_pyfunction!(operators::psd_deflated_trace, module)?)?;
    module.add_function(wrap_pyfunction!(operators::kl_rounding_band, module)?)
}
