//! The block-sparse dictionary. The model is a handful of arrays, so it lives in
//! Python (`gam_sae.Dictionary`); these are the computations on it.

use crate::{Matrix, detached, python_log, value_error};
use gam_sae::dictionary::{Codes, Dictionary, DictionaryConfig, EMPTY, fit};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[pyfunction]
#[pyo3(signature = (x, n_atoms, *, active, block_size, tolerance, seed))]
pub(crate) fn fit_dictionary<'py>(
    py: Python<'py>,
    x: Matrix<'py, f32>,
    n_atoms: usize,
    active: usize,
    block_size: usize,
    tolerance: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyDict>> {
    python_log::follow_python_level(py)?;
    if block_size == 0 || n_atoms % block_size != 0 || active % block_size != 0 {
        return Err(value_error(format!(
            "n_atoms ({n_atoms}) and active ({active}) must be multiples of block_size ({block_size})"
        )));
    }
    let config = DictionaryConfig {
        tolerance,
        seed,
        ..DictionaryConfig::new(n_atoms / block_size, block_size, active / block_size)
    };
    let rows = x.as_array();
    let fitted = detached(py, || fit(&rows, &config)).map_err(value_error)?;
    let out = PyDict::new(py);
    out.set_item("explained_variance", fitted.explained_variance())?;
    out.set_item("decoder", fitted.dictionary.atoms.into_pyarray(py))?;
    out.set_item("mean", fitted.dictionary.mean.into_pyarray(py))?;
    out.set_item("block_size", block_size)?;
    out.set_item("active", active)?;
    Ok(out)
}

/// The model from its arrays, with `active` in blocks.
fn model(
    decoder: &PyReadonlyArray2<'_, f32>,
    mean: &PyReadonlyArray1<'_, f32>,
    block_size: usize,
    active: usize,
) -> PyResult<Dictionary> {
    let (atoms, mean) = (decoder.as_array().to_owned(), mean.as_array().to_owned());
    let whole = block_size > 0 && !atoms.is_empty() && atoms.nrows() % block_size == 0;
    if !whole || mean.len() != atoms.ncols() || active == 0 || active > atoms.nrows() / block_size {
        return Err(value_error(format!(
            "a decoder of shape {:?} does not fit a mean of {} columns, blocks of {block_size} \
             atoms and {active} blocks a row",
            atoms.dim(),
            mean.len()
        )));
    }
    Ok(Dictionary {
        mean,
        atoms,
        block_size,
        active,
    })
}

#[pyfunction]
pub(crate) fn encode_dictionary<'py>(
    py: Python<'py>,
    x: Matrix<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
    block_size: usize,
    active: usize,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray3<f32>>)> {
    let model = model(&decoder, &mean, block_size, active / block_size.max(1))?;
    let rows = x.as_array();
    let codes = detached(py, || model.encode(&rows)).map_err(value_error)?;
    let shape = (rows.nrows(), model.active, block_size);
    let values = codes.values.into_shape_with_order(shape).map_err(value_error)?;
    Ok((codes.support.into_pyarray(py), values.into_pyarray(py)))
}

#[pyfunction]
pub(crate) fn decode_dictionary<'py>(
    py: Python<'py>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let support = blocks.as_array().to_owned();
    let (rows, active, block_size) = codes.as_array().dim();
    if support.dim() != (rows, active) {
        return Err(value_error(format!(
            "blocks have shape {:?}, but values have {:?}",
            support.dim(),
            (rows, active, block_size)
        )));
    }
    let model = model(&decoder, &mean, block_size, active)?;
    let count = model.atoms.nrows() / block_size;
    if let Some(block) = support.iter().find(|&&g| g != EMPTY && g as usize >= count) {
        return Err(value_error(format!("there is no block {block}, only {count}")));
    }
    let values = codes
        .as_array()
        .to_shape((rows, active * block_size))
        .map_err(value_error)?
        .into_owned();
    let codes = Codes { support, values };
    Ok(detached(py, || model.reconstruct(&codes)).into_pyarray(py))
}
