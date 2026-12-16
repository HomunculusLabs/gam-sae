//! The block-sparse dictionary. The model is a handful of arrays, so it lives in
//! Python (`gam_sae.Dictionary`); these are the computations on it.

use crate::{ConvergenceError, Matrix, detached, python_log, value_error};
use gam_sae::sparse_dict::{
    BlockSparseConfig, BlockSparseFitError, block_sparse_dictionary_transform,
    fit_block_sparse_dictionary, reconstruct_block_sparse_rows,
};
use ndarray::{Array2, ArrayView1, ArrayView2, Axis};
use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn centred(x: ArrayView2<'_, f32>, mean: ArrayView1<'_, f32>) -> PyResult<Array2<f32>> {
    if x.ncols() != mean.len() {
        return Err(value_error(format!(
            "X has {} columns; the dictionary was fitted on {}",
            x.ncols(),
            mean.len()
        )));
    }
    Ok(&x - &mean)
}

#[pyfunction]
#[pyo3(signature = (x, n_atoms, *, active, block_size, max_epochs))]
pub(crate) fn fit_dictionary<'py>(
    py: Python<'py>,
    x: Matrix<'py, f32>,
    n_atoms: usize,
    active: usize,
    block_size: usize,
    max_epochs: usize,
) -> PyResult<Bound<'py, PyDict>> {
    python_log::follow_python_level(py)?;
    let mut config =
        BlockSparseConfig::from_scalar_budget(n_atoms, active, block_size).map_err(value_error)?;
    config.max_epochs = max_epochs;
    let mean = x
        .as_array()
        .mapv(f64::from)
        .mean_axis(Axis(0))
        .ok_or_else(|| value_error("X has no rows"))?
        .mapv(|value| value as f32);
    let rows = centred(x.as_array(), mean.view())?;
    let fit = detached(py, || fit_block_sparse_dictionary(rows.view(), &config)).map_err(
        |error| match error {
            BlockSparseFitError::InvalidInput { .. } => value_error(error),
            _ => ConvergenceError::new_err(error.to_string()),
        },
    )?;
    let out = PyDict::new(py);
    out.set_item("decoder", fit.decoder.into_pyarray(py))?;
    out.set_item("mean", mean.into_pyarray(py))?;
    out.set_item("gamma", fit.gamma)?;
    out.set_item("block_size", fit.block_size)?;
    out.set_item("active", fit.block_topk * fit.block_size)?;
    out.set_item("explained_variance", fit.explained_variance)?;
    out.set_item("epochs", fit.epochs)?;
    Ok(out)
}

#[pyfunction]
pub(crate) fn encode_dictionary<'py>(
    py: Python<'py>,
    x: Matrix<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
    gamma: f32,
    block_size: usize,
    active: usize,
) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray3<f32>>)> {
    let rows = centred(x.as_array(), mean.as_array())?;
    let decoder = decoder.as_array();
    let tile = BlockSparseConfig::default().block_tile;
    let (blocks, _, codes) = detached(py, || {
        let blocks = active / block_size;
        block_sparse_dictionary_transform(rows.view(), decoder, gamma, block_size, blocks, tile)
    })
    .map_err(value_error)?;
    Ok((blocks.into_pyarray(py), codes.into_pyarray(py)))
}

#[pyfunction]
pub(crate) fn decode_dictionary<'py>(
    py: Python<'py>,
    blocks: PyReadonlyArray2<'py, u32>,
    codes: PyReadonlyArray3<'py, f32>,
    decoder: PyReadonlyArray2<'py, f32>,
    mean: PyReadonlyArray1<'py, f32>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let (blocks, codes, decoder) = (blocks.as_array(), codes.as_array(), decoder.as_array());
    let block_size = codes.len_of(Axis(2));
    let rows = detached(py, || reconstruct_block_sparse_rows(decoder, blocks, codes, block_size))
        .map_err(value_error)?;
    Ok((rows + &mean.as_array()).into_pyarray(py))
}
