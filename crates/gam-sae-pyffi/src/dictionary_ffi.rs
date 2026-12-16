//! Bindings of `gam_sae::dictionary`.

use crate::{detach_py_result, py_value_error};
use gam_sae::dictionary::{Codes, DictionaryConfig, EMPTY, fit};
use ndarray::Axis;
use numpy::{
    AllowTypeChange, IntoPyArray, PyArray1, PyArray2, PyArray3, PyArrayLike1, PyArrayLike2,
    PyArrayLike3, ToPyArray,
};
use pyo3::prelude::*;

/// A sparse dictionary: `row ≈ mean + Σ values · atoms`, where a row uses at most
/// `active` blocks of `block_size` orthonormal atoms.
#[pyclass(module = "gam_sae._rust", frozen)]
pub(crate) struct Dictionary(gam_sae::dictionary::Dictionary);

#[pymethods]
impl Dictionary {
    #[new]
    #[pyo3(signature = (mean, atoms, active, block_size = 1))]
    fn new(
        mean: PyArrayLike1<'_, f32, AllowTypeChange>,
        atoms: PyArrayLike2<'_, f32, AllowTypeChange>,
        active: usize,
        block_size: usize,
    ) -> PyResult<Self> {
        let (mean, atoms) = (mean.as_array().to_owned(), atoms.as_array().to_owned());
        let (count, width) = atoms.dim();
        if mean.len() != width || !mean.iter().all(|value| value.is_finite()) {
            return Err(py_value_error(format!("mean must hold {width} finite numbers")));
        }
        if block_size == 0 || count == 0 || count % block_size != 0 {
            return Err(py_value_error(format!(
                "{count} atoms do not make whole blocks of {block_size}"
            )));
        }
        if active == 0 || active > count / block_size {
            return Err(py_value_error(format!(
                "active must be 1 to {}, the number of blocks; got {active}",
                count / block_size
            )));
        }
        // What rounding to single precision can add to an inner product.
        let allowed = width as f32 * f32::EPSILON;
        for (block, atoms) in atoms.axis_chunks_iter(Axis(0), block_size).enumerate() {
            let products = atoms.dot(&atoms.t());
            let orthonormal = products.indexed_iter().all(|((i, j), &product)| {
                (product - if i == j { 1.0 } else { 0.0 }).abs() <= allowed
            });
            if !orthonormal {
                return Err(py_value_error(format!(
                    "the atoms of block {block} are not orthonormal"
                )));
            }
        }
        Ok(Self(gam_sae::dictionary::Dictionary {
            mean,
            atoms,
            block_size,
            active,
        }))
    }

    /// What `pickle` rebuilds a dictionary from.
    fn __getnewargs__<'py>(
        &self,
        py: Python<'py>,
    ) -> (Bound<'py, PyArray1<f32>>, Bound<'py, PyArray2<f32>>, usize, usize) {
        (self.mean(py), self.atoms(py), self.0.active, self.0.block_size)
    }

    #[getter]
    fn mean<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray1<f32>> {
        self.0.mean.to_pyarray(py)
    }

    /// `(blocks · block_size) × width`.
    #[getter]
    fn atoms<'py>(&self, py: Python<'py>) -> Bound<'py, PyArray2<f32>> {
        self.0.atoms.to_pyarray(py)
    }

    #[getter]
    fn active(&self) -> usize {
        self.0.active
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.0.block_size
    }

    /// The blocks each row uses, `rows × active`, and their values,
    /// `rows × active × block_size`. Unused slots come last and hold 4294967295.
    fn encode<'py>(
        &self,
        py: Python<'py>,
        rows: PyArrayLike2<'py, f32, AllowTypeChange>,
    ) -> PyResult<(Bound<'py, PyArray2<u32>>, Bound<'py, PyArray3<f32>>)> {
        let view = rows.as_array();
        let codes = detach_py_result(py, "encode", || self.0.encode(&view))?;
        let shape = (view.nrows(), self.0.active, self.0.block_size);
        let values = codes
            .values
            .into_shape_with_order(shape)
            .map_err(|error| py_value_error(error.to_string()))?;
        Ok((codes.support.into_pyarray(py), values.into_pyarray(py)))
    }

    /// Rows from the output of `encode`.
    fn reconstruct<'py>(
        &self,
        py: Python<'py>,
        support: PyArrayLike2<'py, u32>,
        values: PyArrayLike3<'py, f32, AllowTypeChange>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (support, values) = (support.as_array().to_owned(), values.as_array());
        let ((rows, slots), b) = (support.dim(), self.0.block_size);
        if slots == 0 || values.dim() != (rows, slots, b) {
            return Err(py_value_error(format!(
                "values must be {rows} x {slots} x {b} and support must have a slot; got {:?}",
                values.dim()
            )));
        }
        let blocks = self.0.atoms.nrows() / b;
        if let Some(block) = support.iter().find(|&&block| block != EMPTY && block as usize >= blocks) {
            return Err(py_value_error(format!("there is no block {block}, only {blocks}")));
        }
        let values = values
            .to_shape((rows, slots * b))
            .map_err(|error| py_value_error(error.to_string()))?
            .into_owned();
        let codes = Codes { support, values };
        let out = detach_py_result(py, "reconstruct", || Ok(self.0.reconstruct(&codes)))?;
        Ok(out.into_pyarray(py))
    }

    /// Share of the variance of `rows`, about their own mean, that the dictionary explains.
    fn explained_variance(
        &self,
        py: Python<'_>,
        rows: PyArrayLike2<'_, f32, AllowTypeChange>,
    ) -> PyResult<f64> {
        let rows = rows.as_array();
        detach_py_result(py, "explained_variance", || self.0.explained_variance(&rows))
    }
}

/// Fit a dictionary of `blocks` blocks to `rows`. `block_size = 1` is a flat TopK
/// dictionary. The fit ends when one pass lowers the squared error by no more than the
/// share `tolerance`. A single-precision array is read in place, so
/// `numpy.load(path, mmap_mode="r")` fits more rows than fit in memory.
#[pyfunction]
#[pyo3(signature = (rows, blocks, active, block_size = 1, tolerance = 1.0e-4, seed = 0))]
pub(crate) fn fit_dictionary(
    py: Python<'_>,
    rows: PyArrayLike2<'_, f32, AllowTypeChange>,
    blocks: usize,
    active: usize,
    block_size: usize,
    tolerance: f64,
    seed: u64,
) -> PyResult<Dictionary> {
    let config = DictionaryConfig {
        tolerance,
        seed,
        ..DictionaryConfig::new(blocks, block_size, active)
    };
    let rows = rows.as_array();
    let fitted = detach_py_result(py, "fit_dictionary", || fit(&rows, &config))?;
    Ok(Dictionary(fitted.dictionary))
}
