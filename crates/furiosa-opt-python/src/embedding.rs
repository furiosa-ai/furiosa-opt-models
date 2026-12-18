//! NumPy boundary for opt-engine embedding finalization.

use furiosa_opt_engine::embedding::finalize_embedding_rows as finalize_embedding_rows_rust;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

use crate::Error;

/// Validate pooled hidden rows and apply each row's requested width in Rust.
#[gen_stub_pyfunction(module = "engine.embedding")]
#[pyfunction(name = "finalize_embedding_rows")]
#[pyo3(signature = (values, dimensions, normalize_rows))]
fn py_finalize_embedding_rows<'py>(
    py: Python<'py>,
    values: PyReadonlyArray2<'py, f32>,
    dimensions: Vec<Option<usize>>,
    normalize_rows: Vec<bool>,
) -> Result<Vec<Bound<'py, PyArray1<f32>>>, Error> {
    let rows = values.as_array();
    let values = rows
        .as_slice()
        .ok_or_else(|| PyValueError::new_err("pooled embedding rows must be contiguous"))?;
    let output = finalize_embedding_rows_rust(rows.shape(), values, &dimensions, &normalize_rows)?;
    Ok(output.into_iter().map(|row| row.into_pyarray(py)).collect())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(py_finalize_embedding_rows, module)?)
}
