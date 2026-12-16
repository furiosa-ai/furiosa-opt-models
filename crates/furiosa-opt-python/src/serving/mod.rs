//! Python bindings for reusable opt-engine serving operations.

mod embedding;
mod sampler;

use pyo3::prelude::*;

/// Register Python calls used by vLLM and SGLang adapters.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    embedding::register(module)?;
    sampler::register(module)
}
