//! Private numerical harness views of an already loaded H3 state; no separate runtime API.

use super::{AudioDecoder, Component, TextEncoder, Transformer, VideoDecoder};
use crate::Shared;
use furiosa_opt_engine::diffusion::bindings as engine;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

pub(in crate::model::diffusion) fn views(
    py: Python<'_>,
    pipeline: Arc<engine::Pipeline>,
    context: Shared,
) -> PyResult<Py<ComponentViews>> {
    Py::new(py, (ComponentViews, Component { pipeline, context }))
}

#[gen_stub_pyclass]
#[pyclass(frozen, extends=Component, module="engine.diffusion._h3")]
pub(in crate::model::diffusion) struct ComponentViews;

#[gen_stub_pymethods]
#[pymethods]
impl ComponentViews {
    #[getter]
    fn transformer(slf: PyRef<'_, Self>) -> PyResult<Py<Transformer>> {
        let py = slf.py();
        Py::new(py, (Transformer, slf.into_super().clone()))
    }

    #[getter]
    fn text_encoder(slf: PyRef<'_, Self>) -> PyResult<Py<TextEncoder>> {
        let py = slf.py();
        Py::new(py, (TextEncoder, slf.into_super().clone()))
    }

    #[getter]
    fn video_vae(slf: PyRef<'_, Self>) -> PyResult<Py<VideoDecoder>> {
        let py = slf.py();
        Py::new(py, (VideoDecoder, slf.into_super().clone()))
    }

    #[getter]
    fn audio_vae(slf: PyRef<'_, Self>) -> PyResult<Py<AudioDecoder>> {
        let py = slf.py();
        Py::new(py, (AudioDecoder, slf.into_super().clone()))
    }
}
