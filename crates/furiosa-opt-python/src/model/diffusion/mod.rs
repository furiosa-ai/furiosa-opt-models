//! Python bindings for model-specific APIs and the shared request callback.

pub(super) mod minimax_h3;
mod profile;
mod runtime;
pub(super) mod wan;
use furiosa_opt_engine::diffusion::execution::{Control, Progress};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyclass;
use std::io;

pub(super) use furiosa_opt_engine::residency::RequestAdmission as Admission;

/// Completed diffusion values shared by every model pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.diffusion")]
pub(super) struct GenerationOutput {
    pub video: Py<PyAny>,
    pub audio: Option<Py<PyAny>>,
    pub trajectory_latents: Option<Py<PyAny>>,
    pub trajectory_timesteps: Option<Py<PyAny>>,
    pub audio_sample_rate: Option<usize>,
    pub fps: Option<usize>,
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<GenerationOutput>()?;
    module.add_class::<runtime::Pipeline>()?;
    module.add_class::<runtime::GenerationRequest>()?;
    module.add_class::<profile::Model>()?;
    module.add_class::<profile::H3Profile>()?;
    module.add_class::<profile::WanProfile>()?;
    crate::native_submodule(module, "_h3", minimax_h3::register)
}

/// Call a frontend checkpoint with the GIL while model execution runs without it.
pub(super) struct Callback {
    function: Option<Py<PyAny>>,
    error: Option<PyErr>,
}

impl Callback {
    pub(super) fn new(function: Option<Py<PyAny>>, py: Python<'_>) -> PyResult<Self> {
        if function
            .as_ref()
            .is_some_and(|function| !function.bind(py).is_callable())
        {
            return Err(PyTypeError::new_err(
                "generation checkpoint must be callable",
            ));
        }
        Ok(Self {
            function,
            error: None,
        })
    }

    pub(super) fn take_error(&mut self) -> Option<PyErr> {
        self.error.take()
    }
}

impl Control for Callback {
    fn checkpoint(&mut self, progress: Progress) -> io::Result<()> {
        let Some(function) = &self.function else {
            return Ok(());
        };
        Python::attach(|py| {
            function
                .call1(py, (progress.completed, progress.total))
                .map(|_| ())
        })
        .map_err(|error| {
            self.error = Some(error);
            io::Error::other("generation checkpoint failed")
        })
    }
}
