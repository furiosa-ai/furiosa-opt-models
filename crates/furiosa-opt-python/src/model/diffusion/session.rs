//! Thin session ownership and execution control over the shared Rust lifecycle.

use super::{
    Callback, GenerationOutput,
    minimax_h3::{H3Latents, H3Prediction, H3StepInput, arrays, row_shapes},
};
use crate::Error;
use furiosa_opt_engine::{diffusion as engine, residency::block_on};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::{
    exceptions::{PyRuntimeError, PyTypeError, PyValueError},
    prelude::*,
};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::{
    io,
    sync::{Mutex, PoisonError},
    thread::{self, ThreadId},
};

#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct Session {
    state: Mutex<Option<engine::Session>>,
    active: Mutex<Option<ThreadId>>,
}

impl Session {
    pub(super) fn new(session: engine::Session) -> Self {
        Self {
            state: Mutex::new(Some(session)),
            active: Mutex::new(None),
        }
    }

    fn check_reentry(&self) -> PyResult<()> {
        if *self.active.lock().unwrap_or_else(PoisonError::into_inner)
            == Some(thread::current().id())
        {
            return Err(PyRuntimeError::new_err(
                "cannot reenter a diffusion session from its callback",
            ));
        }
        Ok(())
    }

    fn access<T>(
        &self,
        call: impl FnOnce(&mut engine::Session) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.check_reentry()?;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let _active = Active::new(&self.active);
        let result = call(state.as_mut().ok_or_else(closed)?);
        if result.is_err() {
            *state = None;
        }
        result
    }

    fn consume<T>(
        &self,
        call: impl FnOnce(engine::Session) -> Result<T, Error>,
    ) -> Result<T, Error> {
        self.check_reentry()?;
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let _active = Active::new(&self.active);
        call(state.take().ok_or_else(closed)?)
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Session {
    #[getter]
    fn progress(&self, py: Python<'_>) -> Result<(usize, usize), Error> {
        py.detach(|| {
            self.access(|session| {
                let progress = session.progress()?;
                Ok((progress.completed, progress.total))
            })
        })
    }

    #[getter]
    fn timesteps(&self, py: Python<'_>) -> Result<Vec<f32>, Error> {
        py.detach(|| self.access(|session| Ok(session.timesteps()?)))
    }

    #[getter]
    fn latents(&self, py: Python<'_>) -> Result<H3Latents, Error> {
        let rows = py.detach(|| self.access(|session| Ok(session.latents()?)))?;
        H3Latents::from_engine(py, rows)
    }

    #[pyo3(signature=(*, checkpoint=None))]
    fn step(&self, py: Python<'_>, checkpoint: Option<Py<PyAny>>) -> Result<(usize, usize), Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let result = py.detach(|| self.access(|session| Ok(block_on(session.step(&mut control))?)));
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        let progress = result?;
        Ok((progress.completed, progress.total))
    }

    #[pyo3(signature=(input=None, *, decide=None, checkpoint=None))]
    fn predict(
        &self,
        py: Python<'_>,
        input: Option<&H3StepInput>,
        decide: Option<Py<PyAny>>,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<H3Prediction, Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let mut decision = decide
            .map(|function| Decision::new(function, py))
            .transpose()?;
        let input = input
            .map(|input| {
                input
                    .input
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .take()
                    .ok_or_else(|| {
                        PyRuntimeError::new_err("H3 step input has already been consumed")
                    })
            })
            .transpose()?;
        let result = py.detach(|| {
            self.access(|session| {
                let mut policy = decision
                    .as_mut()
                    .map(|decision| move |means| decision.call(means));
                let policy = policy.as_mut().map(|policy| {
                    policy as &mut (dyn FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send)
                });
                Ok(block_on(session.predict(input, &mut control, policy))?)
            })
        });
        if let Some(error) = decision
            .and_then(|decision| decision.error)
            .or_else(|| control.take_error())
        {
            return Err(error.into());
        }
        let result = result?;
        let (video_velocity, audio_velocity) =
            arrays(py, result.video_velocity, result.audio_velocity)?;
        Ok(H3Prediction {
            video_velocity,
            audio_velocity,
        })
    }

    #[pyo3(signature=(video_velocity=None, *, checkpoint=None))]
    fn advance(
        &self,
        py: Python<'_>,
        video_velocity: Option<PyReadonlyArray2<'_, f32>>,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<(usize, usize), Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let velocity = video_velocity
            .map(|video| -> Result<Vec<f32>, Error> {
                if video.shape() != row_shapes().0 {
                    return Err(
                        PyValueError::new_err("H3 video velocity has invalid row shape").into(),
                    );
                }
                Ok(video.as_slice()?.to_vec())
            })
            .transpose()?;
        let result =
            py.detach(|| self.access(|session| Ok(session.advance(velocity, &mut control)?)));
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        let progress = result?;
        Ok((progress.completed, progress.total))
    }

    #[pyo3(signature=(latents=None, *, checkpoint=None))]
    fn decode(
        &self,
        py: Python<'_>,
        latents: Option<&H3Latents>,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<GenerationOutput, Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let latents = latents.map(|latents| latents.input(py)).transpose()?;
        let result = py.detach(|| {
            self.consume(|session| Ok(block_on(session.decode(latents, &mut control))?))
        });
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        GenerationOutput::from_engine(py, result?)
    }

    fn cancel(&self, py: Python<'_>) -> Result<(), Error> {
        self.check_reentry()?;
        py.detach(|| {
            let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(mut session) = state.take() {
                session.cancel();
            }
        });
        Ok(())
    }
}

struct Active<'a>(&'a Mutex<Option<ThreadId>>);
impl<'a> Active<'a> {
    fn new(active: &'a Mutex<Option<ThreadId>>) -> Self {
        *active.lock().unwrap_or_else(PoisonError::into_inner) = Some(thread::current().id());
        Self(active)
    }
}
impl Drop for Active<'_> {
    fn drop(&mut self) {
        *self.0.lock().unwrap_or_else(PoisonError::into_inner) = None;
    }
}

struct Decision {
    function: Py<PyAny>,
    error: Option<PyErr>,
}
impl Decision {
    fn new(function: Py<PyAny>, py: Python<'_>) -> PyResult<Self> {
        if !function.bind(py).is_callable() {
            return Err(PyTypeError::new_err("H3 cache decision must be callable"));
        }
        Ok(Self {
            function,
            error: None,
        })
    }
    fn call(&mut self, means: Option<(f32, f32)>) -> io::Result<bool> {
        Python::attach(|py| self.function.call1(py, (means,))?.extract::<bool>(py)).map_err(
            |error| {
                self.error = Some(error);
                io::Error::other("H3 cache decision failed")
            },
        )
    }
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("diffusion session has already been consumed or cancelled")
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    #[test]
    fn callback_reentry_is_rejected_before_locking_and_other_threads_can_serialize() {
        Python::initialize();
        let session = Arc::new(Session {
            state: Mutex::new(None),
            active: Mutex::new(None),
        });
        let active = Active::new(&session.active);
        assert!(session.check_reentry().is_err());
        let other = session.clone();
        std::thread::spawn(move || assert!(other.check_reentry().is_ok()))
            .join()
            .unwrap();
        drop(active);
        assert!(session.check_reentry().is_ok());
    }
}
