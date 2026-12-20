//! Diffusion-wide Pipeline, tagged requests and output conversion for both model families.
//! Model modules only parse their distinct inputs; runtime, admission and callbacks are shared.

use super::{
    Callback, GenerationOutput, minimax_h3,
    profile::{self, Model},
    wan,
};
use crate::model::Checkpoint;
use crate::tensor::{Device, HostTensor};
use crate::{Error, Shared};
use furiosa_opt_engine::diffusion as engine;
use furiosa_opt_engine::residency::{SharedDevice, block_on};
use numpy::{IntoPyArray, PyReadonlyArray4};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::{Mutex, PoisonError};

/// One model's complete accepted inputs, tagged independently of the loaded checkpoint.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct GenerationRequest {
    input: Mutex<Option<engine::GenerationRequest>>,
    kind: &'static str,
}

#[gen_stub_pymethods]
#[pymethods]
impl GenerationRequest {
    #[staticmethod]
    #[pyo3(signature=(video_noise, audio_noise, *, tokens=None, num_inference_steps=None, video_shift=None, audio_shift=None, solver=None, schedule_policy=None, cache_threshold=None, cache_coefficients=None, refine=None, retain_trajectory=false, cache_enabled=false, encoded_prompt=None, token_tags=None))]
    fn h3(
        video_noise: &HostTensor,
        audio_noise: &HostTensor,
        tokens: Option<Vec<i32>>,
        num_inference_steps: Option<usize>,
        video_shift: Option<f64>,
        audio_shift: Option<f64>,
        solver: Option<&str>,
        schedule_policy: Option<&str>,
        cache_threshold: Option<f64>,
        cache_coefficients: Option<Vec<f64>>,
        refine: Option<f64>,
        retain_trajectory: bool,
        cache_enabled: bool,
        encoded_prompt: Option<&HostTensor>,
        token_tags: Option<Vec<i64>>,
    ) -> Result<Self, Error> {
        Ok(Self {
            input: Mutex::new(Some(engine::GenerationRequest::H3(minimax_h3::input(
                video_noise,
                audio_noise,
                tokens,
                num_inference_steps,
                video_shift,
                audio_shift,
                solver,
                schedule_policy,
                cache_threshold,
                cache_coefficients,
                refine,
                retain_trajectory,
                cache_enabled,
                encoded_prompt,
                token_tags,
            )?))),
            kind: "h3",
        })
    }

    #[staticmethod]
    #[pyo3(signature=(prompt, negative_prompt, noise, *, num_frames, num_inference_steps=None))]
    fn wan(
        prompt: Vec<u32>,
        negative_prompt: Vec<u32>,
        #[gen_stub(override_type(type_repr="numpy.typing.NDArray[numpy.float32]", imports=("numpy", "numpy.typing")))]
        noise: PyReadonlyArray4<'_, f32>,
        num_frames: usize,
        num_inference_steps: Option<usize>,
    ) -> Result<Self, Error> {
        Ok(Self {
            input: Mutex::new(Some(engine::GenerationRequest::Wan(wan::input(
                prompt,
                negative_prompt,
                noise,
                num_frames,
                num_inference_steps,
            )?))),
            kind: "wan",
        })
    }

    #[staticmethod]
    #[pyo3(signature=(*, steps, tokens=None, encoded_prompt=None, token_tags=None))]
    fn h3_external(
        steps: usize,
        tokens: Option<Vec<i32>>,
        encoded_prompt: Option<&HostTensor>,
        token_tags: Option<Vec<i64>>,
    ) -> Result<Self, Error> {
        if steps == 0 {
            return Err(PyValueError::new_err(
                "H3 external execution needs at least one prediction",
            )
            .into());
        }
        Ok(Self {
            input: Mutex::new(Some(engine::GenerationRequest::H3External(
                engine::H3ExternalInput {
                    text: minimax_h3::text(tokens, encoded_prompt, token_tags)?,
                    steps,
                },
            ))),
            kind: "h3",
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        self.kind
    }
}

impl GenerationRequest {
    fn take_for(
        &self,
        accepts: impl FnOnce(&engine::GenerationRequest) -> bool,
    ) -> PyResult<engine::GenerationRequest> {
        let mut input = self.input.lock().unwrap_or_else(PoisonError::into_inner);
        let value = input.as_ref().ok_or_else(consumed)?;
        if !accepts(value) {
            return Err(PyValueError::new_err(
                "diffusion request model does not match the loaded checkpoint",
            ));
        }
        input.take().ok_or_else(consumed)
    }
}

fn consumed() -> PyErr {
    PyRuntimeError::new_err("diffusion generation request has already been consumed")
}

/// Auto-dispatched checkpoint owner. Both model families use this one public runtime.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct Pipeline {
    model: engine::Pipeline,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Pipeline {
    #[staticmethod]
    fn check(checkpoint: &Checkpoint) -> Result<(), Error> {
        engine::Pipeline::check(&checkpoint.0)?;
        Ok(())
    }

    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "H3Profile | WanProfile"))]
    fn inspect(py: Python<'_>, checkpoint: &Checkpoint) -> Result<Py<PyAny>, Error> {
        Ok(profile::profile(
            py,
            engine::Pipeline::inspect(&checkpoint.0)?,
        )?)
    }

    #[staticmethod]
    fn load(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let shared = py.detach(|| SharedDevice::bind(device.0.clone()));
        let model = py.detach(|| block_on(engine::Pipeline::load(&checkpoint.0, shared)))?;
        Ok(Self {
            model,
            context: device.0.clone(),
        })
    }

    #[getter]
    fn model(&self) -> Model {
        self.model.model().into()
    }

    #[getter]
    #[gen_stub(override_return_type(type_repr = "H3Profile | WanProfile"))]
    fn profile(&self, py: Python<'_>) -> PyResult<Py<PyAny>> {
        profile::profile(py, self.model.profile())
    }

    #[getter]
    fn device(&self) -> Device {
        Device(self.context.clone())
    }

    #[getter]
    fn max_num_seqs(&self) -> usize {
        1
    }

    #[pyo3(signature=(request, *, checkpoint=None))]
    fn generate(
        &self,
        py: Python<'_>,
        request: &GenerationRequest,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<GenerationOutput, Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let input = request.take_for(|input| self.model.accepts(input))?;
        let result = py.detach(|| block_on(self.model.generate(input, &mut control)));
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        let output = result?;
        GenerationOutput::from_engine(py, output)
    }

    #[pyo3(signature=(request, *, checkpoint=None))]
    fn begin(
        &self,
        py: Python<'_>,
        request: &GenerationRequest,
        checkpoint: Option<Py<PyAny>>,
    ) -> Result<super::session::Session, Error> {
        let mut control = Callback::new(checkpoint, py)?;
        let input = request.take_for(|input| self.model.accepts(input))?;
        let result = py.detach(|| block_on(self.model.begin(input, &mut control)));
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        Ok(super::session::Session::new(result?))
    }
}

impl GenerationOutput {
    pub(super) fn from_engine(
        py: Python<'_>,
        output: engine::GenerationOutput,
    ) -> Result<Self, Error> {
        let video = output
            .video
            .into_pyarray(py)
            .call_method1("reshape", (output.video_shape,))?
            .unbind();
        let (audio, audio_sample_rate) = match output.audio {
            Some(audio) => (
                Some(
                    audio
                        .samples
                        .into_pyarray(py)
                        .call_method1("reshape", (audio.shape,))?
                        .unbind(),
                ),
                Some(audio.sample_rate),
            ),
            None => (None, None),
        };
        let (trajectory_latents, trajectory_timesteps) = match output.trajectory {
            Some(trajectory) => {
                let values: Vec<f32> = trajectory.latents.into_iter().flatten().collect();
                let rows = values
                    .into_pyarray(py)
                    .call_method1("reshape", (trajectory.shape,))?
                    .unbind();
                (
                    Some(rows),
                    Some(trajectory.timesteps.into_pyarray(py).into_any().unbind()),
                )
            }
            None => (None, None),
        };
        Ok(GenerationOutput {
            video,
            audio,
            trajectory_latents,
            trajectory_timesteps,
            audio_sample_rate,
            fps: output.fps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generation_moves_payload_once_and_rejected_tag_keeps_it_available() {
        Python::initialize();
        let noise = vec![1.0_f32, 2.0, 3.0];
        let address = noise.as_ptr();
        let request = GenerationRequest {
            input: Mutex::new(Some(engine::GenerationRequest::Wan(engine::WanInput {
                prompt: vec![1],
                negative_prompt: vec![1],
                noise,
                frames: engine::WanFrames::Short,
                steps: Some(1),
            }))),
            kind: "wan",
        };
        assert!(request.take_for(|_| false).is_err());
        let engine::GenerationRequest::Wan(input) = request.take_for(|_| true).unwrap() else {
            unreachable!()
        };
        assert_eq!(input.noise.as_ptr(), address);
        assert!(request.take_for(|_| true).is_err());
        assert_eq!(request.kind, "wan");
    }
}
