//! One public Pipeline binding and tagged request API over the shared Engine runtime.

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
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// One model's complete accepted inputs, tagged independently of the loaded checkpoint.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct GenerationRequest {
    input: engine::GenerationRequest,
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
            input: engine::GenerationRequest::H3(minimax_h3::input(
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
            )?),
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
            input: engine::GenerationRequest::Wan(wan::input(
                prompt,
                negative_prompt,
                noise,
                num_frames,
                num_inference_steps,
            )?),
        })
    }

    #[getter]
    fn kind(&self) -> &'static str {
        match &self.input {
            engine::GenerationRequest::H3(_) => "h3",
            engine::GenerationRequest::Wan(_) => "wan",
        }
    }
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
        let input = request.input.clone();
        let result = py.detach(|| block_on(self.model.generate(input, &mut control)));
        if let Some(error) = control.take_error() {
            return Err(error.into());
        }
        let output = result?;
        let video = output
            .video
            .into_pyarray(py)
            .call_method1("reshape", (output.video_shape,))?
            .unbind();
        let audio = match output.audio {
            Some(audio) => Some(
                audio
                    .into_pyarray(py)
                    .call_method1("reshape", (output.audio_shape.expect("audio shape"),))?
                    .unbind(),
            ),
            None => None,
        };
        let (trajectory_latents, trajectory_timesteps) = match output.trajectory_shape {
            Some(shape) => {
                let values: Vec<f32> = output.trajectory.into_iter().flatten().collect();
                let rows = values
                    .into_pyarray(py)
                    .call_method1("reshape", (shape,))?
                    .unbind();
                (
                    Some(rows),
                    Some(
                        output
                            .trajectory_timesteps
                            .into_pyarray(py)
                            .into_any()
                            .unbind(),
                    ),
                )
            }
            None => (None, None),
        };
        Ok(GenerationOutput {
            video,
            audio,
            trajectory_latents,
            trajectory_timesteps,
            audio_sample_rate: output.audio_sample_rate,
            fps: output.fps,
        })
    }

    fn _h3(&self, py: Python<'_>) -> Result<Py<minimax_h3::ComponentViews>, Error> {
        Ok(minimax_h3::views(
            py,
            self.model.h3_components()?,
            self.context.clone(),
        )?)
    }
}
