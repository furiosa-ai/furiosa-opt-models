//! Mechanical Python conversion for the native H3 generation lifecycle.

use super::{Pipeline, floats, tensor_shape};
use crate::Error;
use crate::tensor::HostTensor;
use furiosa_opt_engine::diffusion::{
    execution::{Control, Progress},
    minimax_h3 as engine,
};
use furiosa_opt_engine::residency::block_on;
use furiosa_opt_models::tensor::memory::Dtype;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyclass;
use std::{io, sync::Arc};

/// Completed model values with optional request-owned latent history.
#[gen_stub_pyclass]
#[pyclass(frozen, get_all, module = "engine.minimax_h3")]
pub(super) struct GenerationOutput {
    pub video: Py<PyAny>,
    pub audio: Py<PyAny>,
    pub trajectory_latents: Option<Py<PyAny>>,
    pub trajectory_timesteps: Option<Py<PyAny>>,
}

struct Callback {
    function: Option<Py<PyAny>>,
    error: Option<PyErr>,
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

pub(super) fn generate(
    slf: PyRef<'_, Self>,
    tokens: Vec<i32>,
    video_noise: &HostTensor,
    audio_noise: &HostTensor,
    num_inference_steps: usize,
    video_shift: Option<f64>,
    audio_shift: Option<f64>,
    solver: &str,
    schedule_policy: &str,
    cache_threshold: Option<f64>,
    cache_coefficients: Option<Vec<f64>>,
    checkpoint: Option<Py<PyAny>>,
    refine: Option<f64>,
    retain_trajectory: bool,
    cache_enabled: bool,
) -> Result<GenerationOutput, Error> {
    if tensor_shape::<5>(video_noise, Dtype::F32, "video_noise")?
        != engine::Pipeline::VIDEO_NOISE_SHAPE
        || tensor_shape::<3>(audio_noise, Dtype::F32, "audio_noise")?
            != engine::Pipeline::AUDIO_NOISE_SHAPE
    {
        return Err(PyValueError::new_err(
            "H3 requires FP32 video [1,24,37,48,84] and audio [2,207,32] noise",
        )
        .into());
    }
    let py = slf.py();
    if checkpoint
        .as_ref()
        .is_some_and(|function| !function.bind(py).is_callable())
    {
        return Err(PyTypeError::new_err("generation checkpoint must be callable").into());
    }
    let cache = if cache_enabled || cache_threshold.is_some() || cache_coefficients.is_some() {
        let mut cache = engine::TeaCache::default();
        if let Some(threshold) = cache_threshold {
            cache.threshold = threshold;
        }
        if let Some(coefficients) = cache_coefficients {
            cache.coefficients = coefficients
                .try_into()
                .map_err(|_| PyValueError::new_err("TeaCache requires five coefficients"))?;
        }
        Some(cache)
    } else {
        None
    };
    let input = engine::GenerationInput {
        tokens,
        video_noise: floats(video_noise)?,
        audio_noise: floats(audio_noise)?,
        sampling: engine::Sampling {
            steps: num_inference_steps,
            video_shift,
            audio_shift,
            solver: solver.parse()?,
            schedule_policy: schedule_policy.parse()?,
            cache,
            refine,
            retain_trajectory,
        },
    };
    let component = slf.into_super();
    let _admission = component.admit()?;
    let owner = Arc::clone(&component.pipeline);
    let mut control = Callback {
        function: checkpoint,
        error: None,
    };
    let result = py.detach(|| block_on(owner.generate(input, &mut control)));
    if let Some(error) = control.error {
        return Err(error.into());
    }
    let output = result?;
    let video = output
        .video
        .into_pyarray(py)
        .call_method1("reshape", (output.video_shape,))?;
    let audio = output
        .audio
        .into_pyarray(py)
        .call_method1("reshape", (output.audio_shape,))?;
    let (trajectory_latents, trajectory_timesteps) = if output.trajectory.is_empty() {
        (None, None)
    } else {
        let count = output.trajectory.len();
        let values: Vec<f32> = output.trajectory.into_iter().flatten().collect();
        let trajectory = values
            .into_pyarray(py)
            .call_method1("reshape", ((count, 1, 24, 37, 48, 84),))?;
        let times = output.trajectory_timesteps.into_pyarray(py);
        (Some(trajectory.unbind()), Some(times.into_any().unbind()))
    };
    Ok(GenerationOutput {
        video: video.unbind(),
        audio: audio.unbind(),
        trajectory_latents,
        trajectory_timesteps,
    })
}
