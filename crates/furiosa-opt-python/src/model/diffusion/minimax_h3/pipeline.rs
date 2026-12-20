//! H3 check/load/generate API, retaining optional native component views.

use super::super::GenerationOutput;
use super::{AudioDecoder, Component, TextEncoder, Transformer, VideoDecoder, generation};
use crate::model::Checkpoint;
use crate::tensor::{Device, HostTensor};
use crate::{Error, Shared};
use furiosa_opt_engine::diffusion::minimax_h3 as engine;
use furiosa_opt_engine::residency::{SharedDevice, block_on};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::sync::Arc;

fn object(
    py: Python<'_>,
    pipeline: Arc<engine::Pipeline>,
    context: Shared,
) -> PyResult<Py<Pipeline>> {
    Py::new(py, (Pipeline, Component { pipeline, context }))
}

/// The complete four-chip H3 pipeline, with one serialized request memo and streamed encoder.
#[gen_stub_pyclass]
#[pyclass(
    frozen,
    extends = Component,
    module = "engine.diffusion.minimax_h3"
)]
pub(in crate::model::diffusion) struct Pipeline;

#[gen_stub_pymethods]
#[pymethods]
impl Pipeline {
    #[classattr]
    fn chips() -> usize {
        engine::Pipeline::CHIPS
    }

    #[classattr]
    fn noise_shapes() -> ((usize, usize, usize, usize, usize), (usize, usize, usize)) {
        let [b, c, t, h, w] = engine::Pipeline::VIDEO_NOISE_SHAPE;
        let [a, n, d] = engine::Pipeline::AUDIO_NOISE_SHAPE;
        ((b, c, t, h, w), (a, n, d))
    }

    #[classattr]
    fn output_shape() -> (usize, usize, usize, usize, usize) {
        let [b, c, t, h, w] = engine::Pipeline::OUTPUT_SHAPE;
        (b, c, t, h, w)
    }

    #[classattr]
    fn rates() -> (usize, usize) {
        (engine::Pipeline::FPS, engine::Pipeline::AUDIO_SAMPLE_RATE)
    }

    #[classattr]
    fn default_steps() -> usize {
        engine::Sampling::default().steps
    }

    #[classattr]
    fn max_text_tokens() -> usize {
        engine::Pipeline::MAX_TEXT_TOKENS
    }

    #[classattr]
    fn revision() -> &'static str {
        furiosa_opt_engine::inventory::revision("MiniMaxAI/MiniMax-H3")
            .expect("the model inventory pins MiniMaxAI/MiniMax-H3")
    }

    #[classattr]
    fn names() -> (&'static str, &'static str, &'static str, &'static str) {
        ("transformer", "text_encoder", "video_vae", "audio_vae")
    }

    /// Check registry selection and component documents without reading weights or opening a
    /// device.
    ///
    /// Raises:
    ///     ValueError: The checkpoint names no H3 pipeline or a component document is malformed.
    ///     NotImplementedError: The selected implementation is not this pipeline.
    #[staticmethod]
    fn check(checkpoint: &Checkpoint) -> Result<(), Error> {
        engine::Pipeline::check(&checkpoint.0)?;
        Ok(())
    }

    /// Prepare checked host weights and place the pipeline on `device`.
    ///
    /// Raises:
    ///     ValueError: As `check` does, or a tensor is missing, unexpected or malformed.
    ///     NotImplementedError: As `check` does, or `device` is not four full eight-PE chips.
    ///     RuntimeError: The device fails.
    #[staticmethod]
    fn load(
        py: Python<'_>,
        checkpoint: &Checkpoint,
        device: &Device,
    ) -> Result<Py<Pipeline>, Error> {
        let shared = py.detach(|| SharedDevice::bind(device.0.clone()));
        let prepared = py.detach(|| engine::Prepared::load(&checkpoint.0, shared.placement()))?;
        let pipeline = py.detach(|| block_on(prepared.place(shared)))?;
        Ok(object(py, pipeline, device.0.clone())?)
    }

    /// Execute the native model request; Python only converts its inputs and completed arrays.
    #[pyo3(signature = (video_noise, audio_noise, *, tokens=None, num_inference_steps=50, video_shift=None, audio_shift=None, solver="euler", schedule_policy="strict", cache_threshold=None, cache_coefficients=None, checkpoint=None, refine=None, retain_trajectory=false, cache_enabled=false, encoded_prompt=None, token_tags=None))]
    fn generate(
        slf: PyRef<'_, Self>,
        video_noise: &HostTensor,
        audio_noise: &HostTensor,
        tokens: Option<Vec<i32>>,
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
        encoded_prompt: Option<&HostTensor>,
        token_tags: Option<Vec<i64>>,
    ) -> Result<GenerationOutput, Error> {
        generation::generate(
            slf,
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
            checkpoint,
            refine,
            retain_trajectory,
            cache_enabled,
            encoded_prompt,
            token_tags,
        )
    }

    #[getter]
    fn max_num_seqs(&self) -> usize {
        1
    }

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
