//! One H3 pipeline and component views retaining that same owner and device context.

mod generation;
use super::super::diffusion::GenerationOutput;

use super::Checkpoint;
use crate::tensor::{Device, HostTensor};
use crate::{Error, Shared};
use furiosa_opt_engine::diffusion::minimax_h3 as engine;
use furiosa_opt_engine::residency::{SharedDevice, block_on};
use furiosa_opt_models::tensor::memory::Dtype;
use numpy::IntoPyArray;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use std::{
    collections::HashSet,
    sync::{Arc, Mutex, PoisonError},
    thread::{self, ThreadId},
};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(normalize_metadata, module)?)?;
    module.add_class::<Component>()?;
    module.add_class::<Pipeline>()?;
    module.add_class::<Transformer>()?;
    module.add_class::<TextEncoder>()?;
    module.add_class::<VideoDecoder>()?;
    module.add_class::<AudioDecoder>()?;
    module.add_class::<PreparedStep>()?;
    module.add_class::<Output>()?;
    module.add_class::<PreparedText>()?;
    module.add_class::<Encoded>()?;
    module.add_class::<PreparedAudio>()?;
    module.add_class::<AudioOutput>()?;
    module.add_class::<PreparedVideo>()?;
    module.add_class::<VideoDecoding>()?;
    Ok(())
}

#[gen_stub_pyfunction(module = "furiosa_opt_engine.diffusion._native")]
#[pyfunction]
fn normalize_metadata(py: Python<'_>, data: &Bound<'_, PyDict>) -> PyResult<Py<PyDict>> {
    macro_rules! field {
        ($name:literal, $type:ty) => {
            data.get_item($name)?
                .ok_or_else(|| PyValueError::new_err(concat!("missing ", $name)))?
                .extract::<$type>()?
        };
    }

    let layout = field!("video_layout", Option<(Vec<usize>, usize, usize)>);
    let normalized = engine::FrameworkMetadata {
        sequence: field!("sequence", usize),
        text_rows: field!("text_rows", Vec<usize>),
        audio_rows: field!("audio_rows", Vec<usize>),
        video_rows: field!("video_rows", Vec<usize>),
        selected_video: field!("selected_video", Vec<usize>),
        bounds: field!("bounds", Vec<usize>),
        max_seqlen_q: field!("max_seqlen_q", usize),
        requests: field!("requests", usize),
        refiner_bounds: field!("refiner_bounds", Vec<usize>),
        refiner_max_seqlen_q: field!("refiner_max_seqlen_q", usize),
        unique_timesteps: field!("unique_timesteps", Vec<f32>),
        inverse_indices: field!("inverse_indices", Vec<usize>),
        token_tags: field!("token_tags", Vec<i64>),
        video_update_mask: field!("video_update_mask", Vec<bool>),
        audio_update_mask: field!("audio_update_mask", Option<Vec<bool>>),
        skip_mask_out_condition: field!("skip_mask_out_condition", bool),
        video_layout: layout.map(|(grid, start, spans)| engine::VideoLayout { grid, start, spans }),
        has_rope_table: field!("has_rope_table", bool),
    }
    .normalize()
    .map_err(|error| PyValueError::new_err(error.to_string()))?;
    let result = PyDict::new(py);
    result.set_item("text_rows", normalized.text_rows)?;
    result.set_item("audio_rows", normalized.audio_rows)?;
    result.set_item("video_rows", normalized.video_rows)?;
    result.set_item("selected_video", normalized.selected_video)?;
    result.set_item("bounds", normalized.bounds)?;
    result.set_item("times", (normalized.times[0], normalized.times[1]))?;
    result.set_item("video_mask", normalized.video_mask)?;
    result.set_item("audio_mask", normalized.audio_mask)?;
    Ok(result.unbind())
}

fn object(
    py: Python<'_>,
    pipeline: Arc<engine::Pipeline>,
    context: Shared,
) -> PyResult<Py<Pipeline>> {
    Py::new(
        py,
        (
            Pipeline,
            Component {
                pipeline,
                context,
                callers: Arc::default(),
            },
        ),
    )
}

/// Shared ownership and placement of a pipeline or any of its component views.
#[gen_stub_pyclass]
#[pyclass(frozen, subclass, module = "furiosa_opt_engine.diffusion._native")]
#[derive(Clone)]
pub(super) struct Component {
    pipeline: Arc<engine::Pipeline>,
    context: Shared,
    callers: Arc<Mutex<HashSet<ThreadId>>>,
}

impl Component {
    fn admit(&self) -> PyResult<Admission> {
        let thread = thread::current().id();
        let mut callers = self.callers.lock().unwrap_or_else(PoisonError::into_inner);
        if !callers.insert(thread) {
            return Err(reentry());
        }
        Ok(Admission {
            callers: Arc::clone(&self.callers),
            thread,
        })
    }
}

// A synchronous Python call cannot wait for a handle that the same caller still owns.
// Each thread enters independently. The engine continues to serialize the actual device work.
struct Admission {
    callers: Arc<Mutex<HashSet<ThreadId>>>,
    thread: ThreadId,
}

impl Admission {
    fn transfer(&mut self) -> PyResult<()> {
        let thread = thread::current().id();
        if thread != self.thread {
            let mut callers = self.callers.lock().unwrap_or_else(PoisonError::into_inner);
            if !callers.insert(thread) {
                return Err(reentry());
            }
            callers.remove(&self.thread);
            self.thread = thread;
        }
        Ok(())
    }
}

impl Drop for Admission {
    fn drop(&mut self) {
        self.callers
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.thread);
    }
}

// Drop the device work before releasing the Python thread's admission.
struct Admitted<T> {
    work: T,
    admission: Admission,
}

type AdmittedStep<T> = Admitted<(T, Arc<engine::Pipeline>)>;

impl<T> Admitted<T> {
    fn submit<U>(
        mut self,
        forward: impl FnOnce(T) -> Result<U, Error>,
    ) -> Result<Admitted<U>, Error> {
        self.admission.transfer()?;
        let Self { work, admission } = self;
        Ok(Admitted {
            work: forward(work)?,
            admission,
        })
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Component {
    /// The original device; every view retains it even after the pipeline object is dropped.
    #[getter]
    fn device(&self) -> Device {
        Device(self.context.clone())
    }

    /// Return this view on the device it already owns.
    #[gen_stub(override_return_type(type_repr = "typing.Self", imports = ("typing",)))]
    fn to_hbm<'py>(slf: Bound<'py, Self>, device: &Device) -> PyResult<Bound<'py, Self>> {
        if !Arc::ptr_eq(&slf.borrow().context, &device.0) {
            return Err(PyNotImplementedError::new_err(
                "these weights stay on the device they loaded onto",
            ));
        }
        Ok(slf)
    }

    /// H3 keeps its resident components on their original device.
    #[gen_stub(override_return_type(type_repr = "typing.Self", imports = ("typing",)))]
    fn to_host(slf: Bound<'_, Self>) -> PyResult<Bound<'_, Self>> {
        Err(PyNotImplementedError::new_err(format!(
            "{} weights stay on the device they loaded onto",
            slf.get_type().name()?,
        )))
    }

    /// The pipeline has already prepared and pinned its streamed host sources.
    #[gen_stub(override_return_type(type_repr = "typing.Self", imports = ("typing",)))]
    fn pin(slf: Bound<'_, Self>) -> Bound<'_, Self> {
        slf
    }
}

/// The complete four-chip H3 pipeline, with one serialized request memo and streamed encoder.
#[gen_stub_pyclass]
#[pyclass(
    frozen,
    extends = Component,
    name = "H3Pipeline",
    module = "furiosa_opt_engine.diffusion._native"
)]
pub(super) struct Pipeline;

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

/// Transformer evaluations and optional retained rows, with solver updates in the framework.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct Transformer;

#[gen_stub_pymethods]
#[pymethods]
impl Transformer {
    /// Check host operands and upload them, retaining exclusive staging.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (*, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    fn prepare(
        slf: PyRef<'_, Self>,
        prompt: &HostTensor,
        video: &HostTensor,
        audio: &HostTensor,
        positions: &HostTensor,
        times: (f32, f32),
        text_rows: Vec<usize>,
        audio_rows: Vec<usize>,
        video_rows: Vec<usize>,
        selected_video: Vec<usize>,
        bounds: Vec<usize>,
        video_mask: Vec<bool>,
        audio_mask: Vec<bool>,
    ) -> Result<PreparedStep, Error> {
        let prompt_shape = tensor_shape::<2>(prompt, Dtype::BF16, "prompt")?;
        let video_shape = tensor_shape::<2>(video, Dtype::F32, "video")?;
        let audio_shape = tensor_shape::<2>(audio, Dtype::F32, "audio")?;
        let [sequence, _] = video_shape;
        if tensor_shape::<2>(positions, Dtype::F64, "positions")? != [sequence, 3] {
            return Err(PyValueError::new_err("positions must be [sequence, 3] FP64").into());
        }
        let values = engine::Input {
            text_rows,
            audio_rows,
            video_rows,
            selected_video,
            bounds,
            sequence,
            prompt: prompt
                .buffer
                .chunks_exact(2)
                .map(|bytes| {
                    furiosa_opt_std::prelude::bf16::from_bits(u16::from_le_bytes(
                        bytes.try_into().unwrap(),
                    ))
                })
                .collect(),
            prompt_shape,
            positions: positions
                .buffer
                .chunks_exact(24)
                .map(|bytes| {
                    std::array::from_fn(|axis| {
                        let start = axis * 8;
                        f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
                    })
                })
                .collect(),
            times: [times.0, times.1],
            video: floats(video)?,
            video_shape,
            audio: floats(audio)?,
            audio_shape,
            video_mask,
            audio_mask,
        };
        let py = slf.py();
        let component = slf.into_super();
        let admission = component.admit()?;
        let pipeline = Arc::clone(&component.pipeline);
        let call = py.detach(|| block_on(pipeline.prepare(values)))?;
        Ok(PreparedStep {
            call: Mutex::new(Some(Admitted {
                work: (call, pipeline),
                admission,
            })),
        })
    }

    /// Start a new generation after the preceding call/result has retired.
    fn reset_cache(slf: PyRef<'_, Self>) -> Result<(), Error> {
        let py = slf.py();
        let component = slf.into_super();
        let _admission = component.admit()?;
        let pipeline = Arc::clone(&component.pipeline);
        py.detach(|| block_on(pipeline.reset_cache()))?;
        Ok(())
    }
}

/// Uploaded transformer operands. Each prepared call can be consumed exactly once.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct PreparedStep {
    call: Mutex<Option<AdmittedStep<engine::PreparedStep>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedStep {
    fn forward(&self, py: Python<'_>) -> Result<Output, Error> {
        let result = take(&self.call)?
            .submit(|(call, pipeline)| Ok((py.detach(|| block_on(call.forward()))?, pipeline)))?;
        Ok(Output {
            result: Mutex::new(Some(result)),
        })
    }

    /// Callback errors retain their Python identity and leave no published cache.
    #[pyo3(signature = (decide, /))]
    fn forward_cached(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Callable[[tuple[float, float] | None], bool]", imports = ("collections.abc",)))]
        decide: Py<PyAny>,
    ) -> Result<Output, Error> {
        if !decide.bind(py).is_callable() {
            return Err(PyTypeError::new_err("TeaCache decision must be callable").into());
        }
        let result = take(&self.call)?.submit(|(call, pipeline)| {
            let mut callback_error = None;
            let result = py.detach(|| {
                block_on(call.forward_cached(|means| {
                    Python::attach(|py| decide.call1(py, (means,))?.extract::<bool>(py)).map_err(
                        |error| {
                            callback_error = Some(error);
                            std::io::Error::other("TeaCache decision callback failed")
                        },
                    )
                }))
            });
            if let Some(error) = callback_error {
                return Err(error.into());
            }
            Ok((result?, pipeline))
        })?;
        Ok(Output {
            result: Mutex::new(Some(result)),
        })
    }
}

/// Accepted device velocities; waiting retains both staging admission and unpublished cache.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct Output {
    result: Mutex<Option<AdmittedStep<engine::Output>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Output {
    fn wait(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let result = self.result.lock().unwrap_or_else(PoisonError::into_inner);
            block_on(result.as_ref().ok_or_else(consumed)?.work.0.wait()).map_err(Error::from)
        })
    }

    /// Consume device results into host FP32 NumPy tensors using the Rust gather contract.
    #[gen_stub(override_return_type(type_repr = "tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32]]", imports = ("numpy", "numpy.typing")))]
    fn to_host(&self, py: Python<'_>) -> Result<(Py<PyAny>, Py<PyAny>), Error> {
        let Admitted {
            work: (output, pipeline),
            admission: _admission,
        } = take(&self.result)?;
        let output = py.detach(|| block_on(output.to_host()))?;
        let result = (|| {
            Ok((
                fp32(py, output.video, &output.video_shape)?,
                fp32(py, output.audio, &output.audio_shape)?,
            ))
        })();
        if result.is_err() {
            let _ = py.detach(|| block_on(pipeline.reset_cache()));
        }
        result
    }
}

/// The first 50 text layers before final normalization, on the pipeline's same four chips.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct TextEncoder;

#[gen_stub_pymethods]
#[pymethods]
impl TextEncoder {
    #[pyo3(signature = (input_ids, **media))]
    fn prepare(
        slf: PyRef<'_, Self>,
        input_ids: &Bound<'_, PyAny>,
        media: Option<&Bound<'_, PyDict>>,
    ) -> Result<PreparedText, Error> {
        prepare_text(slf, input_ids, media)
    }

    /// Streaming places each layer before its call; the framework has nothing to move here.
    fn load_to_device(&self) {}
}

fn prepare_text(
    slf: PyRef<'_, TextEncoder>,
    input_ids: &Bound<'_, PyAny>,
    media: Option<&Bound<'_, PyDict>>,
) -> Result<PreparedText, Error> {
    if media.is_some_and(|media| media.values().iter().any(|value| !value.is_none())) {
        return Err(PyNotImplementedError::new_err(
            "the engine encodes text; image and video inputs are not served",
        )
        .into());
    }
    let ids = host(input_ids)?;
    if ids.shape.len() != 1 || ids.shape[0] == 0 || !matches!(ids.dtype, Dtype::I32 | Dtype::I64) {
        return Err(
            PyValueError::new_err("input_ids must be a non-empty 1-D integer tensor").into(),
        );
    }
    let tokens = ids
        .buffer
        .chunks_exact(ids.dtype.size())
        .map(|bytes| {
            let value = match ids.dtype {
                Dtype::I32 => i64::from(i32::from_le_bytes(bytes.try_into().unwrap())),
                Dtype::I64 => i64::from_le_bytes(bytes.try_into().unwrap()),
                _ => unreachable!("integer dtype checked above"),
            };
            i32::try_from(value).map_err(|_| PyValueError::new_err("token ID exceeds int32"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let py = slf.py();
    let component = slf.into_super();
    let admission = component.admit()?;
    let pipeline = Arc::clone(&component.pipeline);
    let call = py.detach(|| block_on(pipeline.prepare_text(&tokens)))?;
    Ok(PreparedText {
        call: Mutex::new(Some(Admitted {
            work: call,
            admission,
        })),
        tokens: tokens.len(),
    })
}

#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct PreparedText {
    call: Mutex<Option<Admitted<engine::PreparedText>>>,
    tokens: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedText {
    fn forward(&self, py: Python<'_>) -> Result<Encoded, Error> {
        let rows = take(&self.call)?
            .submit(|call| py.detach(|| block_on(call.forward())).map_err(Error::from))?;
        Ok(Encoded {
            rows: Mutex::new(Some(rows)),
            tokens: self.tokens,
        })
    }
}

/// Device encoder rows, before final normalization.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct Encoded {
    rows: Mutex<Option<Admitted<engine::Encoded>>>,
    tokens: usize,
}

#[gen_stub_pymethods]
#[pymethods]
impl Encoded {
    fn wait(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let rows = self.rows.lock().unwrap_or_else(PoisonError::into_inner);
            block_on(rows.as_ref().ok_or_else(consumed)?.work.wait()).map_err(Error::from)
        })
    }

    /// Consume into a uint16 NumPy tensor of BF16 bits, preserving every bit for the framework.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.uint16]", imports = ("numpy", "numpy.typing")))]
    fn to_host(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        let Admitted {
            work: rows,
            admission: _admission,
        } = take(&self.rows)?;
        let rows = py.detach(|| block_on(rows.to_host()))?;
        let bits: Vec<u16> = rows.into_iter().map(|value| value.to_bits()).collect();
        Ok(bits
            .into_pyarray(py)
            .call_method1("reshape", ((self.tokens, 5120),))?
            .unbind())
    }
}

/// The original video decoder, tile order and stitching, with optional last-frame trimming.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct VideoDecoder;

#[gen_stub_pymethods]
#[pymethods]
impl VideoDecoder {
    #[pyo3(signature = (z, frame_num=None, process_image=false))]
    fn prepare(
        slf: PyRef<'_, Self>,
        z: &Bound<'_, PyAny>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<PreparedVideo, Error> {
        let host = host(z)?;
        let values = floats(&host)?;
        let py = slf.py();
        let component = slf.into_super();
        let admission = component.admit()?;
        let pipeline = Arc::clone(&component.pipeline);
        let call = py.detach(|| {
            block_on(pipeline.prepare_video(&host.shape, values, frame_num, process_image))
        })?;
        Ok(PreparedVideo {
            call: Mutex::new(Some(Admitted {
                work: call,
                admission,
            })),
        })
    }
}

/// The original stereo audio decoder, returning channel-major FP32 waveform samples.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct AudioDecoder;

#[gen_stub_pymethods]
#[pymethods]
impl AudioDecoder {
    fn prepare(slf: PyRef<'_, Self>, z: &Bound<'_, PyAny>) -> Result<PreparedAudio, Error> {
        let host = host(z)?;
        let values = floats(&host)?;
        let py = slf.py();
        let component = slf.into_super();
        let admission = component.admit()?;
        let pipeline = Arc::clone(&component.pipeline);
        let call = py.detach(|| block_on(pipeline.prepare_audio(&host.shape, &values)))?;
        Ok(PreparedAudio {
            call: Mutex::new(Some(Admitted {
                work: call,
                admission,
            })),
        })
    }
}

#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct PreparedAudio {
    call: Mutex<Option<Admitted<engine::PreparedAudio>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedAudio {
    fn forward(&self, py: Python<'_>) -> Result<AudioOutput, Error> {
        let waveform = take(&self.call)?
            .submit(|call| py.detach(|| block_on(call.forward())).map_err(Error::from))?;
        Ok(AudioOutput {
            waveform: Mutex::new(Some(waveform)),
        })
    }
}

/// Accepted device waveform; host conversion removes only the original per-channel padding.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct AudioOutput {
    waveform: Mutex<Option<Admitted<engine::AudioOutput>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl AudioOutput {
    fn wait(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let waveform = self.waveform.lock().unwrap_or_else(PoisonError::into_inner);
            block_on(waveform.as_ref().ok_or_else(consumed)?.work.wait()).map_err(Error::from)
        })
    }

    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn to_host(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        let Admitted {
            work: waveform,
            admission: _admission,
        } = take(&self.waveform)?;
        let decoded = py.detach(|| block_on(waveform.to_host()))?;
        fp32(py, decoded.values, &decoded.shape).map_err(Into::into)
    }
}

#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct PreparedVideo {
    call: Mutex<Option<Admitted<engine::PreparedVideo>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedVideo {
    fn forward(&self, py: Python<'_>) -> Result<VideoDecoding, Error> {
        let stream = take(&self.call)?
            .submit(|call| py.detach(|| block_on(call.forward())).map_err(Error::from))?;
        Ok(VideoDecoding {
            stream: Mutex::new(Some(stream)),
        })
    }
}

/// Ongoing two-slot video decoding. Final frames require ordered CPU download and stitching.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_engine.diffusion._native")]
pub(super) struct VideoDecoding {
    stream: Mutex<Option<Admitted<engine::VideoDecoding>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl VideoDecoding {
    /// Wait for the currently submitted group; this does not produce or advance final frames.
    fn wait(&self, py: Python<'_>) -> Result<(), Error> {
        py.detach(|| {
            let stream = self.stream.lock().unwrap_or_else(PoisonError::into_inner);
            block_on(stream.as_ref().ok_or_else(consumed)?.work.wait()).map_err(Error::from)
        })
    }

    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn to_host(&self, py: Python<'_>) -> Result<Py<PyAny>, Error> {
        let Admitted {
            work: stream,
            admission: _admission,
        } = take(&self.stream)?;
        let decoded = py.detach(|| block_on(stream.to_host()))?;
        fp32(py, decoded.values, &decoded.shape).map_err(Into::into)
    }
}

fn consumed() -> PyErr {
    PyRuntimeError::new_err("H3 prepared call or device result has already been consumed")
}

fn reentry() -> PyErr {
    PyRuntimeError::new_err(
        "cannot reenter an H3 pipeline while this thread holds a prepared call or device result",
    )
}

fn take<T>(slot: &Mutex<Option<T>>) -> PyResult<T> {
    slot.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .ok_or_else(consumed)
}

fn host(value: &Bound<'_, PyAny>) -> PyResult<HostTensor> {
    let host = if let Ok(host) = value.extract::<PyRef<'_, HostTensor>>() {
        HostTensor {
            buffer: host.buffer.to_vec().into(),
            shape: host.shape.clone(),
            dtype: host.dtype,
        }
    } else {
        HostTensor::from_dlpack(value)?
    };
    let bytes = host
        .shape
        .iter()
        .try_fold(host.dtype.size(), |size, &axis| size.checked_mul(axis));
    if bytes != Some(host.buffer.len()) {
        return Err(PyValueError::new_err(
            "host tensor bytes must match its shape and dtype",
        ));
    }
    Ok(host)
}

fn tensor_shape<const N: usize>(
    tensor: &HostTensor,
    dtype: Dtype,
    name: &str,
) -> PyResult<[usize; N]> {
    let bytes = tensor
        .shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    if tensor.dtype != dtype || bytes != Some(tensor.buffer.len()) {
        return Err(PyValueError::new_err(format!(
            "{name} must hold contiguous {dtype:?} values"
        )));
    }
    tensor
        .shape
        .as_slice()
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

fn floats(host: &HostTensor) -> PyResult<Vec<f32>> {
    if host.dtype != Dtype::F32 {
        return Err(PyValueError::new_err(
            "decoder latents must be host float32",
        ));
    }
    Ok(host
        .buffer
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

fn fp32(py: Python<'_>, values: Vec<f32>, shape: &[usize]) -> PyResult<Py<PyAny>> {
    values
        .into_pyarray(py)
        .call_method1("reshape", (shape.to_vec(),))
        .map(Bound::unbind)
}
