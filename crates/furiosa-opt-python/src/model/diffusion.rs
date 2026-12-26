//! Diffusion root and component views retaining one placed pipeline and device context.

use super::Checkpoint;
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::diffusion::{self, SharedDevice, block_on};
use furiosa_opt_models::{self as root, Dtype};
use numpy::IntoPyArray;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyfunction, gen_stub_pymethods};
use std::{
    collections::{BTreeMap, HashSet},
    sync::{Arc, Mutex, PoisonError},
    thread::{self, ThreadId},
};

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(normalize_metadata, module)?)?;
    module.add_class::<Component>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<Text>()?;
    module.add_class::<VideoVae>()?;
    module.add_class::<AudioVae>()?;
    module.add_class::<PreparedStep>()?;
    module.add_class::<StepOutput>()?;
    module.add_class::<PreparedText>()?;
    module.add_class::<Encoded>()?;
    module.add_class::<PreparedAudio>()?;
    module.add_class::<AudioOutput>()?;
    module.add_class::<PreparedVideo>()?;
    module.add_class::<VideoDecoding>()?;
    Ok(())
}

#[gen_stub_pyfunction(module = "engine.diffusion")]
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
    let normalized = diffusion::FrameworkMetadata {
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
        video_layout: layout.map(|(grid, start, spans)| diffusion::VideoLayout {
            grid,
            start,
            spans,
        }),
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

enum DiffusionMemory {
    Storage(root::Diffusion<root::Storage>),
    Host {
        config: diffusion::Config,
        inner: Mutex<Option<root::Diffusion<root::Host>>>,
    },
    Hbm {
        inner: root::Diffusion<root::Hbm>,
        device: Device,
        callers: Arc<Mutex<HashSet<ThreadId>>>,
    },
}

/// Diffusion pipeline root (`Diffusion[Storage]`, `Diffusion[Host]`, or `Diffusion[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and exposes component views in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Diffusion(DiffusionMemory);

impl Diffusion {
    fn config(&self) -> &diffusion::Config {
        match &self.0 {
            DiffusionMemory::Storage(model) => model.config(),
            DiffusionMemory::Host { config, .. } => config,
            DiffusionMemory::Hbm { inner, .. } => inner.config(),
        }
    }

    fn hbm(
        &self,
    ) -> PyResult<(
        &root::Diffusion<root::Hbm>,
        &Device,
        &Arc<Mutex<HashSet<ThreadId>>>,
    )> {
        match &self.0 {
            DiffusionMemory::Hbm {
                inner,
                device,
                callers,
            } => Ok((inner, device, callers)),
            DiffusionMemory::Storage(_) | DiffusionMemory::Host { .. } => Err(
                PyTypeError::new_err("diffusion pipeline is not in HBM; call to_hbm(device) first"),
            ),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Diffusion {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents in
    /// `Storage`, reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The checkpoint names no diffusion pipeline or a document is malformed.
    ///     NotImplementedError: The registry refuses the pipeline architecture.
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Diffusion[Storage]"))]
    fn open(checkpoint: &Checkpoint) -> Result<Self, Error> {
        let inner = root::Diffusion::<root::Storage>::open(&checkpoint.0)?;
        Ok(Self(DiffusionMemory::Storage(inner)))
    }

    /// The chips the diffusion pipeline runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.config().chips
    }

    /// Optional noise-schedule boundary separating denoiser experts.
    #[getter]
    fn boundary(&self) -> Option<f32> {
        self.config().boundary
    }

    /// Maximum number of concurrent sequences this pipeline serves, or `None` while not in `Hbm`.
    #[getter]
    fn max_num_seqs(&self) -> Option<usize> {
        match &self.0 {
            DiffusionMemory::Hbm { inner, .. } => Some(inner.max_num_seqs()),
            DiffusionMemory::Storage(_) | DiffusionMemory::Host { .. } => None,
        }
    }

    /// Stage this diffusion pipeline's weights from `Storage` into host memory.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is already in `Host`.
    ///     NotImplementedError: HBM-resident pipeline weights stay on the device they loaded onto.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    #[gen_stub(override_return_type(type_repr = "Diffusion[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        match &self.0 {
            DiffusionMemory::Storage(model) => {
                let host = py.detach(|| model.to_host())?;
                Ok(Self(DiffusionMemory::Host {
                    config: *host.config(),
                    inner: Mutex::new(Some(host)),
                }))
            }
            DiffusionMemory::Host { .. } => {
                Err(PyTypeError::new_err("diffusion pipeline is already in Host").into())
            }
            DiffusionMemory::Hbm { .. } => Err(PyNotImplementedError::new_err(
                "diffusion pipeline weights stay on the device they loaded onto",
            )
            .into()),
        }
    }

    /// Load this diffusion pipeline's weights from `Storage` or `Host` onto `device`.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     NotImplementedError: `device` does not match the pipeline's required placement.
    ///     RuntimeError: The device fails or host weights were already placed.
    #[gen_stub(override_return_type(type_repr = "Diffusion[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let loaded = match &self.0 {
            DiffusionMemory::Storage(model) => {
                let shared =
                    py.detach(|| SharedDevice::new(device.shared.clone(), |cx| &mut cx.device));
                py.detach(|| model.to_hbm(shared))?
            }
            DiffusionMemory::Host { inner, .. } => {
                let shared =
                    py.detach(|| SharedDevice::new(device.shared.clone(), |cx| &mut cx.device));
                let host = {
                    let mut host = inner.lock().unwrap_or_else(PoisonError::into_inner);
                    let staged = host.as_ref().ok_or_else(|| {
                        PyRuntimeError::new_err(
                            "diffusion host weights have already been placed on a device",
                        )
                    })?;
                    staged.check_placement(shared.placement())?;
                    host.take().expect("checked present above")
                };
                py.detach(|| host.to_hbm(shared))?
            }
            DiffusionMemory::Hbm { .. } => {
                return Err(PyTypeError::new_err("diffusion pipeline is already in HBM").into());
            }
        };
        Ok(Self(DiffusionMemory::Hbm {
            inner: loaded,
            device: device.clone(),
            callers: Arc::default(),
        }))
    }

    /// Text encoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.Text"))]
    fn text(&self, py: Python<'_>) -> PyResult<Py<Text>> {
        let (inner, device, callers) = self.hbm()?;
        Py::new(
            py,
            (
                Text(inner.text()),
                Component {
                    device: device.clone(),
                    callers: Arc::clone(callers),
                },
            ),
        )
    }

    /// Named denoiser expert views retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "dict[str, diffusion.Denoiser]"))]
    fn experts(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<Denoiser>>> {
        let (inner, device, callers) = self.hbm()?;
        inner
            .experts()
            .into_iter()
            .map(|(name, denoiser)| {
                let component = Component {
                    device: device.clone(),
                    callers: Arc::clone(callers),
                };
                Ok((name, Py::new(py, (Denoiser(denoiser), component))?))
            })
            .collect()
    }

    /// Video VAE decoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.VideoVae"))]
    fn video(&self, py: Python<'_>) -> PyResult<Py<VideoVae>> {
        let (inner, device, callers) = self.hbm()?;
        Py::new(
            py,
            (
                VideoVae(inner.video()),
                Component {
                    device: device.clone(),
                    callers: Arc::clone(callers),
                },
            ),
        )
    }

    /// Optional audio VAE decoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.AudioVae | None"))]
    fn audio(&self, py: Python<'_>) -> PyResult<Option<Py<AudioVae>>> {
        let (inner, device, callers) = self.hbm()?;
        inner
            .audio()
            .map(|audio| {
                let component = Component {
                    device: device.clone(),
                    callers: Arc::clone(callers),
                };
                Py::new(py, (AudioVae(audio), component))
            })
            .transpose()
    }
}

/// Shared ownership and placement of a placed diffusion pipeline's component views.
#[gen_stub_pyclass]
#[pyclass(frozen, subclass, module = "engine.diffusion")]
#[derive(Clone)]
pub(super) struct Component {
    device: Device,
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
// Each thread enters independently. The shared device context still serializes the device work.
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

type AdmittedStep<T> = Admitted<(T, diffusion::Denoiser)>;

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
        self.device.clone()
    }

    /// Return this view on the device it already owns.
    #[gen_stub(override_return_type(type_repr = "typing.Self", imports = ("typing",)))]
    fn to_hbm<'py>(slf: Bound<'py, Self>, device: &Device) -> PyResult<Bound<'py, Self>> {
        if !Arc::ptr_eq(&slf.borrow().device.shared, &device.shared) {
            return Err(PyNotImplementedError::new_err(
                "these weights stay on the device they loaded onto",
            ));
        }
        Ok(slf)
    }

    /// Resident diffusion components stay on their original device.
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

/// Denoiser evaluations and optional retained rows, with solver updates in the framework.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct Denoiser(diffusion::Denoiser);

#[gen_stub_pymethods]
#[pymethods]
impl Denoiser {
    /// Check host operands and upload them, retaining exclusive staging.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (*, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    fn prepare(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Host]", imports = ("engine",)))]
        prompt: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Host]", imports = ("engine",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Host]", imports = ("engine",)))]
        audio: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.Host]", imports = ("engine",)))]
        positions: &Tensor,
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
        let py = slf.py();
        let prompt_bytes = prompt.read_host_bytes(py)?;
        let position_bytes = positions.read_host_bytes(py)?;
        let values = diffusion::StepInput {
            text_rows,
            audio_rows,
            video_rows,
            selected_video,
            bounds,
            sequence,
            prompt: prompt_bytes
                .chunks_exact(2)
                .map(|bytes| {
                    furiosa_opt_std::prelude::bf16::from_bits(u16::from_le_bytes(
                        bytes.try_into().unwrap(),
                    ))
                })
                .collect(),
            prompt_shape,
            positions: position_bytes
                .chunks_exact(24)
                .map(|bytes| {
                    std::array::from_fn(|axis| {
                        let start = axis * 8;
                        f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
                    })
                })
                .collect(),
            times: [times.0, times.1],
            video: floats(py, video)?,
            video_shape,
            audio: floats(py, audio)?,
            audio_shape,
            video_mask,
            audio_mask,
        };
        let denoiser = slf.0.clone();
        let component = slf.into_super();
        let admission = component.admit()?;
        let call = py.detach(|| block_on(denoiser.prepare(values)))?;
        Ok(PreparedStep {
            call: Mutex::new(Some(Admitted {
                work: (call, denoiser),
                admission,
            })),
        })
    }

    /// Start a new generation after the preceding call/result has retired.
    fn reset_cache(slf: PyRef<'_, Self>) -> Result<(), Error> {
        let denoiser = slf.0.clone();
        let py = slf.py();
        let component = slf.into_super();
        let _admission = component.admit()?;
        py.detach(|| block_on(denoiser.reset_cache()))?;
        Ok(())
    }
}

/// Uploaded denoiser operands. Each prepared call can be consumed exactly once.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct PreparedStep {
    call: Mutex<Option<AdmittedStep<diffusion::PreparedStep>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedStep {
    fn forward(&self, py: Python<'_>) -> Result<StepOutput, Error> {
        let result = take(&self.call)?
            .submit(|(call, denoiser)| Ok((py.detach(|| block_on(call.forward()))?, denoiser)))?;
        Ok(StepOutput {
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
    ) -> Result<StepOutput, Error> {
        if !decide.bind(py).is_callable() {
            return Err(PyTypeError::new_err("TeaCache decision must be callable").into());
        }
        let result = take(&self.call)?.submit(|(call, denoiser)| {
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
            Ok((result?, denoiser))
        })?;
        Ok(StepOutput {
            result: Mutex::new(Some(result)),
        })
    }
}

/// Accepted device velocities; waiting retains both staging admission and unpublished cache.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct StepOutput {
    result: Mutex<Option<AdmittedStep<diffusion::StepOutput>>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl StepOutput {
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
            work: (output, denoiser),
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
            let _ = py.detach(|| block_on(denoiser.reset_cache()));
        }
        result
    }
}

/// Text encoder layers on the pipeline's shared device context.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct Text(diffusion::Text);

#[gen_stub_pymethods]
#[pymethods]
impl Text {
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
    slf: PyRef<'_, Text>,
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
    let (_, shape, dtype) = ids.as_host()?;
    if shape.len() != 1 || shape[0] == 0 || !matches!(dtype, Dtype::I32 | Dtype::I64) {
        return Err(
            PyValueError::new_err("input_ids must be a non-empty 1-D integer tensor").into(),
        );
    }
    let py = slf.py();
    let id_bytes = ids.read_host_bytes(py)?;
    let tokens = id_bytes
        .chunks_exact(dtype.size())
        .map(|bytes| {
            let value = match dtype {
                Dtype::I32 => i64::from(i32::from_le_bytes(bytes.try_into().unwrap())),
                Dtype::I64 => i64::from_le_bytes(bytes.try_into().unwrap()),
                _ => unreachable!("integer dtype checked above"),
            };
            i32::try_from(value).map_err(|_| PyValueError::new_err("token ID exceeds int32"))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let text = slf.0.clone();
    let component = slf.into_super();
    let admission = component.admit()?;
    let call = py.detach(|| block_on(text.prepare(&tokens)))?;
    Ok(PreparedText {
        call: Mutex::new(Some(Admitted {
            work: call,
            admission,
        })),
        tokens: tokens.len(),
    })
}

#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct PreparedText {
    call: Mutex<Option<Admitted<diffusion::PreparedText>>>,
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
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct Encoded {
    rows: Mutex<Option<Admitted<diffusion::Encoded>>>,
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

/// Video VAE decoder, tile order, and stitching, with optional last-frame trimming.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct VideoVae(diffusion::VideoVae);

#[gen_stub_pymethods]
#[pymethods]
impl VideoVae {
    #[pyo3(signature = (z, frame_num=None, process_image=false))]
    fn prepare(
        slf: PyRef<'_, Self>,
        z: &Bound<'_, PyAny>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<PreparedVideo, Error> {
        let py = slf.py();
        let host = host(z)?;
        let (_, shape, _) = host.as_host()?;
        let shape = shape.to_vec();
        let values = floats(py, &host)?;
        let video = slf.0.clone();
        let component = slf.into_super();
        let admission = component.admit()?;
        let call =
            py.detach(|| block_on(video.prepare(&shape, values, frame_num, process_image)))?;
        Ok(PreparedVideo {
            call: Mutex::new(Some(Admitted {
                work: call,
                admission,
            })),
        })
    }
}

/// Audio VAE decoder, returning channel-major FP32 waveform samples.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct AudioVae(diffusion::AudioVae);

#[gen_stub_pymethods]
#[pymethods]
impl AudioVae {
    fn prepare(slf: PyRef<'_, Self>, z: &Bound<'_, PyAny>) -> Result<PreparedAudio, Error> {
        let py = slf.py();
        let host = host(z)?;
        let (_, shape, _) = host.as_host()?;
        let shape = shape.to_vec();
        let values = floats(py, &host)?;
        let audio = slf.0.clone();
        let component = slf.into_super();
        let admission = component.admit()?;
        let call = py.detach(|| block_on(audio.prepare(&shape, &values)))?;
        Ok(PreparedAudio {
            call: Mutex::new(Some(Admitted {
                work: call,
                admission,
            })),
        })
    }
}

#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct PreparedAudio {
    call: Mutex<Option<Admitted<diffusion::PreparedAudio>>>,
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
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct AudioOutput {
    waveform: Mutex<Option<Admitted<diffusion::AudioOutput>>>,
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
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct PreparedVideo {
    call: Mutex<Option<Admitted<diffusion::PreparedVideo>>>,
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
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct VideoDecoding {
    stream: Mutex<Option<Admitted<diffusion::VideoDecoding>>>,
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
    PyRuntimeError::new_err("prepared diffusion call or device result has already been consumed")
}

fn reentry() -> PyErr {
    PyRuntimeError::new_err(
        "cannot reenter a diffusion pipeline while this thread holds a prepared call or device result",
    )
}

fn take<T>(slot: &Mutex<Option<T>>) -> PyResult<T> {
    slot.lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take()
        .ok_or_else(consumed)
}

fn host(value: &Bound<'_, PyAny>) -> PyResult<Tensor> {
    let py = value.py();
    let host = if let Ok(host) = value.extract::<PyRef<'_, Tensor>>() {
        let (_, shape, dtype) = host.as_host()?;
        Tensor::from_host_buffer(host.read_host_bytes(py)?.into(), shape.to_vec(), dtype)
    } else {
        Tensor::from_dlpack(value)?
    };
    let (buffer, shape, dtype) = host.as_host()?;
    let bytes = shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    let len = buffer.lock().unwrap_or_else(PoisonError::into_inner).len();
    if bytes != Some(len) {
        return Err(PyValueError::new_err(
            "host tensor bytes must match its shape and dtype",
        ));
    }
    Ok(host)
}

fn tensor_shape<const N: usize>(tensor: &Tensor, dtype: Dtype, name: &str) -> PyResult<[usize; N]> {
    let (buffer, shape, tensor_dtype) = tensor.as_host()?;
    let bytes = shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    let len = buffer.lock().unwrap_or_else(PoisonError::into_inner).len();
    if tensor_dtype != dtype || bytes != Some(len) {
        return Err(PyValueError::new_err(format!(
            "{name} must hold contiguous {dtype:?} values"
        )));
    }
    shape
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

fn floats(py: Python<'_>, host: &Tensor) -> PyResult<Vec<f32>> {
    let (_, _, dtype) = host.as_host()?;
    if dtype != Dtype::F32 {
        return Err(PyValueError::new_err(
            "decoder latents must be host float32",
        ));
    }
    Ok(host
        .read_host_bytes(py)?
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
