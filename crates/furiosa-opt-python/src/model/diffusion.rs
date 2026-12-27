//! Diffusion root and component views retaining one placed pipeline and device context.
//!
//! A component's `forward` runs its host operands on the device to completion without the GIL and
//! returns NumPy arrays, so no call or result outlives it.

use super::Checkpoint;
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::{self as root, Dtype, diffusion};
use furiosa_opt_std::prelude::{self, Device as NpuDevice, bf16};
use numpy::IntoPyArray;
use pyo3::PyClass;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::{
    collections::{BTreeMap, HashSet},
    pin::pin,
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread, ThreadId},
};

type HostTensor = root::Tensor<root::host::Dram>;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Component>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<Text>()?;
    module.add_class::<VideoVae>()?;
    module.add_class::<AudioVae>()?;
    Ok(())
}

enum DiffusionMemory {
    Storage(root::Diffusion<root::host::Storage>),
    Host(root::Diffusion<root::host::Dram>),
    Hbm {
        inner: root::Diffusion,
        component: Component,
    },
}

/// Diffusion pipeline root (`Diffusion[Storage]`, `Diffusion[Host]`, or `Diffusion[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and exposes component views in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Diffusion(DiffusionMemory);

impl Diffusion {
    fn spec(&self) -> &diffusion::Spec {
        match &self.0 {
            DiffusionMemory::Storage(model) => model.spec(),
            DiffusionMemory::Host(model) => model.spec(),
            DiffusionMemory::Hbm { inner, .. } => inner.spec(),
        }
    }

    fn hbm(&self) -> PyResult<(&root::Diffusion, &Component)> {
        match &self.0 {
            DiffusionMemory::Hbm { inner, component } => Ok((inner, component)),
            DiffusionMemory::Storage(_) | DiffusionMemory::Host(_) => Err(PyTypeError::new_err(
                "diffusion pipeline is not in HBM; call to_hbm(device) first",
            )),
        }
    }

    fn wrap_component<T>(&self, py: Python<'_>, view: T) -> PyResult<Py<T>>
    where
        T: PyClass<BaseType = Component>,
    {
        let (_, component) = self.hbm()?;
        Py::new(py, (view, component.clone()))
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
        let inner = root::Diffusion::<root::host::Storage>::from_checkpoint(&checkpoint.0)?;
        Ok(Self(DiffusionMemory::Storage(inner)))
    }

    /// The chips the diffusion pipeline runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.spec().chips
    }

    /// Optional noise-schedule boundary separating denoiser experts.
    #[getter]
    fn boundary(&self) -> Option<f32> {
        self.spec().boundary
    }

    /// Maximum number of concurrent sequences this pipeline serves, or `None` while not in `Hbm`.
    #[getter]
    fn max_num_seqs(&self) -> Option<usize> {
        match &self.0 {
            DiffusionMemory::Hbm { inner, .. } => Some(inner.spec().max_num_seqs),
            DiffusionMemory::Storage(_) | DiffusionMemory::Host(_) => None,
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
                Ok(Self(DiffusionMemory::Host(host)))
            }
            DiffusionMemory::Host(_) => {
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
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Diffusion[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let inner = match &self.0 {
            DiffusionMemory::Storage(model) => py.detach(|| {
                let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
                model.to_device(&mut context.device)
            })?,
            DiffusionMemory::Host(model) => py.detach(|| {
                let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
                model.to_device(&mut context.device)
            })?,
            DiffusionMemory::Hbm { .. } => {
                return Err(PyTypeError::new_err("diffusion pipeline is already in HBM").into());
            }
        };
        Ok(Self(DiffusionMemory::Hbm {
            inner,
            component: Component {
                device: device.clone(),
                callers: Arc::default(),
            },
        }))
    }

    /// Text encoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.Text"))]
    fn text(&self, py: Python<'_>) -> PyResult<Py<Text>> {
        let (inner, _) = self.hbm()?;
        self.wrap_component(py, Text(inner.text()))
    }

    /// Named denoiser expert views retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "dict[str, diffusion.Denoiser]"))]
    fn experts(&self, py: Python<'_>) -> PyResult<BTreeMap<String, Py<Denoiser>>> {
        let (inner, _) = self.hbm()?;
        inner
            .experts()
            .into_iter()
            .map(|(name, denoiser)| Ok((name, self.wrap_component(py, Denoiser(denoiser))?)))
            .collect()
    }

    /// Video VAE decoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.VideoVae"))]
    fn video(&self, py: Python<'_>) -> PyResult<Py<VideoVae>> {
        let (inner, _) = self.hbm()?;
        self.wrap_component(py, VideoVae(inner.video()))
    }

    /// Optional audio VAE decoder view retaining this placed pipeline and its device context.
    #[gen_stub(override_return_type(type_repr = "diffusion.AudioVae | None"))]
    fn audio(&self, py: Python<'_>) -> PyResult<Option<Py<AudioVae>>> {
        let (inner, _) = self.hbm()?;
        inner
            .audio()
            .map(|audio| self.wrap_component(py, AudioVae(audio)))
            .transpose()
    }
}

/// Shared ownership and placement of a placed diffusion pipeline's component views.
///
/// `forward` returns once the device finished. It raises `ValueError` for operands the pipeline
/// refuses, and `RuntimeError` if the device fails or this thread already runs a call on it.
#[gen_stub_pyclass]
#[pyclass(frozen, subclass, module = "engine.diffusion")]
#[derive(Clone)]
pub(super) struct Component {
    device: Device,
    callers: Arc<Mutex<HashSet<ThreadId>>>,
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
}

impl Component {
    /// Runs `forward` on the pipeline's device without the GIL, under this thread's admission.
    fn run<T: Send>(
        &self,
        py: Python<'_>,
        forward: impl FnOnce(&mut NpuDevice) -> Result<T, Error> + Send,
    ) -> Result<T, Error> {
        let _admission = Admission::enter(&self.callers)?;
        py.detach(|| {
            let mut context = self
                .device
                .shared
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            forward(&mut context.device)
        })
    }
}

/// A thread's one running call on a pipeline. A nested call would wait for the device its own
/// caller holds; calls from other threads queue on the device instead.
struct Admission {
    callers: Arc<Mutex<HashSet<ThreadId>>>,
    thread: ThreadId,
}

impl Admission {
    fn enter(callers: &Arc<Mutex<HashSet<ThreadId>>>) -> PyResult<Self> {
        let thread = thread::current().id();
        let mut admitted = callers.lock().unwrap_or_else(PoisonError::into_inner);
        if !admitted.insert(thread) {
            return Err(PyRuntimeError::new_err(
                "cannot reenter a diffusion pipeline while this thread runs a call on it",
            ));
        }
        Ok(Self {
            callers: Arc::clone(callers),
            thread,
        })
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

/// Denoiser evaluations and optional retained rows, with solver updates in the framework.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct Denoiser(diffusion::Denoiser);

#[gen_stub_pymethods]
#[pymethods]
impl Denoiser {
    /// Evaluate one denoising step, computing every block and retaining no rows, and return the
    /// video and audio velocities of the selected rows, `[rows, width]` each.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (*, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    #[gen_stub(override_return_type(type_repr = "tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32]]", imports = ("numpy", "numpy.typing")))]
    fn forward(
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
    ) -> Result<(Py<PyAny>, Py<PyAny>), Error> {
        let input = Operands {
            prompt,
            video,
            audio,
            positions,
            times,
            text_rows,
            audio_rows,
            video_rows,
            selected_video,
            bounds,
            video_mask,
            audio_mask,
        }
        .read(slf.py())?;
        Self::step(&slf, |denoiser, device| {
            Ok(block_on(denoiser.forward(device, input))?)
        })
    }

    /// Evaluate one denoising step as `forward` does, retaining its rows for the next cached step.
    ///
    /// `decide` runs once, on this thread, with the mean distance to the prior step's probe and
    /// that probe's mean norm, or `None` without a prior step. `True` computes every block and
    /// `False` reuses the residual. An exception it raises reaches the caller unchanged and
    /// discards the retained rows.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (decide, /, *, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    #[gen_stub(override_return_type(type_repr = "tuple[numpy.typing.NDArray[numpy.float32], numpy.typing.NDArray[numpy.float32]]", imports = ("numpy", "numpy.typing")))]
    fn forward_cached(
        slf: PyRef<'_, Self>,
        #[gen_stub(override_type(type_repr = "collections.abc.Callable[[tuple[float, float] | None], bool]", imports = ("collections.abc",)))]
        decide: Py<PyAny>,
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
    ) -> Result<(Py<PyAny>, Py<PyAny>), Error> {
        if !decide.bind(slf.py()).is_callable() {
            return Err(PyTypeError::new_err("TeaCache decision must be callable").into());
        }
        let input = Operands {
            prompt,
            video,
            audio,
            positions,
            times,
            text_rows,
            audio_rows,
            video_rows,
            selected_video,
            bounds,
            video_mask,
            audio_mask,
        }
        .read(slf.py())?;
        Self::step(&slf, |denoiser, device| {
            let mut callback_error = None;
            let decide = |means: Option<(f32, f32)>| {
                Python::attach(|py| decide.call1(py, (means,))?.extract::<bool>(py)).map_err(
                    |error| {
                        callback_error = Some(error);
                        root::Error::Internal("TeaCache decision callback failed".into())
                    },
                )
            };
            let result = block_on(denoiser.forward_cached(device, input, decide));
            match callback_error {
                Some(error) => Err(error.into()),
                None => Ok(result?),
            }
        })
    }

    /// Discard the rows `forward_cached` retained, once a running step ends, for a new generation.
    fn reset_cache(slf: PyRef<'_, Self>) -> Result<(), Error> {
        let denoiser = &slf.0;
        let _admission = Admission::enter(&slf.as_super().callers)?;
        Ok(slf.py().detach(|| block_on(denoiser.reset_cache()))?)
    }
}

impl Denoiser {
    /// The NumPy velocities of the step `forward` runs. A failed conversion also discards the rows
    /// that step retained, as the framework never saw it end.
    fn step(
        slf: &PyRef<'_, Self>,
        forward: impl FnOnce(
            &diffusion::Denoiser,
            &mut NpuDevice,
        ) -> Result<diffusion::StepOutput, Error>
        + Send,
    ) -> Result<(Py<PyAny>, Py<PyAny>), Error> {
        let (py, denoiser) = (slf.py(), &slf.0);
        let output = slf.as_super().run(py, |device| forward(denoiser, device))?;
        let velocities = numpy(py, output.video, "float32")
            .and_then(|video| Ok((video, numpy(py, output.audio, "float32")?)));
        if velocities.is_err() {
            let _ = py.detach(|| block_on(denoiser.reset_cache()));
        }
        Ok(velocities?)
    }
}

/// One denoising step's operands as Python passes them.
struct Operands<'a> {
    prompt: &'a Tensor,
    video: &'a Tensor,
    audio: &'a Tensor,
    positions: &'a Tensor,
    times: (f32, f32),
    text_rows: Vec<usize>,
    audio_rows: Vec<usize>,
    video_rows: Vec<usize>,
    selected_video: Vec<usize>,
    bounds: Vec<usize>,
    video_mask: Vec<bool>,
    audio_mask: Vec<bool>,
}

impl Operands<'_> {
    /// Checks each tensor's dtype and rank and copies its values for the engine.
    fn read(self, py: Python<'_>) -> Result<diffusion::StepInput, Error> {
        let prompt_shape = tensor_shape::<2>(self.prompt, Dtype::Bf16, "prompt")?;
        let video_shape = tensor_shape::<2>(self.video, Dtype::F32, "video")?;
        let audio_shape = tensor_shape::<2>(self.audio, Dtype::F32, "audio")?;
        let [sequence, _] = video_shape;
        if tensor_shape::<2>(self.positions, Dtype::F64, "positions")? != [sequence, 3] {
            return Err(PyValueError::new_err("positions must be [sequence, 3] FP64").into());
        }
        let prompt = self.prompt.read_host_bytes(py)?;
        let positions = self.positions.read_host_bytes(py)?;
        Ok(diffusion::StepInput {
            text_rows: self.text_rows,
            audio_rows: self.audio_rows,
            video_rows: self.video_rows,
            selected_video: self.selected_video,
            bounds: self.bounds,
            sequence,
            prompt: prompt
                .chunks_exact(2)
                .map(|bytes| bf16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap())))
                .collect(),
            prompt_shape,
            positions: positions
                .chunks_exact(24)
                .map(|bytes| {
                    std::array::from_fn(|axis| {
                        let start = axis * 8;
                        f64::from_le_bytes(bytes[start..start + 8].try_into().unwrap())
                    })
                })
                .collect(),
            times: [self.times.0, self.times.1],
            video: floats(py, self.video)?,
            video_shape,
            audio: floats(py, self.audio)?,
            audio_shape,
            video_mask: self.video_mask,
            audio_mask: self.audio_mask,
        })
    }
}

/// Text encoder layers on the pipeline's shared device context.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct Text(diffusion::Text);

#[gen_stub_pymethods]
#[pymethods]
impl Text {
    /// Encode one-dimensional integer `input_ids` into rows before final normalization,
    /// `[tokens, width]` BF16 values as their uint16 bits. This discards the rows a cached
    /// denoising step retained. `media` other than `None` raises `NotImplementedError`.
    #[pyo3(signature = (input_ids, **media))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.uint16]", imports = ("numpy", "numpy.typing")))]
    fn forward(
        slf: PyRef<'_, Self>,
        input_ids: &Bound<'_, PyAny>,
        media: Option<&Bound<'_, PyDict>>,
    ) -> Result<Py<PyAny>, Error> {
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
        let (py, text) = (slf.py(), &slf.0);
        let tokens = ids
            .read_host_bytes(py)?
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
        let rows = slf
            .as_super()
            .run(py, |device| Ok(block_on(text.forward(device, &tokens))?))?;
        Ok(numpy(py, rows, "uint16")?)
    }
}

/// Video VAE decoder, tile order, and stitching, with optional last-frame trimming.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct VideoVae(diffusion::VideoVae);

#[gen_stub_pymethods]
#[pymethods]
impl VideoVae {
    /// Decode host float32 latents `z` into frames `[batch, channel, frame, row, column]`, keeping
    /// the last `frame_num` frames when given.
    #[pyo3(signature = (z, *, frame_num=None, process_image=false))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn forward(
        slf: PyRef<'_, Self>,
        z: &Bound<'_, PyAny>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<Py<PyAny>, Error> {
        let (py, vae, latents) = (slf.py(), &slf.0, latents(z)?);
        let frames = slf.as_super().run(py, |device| {
            Ok(block_on(vae.forward(
                device,
                &latents,
                frame_num,
                process_image,
            ))?)
        })?;
        Ok(numpy(py, frames, "float32")?)
    }
}

/// Audio VAE decoder, returning channel-major FP32 waveform samples.
#[gen_stub_pyclass]
#[pyclass(frozen, extends = Component, module = "engine.diffusion")]
pub(super) struct AudioVae(diffusion::AudioVae);

#[gen_stub_pymethods]
#[pymethods]
impl AudioVae {
    /// Decode host float32 latents `z` into waveform samples for each audio channel.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn forward(slf: PyRef<'_, Self>, z: &Bound<'_, PyAny>) -> Result<Py<PyAny>, Error> {
        let (py, vae, latents) = (slf.py(), &slf.0, latents(z)?);
        let samples = slf
            .as_super()
            .run(py, |device| Ok(block_on(vae.forward(device, &latents))?))?;
        Ok(numpy(py, samples, "float32")?)
    }
}

/// Run `future` to completion on this thread, which may already be blocking on another future.
fn block_on<F: Future>(future: F) -> F::Output {
    struct Signal {
        thread: Thread,
        woken: AtomicBool,
    }
    impl Wake for Signal {
        fn wake(self: Arc<Self>) {
            self.woken.store(true, Ordering::Release);
            self.thread.unpark();
        }
    }
    let signal = Arc::new(Signal {
        thread: thread::current(),
        woken: AtomicBool::new(false),
    });
    let waker = Waker::from(Arc::clone(&signal));
    let mut context = Context::from_waker(&waker);
    let mut future = pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        // Nested calls share one park token, so each call keeps its own wake.
        while !signal.woken.swap(false, Ordering::Acquire) {
            thread::park();
        }
    }
}

/// `value` itself when it is a tensor already, or a tensor holding a copy of its DLPack values.
fn host<'py>(value: &Bound<'py, PyAny>) -> PyResult<PyRef<'py, Tensor>> {
    let host = if let Ok(host) = value.extract::<PyRef<'py, Tensor>>() {
        host
    } else {
        Bound::new(value.py(), Tensor::from_dlpack(value)?)?.borrow()
    };
    if !contiguous(&host)? {
        return Err(PyValueError::new_err(
            "host tensor bytes must match its shape and dtype",
        ));
    }
    Ok(host)
}

/// Whether a host tensor holds exactly the bytes its shape and dtype span.
fn contiguous(tensor: &Tensor) -> PyResult<bool> {
    let (buffer, shape, dtype) = tensor.as_host()?;
    let bytes = shape
        .iter()
        .try_fold(dtype.size(), |size, &axis| size.checked_mul(axis));
    let len = buffer.lock().unwrap_or_else(PoisonError::into_inner).len();
    Ok(bytes == Some(len))
}

fn tensor_shape<const N: usize>(tensor: &Tensor, dtype: Dtype, name: &str) -> PyResult<[usize; N]> {
    let (_, shape, tensor_dtype) = tensor.as_host()?;
    if tensor_dtype != dtype || !contiguous(tensor)? {
        return Err(PyValueError::new_err(format!(
            "{name} must hold contiguous {dtype} values"
        )));
    }
    shape
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

/// A copy of the float32 latents `value` holds, for a decoder call.
fn latents(value: &Bound<'_, PyAny>) -> Result<HostTensor, Error> {
    let host = host(value)?;
    let (_, shape, dtype) = host.as_host()?;
    if dtype != Dtype::F32 {
        return Err(PyValueError::new_err("decoder latents must be host float32").into());
    }
    let bytes = host.read_host_bytes(value.py())?;
    let buffer = root::HostBuffer::new(prelude::HostBuffer::from_vec(bytes));
    Ok(HostTensor::new(buffer, shape.to_vec(), dtype)?)
}

/// The values of `host`, which [`tensor_shape`] checked to be float32.
fn floats(py: Python<'_>, host: &Tensor) -> PyResult<Vec<f32>> {
    Ok(host
        .read_host_bytes(py)?
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect())
}

/// The NumPy array of `dtype` that takes over the bytes of `tensor`.
fn numpy(py: Python<'_>, tensor: HostTensor, dtype: &str) -> PyResult<Py<PyAny>> {
    let shape = tensor.shape().to_vec();
    let bytes = Vec::<u8>::from(Arc::unwrap_or_clone(tensor.into_buffer().into_arc()));
    bytes
        .into_pyarray(py)
        .call_method1("view", (dtype,))?
        .call_method1("reshape", (shape,))
        .map(Bound::unbind)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;

    /// A wake that arrives while the woken future blocks on another future is not lost.
    #[test]
    fn keeps_wake_across_nested_block() {
        let (mut outer, mut inner) = (false, false);
        block_on(poll_fn(|context| {
            if std::mem::replace(&mut outer, true) {
                return Poll::Ready(());
            }
            context.waker().wake_by_ref();
            block_on(poll_fn(|context| {
                if std::mem::replace(&mut inner, true) {
                    return Poll::Ready(());
                }
                context.waker().wake_by_ref();
                Poll::Pending
            }));
            Poll::Pending
        }));
        assert!(outer && inner);
    }

    /// A thread in a call is refused another one until that call ends; other threads are admitted.
    #[test]
    fn refuses_reentry_until_call_ends() {
        Python::initialize();
        let callers = Arc::default();
        let call = Admission::enter(&callers).unwrap();
        for _ in 0..2 {
            assert!(Admission::enter(&callers).is_err());
        }
        thread::scope(|scope| {
            scope.spawn(|| assert!(Admission::enter(&callers).is_ok()));
        });
        drop(call);
        assert!(Admission::enter(&callers).is_ok());
    }
}
