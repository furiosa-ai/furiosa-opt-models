//! Diffusion root and the component views that share its pipeline.
//!
//! A component's `forward` runs its host operands on the device to completion without the GIL and
//! returns host tensors, so no call outlives it.

use super::{Checkpoint, Tier};
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::{self as root, diffusion};
use furiosa_opt_std::prelude::{self, Device as NpuDevice};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_complex_enum, gen_stub_pymethods};
use std::{
    collections::BTreeMap,
    pin::pin,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
    thread::{self, Thread},
};

type HostTensor = root::Tensor<root::host::Dram>;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<StepInput>()?;
    module.add_class::<StepOutput>()?;
    module.add_class::<VideoTarget>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<Text>()?;
    module.add_class::<VideoVae>()?;
    module.add_class::<AudioVae>()?;
    Ok(())
}

/// Evaluates `$use` with the value of `$tier` bound to `$model`, and `$held` to the `Tier` variant
/// of its memory.
macro_rules! each_tier {
    ($tier:expr, $held:ident($model:ident) => $use:expr) => {
        match $tier {
            Tier::Storage($model) => {
                use Tier::Storage as $held;
                $use
            }
            Tier::Host($model) => {
                use Tier::Host as $held;
                $use
            }
            Tier::Device($model) => {
                use Tier::Device as $held;
                $use
            }
        }
    };
}

const KIND: &str = "diffusion pipeline";

/// Diffusion pipeline root in the memory its type names, which lends each of its components as a
/// view in that memory.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Diffusion(
    Tier<root::Diffusion<root::host::Storage>, root::Diffusion<root::host::Dram>, root::Diffusion>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Diffusion {
    /// Select and validate a diffusion pipeline from `checkpoint`'s component documents and options,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The checkpoint names no listed architecture, a document is missing or
    ///         malformed, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture, it is no diffusion pipeline,
    ///         or a requested option is unsupported.
    #[new]
    #[gen_stub(override_return_type(type_repr = "Diffusion[host.Storage]"))]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let mut options = diffusion::Options::new();
        if let Some(chips) = chips {
            options = options.chips(chips);
        }
        if let Some(architecture) = architecture {
            options = options.architecture(architecture);
        }
        let model = root::Diffusion::<root::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(Tier::Storage(model)))
    }

    /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
    #[getter]
    fn spec(&self) -> Spec {
        Spec(*match &self.0 {
            Tier::Storage(model) => model.spec(),
            Tier::Host(model) => model.spec(),
            Tier::Device(model) => model.spec(),
        })
    }

    /// Stage this diffusion pipeline's weights from its checkpoint, or download them from `device`,
    /// which holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is already in `host.Dram`, or `device` is given
    ///         without one in `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Diffusion[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0
            .to_host(
                py,
                device,
                KIND,
                |model| model.to_host(),
                |model, device| model.to_host(device),
            )
            .map(Self)
    }

    /// Load this diffusion pipeline's weights from its checkpoint or host memory into the memory of
    /// `device`.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     NotImplementedError: `device` does not match the pipeline's required placement.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Diffusion[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0
            .to_device(
                py,
                device,
                KIND,
                |model, device| model.to_device(device),
                |model, device| model.to_device(device),
            )
            .map(Self)
    }

    /// Text encoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Text[_M]"))]
    fn text(&self) -> Text {
        Text(each_tier!(&self.0, Held(model) => Held(model.text())))
    }

    /// Named denoiser expert views retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "dict[str, diffusion.Denoiser[_M]]"))]
    fn experts(&self) -> BTreeMap<String, Denoiser> {
        each_tier!(&self.0, Held(model) => model
            .experts()
            .into_iter()
            .map(|(name, denoiser)| (name, Denoiser(Held(denoiser))))
            .collect())
    }

    /// Video VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.VideoVae[_M]"))]
    fn video(&self) -> VideoVae {
        VideoVae(each_tier!(&self.0, Held(model) => Held(model.video())))
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.AudioVae[_M] | None"))]
    fn audio(&self) -> Option<AudioVae> {
        each_tier!(&self.0, Held(model) => model.audio().map(|audio| AudioVae(Held(audio))))
    }
}

/// Capabilities, topology, concurrency, and optional noise-schedule boundary of a `Diffusion`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.diffusion")]
#[derive(PartialEq)]
pub(super) struct Spec(diffusion::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// The upstream architecture name the pipeline implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `FL2VA`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The chips the diffusion pipeline runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// Concurrent sequences the pipeline serves at most.
    #[getter]
    fn max_num_seqs(&self) -> usize {
        self.0.max_num_seqs
    }

    /// Optional noise-schedule boundary separating denoiser experts.
    #[getter]
    fn boundary(&self) -> Option<f32> {
        self.0.boundary
    }

    fn __repr__(&self) -> String {
        let boundary = match self.0.boundary {
            Some(boundary) => boundary.to_string(),
            None => "None".to_owned(),
        };
        format!(
            "Spec(architecture='{}', size='{}', chips={}, max_num_seqs={}, boundary={boundary})",
            self.0.architecture, self.0.size, self.0.chips, self.0.max_num_seqs
        )
    }
}

/// Host operands of one denoising step, whose times and masks already express the operation asked
/// for.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct StepInput {
    prompt: Py<Tensor>,
    video: Py<Tensor>,
    audio: Py<Tensor>,
    positions: Py<Tensor>,
    /// The effective timesteps of the video, then of the audio.
    #[pyo3(get)]
    times: (f32, f32),
    /// The sequence rows that hold the text.
    #[pyo3(get)]
    text_rows: Vec<usize>,
    /// The sequence rows that hold the audio.
    #[pyo3(get)]
    audio_rows: Vec<usize>,
    /// The sequence rows that hold the video.
    #[pyo3(get)]
    video_rows: Vec<usize>,
    /// The video rows whose velocities the step returns, in order.
    #[pyo3(get)]
    selected_video: Vec<usize>,
    /// The packed `[0, live rows, sequence]`.
    #[pyo3(get)]
    bounds: Vec<usize>,
    /// Whether each selected video row takes its velocity or stays zero.
    #[pyo3(get)]
    video_mask: Vec<bool>,
    /// Whether each audio row takes its velocity or stays zero.
    #[pyo3(get)]
    audio_mask: Vec<bool>,
}

#[gen_stub_pymethods]
#[pymethods]
impl StepInput {
    /// Hold the operands of one step, which `Denoiser` checks against its pipeline and copies when
    /// a call runs.
    ///
    /// Raises:
    ///     TypeError: A tensor is not in `host.Dram`.
    #[new]
    #[pyo3(signature = (*, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    #[expect(
        clippy::too_many_arguments,
        reason = "Each operand of a step has its own Python keyword."
    )]
    fn new(
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        prompt: Py<Tensor>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        video: Py<Tensor>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        audio: Py<Tensor>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        positions: Py<Tensor>,
        times: (f32, f32),
        text_rows: Vec<usize>,
        audio_rows: Vec<usize>,
        video_rows: Vec<usize>,
        selected_video: Vec<usize>,
        bounds: Vec<usize>,
        video_mask: Vec<bool>,
        audio_mask: Vec<bool>,
    ) -> PyResult<Self> {
        for tensor in [&prompt, &video, &audio, &positions] {
            tensor.get().as_host()?;
        }
        Ok(Self {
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
        })
    }

    /// BF16 `[tokens, width]`, one row for each valid text token.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn prompt(&self, py: Python<'_>) -> Py<Tensor> {
        self.prompt.clone_ref(py)
    }

    /// FP32 `[sequence, patch]`, a row for each row of the packed sequence.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn video(&self, py: Python<'_>) -> Py<Tensor> {
        self.video.clone_ref(py)
    }

    /// FP32 `[sequence, latent]`, a row for each row of the packed sequence.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn audio(&self, py: Python<'_>) -> Py<Tensor> {
        self.audio.clone_ref(py)
    }

    /// FP64 `[sequence, 3]`, the coordinates of each row of the packed sequence.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn positions(&self, py: Python<'_>) -> Py<Tensor> {
        self.positions.clone_ref(py)
    }
}

impl StepInput {
    /// This step as the engine reads it, apart from memory Python may write while a call runs.
    fn read(&self, py: Python<'_>) -> Result<diffusion::StepInput, Error> {
        Ok(diffusion::StepInput {
            prompt: host_copy(py, self.prompt.get())?,
            video: host_copy(py, self.video.get())?,
            audio: host_copy(py, self.audio.get())?,
            positions: host_copy(py, self.positions.get())?,
            times: self.times.into(),
            text_rows: self.text_rows.clone(),
            audio_rows: self.audio_rows.clone(),
            video_rows: self.video_rows.clone(),
            selected_video: self.selected_video.clone(),
            bounds: self.bounds.clone(),
            video_mask: self.video_mask.clone(),
            audio_mask: self.audio_mask.clone(),
        })
    }
}

/// Finished velocities of one denoising step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.diffusion")]
pub(super) struct StepOutput {
    video: Py<Tensor>,
    audio: Py<Tensor>,
}

#[gen_stub_pymethods]
#[pymethods]
impl StepOutput {
    /// FP32 `[rows, patch]`, a row for each row of `StepInput.selected_video`, in order.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn video(&self, py: Python<'_>) -> Py<Tensor> {
        self.video.clone_ref(py)
    }

    /// FP32 `[rows, latent]`, a row for each row of `StepInput.audio_rows`, in order.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn audio(&self, py: Python<'_>) -> Py<Tensor> {
        self.audio.clone_ref(py)
    }
}

impl StepOutput {
    fn new(py: Python<'_>, output: diffusion::StepOutput) -> Result<Self, Error> {
        Ok(Self {
            video: Py::new(py, Tensor::from_host(output.video))?,
            audio: Py::new(py, Tensor::from_host(output.audio))?,
        })
    }
}

/// What a `VideoVae` decodes latents into.
#[gen_stub_pyclass_complex_enum]
#[pyclass(frozen, eq, module = "engine.diffusion")]
#[derive(Clone, PartialEq)]
pub(super) enum VideoTarget {
    /// Video frames, the last `frames` of them when given.
    #[pyo3(constructor = (frames=None))]
    Video { frames: Option<usize> },
    /// A single still image.
    Image {},
}

#[gen_stub_pymethods]
#[pymethods]
impl VideoTarget {
    fn __repr__(&self) -> String {
        match self {
            Self::Video {
                frames: Some(frames),
            } => format!("VideoTarget.Video(frames={frames})"),
            Self::Video { frames: None } => "VideoTarget.Video(frames=None)".to_owned(),
            Self::Image {} => "VideoTarget.Image()".to_owned(),
        }
    }
}

impl From<VideoTarget> for diffusion::VideoTarget {
    fn from(target: VideoTarget) -> Self {
        match target {
            VideoTarget::Video { frames } => Self::Video { frames },
            VideoTarget::Image {} => Self::Image,
        }
    }
}

/// Runs `forward` on `device` without the GIL, as this thread's one diffusion call on it.
fn run<T: Send>(
    py: Python<'_>,
    device: &Device,
    forward: impl FnOnce(&mut NpuDevice) -> Result<T, Error> + Send,
) -> Result<T, Error> {
    let _admission = device.admit()?;
    device.run(py, |context| forward(&mut context.device))
}

/// Denoiser evaluations and optional retained rows, with solver updates in the framework.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine.diffusion")]
pub(super) struct Denoiser(
    Tier<
        diffusion::Denoiser<root::host::Storage>,
        diffusion::Denoiser<root::host::Dram>,
        diffusion::Denoiser,
    >,
);

impl Denoiser {
    fn placed(&self) -> PyResult<&diffusion::Denoiser> {
        self.0.placed("denoiser")
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Denoiser {
    /// Evaluate one denoising step on `device`, computing every block and retaining no rows.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`.
    ///     ValueError: The pipeline refuses an operand of `step`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &StepInput,
    ) -> Result<StepOutput, Error> {
        let denoiser = self.placed()?;
        let step = step.read(py)?;
        let output = run(py, device, |device| {
            Ok(block_on(denoiser.forward(device, step))?)
        })?;
        StepOutput::new(py, output)
    }

    /// Alias for `forward(device, step)`.
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &StepInput,
    ) -> Result<StepOutput, Error> {
        self.forward(py, device, step)
    }

    /// Evaluate one denoising step as `forward` does, retaining its rows for the next cached step.
    ///
    /// `decide` runs once, on this thread, with the mean distance to the prior step's probe and
    /// that probe's mean norm, or `None` without a prior step. `True` computes every block and
    /// `False` reuses the residual. An exception it raises reaches the caller unchanged and
    /// discards the retained rows.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`, or `decide` is not callable.
    ///     ValueError: The pipeline refuses an operand of `step`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    fn forward_cached(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &StepInput,
        #[gen_stub(override_type(type_repr = "collections.abc.Callable[[tuple[float, float] | None], bool]", imports = ("collections.abc",)))]
        decide: Py<PyAny>,
    ) -> Result<StepOutput, Error> {
        let denoiser = self.placed()?;
        if !decide.bind(py).is_callable() {
            return Err(PyTypeError::new_err("the cache decision must be callable").into());
        }
        let step = step.read(py)?;
        let output = run(py, device, |device| {
            let mut callback_error = None;
            let decide = |means: Option<(f32, f32)>| {
                Python::attach(|py| decide.call1(py, (means,))?.extract::<bool>(py)).map_err(
                    |error| {
                        callback_error = Some(error);
                        root::Error::Internal("the cache decision callback failed".into())
                    },
                )
            };
            let result = block_on(denoiser.forward_cached(device, step, decide));
            match callback_error {
                Some(error) => Err(error.into()),
                None => Ok(result?),
            }
        })?;
        StepOutput::new(py, output)
    }

    /// Discard the rows `forward_cached` retained, once a running step ends, for a new generation.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`.
    ///     RuntimeError: `decide` of a running step called this.
    fn reset_cache(&self, py: Python<'_>) -> Result<(), Error> {
        let denoiser = self.placed()?;
        Ok(py.detach(|| block_on(denoiser.reset_cache()))?)
    }
}

/// Text encoder layers of the pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine.diffusion")]
pub(super) struct Text(
    Tier<diffusion::Text<root::host::Storage>, diffusion::Text<root::host::Dram>, diffusion::Text>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Text {
    /// Encode formatted prompt `tokens` on `device` into BF16 rows before final normalization,
    /// `[tokens, width]`, one for each token in order. This discards the rows a cached denoising
    /// step retained.
    ///
    /// Raises:
    ///     TypeError: This text encoder is not in `device.Dram`.
    ///     ValueError: The pipeline refuses `tokens`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn forward(&self, py: Python<'_>, device: &Device, tokens: Vec<i32>) -> Result<Tensor, Error> {
        let text = self.0.placed("text encoder")?;
        run(py, device, |device| {
            Ok(block_on(text.forward(device, &tokens))?)
        })
        .map(Tensor::from_host)
    }

    /// Alias for `forward(device, tokens)`.
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn __call__(&self, py: Python<'_>, device: &Device, tokens: Vec<i32>) -> Result<Tensor, Error> {
        self.forward(py, device, tokens)
    }
}

/// Video VAE decoder, tile order, and stitching, with optional last-frame trimming.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine.diffusion")]
pub(super) struct VideoVae(
    Tier<
        diffusion::VideoVae<root::host::Storage>,
        diffusion::VideoVae<root::host::Dram>,
        diffusion::VideoVae,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl VideoVae {
    /// Decode FP32 `latents` on `device` into channel-first FP32 frames
    /// `[batch, channel, frame, row, column]`, as `target` asks, by default every video frame.
    ///
    /// Raises:
    ///     TypeError: This video decoder is not in `device.Dram`, or `latents` not in `host.Dram`.
    ///     ValueError: The pipeline refuses an operand, or lies on another device.
    ///     NotImplementedError: The pipeline does not decode `target`.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[pyo3(signature = (device, latents, *, target=None))]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        latents: &Tensor,
        target: Option<VideoTarget>,
    ) -> Result<Tensor, Error> {
        let vae = self.0.placed("video decoder")?;
        let latents = host_copy(py, latents)?;
        let target: diffusion::VideoTarget = target.map(Into::into).unwrap_or_default();
        run(py, device, |device| {
            Ok(block_on(vae.forward(device, &latents, target))?)
        })
        .map(Tensor::from_host)
    }

    /// Alias for `forward(device, latents, target=target)`.
    #[pyo3(signature = (device, latents, *, target=None))]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        latents: &Tensor,
        target: Option<VideoTarget>,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, latents, target)
    }
}

/// Audio VAE decoder, returning channel-major FP32 waveform samples.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine.diffusion")]
pub(super) struct AudioVae(
    Tier<
        diffusion::AudioVae<root::host::Storage>,
        diffusion::AudioVae<root::host::Dram>,
        diffusion::AudioVae,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl AudioVae {
    /// Decode FP32 `latents` on `device` into FP32 waveform samples for each audio channel.
    ///
    /// Raises:
    ///     TypeError: This audio decoder is not in `device.Dram`, or `latents` not in `host.Dram`.
    ///     ValueError: The pipeline refuses `latents`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let vae = self.0.placed("audio decoder")?;
        let latents = host_copy(py, latents)?;
        run(py, device, |device| {
            Ok(block_on(vae.forward(device, &latents))?)
        })
        .map(Tensor::from_host)
    }

    /// Alias for `forward(device, latents)`.
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, latents)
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

/// A copy of the host tensor `tensor`, which Python may write while a call reads it.
fn host_copy(py: Python<'_>, tensor: &Tensor) -> Result<HostTensor, Error> {
    let (_, shape, dtype) = tensor.as_host()?;
    let bytes = tensor.read_host_bytes(py)?;
    let buffer = root::HostBuffer::new(prelude::HostBuffer::from_vec(bytes));
    Ok(HostTensor::new(buffer, shape.to_vec(), dtype)?)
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
}
