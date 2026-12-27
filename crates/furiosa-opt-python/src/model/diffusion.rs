//! Diffusion root and the component views that share its pipeline.
//!
//! A component's `forward` runs its host operands on the device to completion without the GIL and
//! returns host tensors, so no call outlives it.

use super::{Checkpoint, Tier};
use crate::Error;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::{self as root, Dtype, diffusion};
use furiosa_opt_std::prelude::{self, Device as NpuDevice, bf16};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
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

    /// Topology, concurrency, and noise-schedule boundary of this diffusion pipeline.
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

/// Topology, concurrency, and optional noise-schedule boundary of a diffusion pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "engine.diffusion")]
#[derive(PartialEq)]
pub(super) struct Spec(diffusion::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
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
            "Spec(chips={}, max_num_seqs={}, boundary={boundary})",
            self.0.chips, self.0.max_num_seqs
        )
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
    /// Evaluate one denoising step on `device`, computing every block and retaining no rows, and
    /// return the FP32 video and audio velocities of the selected rows, `[rows, width]` each.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`, or an operand is not in `host.Dram`.
    ///     ValueError: The pipeline refuses an operand, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (device, *, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    #[gen_stub(override_return_type(type_repr = "tuple[engine.Tensor[engine.host.Dram], engine.Tensor[engine.host.Dram]]", imports = ("engine",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        prompt: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        audio: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        positions: &Tensor,
        times: (f32, f32),
        text_rows: Vec<usize>,
        audio_rows: Vec<usize>,
        video_rows: Vec<usize>,
        selected_video: Vec<usize>,
        bounds: Vec<usize>,
        video_mask: Vec<bool>,
        audio_mask: Vec<bool>,
    ) -> Result<(Tensor, Tensor), Error> {
        let denoiser = self.placed()?;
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
        .read(py)?;
        let output = run(py, device, |device| {
            Ok(block_on(denoiser.forward(device, input))?)
        })?;
        Ok(velocities(output))
    }

    /// Evaluate one denoising step as `forward` does, retaining its rows for the next cached step.
    ///
    /// `decide` runs once, on this thread, with the mean distance to the prior step's probe and
    /// that probe's mean norm, or `None` without a prior step. `True` computes every block and
    /// `False` reuses the residual. An exception it raises reaches the caller unchanged and
    /// discards the retained rows.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`, an operand is not in `host.Dram`, or
    ///         `decide` is not callable.
    ///     ValueError: The pipeline refuses an operand, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each engine operand has its own Python keyword."
    )]
    #[pyo3(signature = (device, decide, /, *, prompt, video, audio, positions, times, text_rows, audio_rows, video_rows, selected_video, bounds, video_mask, audio_mask))]
    #[gen_stub(override_return_type(type_repr = "tuple[engine.Tensor[engine.host.Dram], engine.Tensor[engine.host.Dram]]", imports = ("engine",)))]
    fn forward_cached(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Callable[[tuple[float, float] | None], bool]", imports = ("collections.abc",)))]
        decide: Py<PyAny>,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        prompt: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        audio: &Tensor,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        positions: &Tensor,
        times: (f32, f32),
        text_rows: Vec<usize>,
        audio_rows: Vec<usize>,
        video_rows: Vec<usize>,
        selected_video: Vec<usize>,
        bounds: Vec<usize>,
        video_mask: Vec<bool>,
        audio_mask: Vec<bool>,
    ) -> Result<(Tensor, Tensor), Error> {
        let denoiser = self.placed()?;
        if !decide.bind(py).is_callable() {
            return Err(PyTypeError::new_err("the cache decision must be callable").into());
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
        .read(py)?;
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
            let result = block_on(denoiser.forward_cached(device, input, decide));
            match callback_error {
                Some(error) => Err(error.into()),
                None => Ok(result?),
            }
        })?;
        Ok(velocities(output))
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

fn velocities(output: diffusion::StepOutput) -> (Tensor, Tensor) {
    (
        Tensor::from_host(output.video),
        Tensor::from_host(output.audio),
    )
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
    /// `[batch, channel, frame, row, column]`, keeping the last `frame_num` frames when given.
    ///
    /// Raises:
    ///     TypeError: This video decoder is not in `device.Dram`, or `latents` not in `host.Dram`.
    ///     ValueError: The pipeline refuses an operand, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[pyo3(signature = (device, latents, *, frame_num=None, process_image=false))]
    #[gen_stub(override_return_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "engine.Tensor[engine.host.Dram]", imports = ("engine",)))]
        latents: &Tensor,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<Tensor, Error> {
        let vae = self.0.placed("video decoder")?;
        let latents = host_copy(py, latents)?;
        run(py, device, |device| {
            Ok(block_on(vae.forward(
                device,
                &latents,
                frame_num,
                process_image,
            ))?)
        })
        .map(Tensor::from_host)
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

fn tensor_shape<const N: usize>(tensor: &Tensor, dtype: Dtype, name: &str) -> PyResult<[usize; N]> {
    let (_, shape, held) = tensor.as_host()?;
    if held != dtype {
        return Err(PyValueError::new_err(format!(
            "{name} must hold {dtype} values"
        )));
    }
    shape
        .try_into()
        .map_err(|_| PyValueError::new_err(format!("{name} must have {N} dimensions")))
}

/// A copy of the host tensor `tensor`, which Python may write while a call reads it.
fn host_copy(py: Python<'_>, tensor: &Tensor) -> Result<HostTensor, Error> {
    let (_, shape, dtype) = tensor.as_host()?;
    let bytes = tensor.read_host_bytes(py)?;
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
