//! Diffusion root and the component views that share its pipeline.
//!
//! Every component's `forward` runs strictly from `Tensor[device.Dram]` to `Tensor[device.Dram]`
//! on the device without the GIL.

use super::{DiffusionModel, ModelMemory, Tier, read_model};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Context as DeviceContext, Device, Tensor};
use furiosa_opt_models::{self as root, diffusion};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Latent>()?;
    module.add_class::<Input>()?;
    module.add_class::<Output>()?;
    module.add_class::<Context>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<Embedder>()?;
    module.add_class::<Layer>()?;
    module.add_class::<Head>()?;
    module.add_class::<Text>()?;
    module.add_class::<Vae>()?;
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

/// Evaluates `$use` with the root in `$memory`, whichever memory holds it, bound to `$model`, and
/// `$held` to the `Tier` variant of its memory.
macro_rules! each_model_tier {
    ($memory:expr, $py:expr, $held:ident($model:ident) => $use:expr) => {
        match &$memory.0 {
            Tier::Storage($model) => {
                use Tier::Storage as $held;
                $use
            }
            Tier::Host(inner) => {
                let $model = read_model(inner, $py);
                use Tier::Host as $held;
                $use
            }
            Tier::Device(inner) => {
                let $model = read_model(inner, $py);
                use Tier::Device as $held;
                $use
            }
        }
    };
}

/// Diffusion pipeline root in the memory its type names, which lends each of its components as a
/// view in that memory.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Diffusion(ModelMemory<DiffusionModel>);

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
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(*model.spec()))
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
        self.0.to_host(py, device).map(Self)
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
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new diffusion pipeline in the same memory from the tensors of `updates`, by their
    /// checkpoint names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    #[gen_stub(override_return_type(type_repr = "Diffusion[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, args, kwargs).map(Self)
    }

    /// Overwrite this diffusion pipeline's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    fn overwrite(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, args, kwargs)
    }

    /// Text encoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Text[_M]"))]
    fn text(&self, py: Python<'_>) -> Text {
        Text(each_model_tier!(self.0, py, Held(model) => Held(model.text())))
    }

    /// Named denoiser expert views retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "dict[str, diffusion.Denoiser[_M]]"))]
    fn experts(&self, py: Python<'_>) -> BTreeMap<String, Denoiser> {
        each_model_tier!(self.0, py, Held(model) => model
            .experts()
            .into_iter()
            .map(|(name, denoiser)| (name, Denoiser(Held(denoiser))))
            .collect())
    }

    /// Video VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Vae[_M]"))]
    fn video(&self, py: Python<'_>) -> Vae {
        Vae(each_model_tier!(self.0, py, Held(model) => Held(model.video())))
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Vae[_M] | None"))]
    fn audio(&self, py: Python<'_>) -> Option<Vae> {
        each_model_tier!(self.0, py, Held(model) => model.audio().map(|audio| Vae(Held(audio))))
    }
}

/// Capabilities, topology, concurrency, and optional noise-schedule boundary of a `Diffusion`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.diffusion")]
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

/// Noisy latent operand of one denoising step, in device memory.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Latent(diffusion::Latent);

#[gen_stub_pymethods]
#[pymethods]
impl Latent {
    /// Single video latent tensor in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: `latent` is not in `device.Dram`.
    #[staticmethod]
    fn video(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        latent: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Latent::Video(latent.as_device()?.clone())))
    }

    /// Video latent conditioned on `image` and `reference` tensors in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: A tensor is not in `device.Dram`.
    #[staticmethod]
    fn guided(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        latent: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        image: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        reference: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Latent::Guided {
            latent: latent.as_device()?.clone(),
            image: image.as_device()?.clone(),
            reference: reference.as_device()?.clone(),
        }))
    }

    /// Joint `video` and `audio` latents with packed `position` coordinates in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: A tensor is not in `device.Dram`.
    #[staticmethod]
    fn audio_video(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        audio: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        position: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Latent::AudioVideo {
            video: video.as_device()?.clone(),
            audio: audio.as_device()?.clone(),
            position: position.as_device()?.clone(),
        }))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            diffusion::Latent::Video(latent) => format!("Latent.video({})", describe(latent)),
            diffusion::Latent::Guided {
                latent,
                image,
                reference,
            } => format!(
                "Latent.guided({}, {}, {})",
                describe(latent),
                describe(image),
                describe(reference)
            ),
            diffusion::Latent::AudioVideo {
                video,
                audio,
                position,
            } => format!(
                "Latent.audio_video({}, {}, {})",
                describe(video),
                describe(audio),
                describe(position)
            ),
        }
    }
}

/// Device operands of one denoising step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Input(diffusion::Input);

#[gen_stub_pymethods]
#[pymethods]
impl Input {
    /// Hold the device-resident operands of one denoising step.
    ///
    /// Raises:
    ///     TypeError: `time` or `condition` is not in `device.Dram`.
    #[new]
    #[pyo3(signature = (*, time, condition, latent))]
    fn new(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        condition: &Tensor,
        latent: &Latent,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Input {
            time: time.as_device()?.clone(),
            condition: condition.as_device()?.clone(),
            latent: latent.0.clone(),
        }))
    }

    /// Timestep tensor in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn time(&self) -> Tensor {
        Tensor::from_device(self.0.time.clone())
    }

    /// Conditioning tensor in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn condition(&self) -> Tensor {
        Tensor::from_device(self.0.condition.clone())
    }

    /// Noisy latent operand in `device.Dram`.
    #[getter]
    fn latent(&self) -> Latent {
        Latent(self.0.latent.clone())
    }
}

/// Velocity outputs of one denoising step, in device memory.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Output(diffusion::Output);

#[gen_stub_pymethods]
#[pymethods]
impl Output {
    /// Video velocity tensor in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn video(&self) -> Tensor {
        match &self.0 {
            diffusion::Output::Video(video) | diffusion::Output::AudioVideo { video, .. } => {
                Tensor::from_device(video.clone())
            }
        }
    }

    /// Audio velocity tensor in `device.Dram`, or `None` for video-only pipelines.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
    fn audio(&self) -> Option<Tensor> {
        match &self.0 {
            diffusion::Output::Video(_) => None,
            diffusion::Output::AudioVideo { audio, .. } => Some(Tensor::from_device(audio.clone())),
        }
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            diffusion::Output::Video(video) => format!("Output(video={})", describe(video)),
            diffusion::Output::AudioVideo { video, audio } => {
                format!(
                    "Output(video={}, audio={})",
                    describe(video),
                    describe(audio)
                )
            }
        }
    }
}

/// Per-step conditioning and embedded-timestep context produced by `Embedder` and consumed by
/// `Layer` and `Head`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Context(diffusion::Context);

fn run<T: Send>(
    py: Python<'_>,
    device: &Device,
    call: impl FnOnce(&mut DeviceContext) -> Result<T, Error> + Send,
) -> Result<T, Error> {
    let _admission = device.admit()?;
    device.run(py, call)
}

/// Stateless denoiser expert view in memory `_M`, with composable `embed`, `blocks`, and `head`
/// stages.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Denoiser(
    Tier<
        diffusion::Denoiser<root::host::Storage>,
        diffusion::Denoiser<root::host::Dram>,
        diffusion::Denoiser,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Denoiser {
    /// Embedding stage view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "Embedder[_M]"))]
    fn embed(&self) -> Embedder {
        Embedder(each_tier!(&self.0, Held(model) => Held(model.embed())))
    }

    /// Ordered transformer block views retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Layer[_M]]", imports = ("builtins",)))]
    fn blocks(&self) -> Vec<Layer> {
        each_tier!(&self.0, Held(model) => model
            .blocks()
            .iter()
            .cloned()
            .map(|layer| Layer(Held(layer)))
            .collect())
    }

    /// Output head stage view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "Head[_M]"))]
    fn head(&self) -> Head {
        Head(each_tier!(&self.0, Held(model) => Held(model.head())))
    }

    /// Evaluate one denoising step on `device`, computing every block.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`.
    ///     ValueError: The pipeline refuses an operand of `input`, or lies on another device.
    ///     NotImplementedError: The pipeline does not serve `input.latent`.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    fn forward(&self, py: Python<'_>, device: &Device, input: &Input) -> Result<Output, Error> {
        let denoiser = self.0.placed("denoiser")?;
        let input = input.0.clone();
        run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(denoiser.forward(&mut ctx.device, &input))?)
        })
        .map(Output)
    }

    /// Alias for `forward(device, input)`.
    fn __call__(&self, py: Python<'_>, device: &Device, input: &Input) -> Result<Output, Error> {
        self.forward(py, device, input)
    }
}

/// Embedding stage view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Embedder(
    Tier<
        diffusion::Embedder<root::host::Storage>,
        diffusion::Embedder<root::host::Dram>,
        diffusion::Embedder,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Embedder {
    /// Run the denoiser's embedding stage on `device`, returning `(hidden, context)`.
    ///
    /// Raises:
    ///     TypeError: This embedder is not in `device.Dram`.
    ///     ValueError: The pipeline refuses an operand of `input`, or lies on another device.
    ///     NotImplementedError: The pipeline does not serve `input.latent`.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], Context]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        input: &Input,
    ) -> Result<(Tensor, Context), Error> {
        let embedder = self.0.placed("denoiser embedder")?;
        let input = input.0.clone();
        let (hidden, context) = run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(embedder.forward(&mut ctx.device, &input))?)
        })?;
        Ok((Tensor::from_device(hidden), Context(context)))
    }

    /// Alias for `forward(device, input)`.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], Context]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        input: &Input,
    ) -> Result<(Tensor, Context), Error> {
        self.forward(py, device, input)
    }
}

/// One transformer block view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Layer(
    Tier<
        diffusion::Layer<root::host::Storage>,
        diffusion::Layer<root::host::Dram>,
        diffusion::Layer,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Layer {
    /// Run this transformer block on `device` over `hidden` and `context`.
    ///
    /// Raises:
    ///     TypeError: This layer is not in `device.Dram`, or `hidden` is not in `device.Dram`.
    ///     ValueError: `hidden` has another shape, dtype, or mapping, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Tensor, Error> {
        let layer = self.0.placed("denoiser layer")?;
        let hidden = hidden.as_device()?.clone();
        let context = context.0.clone();
        run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(layer.forward(&mut ctx.device, &hidden, &context))?)
        })
        .map(Tensor::from_device)
    }

    /// Alias for `forward(device, hidden, context)`.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, hidden, context)
    }
}

/// Output head stage view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Head(
    Tier<diffusion::Head<root::host::Storage>, diffusion::Head<root::host::Dram>, diffusion::Head>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Head {
    /// Project final `hidden` rows with `context` into velocity outputs on `device`.
    ///
    /// Raises:
    ///     TypeError: This head is not in `device.Dram`, or `hidden` is not in `device.Dram`.
    ///     ValueError: `hidden` has another shape, dtype, or mapping, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Output, Error> {
        let head = self.0.placed("denoiser head")?;
        let hidden = hidden.as_device()?.clone();
        let context = context.0.clone();
        run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(head.forward(&mut ctx.device, &hidden, &context))?)
        })
        .map(Output)
    }

    /// Alias for `forward(device, hidden, context)`.
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Output, Error> {
        self.forward(py, device, hidden, context)
    }
}

/// Text encoder layers of the pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Text(
    Tier<diffusion::Text<root::host::Storage>, diffusion::Text<root::host::Dram>, diffusion::Text>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Text {
    /// Encode 1D I32 prompt `tokens` (`[tokens]`) on `device` into BF16 rows `[tokens, width]` in
    /// `device.Dram`, one for each token in order.
    ///
    /// Raises:
    ///     TypeError: This text encoder is not in `device.Dram`, or `tokens` not in `device.Dram`.
    ///     ValueError: The pipeline refuses `tokens`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        tokens: &Tensor,
    ) -> Result<Tensor, Error> {
        let text = self.0.placed("text encoder")?;
        let tokens = tokens.as_device()?.clone();
        run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(text.forward(&mut ctx.device, &tokens))?)
        })
        .map(Tensor::from_device)
    }

    /// Alias for `forward(device, tokens)`.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        tokens: &Tensor,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, tokens)
    }
}

/// VAE decoder view in memory `_M`, returning decoded media samples in `device.Dram`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Vae(
    Tier<diffusion::Vae<root::host::Storage>, diffusion::Vae<root::host::Dram>, diffusion::Vae>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Vae {
    /// Decode FP32 `latents` on `device` into FP32 media samples in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `device.Dram`, or `latents` not in `device.Dram`.
    ///     ValueError: The pipeline refuses `latents`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a diffusion call on it.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        let vae = self.0.placed("vae decoder")?;
        let latents = latents.as_device()?.clone();
        run(py, device, |ctx| {
            Ok(ctx
                .runtime
                .block_on(vae.forward(&mut ctx.device, &latents))?)
        })
        .map(Tensor::from_device)
    }

    /// Alias for `forward(device, latents)`.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        latents: &Tensor,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, latents)
    }
}

fn describe(tensor: &root::Tensor) -> String {
    format!("<{} {:?}>", tensor.dtype(), tensor.shape())
}
