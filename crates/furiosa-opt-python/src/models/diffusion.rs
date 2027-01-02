//! Diffusion root and the component views that share its pipeline.
//!
//! - Every component's `forward` runs strictly from `Tensor[device.Dram]` to `Tensor[device.Dram]`
//!   on the device without the GIL.
//! - The denoising steps of a request share one `Metadata`: `metadata(input)` packs its prompt on
//!   the host alone, `to_device(device)` copies it, and every `Step` runs beside it. The first step
//!   refines the prompt, once for all of them.

use super::{InMemory, ModelMemory, Updates, shared};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Context, Device, Tensor, describe};
use furiosa_opt_models::{self as root, diffusion};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;
use std::convert::Infallible;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Latent>()?;
    module.add_class::<Input>()?;
    module.add_class::<Step>()?;
    module.add_class::<Output>()?;
    module.add_class::<Metadata>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<MiniMaxH3Session>()?;
    module.add_class::<Embedder>()?;
    module.add_class::<Layer>()?;
    module.add_class::<Head>()?;
    module.add_class::<Text>()?;
    module.add_class::<Vae>()?;
    Ok(())
}

/// Diffusion pipeline root in the memory its type names, which lends each of its components as a
/// view in that memory.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Diffusion(
    ModelMemory<
        root::Diffusion<root::host::Storage>,
        root::Diffusion<root::host::Dram>,
        root::Diffusion<root::device::Dram>,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Diffusion {
    /// Select and validate a diffusion pipeline from `checkpoint`'s component documents and options,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The checkpoint names no architecture, a document is missing or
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
        Ok(Self(ModelMemory::stored("diffusion pipeline", model)))
    }

    /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        match_memory!(self.0.read(py), model => Spec(*model.spec()))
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
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Diffusion[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this diffusion pipeline's weights in place with the tensors of `updates`, by their
    /// checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (updates, *, device=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, &updates, device)
    }

    /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
    ///
    /// Raises:
    ///     TypeError: This diffusion pipeline is not in `device.Dram`.
    ///     ValueError: The pipeline refuses an operand of `input`.
    #[gen_stub(override_return_type(type_repr = "diffusion.Metadata[host.Dram]"))]
    fn metadata(&self, py: Python<'_>, input: &Input) -> Result<Metadata, Error> {
        let model = self.0.placed()?;
        let packed = py.detach(|| shared(model).metadata(&input.0))?;
        Ok(Metadata(InMemory::Host(packed)))
    }

    /// Text encoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Text[_M]"))]
    fn text(&self, py: Python<'_>) -> Text {
        Text(match_memory!(self.0.read(py), Held(model) => Held(model.text())))
    }

    /// Named denoiser expert views retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "dict[str, diffusion.Denoiser[_M]]"))]
    fn experts(&self, py: Python<'_>) -> BTreeMap<String, Denoiser> {
        match_memory!(self.0.read(py), Held(model) => model
            .experts()
            .into_iter()
            .map(|(name, denoiser)| (name, Denoiser(Held(denoiser))))
            .collect())
    }

    /// Video VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Vae[_M]"))]
    fn video(&self, py: Python<'_>) -> Vae {
        Vae(match_memory!(self.0.read(py), Held(model) => Held(model.video())))
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "diffusion.Vae[_M] | None"))]
    fn audio(&self, py: Python<'_>) -> Option<Vae> {
        match_memory!(self.0.read(py), Held(model) => model.audio().map(|audio| Vae(Held(audio))))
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

/// Noisy latents of one denoising step, in device memory.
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

    /// Joint `video` and `audio` latents in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: A tensor is not in `device.Dram`.
    #[staticmethod]
    fn audio_video(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        audio: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Latent::AudioVideo {
            video: video.as_device()?.clone(),
            audio: audio.as_device()?.clone(),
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
            diffusion::Latent::AudioVideo { video, audio } => format!(
                "Latent.audio_video({}, {})",
                describe(video),
                describe(audio)
            ),
        }
    }
}

/// What every denoising step of a request shares.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Input(diffusion::Input);

#[gen_stub_pymethods]
#[pymethods]
impl Input {
    /// The prompt's encoded rows `condition` in `device.Dram`, and the `position` of each packed
    /// row in `host.Dram`, which this copies.
    ///
    /// Raises:
    ///     TypeError: `condition` is not in `device.Dram`, or `position` not in `host.Dram`.
    #[new]
    #[pyo3(signature = (*, condition, position))]
    fn new(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        condition: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        position: &Tensor,
    ) -> Result<Self, Error> {
        Ok(Self(diffusion::Input {
            condition: condition.as_device()?.clone(),
            position: position.host_copy(py)?,
        }))
    }

    /// Conditioning tensor in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn condition(&self) -> Tensor {
        Tensor::from_device(self.0.condition.clone())
    }
}

/// Device operands of one denoising step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.diffusion")]
pub(super) struct Step(diffusion::Step);

#[gen_stub_pymethods]
#[pymethods]
impl Step {
    /// Hold the timesteps `time` and the noisy `latent` of one denoising step.
    ///
    /// Raises:
    ///     TypeError: `time` is not in `device.Dram`.
    #[new]
    #[pyo3(signature = (*, time, latent))]
    fn new(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        latent: &Latent,
    ) -> PyResult<Self> {
        Ok(Self(diffusion::Step {
            time: time.as_device()?.clone(),
            latent: latent.0.clone(),
        }))
    }

    /// Timestep tensor in `device.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn time(&self) -> Tensor {
        Tensor::from_device(self.0.time.clone())
    }

    /// Noisy latents in `device.Dram`.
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

/// The metadata of one request in the memory its type names, which `metadata` of the pipeline packs
/// and every denoising step of the request reads. It retains the pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Metadata(
    InMemory<Infallible, diffusion::Metadata<root::host::Dram>, diffusion::Metadata>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Metadata {
    /// Copy this metadata to `device`; the first step that reads it there refines its prompt, once
    /// for all of the request's. The pipeline reserves device memory for one request's, so drop
    /// another's first.
    ///
    /// Raises:
    ///     TypeError: This metadata is already in `device.Dram`.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
    ) -> Result<Self, Error> {
        let packed = self.0.staged("metadata")?;
        let placed = device.run(py, |Context { device, runtime }| {
            runtime.block_on(packed.to_device(device))
        })?;
        Ok(Self(InMemory::Device(placed)))
    }
}

/// Stateless denoiser expert view in memory `_M`, with composable `embed`, `blocks`, and `head`
/// stages.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Denoiser(
    InMemory<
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
        Embedder(match_memory!(&self.0, Held(model) => Held(model.embed())))
    }

    /// Ordered transformer block views retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "builtins.list[Layer[_M]]", imports = ("builtins",)))]
    fn blocks(&self) -> Vec<Layer> {
        match_memory!(&self.0, Held(model) => model
            .blocks()
            .iter()
            .cloned()
            .map(|layer| Layer(Held(layer)))
            .collect())
    }

    /// Output head stage view retaining this pipeline.
    #[gen_stub(override_return_type(type_repr = "Head[_M]"))]
    fn head(&self) -> Head {
        Head(match_memory!(&self.0, Held(model) => Held(model.head())))
    }

    /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`.
    ///     ValueError: The pipeline refuses an operand of `input`.
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
    fn metadata(&self, py: Python<'_>, input: &Input) -> Result<Metadata, Error> {
        let model = self.0.placed("denoiser")?;
        let packed = py.detach(|| model.metadata(&input.0))?;
        Ok(Metadata(InMemory::Host(packed)))
    }

    /// Evaluate `step` of the request of `metadata` on `device`, computing every block.
    ///
    /// Raises:
    ///     TypeError: This denoiser is not in `device.Dram`, or `metadata` is not.
    ///     ValueError: The pipeline refuses an operand of `step`, did not pack `metadata`, or
    ///         lies on another device.
    ///     NotImplementedError: The pipeline does not serve `step.latent`.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &Step,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        let denoiser = self.0.placed("denoiser")?;
        let metadata = metadata.0.placed("metadata")?;
        let step = step.0.clone();
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(denoiser.forward(device, &step, metadata))
            })
            .map(Output)
    }

    /// Compute H3 TeaCache L1 statistics without reading activation tensors to the host.
    ///
    /// The returned floats are the two cache-control means; the hidden tensors remain on HBM.
    #[gen_stub(override_return_type(type_repr = "tuple[float, float]", imports = ("builtins",)))]
    fn teacache_statistics(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        current: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        previous: &Tensor,
    ) -> Result<(f32, f32), Error> {
        let denoiser = self.0.placed("denoiser")?;
        let current = current.as_device()?.clone();
        let previous = previous.as_device()?.clone();
        device.run(py, |Context { device, runtime }| {
            runtime.block_on(denoiser.teacache_statistics(device, &current, &previous))
        })
    }

    /// Compute the full-path H3 TeaCache residual on HBM.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn teacache_residual(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        current: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        previous: &Tensor,
    ) -> Result<Tensor, Error> {
        let denoiser = self.0.placed("denoiser")?;
        let current = current.as_device()?.clone();
        let previous = previous.as_device()?.clone();
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(denoiser.teacache_residual(device, &current, &previous))
            })
            .map(Tensor::from_device)
    }

    /// Add a cached H3 TeaCache residual to a probe on HBM.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn teacache_reuse(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        probe: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        residual: &Tensor,
    ) -> Result<Tensor, Error> {
        let denoiser = self.0.placed("denoiser")?;
        let probe = probe.as_device()?.clone();
        let residual = residual.as_device()?.clone();
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(denoiser.teacache_reuse(device, &probe, &residual))
            })
            .map(Tensor::from_device)
    }

    /// Start a request-scoped MiniMax H3 session from host video and audio latents.
    ///
    /// The session shards these once and retains them on device; use `step()` for each
    /// scheduler step and `decode()` to run both VAEs without a latent host round trip.
    #[gen_stub(override_return_type(type_repr = "MiniMaxH3Session"))]
    fn minimax_h3_session(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        video: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        audio: &Tensor,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<MiniMaxH3Session, Error> {
        let denoiser = self.0.placed("denoiser")?;
        let metadata = metadata.0.placed("metadata")?;
        let video = video.host_copy(py)?;
        let audio = audio.host_copy(py)?;
        let session = device.run(py, |Context { device, runtime }| {
            runtime.block_on(denoiser.minimax_h3_session(device, &video, &audio, metadata))
        })?;
        Ok(MiniMaxH3Session(session))
    }

    /// Alias for `forward(device, step, metadata)`.
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &Step,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        self.forward(py, device, step, metadata)
    }
}

/// Request-owned H3 latents that remain chip-sharded between denoising steps.
#[gen_stub_pyclass]
#[pyclass(module = "furiosa_opt_models.diffusion")]
pub(super) struct MiniMaxH3Session(diffusion::minimax_h3::Session);

#[gen_stub_pymethods]
#[pymethods]
impl MiniMaxH3Session {
    /// Run one H3 denoising and exact FP32 Euler step on the device-side latent.
    #[pyo3(signature = (device, *, time_video, sigma_current_video, sigma_next_video, time_audio, sigma_current_audio, sigma_next_audio))]
    fn step(
        &mut self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        time_video: f32,
        sigma_current_video: f32,
        sigma_next_video: f32,
        time_audio: f32,
        sigma_current_audio: f32,
        sigma_next_audio: f32,
    ) -> Result<(), Error> {
        device.run(py, |Context { device, runtime }| {
            runtime.block_on(self.0.step(
                device,
                diffusion::minimax_h3::EulerStep {
                    video: diffusion::minimax_h3::ModalityUpdate::new(
                        time_video,
                        sigma_current_video,
                        sigma_next_video,
                    )?,
                    audio: diffusion::minimax_h3::ModalityUpdate::new(
                        time_audio,
                        sigma_current_audio,
                        sigma_next_audio,
                    )?,
                },
            ))
        })
    }

    /// Copy the final video and audio latents to host memory.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram], furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]]", imports = ("builtins", "furiosa_opt_models")))]
    fn to_host(
        &mut self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
    ) -> Result<(Tensor, Tensor), Error> {
        let (video, audio) = device.run(py, |Context { device, runtime }| {
            runtime.block_on(self.0.to_host(device))
        })?;
        Ok((Tensor::from_host(video), Tensor::from_host(audio)))
    }

    /// Decode the final video and audio latents, returning both media tensors on HBM.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]", imports = ("builtins", "furiosa_opt_models")))]
    fn decode(
        &mut self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
    ) -> Result<(Tensor, Tensor), Error> {
        let (video, audio) = device.run(py, |Context { device, runtime }| {
            runtime.block_on(self.0.decode(device))
        })?;
        Ok((Tensor::from_device(video), Tensor::from_device(audio)))
    }

    /// Release the request's device tensors and prompt buffers.
    fn close(&mut self) {
        self.0.close();
    }
}

/// Embedding stage view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Embedder(
    InMemory<
        diffusion::Embedder<root::host::Storage>,
        diffusion::Embedder<root::host::Dram>,
        diffusion::Embedder,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Embedder {
    /// Run the denoiser's embedding stage on `device`, returning the joint hidden rows and the
    /// embedded timesteps, `(hidden, time)`.
    ///
    /// Raises:
    ///     TypeError: This embedder is not in `device.Dram`, or `metadata` is not.
    ///     ValueError: The pipeline refuses an operand of `step`, did not pack `metadata`, or
    ///         lies on another device.
    ///     NotImplementedError: The pipeline does not serve `step.latent`.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &Step,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<(Tensor, Tensor), Error> {
        let embedder = self.0.placed("denoiser embedder")?;
        let metadata = metadata.0.placed("metadata")?;
        let step = step.0.clone();
        let (hidden, time) = device.run(py, |Context { device, runtime }| {
            runtime.block_on(embedder.forward(device, &step, metadata))
        })?;
        Ok((Tensor::from_device(hidden), Tensor::from_device(time)))
    }

    /// Alias for `forward(device, step, metadata)`.
    #[gen_stub(override_return_type(type_repr = "tuple[furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram], furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        step: &Step,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<(Tensor, Tensor), Error> {
        self.forward(py, device, step, metadata)
    }
}

/// One transformer block view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Layer(
    InMemory<
        diffusion::Layer<root::host::Storage>,
        diffusion::Layer<root::host::Dram>,
        diffusion::Layer,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Layer {
    /// Run this transformer block on `device` over `hidden` and the step's embedded `time`.
    ///
    /// Raises:
    ///     TypeError: This layer or an argument is not in `device.Dram`.
    ///     ValueError: `hidden` or `time` is no output of an earlier stage, another pipeline packed
    ///         `metadata`, or an argument lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Tensor, Error> {
        let layer = self.0.placed("denoiser layer")?;
        let hidden = hidden.as_device()?.clone();
        let time = time.as_device()?.clone();
        let metadata = metadata.0.placed("metadata")?;
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(layer.forward(device, &hidden, &time, metadata))
            })
            .map(Tensor::from_device)
    }

    /// Alias for `forward(device, hidden, time, metadata)`.
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, hidden, time, metadata)
    }
}

/// Output head stage view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Head(
    InMemory<
        diffusion::Head<root::host::Storage>,
        diffusion::Head<root::host::Dram>,
        diffusion::Head,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Head {
    /// Project final `hidden` rows with the step's embedded `time` into velocity outputs on
    /// `device`.
    ///
    /// Raises:
    ///     TypeError: This head or an argument is not in `device.Dram`.
    ///     ValueError: `hidden` or `time` is no output of an earlier stage, another pipeline packed
    ///         `metadata`, or an argument lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        let head = self.0.placed("denoiser head")?;
        let hidden = hidden.as_device()?.clone();
        let time = time.as_device()?.clone();
        let metadata = metadata.0.placed("metadata")?;
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(head.forward(device, &hidden, &time, metadata))
            })
            .map(Output)
    }

    /// Alias for `forward(device, hidden, time, metadata)`.
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        hidden: &Tensor,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        time: &Tensor,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        self.forward(py, device, hidden, time, metadata)
    }
}

/// Text encoder layers of the pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Text(
    InMemory<
        diffusion::Text<root::host::Storage>,
        diffusion::Text<root::host::Dram>,
        diffusion::Text,
    >,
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
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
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
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(text.forward(device, &tokens))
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
    InMemory<diffusion::Vae<root::host::Storage>, diffusion::Vae<root::host::Dram>, diffusion::Vae>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Vae {
    /// Decode FP32 `latents` on `device` into FP32 media samples in `device.Dram`.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `device.Dram`, or `latents` not in `device.Dram`.
    ///     ValueError: The pipeline refuses `latents`, or lies on another device.
    ///     RuntimeError: The device fails, or this thread already runs a call on it.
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
        device
            .run(py, |Context { device, runtime }| {
                runtime.block_on(vae.forward(device, &latents))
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
