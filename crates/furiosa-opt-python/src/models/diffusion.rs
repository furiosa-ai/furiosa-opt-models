//! Diffusion root and the component views that share its pipeline.
//!
//! - Every component's `forward` runs strictly from `Tensor[device.Dram]` to `Tensor[device.Dram]`
//!   on the device without the GIL.
//! - The denoising steps of a request share one `Metadata`: `metadata(input)` packs its prompt on
//!   the host alone, `to_device(device)` copies it, and every `Step` runs beside it. The first step
//!   refines the prompt, once for all of them.

use super::InMemory;
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Device, Tensor};
use furiosa_opt_models::{self as models, diffusion, host};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;
use std::convert::Infallible;

root! {
    /// Diffusion pipeline root in the memory its type names, which lends each of its components as a
    /// view in that memory.
    Diffusion: "diffusion pipeline" {
        /// Select and validate a diffusion pipeline from `checkpoint`'s component documents and options,
        /// reading no parameters and opening no device.
        ///
        /// Raises:
        ///     ValueError: The checkpoint names no architecture, a document is missing or
        ///         malformed, or an option value is invalid.
        ///     NotImplementedError: The registry refuses the architecture, it is no diffusion pipeline,
        ///         or a requested option is unsupported.
        #[new]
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
            Ok(Self(InMemory::Storage(models::Diffusion::new(&checkpoint.0, options)?)))
        }

        /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
        ///
        /// Raises:
        ///     TypeError: This diffusion pipeline is not in `device.Dram`.
        ///     ValueError: The pipeline refuses an operand of `input`.
        #[gen_stub(override_return_type(type_repr = "diffusion.Metadata[host.Dram]"))]
        fn metadata(&self, py: Python<'_>, input: &Input) -> Result<Metadata, Error> {
            let model = self.0.placed("diffusion pipeline")?;
            let packed = py.detach(|| model.read().metadata(&input.0))?;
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

        /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(*model.spec()))
        }
    }
}

/// Stateless denoiser expert view in memory `_M`, with composable `embed`, `blocks`, and `head`
/// stages.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Denoiser(
    InMemory<
        diffusion::Denoiser<host::Storage>,
        diffusion::Denoiser<host::Dram>,
        diffusion::Denoiser,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Denoiser {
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
        let output = device.block_on(py, async |device| {
            denoiser.forward(device, &step.0, metadata).await
        })?;
        Ok(Output(output))
    }

    /// Alias for `forward`.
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
}

/// Embedding stage view of a `Denoiser` in memory `_M`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Embedder(
    InMemory<
        diffusion::Embedder<host::Storage>,
        diffusion::Embedder<host::Dram>,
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
        let (hidden, time) = device.block_on(py, async |device| {
            embedder.forward(device, &step.0, metadata).await
        })?;
        Ok((Tensor::from_device(hidden), Tensor::from_device(time)))
    }

    /// Alias for `forward`.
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
    InMemory<diffusion::Layer<host::Storage>, diffusion::Layer<host::Dram>, diffusion::Layer>,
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
        let (hidden, time) = (hidden.as_device()?, time.as_device()?);
        let metadata = metadata.0.placed("metadata")?;
        let rows = device.block_on(py, async |device| {
            layer.forward(device, hidden, time, metadata).await
        })?;
        Ok(Tensor::from_device(rows))
    }

    /// Alias for `forward`.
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
    InMemory<diffusion::Head<host::Storage>, diffusion::Head<host::Dram>, diffusion::Head>,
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
        let (hidden, time) = (hidden.as_device()?, time.as_device()?);
        let metadata = metadata.0.placed("metadata")?;
        let output = device.block_on(py, async |device| {
            head.forward(device, hidden, time, metadata).await
        })?;
        Ok(Output(output))
    }

    /// Alias for `forward`.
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
    InMemory<diffusion::Text<host::Storage>, diffusion::Text<host::Dram>, diffusion::Text>,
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
        let tokens = tokens.as_device()?;
        let rows = device.block_on(py, async |device| text.forward(device, tokens).await)?;
        Ok(Tensor::from_device(rows))
    }

    /// Alias for `forward`.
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
    InMemory<diffusion::Vae<host::Storage>, diffusion::Vae<host::Dram>, diffusion::Vae>,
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
        let latents = latents.as_device()?;
        let samples = device.block_on(py, async |device| vae.forward(device, latents).await)?;
        Ok(Tensor::from_device(samples))
    }

    /// Alias for `forward`.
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

/// The metadata of one request in the memory its type names, which `metadata` of the pipeline packs
/// and every denoising step of the request reads. It retains the pipeline.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.diffusion")]
pub(super) struct Metadata(
    InMemory<Infallible, diffusion::Metadata<host::Dram>, diffusion::Metadata>,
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
        let placed = device.block_on(py, async |device| packed.to_device(device).await)?;
        Ok(Self(InMemory::Device(placed)))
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
            diffusion::Latent::Video(latent) => {
                format!("Latent.video({})", Tensor::describe(latent))
            }
            diffusion::Latent::Guided {
                latent,
                image,
                reference,
            } => format!(
                "Latent.guided({}, {}, {})",
                Tensor::describe(latent),
                Tensor::describe(image),
                Tensor::describe(reference)
            ),
            diffusion::Latent::AudioVideo { video, audio } => format!(
                "Latent.audio_video({}, {})",
                Tensor::describe(video),
                Tensor::describe(audio)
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

    /// A copy of each packed row's position in `host.Dram`.
    #[getter]
    #[gen_stub(override_return_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
    fn position(&self) -> Tensor {
        Tensor::from_host(self.0.position.clone())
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
            diffusion::Output::Video(video) => format!("Output(video={})", Tensor::describe(video)),
            diffusion::Output::AudioVideo { video, audio } => {
                format!(
                    "Output(video={}, audio={})",
                    Tensor::describe(video),
                    Tensor::describe(audio)
                )
            }
        }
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

/// Adds the pipeline's spec, operands and component views to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Spec>()?;
    module.add_class::<Latent>()?;
    module.add_class::<Input>()?;
    module.add_class::<Step>()?;
    module.add_class::<Output>()?;
    module.add_class::<Metadata>()?;
    module.add_class::<Denoiser>()?;
    module.add_class::<Embedder>()?;
    module.add_class::<Layer>()?;
    module.add_class::<Head>()?;
    module.add_class::<Text>()?;
    module.add_class::<Vae>()?;
    Ok(())
}
