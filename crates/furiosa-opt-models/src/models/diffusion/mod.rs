//! A diffusion pipeline root and the components that run on its device.
//!
//! - [`Diffusion`] places a checkpoint's text encoder, denoiser and decoders together, as they
//!   share one memory budget, and lends each as a component view in its own memory.
//! - Every component's `forward` runs strictly from [`Tensor`] in [`device::Dram`] to [`Tensor`]
//!   in [`device::Dram`].
//! - The denoising steps of a request share one [`Metadata`]: `metadata` checks and packs its
//!   prompt on the host alone, [`Metadata::to_device`] conditions it once, and every step's
//!   [`Step`] runs beside it.
//! - Schedules, solver steps, caching hooks and media packaging stay in the framework.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::registry::{self, erased::HostTensors};
use crate::{Tensor, device, host};
use furiosa_opt_std::prelude::{Device, Placement};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod minimax_h3;

pub use super::Options;

/// Capabilities, topology, concurrency, and optional noise-schedule boundary of a [`Diffusion`].
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
    pub architecture: &'static str,
    pub size: &'static str,
    pub chips: usize,
    /// Concurrent sequences the pipeline serves at most.
    pub max_num_seqs: usize,
    pub boundary: Option<f32>,
}

/// What every denoising step of a request shares.
#[derive(Clone, Debug)]
pub struct Input {
    /// The prompt's encoded rows, in device memory.
    pub condition: Tensor,
    /// The position of each packed row, which the host reads.
    pub position: Tensor<host::Dram>,
}

/// Noisy latents of one denoising step, in device memory.
#[derive(Clone, Debug)]
pub enum Latent {
    /// Single video latent tensor.
    Video(Tensor),
    /// Video latent conditioned on image and reference tensors.
    Guided {
        latent: Tensor,
        image: Tensor,
        reference: Tensor,
    },
    /// Joint video and audio latents.
    AudioVideo { video: Tensor, audio: Tensor },
}

/// Device operands of one denoising step.
#[derive(Clone, Debug)]
pub struct Step {
    pub time: Tensor,
    pub latent: Latent,
}

/// Velocity outputs of one denoising step, in device memory.
#[derive(Clone, Debug)]
pub enum Output {
    /// Video velocity tensor.
    Video(Tensor),
    /// Joint video and audio velocity tensors.
    AudioVideo { video: Tensor, audio: Tensor },
}

/// The pipeline in the memory it is in, which its component views share.
#[derive(Clone)]
enum State {
    /// A checkpoint no weight is read from yet.
    Storage(Arc<Checkpoint>),
    Host(Arc<minimax_h3::HostParameters>),
    Dram(Arc<minimax_h3::Model>),
}

/// The pipeline in memory `X` that a root and its component views share.
struct Shared<X> {
    state: State,
    _memory: PhantomData<X>,
}

impl<X> Shared<X> {
    fn new(state: State) -> Self {
        Self {
            state,
            _memory: PhantomData,
        }
    }
}

impl<X> Clone for Shared<X> {
    fn clone(&self) -> Self {
        Self::new(self.state.clone())
    }
}

impl<X> fmt::Debug for Shared<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Shared")
            .field("memory", &self._memory)
            .finish_non_exhaustive()
    }
}

impl Shared<device::Dram> {
    fn model(&self) -> &minimax_h3::Model {
        let State::Dram(model) = &self.state else {
            unreachable!("device memory holds a placed model")
        };
        model
    }
}

/// The metadata of a request in the memory it is in.
#[derive(Clone)]
enum Conditioning {
    Host(Arc<minimax_h3::Prompt>),
    Dram(Arc<minimax_h3::Request>),
}

/// The metadata of one request in memory `X`, which its every denoising step reads: its packed
/// positions, and on a device its conditioned prompt.
///
/// It retains the pipeline that packed it, whose weights take no overwrite until it is dropped.
#[derive(Clone)]
pub struct Metadata<X = device::Dram> {
    conditioning: Conditioning,
    pipeline: Shared<device::Dram>,
    _memory: PhantomData<X>,
}

impl<X> fmt::Debug for Metadata<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Metadata")
            .field("memory", &self._memory)
            .finish_non_exhaustive()
    }
}

impl Metadata<host::Dram> {
    fn pack(pipeline: &Shared<device::Dram>, input: &Input) -> Result<Self, Error> {
        let prompt = minimax_h3::Prompt::new(input)?;
        Ok(Self {
            conditioning: Conditioning::Host(Arc::new(prompt)),
            pipeline: pipeline.clone(),
            _memory: PhantomData,
        })
    }

    /// Place this metadata on `device` and condition its prompt there, once for all of the
    /// request's steps. The pipeline reserves device memory for one request's, so drop another's
    /// first.
    pub async fn to_device(&self, device: &mut Device) -> Result<Metadata<device::Dram>, Error> {
        let Conditioning::Host(prompt) = &self.conditioning else {
            unreachable!("host memory holds a packed prompt")
        };
        let request = self.pipeline.model().condition(device, prompt).await?;
        Ok(Metadata {
            conditioning: Conditioning::Dram(Arc::new(request)),
            pipeline: self.pipeline.clone(),
            _memory: PhantomData,
        })
    }
}

impl Metadata<device::Dram> {
    /// The conditioned request, refused unless `pipeline` conditioned it.
    fn request(&self, pipeline: &Shared<device::Dram>) -> Result<&minimax_h3::Request, Error> {
        if !std::ptr::eq(self.pipeline.model(), pipeline.model()) {
            return Err(Error::InvalidInput(
                "the metadata was packed by another pipeline".into(),
            ));
        }
        let Conditioning::Dram(request) = &self.conditioning else {
            unreachable!("device memory holds a conditioned request")
        };
        Ok(request)
    }
}

/// Diffusion pipeline root in memory `X`.
pub struct Diffusion<X = device::Dram> {
    spec: Spec,
    shared: Shared<X>,
}

impl<X> fmt::Debug for Diffusion<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Diffusion")
            .field("memory", &self.shared._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<X> Diffusion<X> {
    /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Text encoder view retaining this pipeline.
    pub fn text(&self) -> Text<X> {
        Text(self.shared.clone())
    }

    /// Named denoiser expert views retaining this pipeline.
    pub fn experts(&self) -> BTreeMap<String, Denoiser<X>> {
        let denoiser = Denoiser::new(self.shared.clone());
        BTreeMap::from([("default".to_owned(), denoiser)])
    }

    /// Video VAE decoder view retaining this pipeline.
    pub fn video(&self) -> Vae<X> {
        Vae {
            shared: self.shared.clone(),
            media: Media::Video,
        }
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    pub fn audio(&self) -> Option<Vae<X>> {
        Some(Vae {
            shared: self.shared.clone(),
            media: Media::Audio,
        })
    }

    /// Validate whether `placement` satisfies this pipeline's device topology.
    fn check_placement(&self, placement: &Placement) -> Result<(), Error> {
        minimax_h3::Model::check_placement(placement)
    }

    /// Place `prepared` on `device`, releasing each component's handle once it is uploaded.
    fn place(
        &self,
        prepared: minimax_h3::HostParameters,
        device: &mut Device,
    ) -> Result<Diffusion<device::Dram>, Error> {
        Ok(self.with(State::Dram(prepared.place(device)?)))
    }

    fn with<N>(&self, state: State) -> Diffusion<N> {
        Diffusion {
            spec: self.spec,
            shared: Shared::new(state),
        }
    }
}

impl Diffusion<host::Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents and
    /// `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let source = checkpoint.view();
        let listed = registry::select(registry::DIFFUSIONS, source, &options)?;
        minimax_h3::Inputs::read(source)?;
        Ok(Self {
            spec: Spec {
                architecture: listed.architecture,
                size: listed.size,
                chips: listed.chips,
                max_num_seqs: 1,
                boundary: None,
            },
            shared: Shared::new(State::Storage(Arc::new(checkpoint.clone()))),
        })
    }

    /// Load and validate all pipeline weights into host memory without opening a device.
    pub fn to_host(&self) -> Result<Diffusion<host::Dram>, Error> {
        Ok(self.with(State::Host(Arc::new(self.prepare()?))))
    }

    /// Validate placement, load weights into host memory, and place the pipeline on `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        self.place(self.prepare()?, device)
    }

    fn prepare(&self) -> Result<minimax_h3::HostParameters, Error> {
        let State::Storage(checkpoint) = &self.shared.state else {
            unreachable!("Storage holds a checkpoint")
        };
        let source = checkpoint.view();
        minimax_h3::HostParameters::from_inputs(source, minimax_h3::Inputs::read(source)?)
    }
}

impl Diffusion<host::Dram> {
    /// Validate placement and upload this pipeline's host-staged weights onto `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        let State::Host(prepared) = &self.shared.state else {
            unreachable!("host memory holds prepared weights")
        };
        self.place(minimax_h3::HostParameters::clone(prepared), device)
    }

    /// Build a new host pipeline from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<'a>(&self, updates: impl Into<HostTensors<'a>>) -> Result<Self, Error> {
        let State::Host(prepared) = &self.shared.state else {
            unreachable!("host memory holds prepared weights")
        };
        let next = updates.into().read(|source| prepared.replace(source))?;
        Ok(self.with(State::Host(Arc::new(next))))
    }

    /// Overwrite this host pipeline atomically with the tensors of `updates`.
    pub fn overwrite<'a>(&mut self, updates: impl Into<HostTensors<'a>>) -> Result<(), Error> {
        let State::Host(prepared) = &self.shared.state else {
            unreachable!("host memory holds prepared weights")
        };
        let next = updates.into().read(|source| prepared.replace(source))?;
        self.shared = Shared::new(State::Host(Arc::new(next)));
        Ok(())
    }
}

impl Diffusion<device::Dram> {
    /// Download this pipeline's weights from `device` into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Diffusion<host::Dram>, Error> {
        let prepared = self.shared.model().to_host(device)?;
        Ok(self.with(State::Host(Arc::new(prepared))))
    }

    /// Build a new device pipeline from the tensors of `updates`, by their checkpoint names,
    /// aliasing every other leaf zero-copy.
    pub fn replace<'a>(
        &self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<Self, Error> {
        let next = self.shared.model().replace(device, updates.into())?;
        Ok(self.with(State::Dram(next)))
    }

    /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
    pub fn metadata(&self, input: &Input) -> Result<Metadata<host::Dram>, Error> {
        Metadata::pack(&self.shared, input)
    }

    /// Overwrite this device pipeline in place with the tensors of `updates`, refusing shared
    /// aliases, component views and metadata.
    pub fn overwrite<'a>(
        &mut self,
        device: &mut Device,
        updates: impl Into<HostTensors<'a>>,
    ) -> Result<(), Error> {
        let State::Dram(model) = &mut self.shared.state else {
            unreachable!("device memory holds a placed model")
        };
        let Some(model) = Arc::get_mut(model) else {
            return Err(Error::InvalidInput(super::SHARED.into()));
        };
        model.overwrite(device, updates.into())
    }
}

/// Denoiser expert component view in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Denoiser<X = device::Dram> {
    shared: Shared<X>,
    blocks: Vec<Layer<X>>,
}

impl<X> Denoiser<X> {
    fn new(shared: Shared<X>) -> Self {
        let blocks = (0..minimax_h3::Model::DEPTH)
            .map(|index| Layer {
                shared: shared.clone(),
                index,
            })
            .collect();
        Self { shared, blocks }
    }

    /// Embedding stage view retaining this pipeline.
    pub fn embed(&self) -> Embedder<X> {
        Embedder(self.shared.clone())
    }

    /// Ordered transformer block views retaining this pipeline.
    pub fn blocks(&self) -> &[Layer<X>] {
        &self.blocks
    }

    /// Output head stage view retaining this pipeline.
    pub fn head(&self) -> Head<X> {
        Head(self.shared.clone())
    }
}

impl Denoiser<device::Dram> {
    /// The metadata of a request that this expert denoises, as [`Diffusion::metadata`] packs it.
    pub fn metadata(&self, input: &Input) -> Result<Metadata<host::Dram>, Error> {
        Metadata::pack(&self.shared, input)
    }

    /// Evaluate `step` of the request of `metadata` on `device`, computing every block.
    pub async fn forward(
        &self,
        device: &mut Device,
        step: &Step,
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        let request = metadata.request(&self.shared)?;
        self.shared.model().denoise(device, step, request).await
    }
}

/// Embedding stage view of a [`Denoiser`] in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Embedder<X = device::Dram>(Shared<X>);

impl Embedder<device::Dram> {
    /// Project the media and timesteps of `step` beside the prompt of `metadata` into joint hidden
    /// rows and embedded timesteps on `device`.
    pub async fn forward(
        &self,
        device: &mut Device,
        step: &Step,
        metadata: &Metadata,
    ) -> Result<(Tensor, Tensor), Error> {
        let request = metadata.request(&self.0)?;
        self.0.model().embed(device, step, request).await
    }
}

/// One transformer block view of a [`Denoiser`] in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Layer<X = device::Dram> {
    shared: Shared<X>,
    index: usize,
}

impl Layer<device::Dram> {
    /// Run this transformer block on `device` over `hidden` and the step's embedded `time`.
    pub async fn forward(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        time: &Tensor,
        metadata: &Metadata,
    ) -> Result<Tensor, Error> {
        let request = metadata.request(&self.shared)?;
        self.shared
            .model()
            .block(device, self.index, hidden, time, request)
            .await
    }
}

/// Output head stage view of a [`Denoiser`] in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Head<X = device::Dram>(Shared<X>);

impl Head<device::Dram> {
    /// Project final `hidden` rows with the step's embedded `time` into velocity outputs on
    /// `device`.
    pub async fn forward(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        time: &Tensor,
        metadata: &Metadata,
    ) -> Result<Output, Error> {
        let request = metadata.request(&self.0)?;
        self.0.model().head(device, hidden, time, request).await
    }
}

/// Text encoder component view in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Text<X = device::Dram>(Shared<X>);

impl Text<device::Dram> {
    /// Encode 1D I32 prompt `tokens` (`[tokens]`) on `device` into BF16 rows `[tokens, width]` on
    /// `device`.
    pub async fn forward(&self, device: &mut Device, tokens: &Tensor) -> Result<Tensor, Error> {
        self.0.model().encode(device, tokens).await
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Media {
    Video,
    Audio,
}

/// VAE decoder component view in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Vae<X = device::Dram> {
    shared: Shared<X>,
    media: Media,
}

impl Vae<device::Dram> {
    /// Decode FP32 `latents` on `device` into FP32 media samples on `device`.
    pub async fn forward(&self, device: &mut Device, latents: &Tensor) -> Result<Tensor, Error> {
        match self.media {
            Media::Video => self.shared.model().decode_video(device, latents).await,
            Media::Audio => self.shared.model().decode_audio(device, latents).await,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Denoiser, Diffusion, Embedder, Head, Input, Latent, Layer, Metadata, Options, Output, Spec,
        Step, Text, Vae,
    };
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{device, host};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    fn assert_data_traits<T: Clone + Debug + Send + Sync>() {}

    /// `Diffusion::new` refuses non-diffusion, unknown, and unimplemented checkpoints without
    /// opening a device, and diffusion types satisfy `Debug + Send + Sync`.
    #[test]
    fn rejects_non_diffusion() {
        assert_handle_traits::<Diffusion<host::Storage>>();
        assert_handle_traits::<Diffusion<host::Dram>>();
        assert_handle_traits::<Diffusion<device::Dram>>();
        assert_handle_traits::<Denoiser>();
        assert_handle_traits::<Denoiser<host::Storage>>();
        assert_handle_traits::<Embedder>();
        assert_handle_traits::<Layer>();
        assert_handle_traits::<Head>();
        assert_handle_traits::<Text>();
        assert_handle_traits::<Text<host::Storage>>();
        assert_handle_traits::<Text<host::Dram>>();
        assert_handle_traits::<Vae>();
        assert_handle_traits::<Vae<host::Storage>>();
        assert_data_traits::<Spec>();
        assert_data_traits::<Input>();
        assert_data_traits::<Latent>();
        assert_data_traits::<Output>();
        assert_data_traits::<Step>();
        assert_data_traits::<Metadata<host::Dram>>();
        assert_data_traits::<Metadata>();

        let spec = Spec {
            architecture: "MiniMaxH3Pipeline",
            size: "FL2VA",
            chips: 4,
            max_num_seqs: 1,
            boundary: Some(0.5),
        };
        assert_eq!(spec.chips, 4);
        assert_eq!(spec.boundary, Some(0.5));
        let copy = spec;
        assert_eq!(copy, spec);

        let decoder = Checkpoint {
            configs: [(
                "config.json".into(),
                json!({"architectures": ["Qwen3ForCausalLM"]}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::new(&decoder, Options::new()),
            Err(Error::Unsupported { name, .. }) if name == "Qwen3ForCausalLM"
        ));

        let unimplemented = Checkpoint {
            configs: [(
                "model_index.json".into(),
                json!({"_class_name": "FluxPipeline"}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::new(&unimplemented, Options::new()),
            Err(Error::Unsupported { name, .. }) if name == "FluxPipeline"
        ));

        let missing = Checkpoint {
            configs: [("config.json".into(), json!({}))].into(),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::new(&missing, Options::new()),
            Err(Error::InvalidData { name, .. }) if name == "config.json:architectures"
        ));

        let unknown = Checkpoint {
            configs: [(
                "model_index.json".into(),
                json!({"_class_name": "UnknownDiffusionPipeline"}),
            )]
            .into(),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::new(&unknown, Options::new()),
            Err(Error::Unsupported { name, .. }) if name == "UnknownDiffusionPipeline"
        ));
    }

    /// Opening refuses zero chips as invalid input, another chip count or architecture as
    /// unsupported, and serves the architecture the options name whatever the index names.
    #[test]
    fn checks_options_before_documents() {
        let index = |index: serde_json::Value| Checkpoint {
            configs: [("model_index.json".into(), index)].into(),
            ..Default::default()
        };
        let pipeline = index(json!({"_class_name": "MiniMaxH3Pipeline"}));
        let open = |options| Diffusion::<host::Storage>::new(&pipeline, options).map(drop);
        assert!(matches!(
            open(Options::new().chips(0)),
            Err(Error::InvalidInput(_))
        ));
        assert!(matches!(
            open(Options::new().chips(1)),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            open(Options::new().architecture("Qwen3ForCausalLM")),
            Err(Error::Unsupported { name, .. }) if name == "Qwen3ForCausalLM"
        ));
        let unnamed = index(json!({}));
        assert!(matches!(
            Diffusion::<host::Storage>::new(&unnamed, Options::new()),
            Err(Error::InvalidData { name, .. }) if name == "model_index.json:_class_name"
        ));
        let named = Options::new().chips(4).architecture("MiniMaxH3Pipeline");
        assert!(matches!(
            Diffusion::<host::Storage>::new(&unnamed, named),
            Err(Error::Missing(names)) if names == ["model_index.json:transformer"]
        ));
    }
}
