//! A diffusion pipeline root and the components that run on its device.
//!
//! - [`Diffusion`] places a checkpoint's text encoder, denoiser and decoders together, as they
//!   share one memory budget, and lends each as a component view in its own memory.
//! - Every component's `forward` runs strictly from [`Tensor`] in [`device::Dram`] to [`Tensor`]
//!   in [`device::Dram`].
//! - The denoising steps of a request share one [`Metadata`]: `metadata` checks and packs its
//!   prompt on the host alone, [`Metadata::to_device`] copies it, and every step's [`Step`] runs
//!   beside it. The first step refines the prompt, once for all of them.
//! - Schedules, solver steps, caching hooks and media packaging stay in the framework.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::models::{Lifecycle, Model, Parameters};
use crate::registry::{self, erased::HostTensors};
use crate::{Tensor, device, host};
use furiosa_opt_std::prelude::Device;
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

/// The pipeline's parameters in memory `X`, which a root and its component views share.
struct Shared<X> {
    parameters: Arc<Parameters<minimax_h3::Model>>,
    _memory: PhantomData<X>,
}

impl<X> Clone for Shared<X> {
    fn clone(&self) -> Self {
        Self {
            parameters: Arc::clone(&self.parameters),
            _memory: PhantomData,
        }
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
    /// The placed pipeline, refused once a failed overwrite may have torn it.
    fn model(&self) -> Result<&minimax_h3::Model, Error> {
        self.parameters.loaded()
    }
}

/// The metadata of a request in the memory it is in.
#[derive(Clone)]
enum Conditioning {
    Host(Arc<minimax_h3::Prompt>),
    Dram(Arc<minimax_h3::Request>),
}

/// The metadata of one request in memory `X`, which its every denoising step reads: its packed
/// positions, and its prompt, which the first step on a device refines.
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
        let prompt = pipeline.model()?.pack(input)?;
        Ok(Self {
            conditioning: Conditioning::Host(Arc::new(prompt)),
            pipeline: pipeline.clone(),
            _memory: PhantomData,
        })
    }

    /// Copy this metadata to `device`, launching nothing; the first step that reads it there refines
    /// its prompt. The pipeline reserves device memory for one request's, so drop another's first.
    pub async fn to_device(&self, device: &mut Device) -> Result<Metadata<device::Dram>, Error> {
        let Conditioning::Host(prompt) = &self.conditioning else {
            unreachable!("host memory holds a packed prompt")
        };
        let request = prompt.to_device(device).await?;
        Ok(Metadata {
            conditioning: Conditioning::Dram(Arc::new(request)),
            pipeline: self.pipeline.clone(),
            _memory: PhantomData,
        })
    }
}

impl Metadata<device::Dram> {
    /// The placed request, refused unless `pipeline` packed it.
    fn request(&self, pipeline: &Shared<device::Dram>) -> Result<&minimax_h3::Request, Error> {
        if !Arc::ptr_eq(&self.pipeline.parameters, &pipeline.parameters) {
            return Err(Error::InvalidInput(
                "the metadata was packed by another pipeline".into(),
            ));
        }
        let Conditioning::Dram(request) = &self.conditioning else {
            unreachable!("device memory holds a placed request")
        };
        Ok(request)
    }
}

/// Diffusion pipeline root in memory `X`.
pub type Diffusion<X = device::Dram> = Model<Pipeline, X>;

impl<X> Diffusion<X> {
    /// Text encoder view retaining this pipeline.
    pub fn text(&self) -> Text<X> {
        Text(self.shared())
    }

    /// Named denoiser expert views retaining this pipeline.
    pub fn experts(&self) -> BTreeMap<String, Denoiser<X>> {
        let denoiser = Denoiser::new(self.shared());
        BTreeMap::from([("default".to_owned(), denoiser)])
    }

    /// Video VAE decoder view retaining this pipeline.
    pub fn video(&self) -> Vae<X> {
        Vae {
            shared: self.shared(),
            media: Media::Video,
        }
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    pub fn audio(&self) -> Option<Vae<X>> {
        Some(Vae {
            shared: self.shared(),
            media: Media::Audio,
        })
    }

    fn shared(&self) -> Shared<X> {
        Shared {
            parameters: Arc::clone(&self.state.parameters),
            _memory: PhantomData,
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
        Ok(Self::from_state(Pipeline {
            spec: Spec {
                architecture: listed.architecture,
                size: listed.size,
                chips: listed.chips,
                max_num_seqs: 1,
                boundary: None,
            },
            parameters: Arc::new(Parameters::read_by(
                checkpoint.clone(),
                listed.scope,
                |checkpoint, _, _| {
                    let source = checkpoint.view();
                    minimax_h3::HostParameters::from_inputs(
                        source,
                        minimax_h3::Inputs::read(source)?,
                    )
                },
            )),
        }))
    }
}

impl Diffusion<device::Dram> {
    /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
    pub fn metadata(&self, input: &Input) -> Result<Metadata<host::Dram>, Error> {
        Metadata::pack(&self.shared(), input)
    }
}

/// What a diffusion pipeline root holds, whose component views share its parameters.
pub struct Pipeline {
    spec: Spec,
    parameters: Arc<Parameters<minimax_h3::Model>>,
}

impl Pipeline {
    fn with(&self, parameters: Parameters<minimax_h3::Model>) -> Self {
        Self {
            spec: self.spec,
            parameters: Arc::new(parameters),
        }
    }
}

impl Lifecycle for Pipeline {
    type Spec = Spec;

    fn spec(&self) -> &Spec {
        &self.spec
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        Ok(self.with(self.parameters.to_host(device)?))
    }

    fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
        minimax_h3::Model::check_placement(device.placement())?;
        Ok(self.with(self.parameters.to_device(device)?))
    }

    fn replace(
        &self,
        device: Option<&mut Device>,
        updates: HostTensors<'_>,
    ) -> Result<Self, Error> {
        Ok(self.with(self.parameters.replace(device, updates)?))
    }

    fn overwrite(&mut self, device: &mut Device, updates: HostTensors<'_>) -> Result<(), Error> {
        let Some(parameters) = Arc::get_mut(&mut self.parameters) else {
            return Err(Error::InvalidInput(super::SHARED.into()));
        };
        parameters.overwrite(device, updates)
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
        self.shared.model()?.denoise(device, step, request).await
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
        self.0.model()?.embed(device, step, request).await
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
            .model()?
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
        self.0.model()?.head(device, hidden, time, request).await
    }
}

/// Text encoder component view in memory `X`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Text<X = device::Dram>(Shared<X>);

impl Text<device::Dram> {
    /// Encode 1D I32 prompt `tokens` (`[tokens]`) on `device` into BF16 rows `[tokens, width]` on
    /// `device`.
    pub async fn forward(&self, device: &mut Device, tokens: &Tensor) -> Result<Tensor, Error> {
        self.0.model()?.encode(device, tokens).await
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
            Media::Video => self.shared.model()?.decode_video(device, latents).await,
            Media::Audio => self.shared.model()?.decode_audio(device, latents).await,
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
