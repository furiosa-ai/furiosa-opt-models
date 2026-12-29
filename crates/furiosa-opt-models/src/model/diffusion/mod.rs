//! A diffusion pipeline root and the components that run on its device.
//!
//! - [`Diffusion`] places a checkpoint's text encoder, denoiser and decoders together, as they
//!   share one memory budget, and lends each as a component view in its own memory.
//! - Every component's `forward` runs strictly from [`Tensor`] in [`device::Dram`] to [`Tensor`]
//!   in [`device::Dram`].
//! - Schedules, solver steps, caching hooks and media packaging stay in the framework.

use crate::Error;
use crate::checkpoint::{Checkpoint, View};
use crate::registry::{self, Implementation};
use crate::tensor::Lazy;
use crate::{HostMemory, Tensor, device, host};
use furiosa_opt_std::prelude::{Device, Placement};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod minimax_h3;

/// Choices for opening a [`Diffusion`] pipeline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    chips: Option<usize>,
    architecture: Option<String>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected pipeline allows; opening
    /// refuses zero.
    pub fn chips(self, chips: usize) -> Self {
        Self {
            chips: Some(chips),
            ..self
        }
    }

    /// Select the architecture `name` instead of the one the checkpoint's `model_index.json`
    /// names; opening refuses a name the registry does not serve.
    pub fn architecture(self, name: impl Into<String>) -> Self {
        Self {
            architecture: Some(name.into()),
            ..self
        }
    }
}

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

/// Noisy latent operand of one denoising step, in device memory.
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
    /// Joint video and audio latents with packed sequence positions.
    AudioVideo {
        video: Tensor,
        audio: Tensor,
        position: Tensor,
    },
}

/// Device operands of one denoising step.
#[derive(Clone, Debug)]
pub struct Input {
    pub time: Tensor,
    pub condition: Tensor,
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

/// Per-step conditioning and embedded-timestep context shared across [`Embedder`], [`Layer`], and
/// [`Head`].
#[derive(Clone, Debug)]
pub struct Context(Arc<minimax_h3::model::StepContext>);

#[derive(Clone)]
enum Backing {
    Storage {
        checkpoint: Arc<Checkpoint>,
        inputs: Arc<minimax_h3::Inputs>,
    },
    Host(Arc<minimax_h3::Prepared>),
    Device(Arc<minimax_h3::Model>),
}

/// The pipeline in memory `Space` that a root and its component views share.
struct Shared<Space> {
    backing: Backing,
    _memory: PhantomData<Space>,
}

impl<Space> Shared<Space> {
    fn new(backing: Backing) -> Self {
        Self {
            backing,
            _memory: PhantomData,
        }
    }
}

impl<Space> Clone for Shared<Space> {
    fn clone(&self) -> Self {
        Self::new(self.backing.clone())
    }
}

impl<Space> fmt::Debug for Shared<Space> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Shared")
            .field("memory", &self._memory)
            .finish_non_exhaustive()
    }
}

impl Shared<device::Dram> {
    fn model(&self) -> &minimax_h3::Model {
        let Backing::Device(model) = &self.backing else {
            unreachable!("device memory holds a placed model")
        };
        model
    }
}

/// Diffusion pipeline root in memory `Space`.
pub struct Diffusion<Space = device::Dram> {
    spec: Spec,
    shared: Shared<Space>,
}

impl<Space> fmt::Debug for Diffusion<Space> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Diffusion")
            .field("memory", &self.shared._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<Space> Diffusion<Space> {
    /// Capabilities, topology, concurrency, and noise-schedule boundary of this pipeline.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Text encoder view retaining this pipeline.
    pub fn text(&self) -> Text<Space> {
        Text(self.shared.clone())
    }

    /// Named denoiser expert views retaining this pipeline.
    pub fn experts(&self) -> BTreeMap<String, Denoiser<Space>> {
        let denoiser = Denoiser::new(self.shared.clone());
        BTreeMap::from([("default".to_owned(), denoiser)])
    }

    /// Video VAE decoder view retaining this pipeline.
    pub fn video(&self) -> Vae<Space> {
        Vae {
            shared: self.shared.clone(),
            media: Media::Video,
        }
    }

    /// Optional audio VAE decoder view retaining this pipeline.
    pub fn audio(&self) -> Option<Vae<Space>> {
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
    fn place<X: minimax_h3::Placeable>(
        &self,
        prepared: minimax_h3::Prepared<X>,
        device: &mut Device,
    ) -> Result<Diffusion<device::Dram>, Error> {
        Ok(self.with_backing(Backing::Device(prepared.place(device)?)))
    }

    fn with_backing<N>(&self, backing: Backing) -> Diffusion<N> {
        Diffusion {
            spec: self.spec,
            shared: Shared::new(backing),
        }
    }
}

impl Diffusion<host::Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents and
    /// `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let asked = options.chips.map(registry::non_zero_chips).transpose()?;
        let named = options
            .architecture
            .as_deref()
            .map(registry::listed_architecture)
            .transpose()?;
        let source = checkpoint.view();
        let (architecture, implementations) = registry::resolve_architecture(source, named)?;
        let implementation =
            Implementation::choose_diffusion(architecture, implementations, source)?;
        let chips = implementation.chips();
        if asked.is_some_and(|asked| asked.get() != chips) {
            return Err(Error::Unsupported {
                name: "chips".into(),
                reason: format!("the {architecture} pipeline runs on {chips} chips"),
            });
        }
        implementation.check(source)?;
        let inputs = minimax_h3::Inputs::read(source)?;
        Ok(Self {
            spec: Spec {
                architecture,
                size: implementation.size(),
                chips,
                max_num_seqs: 1,
                boundary: None,
            },
            shared: Shared::new(Backing::Storage {
                checkpoint: Arc::new(checkpoint.clone()),
                inputs: Arc::new(inputs),
            }),
        })
    }

    /// Load and validate all pipeline weights into host memory without opening a device.
    pub fn to_host(&self) -> Result<Diffusion<host::Dram>, Error> {
        Ok(self.with_backing(Backing::Host(Arc::new(self.prepare()?.to_host()?))))
    }

    /// Validate placement and every weight's header, then place the pipeline on `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        self.place(self.prepare()?, device)
    }

    fn prepare(&self) -> Result<minimax_h3::Prepared<Lazy>, Error> {
        let Backing::Storage { checkpoint, inputs } = &self.shared.backing else {
            unreachable!("Storage holds a checkpoint and checked documents")
        };
        minimax_h3::Prepared::from_inputs(checkpoint.view(), minimax_h3::Inputs::clone(inputs))
    }
}

impl Diffusion<host::Dram> {
    /// Validate placement and upload this pipeline's host-staged weights onto `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        let Backing::Host(prepared) = &self.shared.backing else {
            unreachable!("host memory holds prepared weights")
        };
        self.place(minimax_h3::Prepared::clone(prepared), device)
    }

    /// Build a new host pipeline from the tensors of `updates`, by their checkpoint names, sharing
    /// every other leaf zero-copy.
    pub fn replace<Space: HostMemory>(
        &self,
        updates: &BTreeMap<String, Tensor<Space>>,
    ) -> Result<Self, Error> {
        let Backing::Host(prepared) = &self.shared.backing else {
            unreachable!("host memory holds prepared weights")
        };
        let next = prepared.replace(View::from_tensors(updates))?;
        Ok(self.with_backing(Backing::Host(Arc::new(next))))
    }

    /// Overwrite this host pipeline atomically with the tensors of `updates`.
    pub fn overwrite<Space: HostMemory>(
        &mut self,
        updates: &BTreeMap<String, Tensor<Space>>,
    ) -> Result<(), Error> {
        let Backing::Host(prepared) = &self.shared.backing else {
            unreachable!("host memory holds prepared weights")
        };
        let next = prepared.replace(View::from_tensors(updates))?;
        self.shared = Shared::new(Backing::Host(Arc::new(next)));
        Ok(())
    }
}

impl Diffusion<device::Dram> {
    /// Download this pipeline's weights from `device` into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Diffusion<host::Dram>, Error> {
        let prepared = self.shared.model().to_host(device)?;
        Ok(self.with_backing(Backing::Host(Arc::new(prepared))))
    }

    /// Build a new device pipeline from the tensors of `updates`, by their checkpoint names,
    /// aliasing every other leaf zero-copy.
    pub fn replace<Space: HostMemory>(
        &self,
        device: &mut Device,
        updates: &BTreeMap<String, Tensor<Space>>,
    ) -> Result<Self, Error> {
        let next = self
            .shared
            .model()
            .replace(device, View::from_tensors(updates))?;
        Ok(self.with_backing(Backing::Device(next)))
    }

    /// Overwrite this device pipeline in place with the tensors of `updates`, refusing shared
    /// aliases and component views.
    pub fn overwrite<Space: HostMemory>(
        &mut self,
        device: &mut Device,
        updates: &BTreeMap<String, Tensor<Space>>,
    ) -> Result<(), Error> {
        let Backing::Device(model) = &mut self.shared.backing else {
            unreachable!("device memory holds a placed model")
        };
        let Some(model) = Arc::get_mut(model) else {
            return Err(Error::InvalidInput(
                "HBM weights are shared with another handle; use replace instead".into(),
            ));
        };
        model.overwrite(device, View::from_tensors(updates))
    }
}

/// Denoiser expert component view in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Denoiser<Space = device::Dram> {
    shared: Shared<Space>,
    blocks: Vec<Layer<Space>>,
}

impl<Space> Denoiser<Space> {
    fn new(shared: Shared<Space>) -> Self {
        let blocks = (0..minimax_h3::Model::DEPTH)
            .map(|index| Layer {
                shared: shared.clone(),
                index,
            })
            .collect();
        Self { shared, blocks }
    }

    /// Embedding stage view retaining this pipeline.
    pub fn embed(&self) -> Embedder<Space> {
        Embedder(self.shared.clone())
    }

    /// Ordered transformer block views retaining this pipeline.
    pub fn blocks(&self) -> &[Layer<Space>] {
        &self.blocks
    }

    /// Output head stage view retaining this pipeline.
    pub fn head(&self) -> Head<Space> {
        Head(self.shared.clone())
    }
}

impl Denoiser<device::Dram> {
    /// Evaluate one denoising step on `device`, computing every block.
    pub async fn forward(&self, device: &mut Device, input: &Input) -> Result<Output, Error> {
        self.shared.model().denoise(device, input).await
    }
}

/// Embedding stage view of a [`Denoiser`] in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Embedder<Space = device::Dram>(Shared<Space>);

impl Embedder<device::Dram> {
    /// Project media, timesteps, and condition into joint hidden rows and step context on `device`.
    pub async fn forward(
        &self,
        device: &mut Device,
        input: &Input,
    ) -> Result<(Tensor, Context), Error> {
        let (hidden, context) = self.0.model().embed(device, input).await?;
        Ok((hidden, Context(context)))
    }
}

/// One transformer block view of a [`Denoiser`] in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Layer<Space = device::Dram> {
    shared: Shared<Space>,
    index: usize,
}

impl Layer<device::Dram> {
    /// Run this transformer block on `device` over `hidden` and `context`.
    pub async fn forward(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Tensor, Error> {
        self.shared
            .model()
            .block(device, self.index, hidden, &context.0)
            .await
    }
}

/// Output head stage view of a [`Denoiser`] in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Head<Space = device::Dram>(Shared<Space>);

impl Head<device::Dram> {
    /// Project final `hidden` rows with `context` into velocity outputs on `device`.
    pub async fn forward(
        &self,
        device: &mut Device,
        hidden: &Tensor,
        context: &Context,
    ) -> Result<Output, Error> {
        self.0.model().head(device, hidden, &context.0).await
    }
}

/// Text encoder component view in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Text<Space = device::Dram>(Shared<Space>);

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

/// VAE decoder component view in memory `Space`, retaining its pipeline.
#[derive(Clone, Debug)]
pub struct Vae<Space = device::Dram> {
    shared: Shared<Space>,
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
        Context, Denoiser, Diffusion, Embedder, Head, Input, Latent, Layer, Options, Output, Spec,
        Text, Vae,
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
        assert_data_traits::<Context>();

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
            Err(Error::Unsupported { name, .. }) if name == "pipeline"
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
            Err(Error::InvalidData { name, .. }) if name == "UnknownDiffusionPipeline"
        ));
    }

    /// Opening refuses zero chips and an unlisted architecture as invalid input, another chip count
    /// as unsupported, and serves the architecture the options name whatever the index names.
    #[test]
    fn checks_options_before_documents() {
        let index = |index: serde_json::Value| Checkpoint {
            configs: [("model_index.json".into(), index)].into(),
            ..Default::default()
        };
        let pipeline = index(json!({"_class_name": "MiniMaxH3Pipeline"}));
        let open = |options| Diffusion::<host::Storage>::new(&pipeline, options).map(drop);
        for refused in [
            Options::new().chips(0),
            Options::new().architecture("UnknownDiffusionPipeline"),
        ] {
            assert!(matches!(open(refused), Err(Error::InvalidInput(_))));
        }
        assert!(matches!(
            open(Options::new().chips(1)),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            open(Options::new().architecture("Qwen3ForCausalLM")),
            Err(Error::Unsupported { name, .. }) if name == "pipeline"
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
