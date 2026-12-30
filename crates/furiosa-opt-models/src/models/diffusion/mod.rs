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
use crate::checkpoint::config::diffusion::minimax_h3 as config;
use crate::models::{HostTensors, Model, Moves, Parameters};
use crate::registry;
use crate::{Tensor, device, host};
use furiosa_opt_std::prelude::Device;
use minimax_h3::Placed;
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod minimax_h3;

pub use super::Options;

/// Diffusion pipeline root in memory `X`.
pub type Diffusion<X = device::Dram> = Model<Pipeline, X>;

impl Diffusion<host::Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents and
    /// `options` without opening a device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        let source = checkpoint.view();
        let listed = registry::select(registry::DIFFUSIONS, source, &options)?;
        let inputs = config::check(source)?;
        let pipeline = Pipeline {
            spec: Spec {
                architecture: listed.architecture,
                size: listed.size,
                chips: listed.chips,
                max_num_seqs: 1,
                boundary: None,
            },
            parameters: Arc::new(Parameters::new(checkpoint.clone(), inputs)),
        };
        Ok(Self::from_kind(pipeline, Pipeline::MOVES))
    }
}

impl<X> Diffusion<X> {
    /// Capabilities, topology and concurrency of this pipeline.
    pub fn spec(&self) -> &Spec {
        &self.kind.spec
    }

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
            parameters: Arc::clone(&self.kind.parameters),
            _memory: PhantomData,
        }
    }
}

impl Diffusion<device::Dram> {
    /// Check `input`, what every denoising step of a request shares, and pack it on the host alone.
    pub fn metadata(&self, input: &Input) -> Result<Metadata<host::Dram>, Error> {
        Metadata::pack(&self.shared(), input)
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

/// What every denoising step of a request shares.
#[derive(Clone, Debug)]
pub struct Input {
    /// The prompt's encoded rows, in device memory.
    pub condition: Tensor,
    /// The position of each packed row, which the host reads.
    pub position: Tensor<host::Dram>,
}

/// Device operands of one denoising step.
#[derive(Clone, Debug)]
pub struct Step {
    pub time: Tensor,
    pub latent: Latent,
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

/// Velocity outputs of one denoising step, in device memory.
#[derive(Clone, Debug)]
pub enum Output {
    /// Video velocity tensor.
    Video(Tensor),
    /// Joint video and audio velocity tensors.
    AudioVideo { video: Tensor, audio: Tensor },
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

impl<X> fmt::Debug for Metadata<X> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Metadata")
            .field("memory", &self._memory)
            .finish_non_exhaustive()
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
        let blocks = (0..Placed::DEPTH)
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Media {
    Video,
    Audio,
}

/// What a diffusion pipeline root holds, whose component views share its parameters.
pub struct Pipeline {
    spec: Spec,
    parameters: Arc<Parameters<Placed>>,
}

impl Pipeline {
    const MOVES: Moves<Self> = Moves {
        spec: |kind| &kind.spec,
        to_host: Self::to_host,
        to_device: Self::to_device,
        replace: Self::replace,
        overwrite: Self::overwrite,
    };

    fn with(&self, parameters: Parameters<Placed>) -> Self {
        Self {
            spec: self.spec,
            parameters: Arc::new(parameters),
        }
    }

    fn to_host(&self, device: Option<&mut Device>) -> Result<Self, Error> {
        Ok(self.with(self.parameters.to_host(device)?))
    }

    fn to_device(&self, device: &mut Device) -> Result<Self, Error> {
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
            return Err(Error::invalid(super::SHARED));
        };
        parameters.overwrite(device, updates)
    }
}

/// The pipeline's parameters in memory `X`, which a root and its component views share.
struct Shared<X> {
    parameters: Arc<Parameters<Placed>>,
    _memory: PhantomData<X>,
}

impl Shared<device::Dram> {
    /// The placed pipeline, refused once a failed overwrite may have torn it.
    fn model(&self) -> Result<&Placed, Error> {
        self.parameters.loaded()
    }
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

/// The metadata of a request in the memory it is in.
#[derive(Clone)]
enum Conditioning {
    Host(Arc<minimax_h3::Prompt>),
    Dram(Arc<minimax_h3::Request>),
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint::config::diffusion::minimax_h3::tests::documents;
    use furiosa_opt_std::prelude::Topology;

    /// A pipeline refuses another placement before it reads a weight, names the weights its
    /// checkpoint lacks, and takes no overwrite while a view of it lives.
    #[test]
    fn refuses_a_pipeline_it_cannot_place_or_write() {
        // An unoptimized build moves the trees through frames larger than a test thread's stack.
        let refuse = std::thread::Builder::new().stack_size(64 << 20);
        let refused = refuse.spawn(check_refusals).unwrap().join().unwrap();
        refused.unwrap();
    }

    fn check_refusals() -> Result<(), Error> {
        let source = documents();
        let stored = Diffusion::<host::Storage>::new(&source, Options::new())?;
        let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
        assert!(matches!(
            stored.to_device(&mut device),
            Err(Error::Unsupported { name, .. }) if name == "placement"
        ));
        assert!(matches!(
            stored.to_host(),
            Err(Error::Missing(names))
                if names.iter().all(|name| name.starts_with("text_encoder.model.language_model."))
        ));
        let mut pipeline = stored.kind.with_view();
        assert!(matches!(
            pipeline.0.overwrite(&mut device, (&BTreeMap::<_, Tensor<host::Storage>>::new()).into()),
            Err(Error::InvalidInput(reason)) if reason == crate::models::SHARED
        ));
        drop(pipeline.1);
        Ok(())
    }

    impl Pipeline {
        /// This pipeline and a view of it.
        fn with_view(self) -> (Self, Shared<host::Storage>) {
            let shared = Shared {
                parameters: Arc::clone(&self.parameters),
                _memory: PhantomData,
            };
            (self, shared)
        }
    }
}
