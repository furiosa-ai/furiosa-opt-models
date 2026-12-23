//! Model-agnostic diffusion root types and pipeline execution adapters.

use crate::Tensor;
use crate::load;
use crate::registry::{Implementation, Pipeline as RegistryPipeline};
use crate::residency::{SharedDevice, block_on};
use crate::transfer::{Hbm, Host, Storage};
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_std::Placement;
use std::collections::BTreeMap;
use std::io;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod minimax_h3;

pub use minimax_h3::metadata::{FrameworkMetadata, NormalizedMetadata, VideoLayout};
pub use minimax_h3::runtime::{
    AudioOutput, Decoded, Encoded, HostOutput, Input as StepInput, Output as StepOutput,
    PreparedAudio, PreparedStep, PreparedText, PreparedVideo, VideoDecoding,
};

/// Topology and optional noise-schedule boundary of a diffusion pipeline.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub chips: usize,
    pub boundary: Option<f32>,
}

/// Denoiser latent state across video, guided image-to-video, and audio-video pipelines.
#[derive(Clone, Debug)]
pub enum Latent {
    Video(Tensor<Hbm>),
    Guided {
        latent: Tensor<Hbm>,
        image: Tensor<Hbm>,
        reference: Tensor<Hbm>,
    },
    AudioVideo {
        video: Tensor<Hbm>,
        audio: Tensor<Hbm>,
        position: Tensor<Hbm>,
    },
}

/// Single denoiser step input: timestep, conditioning tensor, and latent state.
#[derive(Clone, Debug)]
pub struct Input {
    pub time: Tensor<Hbm>,
    pub condition: Tensor<Hbm>,
    pub latent: Latent,
}

/// Single denoiser step output across video and audio-video pipelines.
#[derive(Clone, Debug)]
pub enum Output {
    Video(Tensor<Hbm>),
    AudioVideo {
        video: Tensor<Hbm>,
        audio: Tensor<Hbm>,
    },
}

enum Backing {
    Storage {
        checkpoint: Checkpoint,
        inputs: minimax_h3::Inputs,
    },
    Host(minimax_h3::Prepared),
    Hbm(Arc<minimax_h3::Pipeline>),
}

/// Diffusion pipeline root parameterized by memory tier ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Diffusion<M = Hbm> {
    config: Config,
    backing: Backing,
    _tier: PhantomData<M>,
}

impl<M> Diffusion<M> {
    /// Topology and noise-schedule boundary of this diffusion pipeline.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Validate whether `placement` satisfies this pipeline's device topology.
    pub fn check_placement(&self, placement: &Placement) -> Result<(), LoadError> {
        <minimax_h3::Pipeline as RegistryPipeline>::check_placement(placement)
    }
}

impl Diffusion<Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents without
    /// opening a device.
    pub fn open(checkpoint: &Checkpoint) -> Result<Self, LoadError> {
        let (architecture, implementations) = load::resolve_architecture(checkpoint, None)?;
        let implementation = Implementation::choose_pipeline::<minimax_h3::Pipeline>(
            architecture,
            implementations,
            checkpoint,
        )?;
        implementation.check(checkpoint)?;
        let inputs = <minimax_h3::Pipeline as RegistryPipeline>::inputs(checkpoint)?;
        Ok(Self {
            config: Config {
                chips: implementation.chips(),
                boundary: None,
            },
            backing: Backing::Storage {
                checkpoint: checkpoint.clone(),
                inputs,
            },
            _tier: PhantomData,
        })
    }

    /// Load and validate all pipeline weights into host memory without opening a device.
    pub fn to_host(&self) -> Result<Diffusion<Host>, LoadError> {
        let Backing::Storage { checkpoint, inputs } = &self.backing else {
            unreachable!("storage tier holds a checkpoint and checked documents")
        };
        let prepared =
            <minimax_h3::Pipeline as RegistryPipeline>::prepare(checkpoint, inputs.clone())?;
        Ok(Diffusion {
            config: self.config,
            backing: Backing::Host(prepared),
            _tier: PhantomData,
        })
    }

    /// Validate placement, load weights into host memory, and place the pipeline on `device`.
    pub fn to_hbm(&self, device: SharedDevice) -> Result<Diffusion<Hbm>, LoadError> {
        self.check_placement(device.placement())?;
        self.to_host()?.to_hbm(device)
    }
}

impl Diffusion<Host> {
    /// Validate placement and move host-staged pipeline weights onto `device`.
    pub fn to_hbm(self, device: SharedDevice) -> Result<Diffusion<Hbm>, LoadError> {
        self.check_placement(device.placement())?;
        let Backing::Host(prepared) = self.backing else {
            unreachable!("host tier holds prepared host weights")
        };
        let pipeline = block_on(prepared.place(device)).map_err(|error| match error.kind() {
            io::ErrorKind::InvalidInput | io::ErrorKind::InvalidData => LoadError::InvalidData {
                name: "diffusion".into(),
                reason: error.to_string(),
            },
            io::ErrorKind::Unsupported => LoadError::Unsupported {
                name: "diffusion".into(),
                reason: error.to_string(),
            },
            _ => {
                let message = error.to_string();
                match error
                    .into_inner()
                    .and_then(|inner| inner.downcast::<furiosa_opt_std::Error>().ok())
                {
                    Some(source) => LoadError::Device {
                        path: "diffusion".into(),
                        source: *source,
                    },
                    None => LoadError::Device {
                        path: message,
                        source: furiosa_opt_std::Error::Invalid("device placement failed"),
                    },
                }
            }
        })?;
        Ok(Diffusion {
            config: self.config,
            backing: Backing::Hbm(pipeline),
            _tier: PhantomData,
        })
    }
}

impl Diffusion<Hbm> {
    /// Maximum number of concurrent sequences this pipeline serves.
    pub fn max_num_seqs(&self) -> usize {
        1
    }

    /// Shared device context retaining every placed component of this pipeline.
    pub fn device(&self) -> &SharedDevice {
        self.pipeline().device()
    }

    /// Text encoder view retaining this pipeline and its shared device context.
    pub fn text(&self) -> Text {
        Text(Arc::clone(self.pipeline()))
    }

    /// Named denoiser expert views retaining this pipeline and its shared device context.
    pub fn experts(&self) -> BTreeMap<String, Denoiser> {
        BTreeMap::from([("default".to_owned(), Denoiser(Arc::clone(self.pipeline())))])
    }

    /// Video VAE decoder view retaining this pipeline and its shared device context.
    pub fn video(&self) -> VideoVae {
        VideoVae(Arc::clone(self.pipeline()))
    }

    /// Optional audio VAE decoder view retaining this pipeline and its shared device context.
    pub fn audio(&self) -> Option<AudioVae> {
        Some(AudioVae(Arc::clone(self.pipeline())))
    }

    fn pipeline(&self) -> &Arc<minimax_h3::Pipeline> {
        let Backing::Hbm(pipeline) = &self.backing else {
            unreachable!("HBM tier holds a placed pipeline")
        };
        pipeline
    }
}

/// Denoiser expert component view retaining the placed pipeline and shared device context.
#[derive(Clone)]
pub struct Denoiser(Arc<minimax_h3::Pipeline>);

impl Denoiser {
    pub fn device(&self) -> &SharedDevice {
        self.0.device()
    }

    pub async fn prepare(&self, input: StepInput) -> io::Result<PreparedStep> {
        self.0.prepare(input).await
    }

    pub async fn reset_cache(&self) -> io::Result<()> {
        self.0.reset_cache().await
    }
}

/// Text encoder component view retaining the placed pipeline and shared device context.
#[derive(Clone)]
pub struct Text(Arc<minimax_h3::Pipeline>);

impl Text {
    pub fn device(&self) -> &SharedDevice {
        self.0.device()
    }

    pub async fn prepare(&self, tokens: &[i32]) -> io::Result<PreparedText> {
        self.0.prepare_text(tokens).await
    }
}

/// Video VAE decoder component view retaining the placed pipeline and shared device context.
#[derive(Clone)]
pub struct VideoVae(Arc<minimax_h3::Pipeline>);

impl VideoVae {
    pub fn device(&self) -> &SharedDevice {
        self.0.device()
    }

    pub async fn prepare(
        &self,
        shape: &[usize],
        values: Vec<f32>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> io::Result<PreparedVideo> {
        self.0
            .prepare_video(shape, values, frame_num, process_image)
            .await
    }
}

/// Audio VAE decoder component view retaining the placed pipeline and shared device context.
#[derive(Clone)]
pub struct AudioVae(Arc<minimax_h3::Pipeline>);

impl AudioVae {
    pub fn device(&self) -> &SharedDevice {
        self.0.device()
    }

    pub async fn prepare(&self, shape: &[usize], values: &[f32]) -> io::Result<PreparedAudio> {
        self.0.prepare_audio(shape, values).await
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioVae, Config, Denoiser, Diffusion, Input, Latent, Output, Text, VideoVae};
    use crate::Tensor;
    use crate::transfer::{Hbm, Host, Storage};
    use furiosa_opt_models::load::{Checkpoint, LoadError};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_send_sync<T: Send + Sync>() {}

    fn assert_data_traits<T: Clone + Debug + Send + Sync>() {}

    fn build_types(tensor: Tensor<Hbm>) -> (Input, Output) {
        let guided = Latent::Guided {
            latent: tensor.clone(),
            image: tensor.clone(),
            reference: tensor.clone(),
        };
        let audio_video = Latent::AudioVideo {
            video: tensor.clone(),
            audio: tensor.clone(),
            position: tensor.clone(),
        };
        let _ = (guided, audio_video);
        let input = Input {
            time: tensor.clone(),
            condition: tensor.clone(),
            latent: Latent::Video(tensor.clone()),
        };
        let _ = Output::Video(tensor.clone());
        let output = Output::AudioVideo {
            video: tensor.clone(),
            audio: tensor,
        };
        (input, output)
    }

    /// `Diffusion::open` refuses non-diffusion, unknown, and unimplemented checkpoints without
    /// opening a device, and diffusion types satisfy `Send + Sync`.
    #[test]
    fn rejects_non_diffusion() {
        assert_send_sync::<Diffusion<Storage>>();
        assert_send_sync::<Diffusion<Host>>();
        assert_send_sync::<Diffusion<Hbm>>();
        assert_send_sync::<Denoiser>();
        assert_send_sync::<Text>();
        assert_send_sync::<VideoVae>();
        assert_send_sync::<AudioVae>();
        assert_data_traits::<Config>();
        assert_data_traits::<Latent>();
        assert_data_traits::<Input>();
        assert_data_traits::<Output>();
        let _: fn(Tensor<Hbm>) -> (Input, Output) = build_types;

        let config = Config {
            chips: 4,
            boundary: Some(0.5),
        };
        assert_eq!(config.chips, 4);
        assert_eq!(config.boundary, Some(0.5));
        let copy = config;
        assert_eq!(copy, config);

        let empty = tempfile::tempdir().unwrap();
        let decoder = Checkpoint::new(
            empty.path(),
            Some(json!({"architectures": ["Qwen3ForCausalLM"]})),
        )
        .unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&decoder),
            Err(LoadError::Unsupported { name, .. }) if name == "pipeline"
        ));

        let unimplemented =
            Checkpoint::new(empty.path(), Some(json!({"_class_name": "FluxPipeline"}))).unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&unimplemented),
            Err(LoadError::Unsupported { name, .. }) if name == "FluxPipeline"
        ));

        let missing = Checkpoint::new(empty.path(), Some(json!({}))).unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&missing),
            Err(LoadError::InvalidData { name, .. }) if name == "config.json:architectures"
        ));

        let unknown = Checkpoint::new(
            empty.path(),
            Some(json!({"_class_name": "UnknownDiffusionPipeline"})),
        )
        .unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&unknown),
            Err(LoadError::InvalidData { name, .. }) if name == "UnknownDiffusionPipeline"
        ));
    }
}
