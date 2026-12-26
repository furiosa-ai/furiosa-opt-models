//! Model-agnostic diffusion root types and pipeline execution adapters.

use crate::checkpoint::{Checkpoint, LoadError};
use crate::registry::{self, Implementation};
use crate::{Hbm, Host, Storage};
use furiosa_opt_std::prelude::{Device, Placement};
use std::collections::BTreeMap;
use std::io;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) mod minimax_h3;
mod work;

pub use minimax_h3::metadata::{FrameworkMetadata, NormalizedMetadata, VideoLayout};
pub use minimax_h3::runtime::{
    AudioOutput, Decoded, Encoded, HostOutput, Input as StepInput, Output as StepOutput,
    PreparedAudio, PreparedStep, PreparedText, PreparedVideo, VideoDecoding,
};
pub(crate) use work::Completion;
pub use work::block_on;

type Access = dyn for<'a> Fn(&'a mut (dyn FnMut(&mut Device) + 'a)) + Send + Sync;

/// Serializes access to an already opened device owned by the caller.
#[derive(Clone)]
pub struct SharedDevice {
    access: Arc<Access>,
    placement: Placement,
}

impl SharedDevice {
    /// Wraps an already opened device without extracting, moving, or reopening it.
    pub fn new<T: Send + 'static>(
        shared: Arc<Mutex<T>>,
        device: fn(&mut T) -> &mut Device,
    ) -> Self {
        fn erase(
            call: impl for<'a> Fn(&'a mut (dyn FnMut(&mut Device) + 'a)) + Send + Sync + 'static,
        ) -> Arc<Access> {
            Arc::new(call)
        }
        let placement = {
            let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            device(&mut *guard).placement().clone()
        };
        let access = erase(move |visit| {
            let mut guard = shared.lock().unwrap_or_else(PoisonError::into_inner);
            visit(device(&mut *guard));
        });
        Self { access, placement }
    }

    pub fn placement(&self) -> &Placement {
        &self.placement
    }

    /// Submits or inspects work while holding the bound device lock.
    pub fn with_device<R>(&self, call: impl FnOnce(&mut Device) -> io::Result<R>) -> io::Result<R> {
        let mut call = Some(call);
        let mut result = None;
        let placement = &self.placement;
        (self.access)(&mut |device| {
            let output = if device.placement() != placement {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the bound device placement changed",
                ))
            } else {
                call.take().expect("access invokes visitor once")(device)
            };
            result = Some(output);
        });
        result.expect("access invokes visitor once")
    }
}

/// Topology and optional noise-schedule boundary of a diffusion pipeline.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub chips: usize,
    pub boundary: Option<f32>,
}

enum Backing {
    Storage {
        checkpoint: Checkpoint,
        inputs: minimax_h3::Inputs,
    },
    Host(minimax_h3::Prepared),
    Hbm(Arc<minimax_h3::Pipeline>),
}

/// Diffusion pipeline root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Diffusion<M = Hbm> {
    config: Config,
    backing: Backing,
    _memory: PhantomData<M>,
}

impl<M> Diffusion<M> {
    /// Topology and noise-schedule boundary of this diffusion pipeline.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Validate whether `placement` satisfies this pipeline's device topology.
    pub fn check_placement(&self, placement: &Placement) -> Result<(), LoadError> {
        minimax_h3::Pipeline::check_placement(placement)
    }

    /// Place `prepared` on `device`, releasing each component's handle once it is uploaded.
    fn place(
        &self,
        prepared: minimax_h3::Prepared,
        device: SharedDevice,
    ) -> Result<Diffusion<Hbm>, LoadError> {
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
            _memory: PhantomData,
        })
    }
}

impl Diffusion<Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents without
    /// opening a device.
    pub fn open(checkpoint: &Checkpoint) -> Result<Self, LoadError> {
        let (architecture, implementations) = registry::resolve_architecture(checkpoint, None)?;
        let implementation =
            Implementation::choose_diffusion(architecture, implementations, checkpoint)?;
        implementation.check(checkpoint)?;
        let inputs = minimax_h3::Inputs::read(checkpoint)?;
        Ok(Self {
            config: Config {
                chips: implementation.chips(),
                boundary: None,
            },
            backing: Backing::Storage {
                checkpoint: checkpoint.clone(),
                inputs,
            },
            _memory: PhantomData,
        })
    }

    /// Load and validate all pipeline weights into host memory without opening a device.
    pub fn to_host(&self) -> Result<Diffusion<Host>, LoadError> {
        Ok(Diffusion {
            config: self.config,
            backing: Backing::Host(self.prepare()?),
            _memory: PhantomData,
        })
    }

    /// Validate placement, load weights into host memory, and place the pipeline on `device`.
    pub fn to_hbm(&self, device: SharedDevice) -> Result<Diffusion<Hbm>, LoadError> {
        self.check_placement(device.placement())?;
        self.place(self.prepare()?, device)
    }

    fn prepare(&self) -> Result<minimax_h3::Prepared, LoadError> {
        let Backing::Storage { checkpoint, inputs } = &self.backing else {
            unreachable!("Storage holds a checkpoint and checked documents")
        };
        minimax_h3::Prepared::from_inputs(checkpoint, inputs.clone())
    }
}

impl Diffusion<Host> {
    /// Validate placement and upload this pipeline's host-staged weights onto `device`.
    pub fn to_hbm(&self, device: SharedDevice) -> Result<Diffusion<Hbm>, LoadError> {
        self.check_placement(device.placement())?;
        let Backing::Host(prepared) = &self.backing else {
            unreachable!("Host holds prepared host weights")
        };
        self.place(prepared.clone(), device)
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
            unreachable!("Hbm holds a placed pipeline")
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
    use super::{AudioVae, Config, Denoiser, Diffusion, SharedDevice, Text, VideoVae};
    use crate::checkpoint::{Checkpoint, LoadError};
    use crate::{Hbm, Host, Storage};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_send_sync<T: Send + Sync>() {}

    fn assert_data_traits<T: Clone + Debug + Send + Sync>() {}

    /// `Diffusion::open` refuses non-diffusion, unknown, and unimplemented checkpoints without
    /// opening a device, and diffusion types satisfy `Send + Sync`.
    #[test]
    fn rejects_non_diffusion() {
        assert_send_sync::<SharedDevice>();
        assert_send_sync::<Diffusion<Storage>>();
        assert_send_sync::<Diffusion<Host>>();
        assert_send_sync::<Diffusion<Hbm>>();
        assert_send_sync::<Denoiser>();
        assert_send_sync::<Text>();
        assert_send_sync::<VideoVae>();
        assert_send_sync::<AudioVae>();
        assert_data_traits::<Config>();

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
