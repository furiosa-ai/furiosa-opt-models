//! Model-agnostic diffusion root types and pipeline execution adapters.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::registry::{self, Implementation};
use crate::{Hbm, Host, Storage};
use furiosa_opt_std::prelude::{Device, Placement};
use std::collections::BTreeMap;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, PoisonError};

pub(crate) mod minimax_h3;
mod work;

#[doc(hidden)]
pub use minimax_h3::metadata::{FrameworkMetadata, NormalizedMetadata, VideoLayout};
pub use minimax_h3::runtime::{
    AudioOutput, Decoded, Encoded, HostOutput, Input as StepInput, Output as StepOutput,
    PreparedAudio, PreparedStep, PreparedText, PreparedVideo, VideoDecoding,
};
pub(crate) use work::Completion;
#[doc(hidden)]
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
    pub fn with_device<R>(
        &self,
        call: impl FnOnce(&mut Device) -> Result<R, Error>,
    ) -> Result<R, Error> {
        let mut call = Some(call);
        let mut result = None;
        let placement = &self.placement;
        (self.access)(&mut |device| {
            let output = if device.placement() != placement {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "the bound device placement changed",
                )
                .into())
            } else {
                call.take().expect("access invokes visitor once")(device)
            };
            result = Some(output);
        });
        result.expect("access invokes visitor once")
    }
}

impl fmt::Debug for SharedDevice {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SharedDevice")
            .field("placement", &self.placement)
            .finish_non_exhaustive()
    }
}

/// Topology, concurrency, and optional noise-schedule boundary of a diffusion pipeline.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config {
    pub chips: usize,
    /// Concurrent sequences the pipeline serves at most.
    pub max_num_seqs: usize,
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

impl<M> fmt::Debug for Diffusion<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Diffusion")
            .field("memory", &self._memory)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<M> Diffusion<M> {
    /// Topology, concurrency, and noise-schedule boundary of this diffusion pipeline.
    pub fn config(&self) -> &Config {
        &self.config
    }

    /// Validate whether `placement` satisfies this pipeline's device topology.
    pub fn check_placement(&self, placement: &Placement) -> Result<(), Error> {
        minimax_h3::Pipeline::check_placement(placement)
    }

    /// Place `prepared` on `device`, releasing each component's handle once it is uploaded.
    fn place(
        &self,
        prepared: minimax_h3::Prepared,
        device: SharedDevice,
    ) -> Result<Diffusion<Hbm>, Error> {
        Ok(Diffusion {
            config: self.config,
            backing: Backing::Hbm(block_on(prepared.place(device))?),
            _memory: PhantomData,
        })
    }
}

impl Diffusion<Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents without
    /// opening a device.
    pub fn open(checkpoint: &Checkpoint) -> Result<Self, Error> {
        let (architecture, implementations) = registry::resolve_architecture(checkpoint, None)?;
        let implementation =
            Implementation::choose_diffusion(architecture, implementations, checkpoint)?;
        implementation.check(checkpoint)?;
        let inputs = minimax_h3::Inputs::read(checkpoint)?;
        Ok(Self {
            config: Config {
                chips: implementation.chips(),
                max_num_seqs: 1,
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
    pub fn to_host(&self) -> Result<Diffusion<Host>, Error> {
        Ok(Diffusion {
            config: self.config,
            backing: Backing::Host(self.prepare()?),
            _memory: PhantomData,
        })
    }

    /// Validate placement, load weights into host memory, and place the pipeline on `device`.
    pub fn to_hbm(&self, device: SharedDevice) -> Result<Diffusion<Hbm>, Error> {
        self.check_placement(device.placement())?;
        self.place(self.prepare()?, device)
    }

    fn prepare(&self) -> Result<minimax_h3::Prepared, Error> {
        let Backing::Storage { checkpoint, inputs } = &self.backing else {
            unreachable!("Storage holds a checkpoint and checked documents")
        };
        minimax_h3::Prepared::from_inputs(checkpoint, inputs.clone())
    }
}

impl Diffusion<Host> {
    /// Validate placement and upload this pipeline's host-staged weights onto `device`.
    pub fn to_hbm(&self, device: SharedDevice) -> Result<Diffusion<Hbm>, Error> {
        self.check_placement(device.placement())?;
        let Backing::Host(prepared) = &self.backing else {
            unreachable!("Host holds prepared host weights")
        };
        self.place(prepared.clone(), device)
    }
}

impl Diffusion<Hbm> {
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

    pub async fn prepare(&self, input: StepInput) -> Result<PreparedStep, Error> {
        self.0.prepare(input).await
    }

    pub async fn reset_cache(&self) -> Result<(), Error> {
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

    pub async fn prepare(&self, tokens: &[i32]) -> Result<PreparedText, Error> {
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
    ) -> Result<PreparedVideo, Error> {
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

    pub async fn prepare(&self, shape: &[usize], values: &[f32]) -> Result<PreparedAudio, Error> {
        self.0.prepare_audio(shape, values).await
    }
}

/// Prints a component view with the placement it runs on.
macro_rules! placed {
    ($($component:ident),+) => {$(
        impl fmt::Debug for $component {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.debug_tuple(stringify!($component)).field(self.device()).finish()
            }
        }
    )+};
}

placed!(Denoiser, Text, VideoVae, AudioVae);

#[cfg(test)]
mod tests {
    use super::{AudioVae, Config, Denoiser, Diffusion, SharedDevice, Text, VideoVae};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{Hbm, Host, Storage};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    fn assert_data_traits<T: Clone + Debug + Send + Sync>() {}

    /// `Diffusion::open` refuses non-diffusion, unknown, and unimplemented checkpoints without
    /// opening a device, and diffusion types satisfy `Debug + Send + Sync`.
    #[test]
    fn rejects_non_diffusion() {
        assert_handle_traits::<SharedDevice>();
        assert_handle_traits::<Diffusion<Storage>>();
        assert_handle_traits::<Diffusion<Host>>();
        assert_handle_traits::<Diffusion<Hbm>>();
        assert_handle_traits::<Denoiser>();
        assert_handle_traits::<Text>();
        assert_handle_traits::<VideoVae>();
        assert_handle_traits::<AudioVae>();
        assert_data_traits::<Config>();

        let config = Config {
            chips: 4,
            max_num_seqs: 1,
            boundary: Some(0.5),
        };
        assert_eq!(config.chips, 4);
        assert_eq!(config.boundary, Some(0.5));
        let copy = config;
        assert_eq!(copy, config);

        let empty = tempfile::tempdir().unwrap();
        let decoder = Checkpoint::open(
            empty.path(),
            Some(json!({"architectures": ["Qwen3ForCausalLM"]})),
        )
        .unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&decoder),
            Err(Error::Unsupported { name, .. }) if name == "pipeline"
        ));

        let unimplemented =
            Checkpoint::open(empty.path(), Some(json!({"_class_name": "FluxPipeline"}))).unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&unimplemented),
            Err(Error::Unsupported { name, .. }) if name == "FluxPipeline"
        ));

        let missing = Checkpoint::open(empty.path(), Some(json!({}))).unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&missing),
            Err(Error::InvalidData { name, .. }) if name == "config.json:architectures"
        ));

        let unknown = Checkpoint::open(
            empty.path(),
            Some(json!({"_class_name": "UnknownDiffusionPipeline"})),
        )
        .unwrap();
        assert!(matches!(
            Diffusion::<Storage>::open(&unknown),
            Err(Error::InvalidData { name, .. }) if name == "UnknownDiffusionPipeline"
        ));
    }
}
