//! A diffusion pipeline root and the components that run on its device.
//!
//! - [`Diffusion`] places a checkpoint's text encoder, denoiser and decoders together, as they
//!   share one memory budget, and lends each as a component view.
//! - A component's `forward` borrows the device until its values are in host memory.
//! - Schedules, solver steps and media packaging stay in the framework.

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::registry::{self, Implementation};
use crate::{device, host};
use furiosa_opt_std::prelude::{Device, Placement, bf16};
use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::sync::Arc;

pub(crate) mod minimax_h3;
mod work;

#[doc(hidden)]
pub use minimax_h3::metadata::{FrameworkMetadata, NormalizedMetadata, VideoLayout};
pub use minimax_h3::serve::{Decoded, Input as StepInput, Output as StepOutput};
pub(crate) use work::{Completion, block_on};

/// Topology, concurrency, and optional noise-schedule boundary of a diffusion pipeline.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spec {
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

/// Diffusion pipeline root in memory `M`.
pub struct Diffusion<M = device::Dram> {
    spec: Spec,
    backing: Backing,
    _memory: PhantomData<M>,
}

impl<M> fmt::Debug for Diffusion<M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Diffusion")
            .field("memory", &self._memory)
            .field("spec", &self.spec)
            .finish_non_exhaustive()
    }
}

impl<M> Diffusion<M> {
    /// Topology, concurrency, and noise-schedule boundary of this diffusion pipeline.
    pub fn spec(&self) -> &Spec {
        &self.spec
    }

    /// Validate whether `placement` satisfies this pipeline's device topology.
    fn check_placement(&self, placement: &Placement) -> Result<(), Error> {
        minimax_h3::Pipeline::check_placement(placement)
    }

    /// Place `prepared` on `device`, releasing each component's handle once it is uploaded.
    fn place(
        &self,
        prepared: minimax_h3::Prepared,
        device: &mut Device,
    ) -> Result<Diffusion<device::Dram>, Error> {
        Ok(Diffusion {
            spec: self.spec,
            backing: Backing::Hbm(prepared.place(device)?),
            _memory: PhantomData,
        })
    }
}

impl Diffusion<host::Storage> {
    /// Validate `checkpoint`'s diffusion pipeline architecture and component documents without
    /// opening a device.
    pub fn from_checkpoint(checkpoint: &Checkpoint) -> Result<Self, Error> {
        let source = checkpoint.view();
        let (architecture, implementations) = registry::resolve_architecture(source, None)?;
        let implementation =
            Implementation::choose_diffusion(architecture, implementations, source)?;
        implementation.check(source)?;
        let inputs = minimax_h3::Inputs::read(source)?;
        Ok(Self {
            spec: Spec {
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
    pub fn to_host(&self) -> Result<Diffusion<host::Dram>, Error> {
        Ok(Diffusion {
            spec: self.spec,
            backing: Backing::Host(self.prepare()?),
            _memory: PhantomData,
        })
    }

    /// Validate placement, load weights into host memory, and place the pipeline on `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        self.place(self.prepare()?, device)
    }

    fn prepare(&self) -> Result<minimax_h3::Prepared, Error> {
        let Backing::Storage { checkpoint, inputs } = &self.backing else {
            unreachable!("Storage holds a checkpoint and checked documents")
        };
        minimax_h3::Prepared::from_inputs(checkpoint.view(), inputs.clone())
    }
}

impl Diffusion<host::Dram> {
    /// Validate placement and upload this pipeline's host-staged weights onto `device`.
    pub fn to_device(&self, device: &mut Device) -> Result<Diffusion<device::Dram>, Error> {
        self.check_placement(device.placement())?;
        let Backing::Host(prepared) = &self.backing else {
            unreachable!("Host holds prepared host weights")
        };
        self.place(prepared.clone(), device)
    }
}

impl Diffusion<device::Dram> {
    /// Download this pipeline's weights from `device` into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Diffusion<host::Dram>, Error> {
        Ok(Diffusion {
            spec: self.spec,
            backing: Backing::Host(self.pipeline().to_host(device)?),
            _memory: PhantomData,
        })
    }

    /// Text encoder view retaining this pipeline.
    pub fn text(&self) -> Text {
        Text(Arc::clone(self.pipeline()))
    }

    /// Named denoiser expert views retaining this pipeline.
    pub fn experts(&self) -> BTreeMap<String, Denoiser> {
        BTreeMap::from([("default".to_owned(), Denoiser(Arc::clone(self.pipeline())))])
    }

    /// Video VAE decoder view retaining this pipeline.
    pub fn video(&self) -> VideoVae {
        VideoVae(Arc::clone(self.pipeline()))
    }

    /// Optional audio VAE decoder view retaining this pipeline.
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

/// Denoiser expert component view retaining the placed pipeline.
#[derive(Clone, Debug)]
pub struct Denoiser(Arc<minimax_h3::Pipeline>);

impl Denoiser {
    /// Evaluate one denoising step on `device`, computing every block and retaining no rows.
    pub async fn forward(
        &self,
        device: &mut Device,
        input: StepInput,
    ) -> Result<StepOutput, Error> {
        self.0
            .denoise(
                device,
                input,
                None::<fn(Option<(f32, f32)>) -> Result<bool, Error>>,
            )
            .await
    }

    /// Evaluate one denoising step on `device`, retaining its rows for the next cached step.
    ///
    /// `decide` runs once with the mean distance to the prior step's probe and that probe's mean
    /// norm, or `None` without a prior step; `true` computes every block and `false` reuses the
    /// residual. An error it returns fails the step and discards the retained rows.
    pub async fn forward_cached<F>(
        &self,
        device: &mut Device,
        input: StepInput,
        decide: F,
    ) -> Result<StepOutput, Error>
    where
        F: FnMut(Option<(f32, f32)>) -> Result<bool, Error> + Send,
    {
        self.0.denoise(device, input, Some(decide)).await
    }

    /// Discard the rows retained by [`Self::forward_cached`] before a new generation, once a
    /// running step ends. Refused inside that step's `decide`, which would wait for itself.
    pub async fn reset_cache(&self) -> Result<(), Error> {
        self.0.reset_cache().await
    }
}

/// Text encoder component view retaining the placed pipeline.
#[derive(Clone, Debug)]
pub struct Text(Arc<minimax_h3::Pipeline>);

impl Text {
    /// Encode formatted prompt `tokens` on `device` into contiguous rows of equal width, one for
    /// each token in order. This discards the rows a cached denoising step retained.
    pub async fn forward(&self, device: &mut Device, tokens: &[i32]) -> Result<Vec<bf16>, Error> {
        self.0.encode(device, tokens).await
    }
}

/// Video VAE decoder component view retaining the placed pipeline.
#[derive(Clone, Debug)]
pub struct VideoVae(Arc<minimax_h3::Pipeline>);

impl VideoVae {
    /// Decode latent `values` of `shape` on `device` into channel-first frames, keeping the first
    /// `frame_num` frames when given.
    pub async fn forward(
        &self,
        device: &mut Device,
        shape: &[usize],
        values: Vec<f32>,
        frame_num: Option<usize>,
        process_image: bool,
    ) -> Result<Decoded<5>, Error> {
        self.0
            .decode_video(device, shape, values, frame_num, process_image)
            .await
    }
}

/// Audio VAE decoder component view retaining the placed pipeline.
#[derive(Clone, Debug)]
pub struct AudioVae(Arc<minimax_h3::Pipeline>);

impl AudioVae {
    /// Decode latent `values` of `shape` on `device` into waveform samples for each channel.
    pub async fn forward(
        &self,
        device: &mut Device,
        shape: &[usize],
        values: &[f32],
    ) -> Result<Decoded<3>, Error> {
        self.0.decode_audio(device, shape, values).await
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioVae, Denoiser, Diffusion, Spec, Text, VideoVae};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{device, host};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    fn assert_data_traits<T: Clone + Debug + Send + Sync>() {}

    /// `Diffusion::from_checkpoint` refuses non-diffusion, unknown, and unimplemented checkpoints
    /// without opening a device, and diffusion types satisfy `Debug + Send + Sync`.
    #[test]
    fn rejects_non_diffusion() {
        assert_handle_traits::<Diffusion<host::Storage>>();
        assert_handle_traits::<Diffusion<host::Dram>>();
        assert_handle_traits::<Diffusion<device::Dram>>();
        assert_handle_traits::<Denoiser>();
        assert_handle_traits::<Text>();
        assert_handle_traits::<VideoVae>();
        assert_handle_traits::<AudioVae>();
        assert_data_traits::<Spec>();

        let spec = Spec {
            chips: 4,
            max_num_seqs: 1,
            boundary: Some(0.5),
        };
        assert_eq!(spec.chips, 4);
        assert_eq!(spec.boundary, Some(0.5));
        let copy = spec;
        assert_eq!(copy, spec);

        let decoder = Checkpoint {
            config: json!({"architectures": ["Qwen3ForCausalLM"]}),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::from_checkpoint(&decoder),
            Err(Error::Unsupported { name, .. }) if name == "pipeline"
        ));

        let unimplemented = Checkpoint {
            config: json!({"_class_name": "FluxPipeline"}),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::from_checkpoint(&unimplemented),
            Err(Error::Unsupported { name, .. }) if name == "FluxPipeline"
        ));

        let missing = Checkpoint {
            config: json!({}),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::from_checkpoint(&missing),
            Err(Error::InvalidData { name, .. }) if name == "config.json:architectures"
        ));

        let unknown = Checkpoint {
            config: json!({"_class_name": "UnknownDiffusionPipeline"}),
            ..Default::default()
        };
        assert!(matches!(
            Diffusion::<host::Storage>::from_checkpoint(&unknown),
            Err(Error::InvalidData { name, .. }) if name == "UnknownDiffusionPipeline"
        ));
    }
}
