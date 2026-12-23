//! Serve each modality a model's encoder supports: framework inputs become rows of the model's
//! output width, which the framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Clip`] is frames of samples in HBM, one row each.
//! - [`Vision`] and [`Audio`] validate a checkpoint's config and [`Options`] in `Storage`, stage
//!   weights in `Host`, or load weights into `Hbm` to embed images and audio clips.
//!
//! These input types cover positioned patch features and audio-frame rows. Another processor input
//! form needs its own typed capability; the runtime API does not erase distinct media into a generic
//! container.

mod plan;
mod run;

pub(crate) use run::{Embed, serve};

use crate::checkpoint::{Checkpoint, LoadError};
use crate::decoder::Rows;
use crate::load;
use crate::registry::Implementation;
use crate::{Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;
use std::pin::Pin;

/// Vision encoder root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Vision<M = Hbm> {
    config: Config,
    backing: Backing<Image>,
    _memory: PhantomData<M>,
}

impl<M> Vision<M> {
    /// Topology and input/output widths of this vision encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backing<N>(&self, backing: Backing<Image>) -> Vision<N> {
        Vision {
            config: self.config,
            backing,
            _memory: PhantomData,
        }
    }
}

impl Vision<Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let (config, backing) =
            Backing::open(checkpoint, options, "vision", Implementation::serve_vision)?;
        Ok(Self {
            config,
            backing,
            _memory: PhantomData,
        })
    }

    /// Stage this vision encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backing(self.backing.load_host()?))
    }

    /// Load this vision encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.load_hbm(device)?))
    }
}

impl Vision<Host> {
    /// Upload this vision encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.upload(device)?))
    }

    /// Build a new host vision encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backing(self.backing.replace_host(delta)?))
    }

    /// Overwrite this host vision encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        *self = self.replace(delta)?;
        Ok(())
    }
}

impl Vision<Hbm> {
    /// Download this vision encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backing(self.backing.download(device)?))
    }

    /// Build a new HBM vision encoder replacing leaves in `delta` zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.replace_hbm(device, delta)?))
    }

    /// Overwrite this HBM vision encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backing.overwrite_hbm(device, delta)
    }

    /// Embed `images` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        images: &[Image],
    ) -> io::Result<Vec<Tensor<Hbm>>> {
        self.backing.embed(device, images).await
    }
}

/// Audio encoder root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Audio<M = Hbm> {
    config: Config,
    backing: Backing<Clip>,
    _memory: PhantomData<M>,
}

impl<M> Audio<M> {
    /// Topology and input/output widths of this audio encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backing<N>(&self, backing: Backing<Clip>) -> Audio<N> {
        Audio {
            config: self.config,
            backing,
            _memory: PhantomData,
        }
    }
}

impl Audio<Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let (config, backing) =
            Backing::open(checkpoint, options, "audio", Implementation::serve_audio)?;
        Ok(Self {
            config,
            backing,
            _memory: PhantomData,
        })
    }

    /// Stage this audio encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backing(self.backing.load_host()?))
    }

    /// Load this audio encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.load_hbm(device)?))
    }
}

impl Audio<Host> {
    /// Upload this audio encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.upload(device)?))
    }

    /// Build a new host audio encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backing(self.backing.replace_host(delta)?))
    }

    /// Overwrite this host audio encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        *self = self.replace(delta)?;
        Ok(())
    }
}

impl Audio<Hbm> {
    /// Download this audio encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backing(self.backing.download(device)?))
    }

    /// Build a new HBM audio encoder replacing leaves in `delta` zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backing(self.backing.replace_hbm(device, delta)?))
    }

    /// Overwrite this HBM audio encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backing.overwrite_hbm(device, delta)
    }

    /// Embed `clips` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        clips: &[Clip],
    ) -> io::Result<Vec<Tensor<Hbm>>> {
        self.backing.embed(device, clips).await
    }
}

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
pub struct Image {
    patches: HbmBuffer,
    positions: Vec<[i32; 2]>,
}

impl Image {
    /// The patches stored from the start of `patches`, one for each of `positions`; refuses a
    /// negative position, as a processor's padding patches are not an image's.
    pub fn new(patches: HbmBuffer, positions: Vec<[i32; 2]>) -> io::Result<Self> {
        if positions.iter().flatten().any(|&coordinate| coordinate < 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a patch position is negative: pass the image's valid patches only",
            ));
        }
        Ok(Self { patches, positions })
    }

    /// The image's patches, of the width `Row` maps.
    fn patches<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.patches, self.positions.len())
    }
}

/// Audio as a processor gives it: frames of samples in HBM, one row each.
pub struct Clip {
    frames: HbmBuffer,
    count: usize,
}

impl Clip {
    /// The first `count` frames stored from the start of `frames`.
    pub fn new(frames: HbmBuffer, count: usize) -> Self {
        Self { frames, count }
    }

    /// The clip's frames, of the width `Row` maps.
    fn frames<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.frames, self.count)
    }
}

enum Backing<I> {
    Storage {
        served: Box<dyn Served<I>>,
        scope: &'static str,
        checkpoint: Checkpoint,
    },
    Host(Box<dyn LoadedHost<I>>),
    Hbm(load::HbmWeights<Box<dyn LoadedHbm<I>>>),
}

impl<I> Backing<I> {
    fn open(
        checkpoint: &Checkpoint,
        options: Options,
        modality: &'static str,
        serve: fn(&Implementation) -> Option<Box<dyn Served<I>>>,
    ) -> Result<(Config, Self), LoadError> {
        let (architecture, implementations) =
            load::resolve_architecture(checkpoint, options.architecture)?;
        let (implementation, scope) =
            Implementation::choose_encoder(architecture, implementations, checkpoint)?;
        let chips = implementation.chips();
        if options.chips.is_some_and(|chosen| chosen.get() != chips) {
            return Err(LoadError::Unsupported {
                name: "chips".into(),
                reason: "every implementation runs on one chip".into(),
            });
        }
        let served = serve(implementation).ok_or_else(|| LoadError::Unsupported {
            name: modality.into(),
            reason: format!("this encoder has no {modality} path"),
        })?;
        let config = Config {
            chips,
            input: served.input_width(),
            output: served.output_width(),
        };
        Ok((
            config,
            Self::Storage {
                served,
                scope,
                checkpoint: checkpoint.clone(),
            },
        ))
    }

    fn storage(&self) -> (&dyn Served<I>, &'static str, &Checkpoint) {
        let Self::Storage {
            served,
            scope,
            checkpoint,
        } = self
        else {
            unreachable!("storage memory holds a checkpoint");
        };
        (served.as_ref(), scope, checkpoint)
    }

    fn host(&self) -> &dyn LoadedHost<I> {
        let Self::Host(loaded) = self else {
            unreachable!("host memory holds host weights");
        };
        loaded.as_ref()
    }

    fn hbm(&self) -> &load::HbmWeights<Box<dyn LoadedHbm<I>>> {
        let Self::Hbm(loaded) = self else {
            unreachable!("HBM memory holds device weights");
        };
        loaded
    }

    fn hbm_mut(&mut self) -> &mut load::HbmWeights<Box<dyn LoadedHbm<I>>> {
        let Self::Hbm(loaded) = self else {
            unreachable!("HBM memory holds device weights");
        };
        loaded
    }

    fn load_host(&self) -> Result<Self, LoadError> {
        let (served, scope, checkpoint) = self.storage();
        Ok(Self::Host(served.load_host(checkpoint, scope)?))
    }

    fn load_hbm(&self, device: &mut Device) -> Result<Self, LoadError> {
        let (served, scope, checkpoint) = self.storage();
        let loaded = served.load_hbm(device, checkpoint, scope)?;
        Ok(Self::Hbm(load::HbmWeights::new(loaded)))
    }

    fn upload(&self, device: &mut Device) -> Result<Self, LoadError> {
        let loaded = self.host().to_hbm(device)?;
        Ok(Self::Hbm(load::HbmWeights::new(loaded)))
    }

    fn replace_host(&self, delta: &Checkpoint) -> Result<Self, LoadError> {
        Ok(Self::Host(self.host().replace(delta)?))
    }

    fn download(&self, device: &mut Device) -> Result<Self, LoadError> {
        let loaded = self.hbm().check_load()?.to_host(device)?;
        Ok(Self::Host(loaded))
    }

    fn replace_hbm(&self, device: &mut Device, delta: &Checkpoint) -> Result<Self, LoadError> {
        let backing = self.hbm().replace(|loaded| loaded.replace(device, delta))?;
        Ok(Self::Hbm(backing))
    }

    fn overwrite_hbm(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.hbm_mut()
            .overwrite(|loaded| loaded.overwrite(device, delta))
    }

    async fn embed(&self, device: &mut Device, inputs: &[I]) -> io::Result<Vec<Tensor<Hbm>>> {
        self.hbm().check_io()?.embed(device, inputs).await
    }
}

/// Topology and tensor widths of a media encoder modality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub chips: usize,
    pub input: usize,
    pub output: usize,
}

/// Choices for opening a [`Vision`] or [`Audio`] media encoder.
#[derive(Clone, Debug, Default)]
pub struct Options {
    chips: Option<NonZeroUsize>,
    architecture: Option<&'static str>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected encoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, LoadError> {
        Ok(Self {
            chips: Some(load::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self {
            architecture: Some(load::listed_architecture(name)?),
            ..self
        })
    }
}

/// Host-memory loaded encoder weights supporting HBM upload and checkpoint deltas.
pub(crate) trait LoadedHost<I>: Send + Sync {
    fn to_hbm(&self, device: &mut Device) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
    fn replace(&self, delta: &Checkpoint) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
}

/// HBM-memory loaded encoder weights supporting execution, host download, and checkpoint deltas.
pub(crate) trait LoadedHbm<I>: Send + Sync {
    fn to_host(&self, device: &mut Device) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
    fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
    fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError>;
    fn embed<'a>(
        &'a self,
        device: &'a mut Device,
        inputs: &'a [I],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<Tensor<Hbm>>>> + Send + 'a>>;
}

/// Stateless modality backend stored in the storage memory of [`Vision`] or [`Audio`].
pub(crate) trait Served<I>: Send + Sync {
    fn input_width(&self) -> usize;
    fn output_width(&self) -> usize;
    fn load_host(
        &self,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHost<I>>, LoadError>;
    fn load_hbm(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &'static str,
    ) -> Result<Box<dyn LoadedHbm<I>>, LoadError>;
}

/// The first `count` rows of `buffer`, refused unless the buffer holds exactly them.
fn rows<Row: M>(buffer: &HbmBuffer, count: usize) -> io::Result<Rows<bf16, Row>> {
    let bytes = count
        .checked_mul(Rows::<bf16, Row>::bytes())
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "media input size overflows usize",
            )
        })?;
    if buffer.size() != bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "{} bytes do not hold {count} rows of {} BF16 values",
                buffer.size(),
                Row::SIZE
            ),
        ));
    }
    Rows::new(buffer, 0..count)
}

#[cfg(test)]
mod tests {
    use super::{Audio, Config, Options, Vision};
    use crate::checkpoint::{Checkpoint, LoadError};
    use crate::{Hbm, Host, Storage};
    use serde_json::json;

    fn assert_send_sync<T: Send + Sync>() {}

    /// `Vision` and `Audio` roots resolve modality widths from config alone and refuse invalid or
    /// unsupported options before opening a device.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
        assert_send_sync::<Vision<Storage>>();
        assert_send_sync::<Vision<Host>>();
        assert_send_sync::<Vision<Hbm>>();
        assert_send_sync::<Audio<Storage>>();
        assert_send_sync::<Audio<Host>>();
        assert_send_sync::<Audio<Hbm>>();

        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::new(
            empty.path(),
            Some(json!({
                "model_type": "gemma4_unified",
                "text_config": {"hidden_size": 3840},
                "vision_config": {
                    "mm_embed_dim": 3840,
                    "mm_posemb_size": 1120,
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "rms_norm_eps": 1e-6,
                },
                "audio_config": {"audio_embed_dim": 640, "rms_norm_eps": 1e-6},
                "architectures": ["Gemma4UnifiedForConditionalGeneration"],
            })),
        )
        .unwrap();

        let vision_config = Config {
            chips: 1,
            input: 6912,
            output: 3840,
        };
        let audio_config = Config {
            chips: 1,
            input: 640,
            output: 3840,
        };
        assert_eq!(
            *Vision::<Storage>::open(&checkpoint, Options::new())
                .unwrap()
                .config(),
            vision_config
        );
        assert_eq!(
            *Audio::<Storage>::open(&checkpoint, Options::new())
                .unwrap()
                .config(),
            audio_config
        );

        assert!(matches!(
            Options::new().chips(0),
            Err(LoadError::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Options::new().architecture("UnknownEncoder"),
            Err(LoadError::InvalidData { name, .. }) if name == "UnknownEncoder"
        ));
        let two_chips = Options::new().chips(2).unwrap();
        let qwen = Options::new().architecture("Qwen3ForCausalLM").unwrap();
        let missing_arch = Checkpoint::new(empty.path(), Some(json!({}))).unwrap();
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, two_chips.clone()),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, two_chips),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, qwen.clone()),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, qwen),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&missing_arch, Options::new()),
            Err(LoadError::InvalidData { .. })
        ));
        assert!(matches!(
            Audio::<Storage>::open(&missing_arch, Options::new()),
            Err(LoadError::InvalidData { .. })
        ));
    }
}
