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

pub(crate) use run::{CHIPS, serve_audio, serve_vision};

use crate::checkpoint::{Checkpoint, LoadError};
use crate::model::decoder::Rows;
use crate::registry::{self, ErasedEncoder, Implementation};
use crate::{Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::*;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

/// Vision encoder root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Vision<M = Hbm> {
    config: Config,
    backend: Box<dyn ErasedEncoder<Image>>,
    _memory: PhantomData<M>,
}

impl<M> Vision<M> {
    /// Topology and input/output widths of this vision encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backend<N>(&self, backend: Box<dyn ErasedEncoder<Image>>) -> Vision<N> {
        Vision {
            config: self.config,
            backend,
            _memory: PhantomData,
        }
    }
}

impl Vision<Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let (config, backend) = open(checkpoint, options, "vision", Implementation::serve_vision)?;
        Ok(Self {
            config,
            backend,
            _memory: PhantomData,
        })
    }

    /// Stage this vision encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this vision encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }
}

impl Vision<Host> {
    /// Upload this vision encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }

    /// Build a new host vision encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backend(self.backend.replace(None, delta)?))
    }

    /// Overwrite this host vision encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backend.overwrite(None, delta)
    }
}

impl Vision<Hbm> {
    /// Download this vision encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Vision<Host>, LoadError> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new HBM vision encoder replacing leaves in `delta` zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Vision<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.replace(Some(device), delta)?))
    }

    /// Overwrite this HBM vision encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backend.overwrite(Some(device), delta)
    }

    /// Embed `images` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        images: &[Image],
    ) -> io::Result<Vec<Tensor<Hbm>>> {
        self.backend.embed(device, images).await
    }
}

/// Audio encoder root parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Audio<M = Hbm> {
    config: Config,
    backend: Box<dyn ErasedEncoder<Clip>>,
    _memory: PhantomData<M>,
}

impl<M> Audio<M> {
    /// Topology and input/output widths of this audio encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backend<N>(&self, backend: Box<dyn ErasedEncoder<Clip>>) -> Audio<N> {
        Audio {
            config: self.config,
            backend,
            _memory: PhantomData,
        }
    }
}

impl Audio<Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
        let (config, backend) = open(checkpoint, options, "audio", Implementation::serve_audio)?;
        Ok(Self {
            config,
            backend,
            _memory: PhantomData,
        })
    }

    /// Stage this audio encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this audio encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }
}

impl Audio<Host> {
    /// Upload this audio encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }

    /// Build a new host audio encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backend(self.backend.replace(None, delta)?))
    }

    /// Overwrite this host audio encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backend.overwrite(None, delta)
    }
}

impl Audio<Hbm> {
    /// Download this audio encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Audio<Host>, LoadError> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new HBM audio encoder replacing leaves in `delta` zero-copy.
    pub fn replace(
        &self,
        device: &mut Device,
        delta: &Checkpoint,
    ) -> Result<Audio<Hbm>, LoadError> {
        Ok(self.with_backend(self.backend.replace(Some(device), delta)?))
    }

    /// Overwrite this HBM audio encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), LoadError> {
        self.backend.overwrite(Some(device), delta)
    }

    /// Embed `clips` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        clips: &[Clip],
    ) -> io::Result<Vec<Tensor<Hbm>>> {
        self.backend.embed(device, clips).await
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

fn open<I>(
    checkpoint: &Checkpoint,
    options: Options,
    modality: &'static str,
    serve: fn(&Implementation, Checkpoint, &'static str) -> Option<Box<dyn ErasedEncoder<I>>>,
) -> Result<(Config, Box<dyn ErasedEncoder<I>>), LoadError> {
    let (architecture, implementations) =
        registry::resolve_architecture(checkpoint, options.architecture)?;
    let (implementation, scope) =
        Implementation::choose_encoder(architecture, implementations, checkpoint)?;
    let chips = implementation.chips();
    if options.chips.is_some_and(|chosen| chosen.get() != chips) {
        return Err(LoadError::Unsupported {
            name: "chips".into(),
            reason: "every implementation runs on one chip".into(),
        });
    }
    let backend =
        serve(implementation, checkpoint.clone(), scope).ok_or_else(|| LoadError::Unsupported {
            name: modality.into(),
            reason: format!("this encoder has no {modality} path"),
        })?;
    let config = Config {
        chips,
        input: backend.input_width(),
        output: backend.output_width(),
    };
    Ok((config, backend))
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
            chips: Some(registry::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, LoadError> {
        Ok(Self {
            architecture: Some(registry::listed_architecture(name)?),
            ..self
        })
    }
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
