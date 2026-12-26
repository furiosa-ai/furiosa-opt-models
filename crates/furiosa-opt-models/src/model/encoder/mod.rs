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

use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::model::decoder::Rows;
use crate::registry::{self, ErasedEncoder, Implementation};
use crate::tensor::share;
use crate::{Hbm, Host, Storage, Tensor};
use furiosa_opt_std::prelude::*;
use std::fmt;
use std::io;
use std::marker::PhantomData;
use std::num::NonZeroUsize;

/// Media encoder root of inputs `I`, parameterized by memory ([`Storage`], [`Host`], or [`Hbm`]).
pub struct Encoder<I, M = Hbm> {
    config: Config,
    backend: Box<dyn ErasedEncoder<I>>,
    _memory: PhantomData<M>,
}

/// Vision encoder root, which embeds each [`Image`].
pub type Vision<M = Hbm> = Encoder<Image, M>;

/// Audio encoder root, which embeds each [`Clip`].
pub type Audio<M = Hbm> = Encoder<Clip, M>;

impl<I, M> fmt::Debug for Encoder<I, M> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Encoder")
            .field("memory", &self._memory)
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl<I, M> Encoder<I, M> {
    /// Topology and input/output widths of this encoder.
    pub fn config(&self) -> &Config {
        &self.config
    }

    fn with_backend<N>(&self, backend: Box<dyn ErasedEncoder<I>>) -> Encoder<I, N> {
        Encoder {
            config: self.config,
            backend,
            _memory: PhantomData,
        }
    }
}

impl Encoder<Image, Storage> {
    /// Validate `checkpoint`'s vision config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "vision", Implementation::serve_vision)
    }
}

impl Encoder<Clip, Storage> {
    /// Validate `checkpoint`'s audio config and `options` without opening a device.
    pub fn open(checkpoint: &Checkpoint, options: Options) -> Result<Self, Error> {
        open(checkpoint, options, "audio", Implementation::serve_audio)
    }
}

impl<I> Encoder<I, Storage> {
    /// Stage this encoder's weights into host memory.
    pub fn to_host(&self) -> Result<Encoder<I, Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(None)?))
    }

    /// Load this encoder's weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Encoder<I, Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }
}

impl<I> Encoder<I, Host> {
    /// Upload this encoder's host weights into HBM of `device`.
    pub fn to_hbm(&self, device: &mut Device) -> Result<Encoder<I, Hbm>, Error> {
        Ok(self.with_backend(self.backend.to_hbm(device)?))
    }

    /// Build a new host encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(self.with_backend(self.backend.replace(None, delta)?))
    }

    /// Overwrite this host encoder atomically from `delta`.
    pub fn overwrite(&mut self, delta: &Checkpoint) -> Result<(), Error> {
        self.backend.overwrite(None, delta)
    }
}

impl<I> Encoder<I, Hbm> {
    /// Download this encoder's HBM weights into host memory.
    pub fn to_host(&self, device: &mut Device) -> Result<Encoder<I, Host>, Error> {
        Ok(self.with_backend(self.backend.to_host(Some(device))?))
    }

    /// Build a new HBM encoder replacing leaves in `delta` zero-copy.
    pub fn replace(&self, device: &mut Device, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(self.with_backend(self.backend.replace(Some(device), delta)?))
    }

    /// Overwrite this HBM encoder in place from `delta`, refusing shared aliases.
    pub fn overwrite(&mut self, device: &mut Device, delta: &Checkpoint) -> Result<(), Error> {
        self.backend.overwrite(Some(device), delta)
    }

    /// Embed `inputs` into rows of the language model's width.
    pub async fn forward(
        &self,
        device: &mut Device,
        inputs: &[I],
    ) -> Result<Vec<Tensor<Hbm>>, Error> {
        self.backend.embed(device, inputs).await
    }
}

/// An image or a video's frames as a processor gives them: merged patches in HBM, one row each,
/// and each patch's (x, y) position in its frame.
#[derive(Debug)]
pub struct Image {
    patches: HbmBuffer,
    positions: Vec<[i32; 2]>,
}

impl Clone for Image {
    fn clone(&self) -> Self {
        Self {
            patches: share(&self.patches),
            positions: self.positions.clone(),
        }
    }
}

impl Image {
    /// The patches stored from the start of `patches`, one for each of `positions`; refuses a
    /// negative position, as a processor's padding patches are not an image's.
    pub fn new(patches: HbmBuffer, positions: Vec<[i32; 2]>) -> Result<Self, Error> {
        if positions.iter().flatten().any(|&coordinate| coordinate < 0) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a patch position is negative: pass the image's valid patches only",
            )
            .into());
        }
        Ok(Self { patches, positions })
    }

    /// The image's patches, of the width `Row` maps.
    fn patches<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.patches, self.positions.len())
    }
}

/// Audio as a processor gives it: frames of samples in HBM, one row each.
#[derive(Debug)]
pub struct Clip {
    frames: HbmBuffer,
    count: usize,
}

impl Clone for Clip {
    fn clone(&self) -> Self {
        Self {
            frames: share(&self.frames),
            count: self.count,
        }
    }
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
) -> Result<Encoder<I, Storage>, Error> {
    let (architecture, implementations) =
        registry::resolve_architecture(checkpoint, options.architecture)?;
    let (implementation, scope) =
        Implementation::choose_encoder(architecture, implementations, checkpoint)?;
    let chips = implementation.chips();
    if options.chips.is_some_and(|chosen| chosen.get() != chips) {
        return Err(Error::Unsupported {
            name: "chips".into(),
            reason: "every implementation runs on one chip".into(),
        });
    }
    let backend =
        serve(implementation, checkpoint.clone(), scope).ok_or_else(|| Error::Unsupported {
            name: modality.into(),
            reason: format!("this encoder has no {modality} path"),
        })?;
    let config = Config {
        chips,
        input: backend.input_width(),
        output: backend.output_width(),
    };
    Ok(Encoder {
        config,
        backend,
        _memory: PhantomData,
    })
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
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Options {
    chips: Option<NonZeroUsize>,
    architecture: Option<&'static str>,
}

impl Options {
    pub fn new() -> Self {
        Self::default()
    }

    /// Run onto `chips` chips instead of the one count the selected encoder allows; refuses zero.
    pub fn chips(self, chips: usize) -> Result<Self, Error> {
        Ok(Self {
            chips: Some(registry::non_zero_chips(chips)?),
            ..self
        })
    }

    /// Select the architecture `name` instead of the one the checkpoint's config names.
    pub fn architecture(self, name: &str) -> Result<Self, Error> {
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
    use super::{Audio, Clip, Config, Image, Options, Vision};
    use crate::Error;
    use crate::checkpoint::Checkpoint;
    use crate::{Hbm, Host, Storage};
    use serde_json::json;
    use std::fmt::Debug;

    fn assert_handle_traits<T: Debug + Send + Sync>() {}

    /// `Vision` and `Audio` roots resolve modality widths from config alone and refuse invalid or
    /// unsupported options before opening a device.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
        assert_handle_traits::<Vision<Storage>>();
        assert_handle_traits::<Vision<Host>>();
        assert_handle_traits::<Vision<Hbm>>();
        assert_handle_traits::<Audio<Storage>>();
        assert_handle_traits::<Audio<Host>>();
        assert_handle_traits::<Audio<Hbm>>();
        assert_handle_traits::<Image>();
        assert_handle_traits::<Clip>();

        let empty = tempfile::tempdir().unwrap();
        let checkpoint = Checkpoint::open(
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
            Err(Error::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Options::new().architecture("UnknownEncoder"),
            Err(Error::InvalidData { name, .. }) if name == "UnknownEncoder"
        ));
        let two_chips = Options::new().chips(2).unwrap();
        let qwen = Options::new().architecture("Qwen3ForCausalLM").unwrap();
        let missing_arch = Checkpoint::open(empty.path(), Some(json!({}))).unwrap();
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, two_chips.clone()),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, two_chips),
            Err(Error::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&checkpoint, qwen.clone()),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Audio::<Storage>::open(&checkpoint, qwen),
            Err(Error::Unsupported { name, .. }) if name == "encoder"
        ));
        assert!(matches!(
            Vision::<Storage>::open(&missing_arch, Options::new()),
            Err(Error::InvalidData { .. })
        ));
        assert!(matches!(
            Audio::<Storage>::open(&missing_arch, Options::new()),
            Err(Error::InvalidData { .. })
        ));
    }
}
