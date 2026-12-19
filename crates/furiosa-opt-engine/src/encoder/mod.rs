//! Serve each modality a model's encoder supports: framework inputs become rows of the model's
//! output width, which the framework places at the media's placeholder tokens.
//!
//! - An [`Image`] is merged patches in HBM, one row each, with each patch's (x, y) position in its
//!   frame; the frames of a video are one image each, or one image of all their patches.
//! - [`Audio`] is frames of samples in HBM, one row each.
//! - [`Encoder`] is a stateless executable built from a checkpoint's config and [`Options`]
//!   without a device; `load` reads [`Weights`] into HBM and `vision`/`audio` run against
//!   caller-owned [`Weights`].
//!
//! These input types cover positioned patch features and audio-frame rows. Another processor input
//! form needs its own typed capability; the runtime API does not erase distinct media into a generic
//! container.

mod executor;
pub(crate) use executor::{Builder, EmbedsAudio, EmbedsVision};

use crate::decoder::{HbmTensor, Rows};
use crate::load;
use crate::registry::Implementation;
use crate::weights::Weights;
use furiosa_opt_models::load::{Checkpoint, LoadError};
use furiosa_opt_models::models::Class;
use furiosa_opt_std::prelude::*;
use safetensors::Dtype;
use std::io;
use std::num::NonZeroUsize;
use std::pin::Pin;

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
pub struct Audio {
    frames: HbmBuffer,
    count: usize,
}

impl Audio {
    /// The first `count` frames stored from the start of `frames`.
    pub fn new(frames: HbmBuffer, count: usize) -> Self {
        Self { frames, count }
    }

    /// The clip's frames, of the width `Row` maps.
    fn frames<Row: M>(&self) -> io::Result<Rows<bf16, Row>> {
        rows(&self.frames, self.count)
    }
}

/// Pure-data topology and tensor widths of a media encoder modality.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EncoderConfig {
    pub chips: usize,
    pub input_width: usize,
    pub output_width: usize,
}

/// Choices for building a stateless [`Encoder`].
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

/// Stateless modality backend stored inside [`Encoder`].
pub(crate) trait Served: Send + Sync {
    fn vision_input_width(&self) -> Option<usize>;
    fn audio_input_width(&self) -> Option<usize>;
    fn output_width(&self) -> usize;
    fn load(
        &self,
        device: &mut Device,
        checkpoint: &Checkpoint,
        scope: &str,
    ) -> Result<Weights, LoadError>;
    fn vision<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>>;
    fn audio<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>>;
}

/// Stateless media encoder executable selected from a checkpoint's config and [`Options`]; owns no
/// device weights and runs against caller-owned [`Weights`].
pub struct Encoder {
    served: Box<dyn Served>,
    architecture: &'static str,
    implementation: &'static Implementation,
    scope: &'static str,
    precision: Dtype,
    chips: usize,
}

impl Encoder {
    /// Select and validate a media encoder implementation from `checkpoint`'s config and
    /// `options`, reading no weights and requiring no device.
    pub fn new(checkpoint: &Checkpoint, options: Options) -> Result<Self, LoadError> {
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
        Ok(Self {
            served: implementation.serve_encoder(),
            architecture,
            implementation,
            scope,
            precision: load::precision(checkpoint, true),
            chips,
        })
    }

    pub fn architecture(&self) -> &'static str {
        self.architecture
    }

    pub fn size(&self) -> &'static str {
        self.implementation.size()
    }

    pub fn class(&self) -> Class {
        self.implementation.class()
    }

    pub fn precision(&self) -> Dtype {
        self.precision
    }

    pub fn chips(&self) -> usize {
        self.chips
    }

    pub fn output_width(&self) -> usize {
        self.served.output_width()
    }

    pub fn vision_input_width(&self) -> Option<usize> {
        self.served.vision_input_width()
    }

    pub fn audio_input_width(&self) -> Option<usize> {
        self.served.audio_input_width()
    }

    /// Vision modality configuration, or `None` when this encoder has no vision path.
    pub fn vision_config(&self) -> Option<EncoderConfig> {
        self.vision_input_width().map(|input_width| EncoderConfig {
            chips: self.chips,
            input_width,
            output_width: self.output_width(),
        })
    }

    /// Audio modality configuration, or `None` when this encoder has no audio path.
    pub fn audio_config(&self) -> Option<EncoderConfig> {
        self.audio_input_width().map(|input_width| EncoderConfig {
            chips: self.chips,
            input_width,
            output_width: self.output_width(),
        })
    }

    /// Load this encoder's weights strictly from `checkpoint` into HBM of `device`.
    pub fn load(&self, device: &mut Device, checkpoint: &Checkpoint) -> Result<Weights, LoadError> {
        self.served.load(device, checkpoint, self.scope)
    }

    /// Each image's rows, one per patch, in order; unsupported if the model has no vision path.
    pub fn vision<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        images: &'a [Image],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        self.served.vision(device, weights, images)
    }

    /// Each clip's rows, one per frame, in order; unsupported if the model has no audio path.
    pub fn audio<'a>(
        &'a self,
        device: &'a mut Device,
        weights: &'a Weights,
        clips: &'a [Audio],
    ) -> Pin<Box<dyn Future<Output = io::Result<Vec<HbmTensor>>> + Send + 'a>> {
        self.served.audio(device, weights, clips)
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
    use super::{Encoder, Options};
    use furiosa_opt_models::load::{Checkpoint, LoadError};
    use furiosa_opt_models::models::Class;
    use safetensors::Dtype;
    use serde_json::json;

    /// A stateless encoder resolves its metadata and modality widths from config alone, and
    /// refuses invalid or unsupported options before reading weights.
    #[test]
    fn constructs_stateless_encoder_without_a_device() {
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

        let encoder = Encoder::new(&checkpoint, Options::new()).unwrap();
        assert_eq!(
            encoder.architecture(),
            "Gemma4UnifiedForConditionalGeneration"
        );
        assert_eq!(encoder.size(), "12B");
        assert_eq!(
            encoder.class(),
            Class {
                family: "gemma4_unified",
                name: "Encoder",
            }
        );
        assert_eq!(encoder.precision(), Dtype::BF16);
        assert_eq!(encoder.chips(), 1);
        assert_eq!(encoder.output_width(), 3840);
        assert_eq!(encoder.vision_input_width(), Some(6912));
        assert_eq!(encoder.audio_input_width(), Some(640));
        assert_eq!(
            encoder.vision_config(),
            Some(super::EncoderConfig {
                chips: 1,
                input_width: 6912,
                output_width: 3840,
            })
        );
        assert_eq!(
            encoder.audio_config(),
            Some(super::EncoderConfig {
                chips: 1,
                input_width: 640,
                output_width: 3840,
            })
        );

        assert!(matches!(
            Options::new().chips(0),
            Err(LoadError::InvalidData { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Encoder::new(&checkpoint, Options::new().chips(2).unwrap()),
            Err(LoadError::Unsupported { name, .. }) if name == "chips"
        ));
        assert!(matches!(
            Options::new().architecture("UnknownEncoder"),
            Err(LoadError::InvalidData { name, .. }) if name == "UnknownEncoder"
        ));
        assert!(matches!(
            Encoder::new(
                &checkpoint,
                Options::new().architecture("Qwen3ForCausalLM").unwrap()
            ),
            Err(LoadError::Unsupported { name, .. }) if name == "encoder"
        ));
    }
}
