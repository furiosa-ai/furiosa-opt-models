//! Mllama, by published size: a [`Size`] fixes what its checkpoint declares, and the catalog
//! composition below it encodes image tiles and decodes text whose gated cross-attention layers
//! read them.
//!
//! - Checkpoint: unsloth/Llama-3.2-11B-Vision-Instruct, 677b0c1b7008230a0fb88708c5550748e72b9a83.
//!   The text model sits at `language_model`, the tiled image tower at `vision_model`, the
//!   projector at `multi_modal_projector`.
//! - The text model's token table has eight rows past its vocabulary, one an image token.

use crate::models::{
    Family,
    config::{self, Constant, Disabled, Literal, scaling},
};
use furiosa_opt_std::prelude::*;
use serde::Deserialize;
use std::io;

use crate::modules::{language, multimodal, residual, transformer};
use crate::ops::pointwise::activation::Tanh;
use crate::{Branch, Interleave};
pub use text::Model;

pub mod text;
pub mod vision;

impl<Q: AxisName, const N: usize> crate::Module<&mut Context<Q, N>, (), &mut ()> for Model {
    type Output = text::Scores<Q>;

    fn forward(
        &self,
        device: &mut Device,
        env: (),
        _: &mut (),
        context: &mut Context<Q, N>,
    ) -> Self::Output {
        if N > 0 {
            #[unroll]
            for index in 0..N {
                encoder::Encoder {
                    vision: &self.encoder,
                    text: self.decoder.body(),
                }
                .forward(
                    &mut *device,
                    env,
                    &mut (),
                    (&mut context.images[index], &mut context.text.memory.caches),
                );
            }
        }
        let hidden = self
            .decoder
            .body()
            .forward(&mut *device, env, &mut (), &mut context.text);
        self.decoder
            .head()
            .forward(device, env, &mut Default::default(), &hidden)
    }
}

pub mod encoder;

/// Image chunks to encode and text rows to decode against their cached features.
#[derive(DeviceSend)]
pub struct Context<Q: AxisName, const IMAGES: usize> {
    /// Image inputs and cross-attention cache destinations.
    pub images: [encoder::Input; IMAGES],
    /// Decoder tokens, writable self-attention state, and cached image memory.
    pub text: text::Input<Q>,
}

axes![
    Channels = 3,
    Height = 560,
    Width = 560,
    PatchHeight = 14,
    PatchWidth = 14,
    VisionWidth = 1280,
    VisionIntermediate = 5120,
    VisionHeads = 16,
    Tiles = 4,
    AspectRatios = 9,
];

/// Per-tile token count: 1601 class/patch rows rounded up to eight-row alignment.
#[derive(Clone, Debug)]
pub struct Padded;

impl AxisName for Padded {
    const NAME: Ident = Ident::new("PaddedPatches");
    const SIZE: usize = 1608;
}

axes![
    Hidden = 4096,
    KvWidth = 1024,
    Head = 128,
    Heads = 32,
    Intermediate = 14336,
    Embeddings = 128264,
    Vocabulary = 128256,
];

/// A published Mllama checkpoint size, by its hub spelling: `"11B"` is
/// Llama-3.2-11B-Vision-Instruct.
pub struct Size<const N: &'static str>;

/// The image placeholder's token, `image_token_index`: the first row past the vocabulary.
const IMAGE_TOKEN: usize = Vocabulary::SIZE;

/// Text decoder layers, `num_hidden_layers`, the cross-attention layers among them.
const TEXT_LAYERS: usize = 40;

/// Local image tower layers, `num_hidden_layers`.
const VISION_LAYERS: usize = 32;

/// Global image tower layers, `num_global_layers`.
const GLOBAL_LAYERS: usize = 8;

/// `rms_norm_eps` of the text model and `norm_eps` of the image tower.
const EPSILON: f32 = 1e-5;

/// `rope_theta`: the base of the text model's rotation.
const THETA: f64 = 500000.0;

/// Llama 3's frequency stretch: low frequencies slow by `FACTOR`, high ones keep their speed, and
/// the band between `LOW_FACTOR` and `HIGH_FACTOR` wavelengths of the original context blends.
const FACTOR: f64 = 8.0;
const HIGH_FACTOR: f64 = 4.0;
const LOW_FACTOR: f64 = 1.0;

/// `original_max_position_embeddings`: the context the frequencies were trained at.
const ORIGINAL_POSITIONS: usize = 8192;

/// `max_position_embeddings`: the positions the text model serves.
const POSITIONS: usize = 131072;

/// The tile shapes, as rows by columns of tiles, `supported_aspect_ratios`.
const ASPECT_RATIOS: [[usize; 2]; 8] = [
    [1, 1],
    [1, 2],
    [1, 3],
    [1, 4],
    [2, 1],
    [2, 2],
    [3, 1],
    [4, 1],
];

/// Checkpoint configuration for Mllama 11B.
#[derive(Deserialize)]
pub struct Hf {
    model_type: Literal<"mllama">,
    #[serde(default)]
    image_token_index: Constant<IMAGE_TOKEN>,
    text_config: Text,
    vision_config: Vision,
}

#[derive(Deserialize)]
struct Text {
    #[serde(default)]
    model_type: Literal<"mllama_text_model">,
    #[serde(default)]
    hidden_size: config::Size<Hidden>,
    #[serde(default)]
    intermediate_size: config::Size<Intermediate>,
    #[serde(default)]
    num_hidden_layers: Constant<TEXT_LAYERS>,
    #[serde(default)]
    num_attention_heads: config::Size<Heads>,
    #[serde(default)]
    num_key_value_heads: Constant<{ KvWidth::SIZE / Head::SIZE }>,
    #[serde(default)]
    vocab_size: config::Size<Vocabulary>,
    cross_attention_layers: Option<Vec<usize>>,
    rms_norm_eps: Option<f32>,
    #[serde(flatten, deserialize_with = "config::flattened")]
    rotary: scaling::Spectrum,
    max_position_embeddings: Option<usize>,
    #[serde(default)]
    hidden_act: Literal<"silu">,
    #[serde(default)]
    tie_word_embeddings: Disabled,
}

#[derive(Deserialize)]
struct Vision {
    #[serde(default)]
    model_type: Literal<"mllama_vision_model">,
    #[serde(default)]
    hidden_size: config::Size<VisionWidth>,
    #[serde(default)]
    intermediate_size: config::Size<VisionIntermediate>,
    #[serde(default)]
    attention_heads: config::Size<VisionHeads>,
    #[serde(default)]
    num_hidden_layers: Constant<VISION_LAYERS>,
    #[serde(default)]
    num_global_layers: Constant<GLOBAL_LAYERS>,
    #[serde(default)]
    num_channels: config::Size<Channels>,
    image_size: Option<usize>,
    #[serde(default)]
    patch_size: config::Size<PatchHeight>,
    #[serde(default)]
    max_num_tiles: config::Size<Tiles>,
    #[serde(default)]
    vision_output_dim: Constant<{ VisionWidth::SIZE * (vision::CAPTURES.len() + 1) }>,
    norm_eps: Option<f32>,
    intermediate_layers_indices: Option<Vec<usize>>,
    supported_aspect_ratios: Option<Vec<[usize; 2]>>,
    #[serde(default)]
    hidden_act: Literal<"gelu">,
}

impl Text {
    fn check(&self) -> io::Result<()> {
        let Self {
            model_type: Literal,
            hidden_size: config::Size { .. },
            intermediate_size: config::Size { .. },
            num_hidden_layers: Constant,
            num_attention_heads: config::Size { .. },
            num_key_value_heads: Constant,
            vocab_size: config::Size { .. },
            cross_attention_layers,
            rms_norm_eps,
            rotary,
            max_position_embeddings,
            hidden_act: Literal,
            tie_word_embeddings: Disabled,
        } = self;
        if let Some(layers) = cross_attention_layers {
            config::compiled("cross_attention_layers", layers.as_slice(), &text::CROSS)?;
        }
        config::compiled("rms_norm_eps", rms_norm_eps.unwrap_or(EPSILON), EPSILON)?;
        config::maximum(
            "max_position_embeddings",
            max_position_embeddings.unwrap_or(POSITIONS),
            POSITIONS,
        )?;
        let scaling::Kind::Llama3(llama) = rotary.kind() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "rope_scaling: the text model rotates with Llama 3's frequencies",
            ));
        };
        config::compiled("rope_theta", f64::from(rotary.theta().get()), THETA)?;
        config::compiled("rope_scaling.factor", f64::from(llama.factor.get()), FACTOR)?;
        config::compiled(
            "rope_scaling.high_freq_factor",
            f64::from(llama.high.get()),
            HIGH_FACTOR,
        )?;
        config::compiled(
            "rope_scaling.low_freq_factor",
            f64::from(llama.low.get()),
            LOW_FACTOR,
        )?;
        config::compiled(
            "rope_scaling.original_max_position_embeddings",
            llama.original.get(),
            ORIGINAL_POSITIONS,
        )?;
        Ok(())
    }
}

impl Vision {
    fn check(&self) -> io::Result<()> {
        let Self {
            model_type: Literal,
            hidden_size: config::Size { .. },
            intermediate_size: config::Size { .. },
            attention_heads: config::Size { .. },
            num_hidden_layers: Constant,
            num_global_layers: Constant,
            num_channels: config::Size { .. },
            image_size,
            patch_size: config::Size { .. },
            max_num_tiles: config::Size { .. },
            vision_output_dim: Constant,
            norm_eps,
            intermediate_layers_indices,
            supported_aspect_ratios,
            hidden_act: Literal,
        } = self;
        config::compiled("image_size", image_size.unwrap_or(448), Height::SIZE)?;
        config::compiled("norm_eps", norm_eps.unwrap_or(EPSILON), EPSILON)?;
        if let Some(indices) = intermediate_layers_indices {
            config::compiled(
                "intermediate_layers_indices",
                indices.as_slice(),
                &vision::CAPTURES,
            )?;
        }
        if let Some(ratios) = supported_aspect_ratios {
            config::compiled("supported_aspect_ratios", ratios.as_slice(), &ASPECT_RATIOS)?;
        }
        Ok(())
    }
}

impl TryFrom<Hf> for Size<"11B"> {
    type Error = io::Error;

    fn try_from(hf: Hf) -> io::Result<Self> {
        let Hf {
            model_type: Literal,
            image_token_index: Constant,
            text_config,
            vision_config,
        } = hf;
        text_config
            .check()
            .map_err(|error| config::under("text_config", error))?;
        vision_config
            .check()
            .map_err(|error| config::under("vision_config", error))?;
        Ok(Size)
    }
}

impl Family for Size<"11B"> {
    type Hf = Hf;
}

pub(crate) type CrossLanguage<
    Vision,
    Embedding,
    Attention,
    Cross,
    Mlp,
    Norm,
    Gate,
    Mask,
    Add,
    Head,
    const TEXT_LAYERS: usize,
    const CROSS_LAYERS: usize,
    const ORDER: &'static [Branch],
> = multimodal::EncoderDecoder<
    Vision,
    language::Readout<
        language::Normalized<
            language::Backbone<
                Embedding,
                Interleave<
                    (
                        [Attention; TEXT_LAYERS],
                        [GatedCross<Cross, Mlp, Norm, Gate, Mask, Add>; CROSS_LAYERS],
                    ),
                    ORDER,
                >,
            >,
            Norm,
        >,
        Head,
    >,
>;

pub(crate) type GatedCross<Attention, Mlp, Norm, Gate, Mask, Add> =
    transformer::PreNorm<Attention, Mlp, Norm, residual::Gated<Gate, Tanh, Mask, Add>>;
