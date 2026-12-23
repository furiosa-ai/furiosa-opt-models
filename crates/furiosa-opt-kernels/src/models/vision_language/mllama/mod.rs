//! Mllama, by published size: a [`Size`] fixes what its checkpoint declares, and the catalog
//! composition below it encodes image tiles and decodes text whose gated cross-attention layers
//! read them.
//!
//! - Checkpoint: unsloth/Llama-3.2-11B-Vision-Instruct, 677b0c1b7008230a0fb88708c5550748e72b9a83.
//!   The text model sits at `language_model`, the tiled image tower at `vision_model`, the
//!   projector at `multi_modal_projector`.
//! - The text model's token table has eight rows past its vocabulary, one an image token.

use furiosa_opt_std::prelude::*;
use std::io;

use crate::modules::generic::{Branch, Interleave};
use crate::modules::{language, multimodal, residual, transformer};
use crate::ops::pointwise::activation::Tanh;
pub use text::Model;

pub mod text;
pub mod vision;

impl<Q: AxisName, const N: usize> crate::Module<&mut Context<Q, N>> for Model {
    type Output = text::Scores<Q>;

    fn forward(&self, device: &mut Device, context: &mut Context<Q, N>) -> Self::Output {
        if N > 0 {
            #[unroll]
            for index in 0..N {
                encoder::Encoder {
                    vision: &self.encoder,
                    text: self.decoder.body(),
                }
                .forward(
                    &mut *device,
                    (&mut context.images[index], &mut context.text.memory.caches),
                );
            }
        }
        let hidden = self.decoder.body().forward(&mut *device, &mut context.text);
        self.decoder.head().forward(device, &hidden)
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

pub(crate) type GatedCross<Attention, Mlp, Norm, Gate, Mask, Add> = transformer::Gated<
    transformer::PreNorm<Attention, Mlp, Norm, residual::Gated<Gate, Tanh, Mask, Add>>,
>;
