//! Mllama: encodes image tiles and decodes text whose gated cross-attention layers read them.
//!
//! - The text model sits at `language_model`, the tiled image tower at `vision_model`, the
//!   projector at `multi_modal_projector`.
//! - The text model's token table has eight rows past its vocabulary, one an image token.

use crate::modules::multimodal::EncoderDecoder;
use crate::tensor::prelude::*;
pub use language_model::Model;

pub mod language_model;
pub mod vision_model;

/// Image chunks to encode and text rows to decode against their cached features.
#[derive(DeviceSend)]
pub struct Context<Q: AxisName, const IMAGES: usize> {
    /// Image inputs and cross-attention cache destinations.
    pub images: [ImageInput; IMAGES],
    /// Decoder tokens, writable self-attention state, and cached image memory.
    pub text: language_model::Input<Q>,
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

// # Cross-attention caches, each populated from one independent image chunk

/// Image encoder paired with the text body whose cross-attention projections it uses.
pub type ImageEncoder = EncoderDecoder<vision_model::Model, language_model::Body>;

/// Borrowed image encoder and text projections sharing the caller's model weights.
#[derive(DeviceSend)]
pub struct Encoder<'a> {
    /// Image feature encoder.
    pub vision: &'a vision_model::Model,
    /// Text body supplying each cross-attention key/value projection.
    pub text: &'a language_model::Body,
}

/// One image chunk and destinations for its projected cross-attention keys/values.
#[derive(DeviceSend)]
pub struct ImageInput {
    /// Tiled image samples and writable vision captures.
    pub vision: vision_model::Input,
    /// Per-layer key/value byte offsets and write counts.
    pub writes: [language_model::Write<vision_model::Source>; 8],
}
