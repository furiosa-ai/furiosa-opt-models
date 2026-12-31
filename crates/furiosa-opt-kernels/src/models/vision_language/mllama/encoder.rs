//! Populate each cross-attention cache from one independent image chunk.
use super::{text, vision};
use crate::modules::multimodal::EncoderDecoder;
use furiosa_opt_std::prelude::*;

/// Image encoder paired with the text body whose cross-attention projections it uses.
pub type Model = EncoderDecoder<vision::Model, text::Body>;

/// Borrowed image encoder and text projections sharing the caller's model weights.
#[derive(DeviceSend)]
pub struct Encoder<'a> {
    /// Image feature encoder.
    pub vision: &'a vision::Model,
    /// Text body supplying each cross-attention key/value projection.
    pub text: &'a text::Body,
}

/// One image chunk and destinations for its projected cross-attention keys/values.
#[derive(DeviceSend)]
pub struct Input {
    /// Tiled image samples and writable vision captures.
    pub vision: vision::Input,
    /// Per-layer key/value byte offsets and write counts.
    pub writes: [text::Write<vision::Source>; 8],
}
