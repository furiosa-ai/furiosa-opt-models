//! Encoder-decoder families and the decoder they share.

use crate::modules::language;

pub mod mt5;
pub mod t5;
pub mod whisper;

type CrossDecoder<Embedding, Layer, Norm, Head, const DEPTH: usize> = language::Readout<
    language::Normalized<language::Backbone<Embedding, [Layer; DEPTH]>, Norm>,
    Head,
>;
