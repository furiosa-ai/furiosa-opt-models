//! Multimodal structure: media merged into token embeddings, and encoder memory read by cross
//! layers.

pub use cross::EncoderDecoder;
pub use embedding::{InputEmbedding, Replace};

mod cross;
mod embedding;
