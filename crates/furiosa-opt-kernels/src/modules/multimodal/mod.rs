//! Multimodal structure: rowwise media encoders, media merged into token embeddings, and encoder
//! memory read by cross layers.

pub use cross::EncoderDecoder;
pub use embedding::{InputEmbedding, Replace};
pub use media::{Audio, Coordinate, Encoder, Vision};

mod cross;
mod embedding;
mod media;
