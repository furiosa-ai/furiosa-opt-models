//! Multimodal structure: rowwise media encoders, media merged into token embeddings, and encoder
//! memory read by cross layers.

pub use cross::EncoderDecoder;
pub use media::{Audio, Coordinate, RowEncoder, Vision};

mod cross;
mod media;
