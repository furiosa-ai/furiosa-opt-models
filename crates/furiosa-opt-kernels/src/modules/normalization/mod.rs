//! Layers that normalize: a stored gain and the statistics each divides by.

pub use layer_norm::{LayerNorm, Normalize};
pub use rms_norm::RmsNorm;

pub mod head;
mod layer_norm;
mod rms_norm;
