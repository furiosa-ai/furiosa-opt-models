//! Layers that normalize: a stored gain and the statistics each divides by.

pub use layer_norm::{GroupNorm, LayerNorm, Normalize};
pub use rms_norm::{PerRow, Rms, RmsNorm, UnitRmsNorm};

pub mod head;
mod layer_norm;
mod rms_norm;
