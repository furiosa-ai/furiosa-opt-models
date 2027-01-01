//! Layers that normalize: a stored gain and the statistics each divides by.

pub use crate::functional::attention::full::head::Replicated;
pub use layer_norm::LayerNorm;
pub use rms_norm::RmsNorm;

mod layer_norm;
mod rms_norm;
