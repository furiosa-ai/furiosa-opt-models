//! Layers that normalize: a stored gain and the statistics each divides by.

pub use final_norm::FinalNorm;
pub use layer_norm::{GroupNorm, LayerNorm, Normalize};
pub(crate) use rms_norm::stage_gain;
pub use rms_norm::{PerRow, Rms, RmsNorm, UnitRmsNorm};

mod final_norm;
pub mod head;
mod layer_norm;
mod rms_norm;
