//! Diffusion pipelines, numerical trajectories and condition-modulated transformer blocks.

pub use block::Adaptive;
pub use denoiser::{Head, Time, Transformer};
pub use gated::GatedAdd;
pub use modulation::{AdaptiveNorm, HeadModulation, Modulated, Modulations, ShiftScale};
pub use pipeline::Pipeline;
pub use trajectory::{Guider, Sampler, Values};

mod block;
mod denoiser;
mod gated;
pub mod guidance;
mod modulation;
mod pipeline;
mod trajectory;
