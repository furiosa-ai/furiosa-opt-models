//! Diffusion pipelines, numerical trajectories and condition-modulated transformer blocks.

pub use block::Adaptive;
pub use denoiser::{Head, Time, Transformer};
pub use modulation::{AdaptiveNorm, HeadModulation, Modulations, ShiftScale};
pub use pipeline::Pipeline;
pub use trajectory::{Guider, Sampler, Values};

mod block;
mod denoiser;
pub mod guidance;
mod modulation;
mod pipeline;
mod trajectory;
