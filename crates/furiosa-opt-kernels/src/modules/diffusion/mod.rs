//! Diffusion pipelines, numerical trajectories and condition-modulated transformer blocks.

pub use block::{Adaptive, Single};
pub use denoiser::{DualStream, Head, Time, Transformer};
pub use gated::GatedAdd;
pub use modulation::{
    AdaptiveNorm, HeadModulation, Modulated, Modulations, ScaleFirst, ShiftFirst, ShiftScale,
    SplitGate, SplitGates, SplitModulation,
};
pub use pipeline::Pipeline;
pub use trajectory::{Guider, Sampler, Values, ddim, flow_match};

mod block;
mod denoiser;
mod gated;
pub mod guidance;
mod modulation;
mod pipeline;
mod trajectory;
