//! Diffusion pipelines, numerical trajectories and condition-modulated transformer blocks.

pub use block::{Adaptive, Single};
pub use denoiser::{DualStream, Head, Time, Transformer};
pub use modulation::{
    AdaptiveNorm, Gates, HeadModulation, Modulated, Modulation, ScaleFirst, ShiftFirst, SplitGate,
    SplitGates, SplitModulation,
};
pub use pipeline::Pipeline;
pub use stream::{DropExtra, Dual, Stream};
pub use trajectory::{Guider, Sampler, Values, ddim, flow_match};

mod block;
mod denoiser;
pub mod gated;
mod modulation;
mod pipeline;
mod stream;
mod trajectory;
