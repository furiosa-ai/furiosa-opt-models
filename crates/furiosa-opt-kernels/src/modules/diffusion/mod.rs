//! Diffusion pipelines, numerical trajectories and condition-modulated transformer blocks.

pub use block::{Adaptive, Single};
pub use denoiser::{DualStream, Head, PairedHead, Time, Transformer};
pub use modulation::{
    AdaptiveNorm, Gates, Modulated, Modulation, ScaleFirst, ShiftFirst, SplitGate, SplitGates,
    SplitModulation,
};
pub use pipeline::{Chunked, Pipeline};
pub use stream::{DropExtra, Dual, Stream};
pub use trajectory::{Context, Guider, Sampler, Values, ddim, flow_match};

mod block;
mod denoiser;
mod modulation;
mod pipeline;
mod stream;
mod trajectory;
