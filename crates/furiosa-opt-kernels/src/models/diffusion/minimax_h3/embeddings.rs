//! H3's condition, media and timestep projections, and its final video/audio velocity heads.
//!
//! These trees load relative to the transformer's physical checkpoint prefix. The condition
//! projection runs once before the text refiner; the media and time projections run each step.
//! Packing, the refiner, blocks, output extraction and latent statistics are separate boundaries.
//! The split-projection loaders retain FP32 weights as BF16 high/low images. Text and media
//! projections round their results to BF16; timestep projections and final velocity heads
//! return FP32 results.

use super::Placement;
use crate::modules::diffusion;
use crate::modules::generic::Named;
use crate::ops::functional::linear::{Linear, modulation, split};
use crate::ops::functional::normalization::adaptive;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::Parallelism;
use crate::tensor::quant::split::{Sides, Stacked};
use furiosa_opt_std::prelude::*;

/// The transformer's input weights, with generic children so each tree can retain prepared host
/// storage and lend the same HBM weights for execution. Children remain individually callable.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
#[derive(Debug, DeviceSend)]
pub struct Embeddings<
    Text = self::Text,
    Video = Input<Patch>,
    Audio = Input<Latent>,
    Time = Timesteps,
> {
    pub text: Text,
    pub video: Video,
    pub audio: Audio,
    pub time: Time,
}

/// BF16 prompt rows times a BF16 matrix, with the FP32 bias added before the BF16 rounding.
pub type Text<In = Condition, Out = Width, C = Chips, X = Hbm> = split::Biased<
    In,
    Out,
    C,
    Linear<In, Out, C, <X as Memory>::Tensor<bf16, C, m![Out, In]>>,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// FP32 input and coefficient values split into BF16 parts; the result rounds once to BF16.
/// Its stored matrix is `[Out, In]`; its prepared image is `[2*Out, 2*In]`.
pub type Input<In, Out = Width, C = Chips, X = Hbm> = split::ResidentEmbedding<
    In,
    Out,
    C,
    Linear<
        Sides<In>,
        Stacked<Out>,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
    >,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// Cosines then sines, an FP32 projection, FP32 SiLU, and an FP32 projection. The two projections
/// use the ordinary split loader, under the checkpoint's actual `proj_in` and `proj_out` names.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Timesteps<Hidden = Width, Out = Time, C = Chips, X = Hbm> = split::TimeEmbedding<
    Hidden,
    Out,
    C,
    Named<"proj_in", TimestepProjection<split::Sinusoid, Hidden, C, X>>,
    Named<"proj_out", TimestepProjection<Hidden, Out, C, X>>,
    <X as Memory>::Tensor<f32, C, m![{ Symbol<split::Frequency> }]>,
>;

/// Timestep projections write and combine stacked FP32 sums before the next activation.
type TimestepProjection<In, Out, C, X> = split::Embedding<
    In,
    Out,
    C,
    Linear<
        Sides<In>,
        Stacked<Out>,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, { Symbol<Sides<In>> }]>,
    >,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// Video uses timestep 0 and projects to a 2×2 patch of the 24-channel latent.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type VideoHead<W = Width, T = Time, O = Patch, C = Chips, X = Hbm> = diffusion::Head<
    Named<"adaln_proj.linear", Modulation<0, T, W, C, X>>,
    Named<"norm", Norm<W, C, X>>,
    Named<"video_out", Output<O, W, C, X>>,
>;

/// Audio uses timestep 1 and projects to the stereo decoder's 32-channel latent.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type AudioHead<W = Width, T = Time, O = Latent, C = Chips, X = Hbm> = diffusion::Head<
    Named<"adaln_proj.linear", Modulation<1, T, W, C, X>>,
    Named<"norm", Norm<W, C, X>>,
    Named<"audio_out", Output<O, W, C, X>>,
>;

/// One timestep's final shift/scale: FP32 SiLU, BF16 rounding, biased BF16 projection, BF16 result.
///
/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/minimax_h3_transformer.py
pub type Modulation<const STEP: usize, In = Time, W = Width, C = Chips, X = Hbm> =
    modulation::HeadModulation<
        In,
        W,
        STEP,
        C,
        <X as Memory>::Tensor<bf16, C, m![{ Symbol<modulation::ShiftScale<W>> }, In]>,
        <X as Memory>::Tensor<f32, C, m![{ Symbol<modulation::ShiftScale<W>> }, 1 # 8]>,
    >;

/// RMS normalization rounds to BF16 before shift/scale modulation, which rounds again.
pub type Norm<W = Width, C = Chips, X = Hbm> =
    adaptive::FinalNorm<W, EPSILON, C, <X as Memory>::Tensor<bf16, C, m![W]>>;

/// BF16 hidden rows times the FP32 matrix's BF16 high/low images, summed with FP32 bias into
/// FP32 velocities. Its prepared coefficient image is `[2*Out, In]`.
pub type Output<Out, In = Width, C = Chips, X = Hbm> = split::Precise<
    In,
    Out,
    C,
    Linear<In, Stacked<Out>, C, <X as Memory>::Tensor<bf16, C, m![{ Symbol<Stacked<Out>> }, In]>>,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

axes![
    Condition = 5120,
    Width = 5376,
    Time = 2688,
    Patch = 96,
    Latent = 32
];

/// Four live chips, with a replicated copy of each projection's coefficients on every chip.
pub type Chips = <Placement as Parallelism>::Chip;

/// FP32 bits of the final RMS norm's stabilizer, fixed by the H3 family configuration.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
