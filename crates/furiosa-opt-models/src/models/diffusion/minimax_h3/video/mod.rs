//! MiniMax H3's 36-layer video decoder over one 7 × 16 × 16 latent tile per chip.
//!
//! Weights load relative to the physical video component supplied by the parent. This family
//! consumes `post_quant_conv.*` and `decoder.*`. Every latent is visible during decoding.
//! The parent pipeline accounts for unused `decoder.mask_token`, encoder, and `quant_conv` keys.
//! Rotation and key visibility belong to the call's [`Context`], separately from the weight tree.
//! The residual stream stays FP32; normalization and branch outputs round to BF16 before each
//! learned FP32 scaled add. Output rows retain the registers and padding: only the first
//! [`TOKENS`] rows are pixel patches. Tile extraction, stitching and blending are caller work.

use super::embeddings::Chips;
use crate::load::Named;
use crate::modules::{attention, feedforward, residual::Residual as ResidualBlock};
use crate::ops::attention::{Attention as Attend, full::UnitDivision, single};
use crate::ops::index::scatter::{RegisterShape, Registers, Run};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::SwiGlu;
use crate::ops::swiglu::GateUp;
use crate::tensor::form::{Weight, rounded::Bf16Rounded};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::scalar::F32;
use crate::{First, Layers, Rolled, Sequential, Then};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub use input::{Hidden, Parts};
pub use rotation::{Context, LayerContext};

pub mod input;
pub mod parameters;
pub mod qkv;
pub mod rotation;
pub mod tiling;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/vae.py
/// The upstream video-decoder component contract, bound to one latent tile per chip.
/// Input embedding, rolled transformer layers, final normalization and FP32 patch readout.
/// `X` chooses retained storage; `&X` borrows those same leaves for execution.
pub type Decoder<C = Chips, X = Hbm> = Then<
    Sequential<
        Embedding<C, X>,
        Named<"decoder.transformer_blocks", Layers<[Layer<C, X>; DEPTH], Rolled>>,
    >,
    Then<Named<"decoder.norm_out", FinalNorm<C, X>>, Named<"decoder.proj_out", Head<C, X>>>,
>;

/// Fold the input projection, then overwrite four learned registers and the zero class row.
pub type Embedding<C = Chips, X = Hbm> = Sequential<
    input::Input<C, X>,
    Named<
        "decoder.register_tokens",
        Registers<
            Hidden,
            TOKENS,
            REGISTER_ROWS,
            C,
            Bf16Rounded<C, RegisterRows, <X as Memory>::Tensor<f32, C, RegisterRows>>,
            { RegisterShape::Batched(LEARNED_REGISTERS) },
        >,
    >,
>;

type RegisterRows = m![{ Symbol<Run<REGISTER_ROWS>> }, Hidden];

/// One FP32 pre-norm transformer layer, with independent attention and MLP scales.
pub type Layer<C = Chips, X = Hbm> = Sequential<
    ResidualBlock<
        Named<"norm1", Norm<C, X>>,
        Named<"attn", Attention<C, X>>,
        Named<"scale1", Add<C, X>>,
    >,
    ResidualBlock<Named<"norm2", Norm<C, X>>, Named<"ff", Mlp<C, X>>, Named<"scale2", Add<C, X>>>,
>;

/// Empty child states for attention and the feed-forward network, in layer order.
pub type LayerState = ((((), ((), (), ())), ()), ((), ((), ())));

/// Per-head projections, unit-gain Q/K normalization, one-span attention and output projection.
pub type Attention<C = Chips, X = Hbm> = attention::Full<
    Sequential<
        First,
        attention::NormalizedQkv<
            Named<"to_qkv", qkv::Projection<C, X>>,
            UnitDivision<HeadWidth, EPSILON>,
            UnitDivision<HeadWidth, EPSILON>,
        >,
    >,
    Attend<PhantomData<Heads>, F32<SCALE>>,
    Named<"to_out", Linear<AttentionWidth, Hidden, C, X>>,
>;

/// Packed gate/up projection, BF16 SiLU then product, and the BF16 down projection.
pub type Mlp<C = Chips, X = Hbm> = feedforward::Mlp<
    Named<"w1", Linear<Hidden, GateUp<Intermediate>, C, X>>,
    SwiGlu,
    Named<"w2", Linear<Intermediate, Hidden, C, X>>,
>;

/// Ordinary BF16 coefficients and a BF16-rounded FP32 bias, retaining generic storage.
pub type Linear<In, Out, C = Chips, X = Hbm> = parameters::Dense<
    In,
    Out,
    C,
    <X as Memory>::Tensor<bf16, C, m![Out, In]>,
    <X as Memory>::Tensor<f32, C, m![Out]>,
>;

/// RMS normalization into BF16, with a `1e-5` stabilizer.
pub type Norm<C = Chips, X = Hbm> =
    RmsNorm<Hidden, EPSILON, C, Weight<m![Hidden], C, <X as Memory>::Tensor<bf16, C, m![Hidden]>>>;

/// BF16-rounded learned FP32 gate applied to the branch before the FP32 residual add.
pub type Add<C = Chips, X = Hbm> =
    parameters::Scale<C, <X as Memory>::Tensor<f32, C, parameters::Gate>>;

/// Final BF16 LayerNorm parameters and an FP32 `1e-5` epsilon on every chip.
pub type FinalNorm<C = Chips, X = Hbm> = parameters::FinalNorm<
    C,
    <X as Memory>::Tensor<bf16, C, m![Hidden]>,
    <X as Memory>::Tensor<f32, C, m![1]>,
>;

/// BF16 coefficients and rounded FP32 bias, with FP32 sums returned by public `Unrounded`.
pub type Head<C = Chips, X = Hbm> = parameters::Readout<
    Hidden,
    Patch,
    C,
    <X as Memory>::Tensor<bf16, C, m![Patch, Hidden]>,
    <X as Memory>::Tensor<f32, C, m![Patch]>,
>;

/// Split-BF16 latent parts; callers initialize padding rows to finite zero values.
pub type Latent<C = Chips> = HbmTensor<bf16, C, m![Rows, Parts]>;
/// FP32 residual stream including register, class and padding rows.
pub type Residual<C = Chips> = HbmTensor<f32, C, m![Rows, Hidden]>;
/// Normalized or projected branch rows.
pub type Normalized<C = Chips> = HbmTensor<bf16, C, m![Rows, Hidden]>;
/// Per-head Q/K/V and attended rows, 32 heads of 64 features.
pub type Major<C = Chips> = single::Major<AttentionWidth, C>;
/// Each token's channel-major 4 × 16 × 16 RGB patch, with trailing rows retained.
pub type Pixels<C = Chips> = HbmTensor<f32, C, m![Rows, Patch]>;
/// Use the single-tile numerical leaf's nominal row and head axes.
pub type Rows = single::Rows;
pub type HeadWidth = single::Head;

axes![
    AttentionWidth = 2048,
    Heads = 32,
    Intermediate = 8192,
    Patch = 3072,
    Rotated = 48
];

pub const DEPTH: usize = 36;
pub const TOKENS: usize = 7 * 16 * 16;
const LEARNED_REGISTERS: usize = 4;
const REGISTER_ROWS: usize = LEARNED_REGISTERS + 1;
pub const LIVE: usize = TOKENS + REGISTER_ROWS;
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
pub const SCALE: usize = 0.125_f32.to_bits() as usize;
