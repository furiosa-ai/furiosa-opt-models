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
use super::transformer::Unpositioned;
use crate::load::{Load, Named};
use crate::modules::{attention, feedforward};
use crate::ops::attention::{Attention as Attend, full::UnitDivision, single};
use crate::ops::index::scatter::{RegisterShape, Registers, Run};
use crate::ops::normalization::RmsNorm;
use crate::ops::pointwise::SwiGlu;
use crate::ops::swiglu::GateUp;
use crate::tensor::form::{Weight, rounded::Bf16Rounded};
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use crate::tensor::scalar::F32;
use crate::{Layers, Module, Rolled};
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;

pub use input::{Hidden, Parts};
pub use rotation::{Context, LayerContext};

pub mod input;
pub mod parameters;
pub mod qkv;
pub mod rotation;
pub mod tiling;

/// Input embedding, rolled transformer layers, final normalization and FP32 patch readout.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Embedding, Layers, Norm, Head))]
pub struct VideoDecoder<Embedding, Layers, Norm, Head> {
    #[load(rename = "")]
    pub embedding: Embedding,
    #[load(rename = "decoder.transformer_blocks")]
    pub layers: Layers,
    #[load(rename = "decoder.norm_out")]
    pub norm: Norm,
    #[load(rename = "decoder.proj_out")]
    pub head: Head,
}

impl<I, Embedding, Layers, Norm, Head> !crate::Op<I>
    for VideoDecoder<Embedding, Layers, Norm, Head>
{
}

impl<
    's,
    I,
    E,
    L,
    N,
    O,
    EmbeddingState,
    LayersState,
    NormState,
    HeadState,
    Embedding,
    Layers,
    Norm,
    Head,
    Env: Copy,
> Module<I, Env, &'s mut ((EmbeddingState, LayersState), (NormState, HeadState))>
    for VideoDecoder<Embedding, Layers, Norm, Head>
where
    Embedding: Module<I, Env, &'s mut EmbeddingState, Output = E>,
    Layers: Module<E, Env, &'s mut LayersState, Output = L>,
    Norm: for<'l> Module<&'l L, Env, &'s mut NormState, Output = N>,
    Head: for<'n> Module<&'n N, Env, &'s mut HeadState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        ((embedding, layers), (norm, head)): &'s mut (
            (EmbeddingState, LayersState),
            (NormState, HeadState),
        ),
        input: I,
    ) -> O {
        let hidden = self.embedding.forward(&mut *device, env, embedding, input);
        let hidden = self.layers.forward(&mut *device, env, layers, hidden);
        let hidden = self.norm.forward(&mut *device, env, norm, &hidden);
        self.head.forward(device, env, head, &hidden)
    }
}

/// Folds the input projection, then overwrites learned registers and the zero class row.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Input, Registers))]
pub struct VideoEmbedding<Input, Registers> {
    #[load(rename = "")]
    pub input: Input,
    #[load(rename = "decoder.register_tokens")]
    pub registers: Registers,
}

impl<I, Input, Registers> !crate::Op<I> for VideoEmbedding<Input, Registers> {}

impl<'s, I, Y, O, InputState, RegistersState, Input, Registers, Env: Copy>
    Module<I, Env, &'s mut (InputState, RegistersState)> for VideoEmbedding<Input, Registers>
where
    Input: Module<I, Env, &'s mut InputState, Output = Y>,
    Registers: Module<Y, Env, &'s mut RegistersState, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (input_state, registers): &'s mut (InputState, RegistersState),
        input: I,
    ) -> O {
        let embedded = self.input.forward(&mut *device, env, input_state, input);
        self.registers.forward(device, env, registers, embedded)
    }
}

/// Pre-norm attention and feed-forward residuals with learned branch scales.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Attention, FeedForward, Norm, Scale))]
pub struct VideoLayer<Attention, FeedForward, Norm, Scale> {
    pub norm1: Norm,
    pub attn: Attention,
    pub scale1: Scale,
    pub norm2: Norm,
    pub ff: FeedForward,
    pub scale2: Scale,
}

impl<X, Attention, FeedForward, Norm, Scale> !crate::Op<X>
    for VideoLayer<Attention, FeedForward, Norm, Scale>
{
}

impl<
    's,
    X,
    N1,
    A,
    H,
    N2,
    F,
    O,
    AttentionState,
    FeedForwardState,
    Attention,
    FeedForward,
    Norm,
    Scale,
    Env: Copy,
> Module<X, Env, &'s mut (AttentionState, FeedForwardState)>
    for VideoLayer<Attention, FeedForward, Norm, Scale>
where
    Norm: for<'d, 'x> Module<&'x X, Env, &'d mut (), Output = N1>
        + for<'d, 'h> Module<&'h H, Env, &'d mut (), Output = N2>,
    Attention: for<'y> Module<&'y N1, Env, &'s mut AttentionState, Output = A>,
    FeedForward: for<'y> Module<&'y N2, Env, &'s mut FeedForwardState, Output = F>,
    Scale: for<'d, 'x, 'a> Module<(&'x X, &'a A), Env, &'d mut (), Output = H>
        + for<'d, 'h, 'f> Module<(&'h H, &'f F), Env, &'d mut (), Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        env: Env,
        (attention, feedforward): &'s mut (AttentionState, FeedForwardState),
        input: X,
    ) -> O {
        let normalized = self.norm1.forward(&mut *device, env, &mut (), &input);
        let branch = self.attn.forward(&mut *device, env, attention, &normalized);
        let hidden = self
            .scale1
            .forward(&mut *device, env, &mut (), (&input, &branch));
        let normalized = self.norm2.forward(&mut *device, env, &mut (), &hidden);
        let branch = self.ff.forward(&mut *device, env, feedforward, &normalized);
        self.scale2
            .forward(device, env, &mut (), (&hidden, &branch))
    }
}

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/vae.py
/// The upstream video-decoder component contract, bound to one latent tile per chip.
/// Input embedding, rolled transformer layers, final normalization and FP32 patch readout.
/// `X` chooses retained storage; `&X` borrows those same leaves for execution.
pub type Decoder<C = Chips, X = Hbm> = VideoDecoder<
    Embedding<C, X>,
    Layers<[Layer<C, X>; DEPTH], Rolled>,
    FinalNorm<C, X>,
    Head<C, X>,
>;

/// Fold the input projection, then overwrite four learned registers and the zero class row.
pub type Embedding<C = Chips, X = Hbm> = VideoEmbedding<
    input::Input<C, X>,
    Registers<
        Hidden,
        TOKENS,
        REGISTER_ROWS,
        C,
        Bf16Rounded<C, RegisterRows, <X as Memory>::Tensor<f32, C, RegisterRows>>,
        { RegisterShape::Batched(LEARNED_REGISTERS) },
    >,
>;

type RegisterRows = m![{ Symbol<Run<REGISTER_ROWS>> }, Hidden];

/// One FP32 pre-norm transformer layer, with independent attention and MLP scales.
pub type Layer<C = Chips, X = Hbm> = VideoLayer<Attention<C, X>, Mlp<C, X>, Norm<C, X>, Add<C, X>>;

/// Empty child states for attention and the feed-forward network, in layer order.
pub type LayerState = ((((), ((), (), ())), ()), ((), ((), ())));

/// Per-head projections, unit-gain Q/K normalization, one-span attention and output projection.
pub type Attention<C = Chips, X = Hbm> = attention::Full<
    Unpositioned<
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
