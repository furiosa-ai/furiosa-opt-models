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
use crate::Module;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::single;
use crate::functional::embedding::scatter::{RegisterShape, Run};
use crate::modules::activation::SwiGlu;
use crate::modules::attention::dot_product::DotProduct as Attend;
use crate::modules::identity::{First, Identity};
use crate::modules::normalization::RmsNorm;
use crate::modules::normalization::head::UnitDivision;
use crate::modules::vision::Registers;
use crate::modules::{attention, feedforward};
use crate::tensor::Parameter;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::scalar::F32;
use core::marker::PhantomData;
use furiosa_opt_std::prelude::*;
pub use input::{Hidden, Parts};
use parameters::Bf16Rounded;
pub use rotation::{Context, LayerContext, Rotation, Span};

pub mod input;
pub mod parameters;
pub mod qkv;
pub mod rotation;

/// Input embedding, rolled transformer layers, final normalization and FP32 patch readout.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct VideoDecoder<Embedding, Layers, Norm, Head> {
    #[transfer(flatten)]
    pub embedding: Embedding,
    pub layers: Layers,
    pub norm: Norm,
    pub head: Head,
}

impl<I, E, L, N, O, Embedding, Layers, Norm, Head, Env> Module<(I, Env)>
    for VideoDecoder<Embedding, Layers, Norm, Head>
where
    Embedding: Module<I, Output = E>,
    Layers: Module<(E, Env), Output = L>,
    Norm: for<'l> Module<&'l L, Output = N>,
    Head: for<'n> Module<&'n N, Output = O>,
{
    type Output = O;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, (input, env): (I, Env)) -> O {
        let hidden = self.embedding.forward(&mut *device, input);
        let hidden = self.layers.forward(&mut *device, (hidden, env));
        let hidden = self.norm.forward(&mut *device, &hidden);
        self.head.forward(device, &hidden)
    }
}

impl<'s, I, E, L, N, O, LayersState, Embedding, Layers, Norm, Head, Env>
    Module<(I, Env, &'s mut LayersState)> for VideoDecoder<Embedding, Layers, Norm, Head>
where
    Embedding: Module<I, Output = E>,
    Layers: Module<(E, Env), Output = L>,
    Norm: for<'l> Module<&'l L, Output = N>,
    Head: for<'n> Module<&'n N, Output = O>,
{
    type Output = O;

    const TOPOLOGY: Topology = Topology { chips: 4, pes: 8 };

    fn forward(&self, device: &mut Device, (input, env, _): (I, Env, &'s mut LayersState)) -> O {
        self.forward(device, (input, env))
    }
}

/// Folds the input projection, then overwrites learned registers and the zero class row.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct VideoEmbedding<Input, Registers> {
    #[transfer(flatten)]
    pub input: Input,
    pub registers: Registers,
}

impl<I, Y, O, Input, Registers> Module<I> for VideoEmbedding<Input, Registers>
where
    Input: Module<I, Output = Y>,
    Registers: Module<Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let embedded = self.input.forward(&mut *device, input);
        self.registers.forward(device, embedded)
    }
}

/// Pre-norm attention and feed-forward residuals with learned branch scales.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct VideoLayer<Attention, FeedForward, Norm, Scale> {
    pub norm1: Norm,
    pub attn: Attention,
    pub scale1: Scale,
    pub norm2: Norm,
    pub ff: FeedForward,
    pub scale2: Scale,
}

impl<X, N1, A, H, N2, F, O, Attention, FeedForward, Norm, Scale, Env> Module<(X, Env)>
    for VideoLayer<Attention, FeedForward, Norm, Scale>
where
    Norm: for<'x> Module<&'x X, Output = N1> + for<'h> Module<&'h H, Output = N2>,
    Attention: for<'y> Module<(&'y N1, Env), Output = A>,
    FeedForward: for<'y> Module<&'y N2, Output = F>,
    Scale: for<'x, 'a> Module<(&'x X, &'a A), Output = H>
        + for<'h, 'f> Module<(&'h H, &'f F), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, (input, env): (X, Env)) -> O {
        let normalized = self.norm1.forward(&mut *device, &input);
        let branch = self.attn.forward(&mut *device, (&normalized, env));
        let hidden = self.scale1.forward(&mut *device, (&input, &branch));
        let normalized = self.norm2.forward(&mut *device, &hidden);
        let branch = self.ff.forward(&mut *device, &normalized);
        self.scale2.forward(device, (&hidden, &branch))
    }
}

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/vae.py>
/// The upstream video-decoder component contract, bound to one latent tile per chip.
/// Input embedding, rolled transformer layers, final normalization and FP32 patch readout.
/// `X` chooses retained storage; `&X` borrows those same leaves for execution.
pub type Decoder<C = Chips, X = Dram> =
    VideoDecoder<Embedding<C, X>, [Layer<C, X>; DEPTH], FinalNorm<C, X>, Head<C, X>>;

/// Fold the input projection, then overwrite four learned registers and the zero class row.
pub type Embedding<C = Chips, X = Dram> = VideoEmbedding<
    input::Input<C, X>,
    Registers<
        Hidden,
        TOKENS,
        REGISTER_ROWS,
        C,
        Bf16Rounded<C, RegisterRows, X>,
        { RegisterShape::Batched(LEARNED_REGISTERS) },
    >,
>;

type RegisterRows = m![{ Symbol<Run<REGISTER_ROWS>> }, Hidden];

/// One FP32 pre-norm transformer layer, with independent attention and MLP scales.
pub type Layer<C = Chips, X = Dram> = VideoLayer<Attention<C, X>, Mlp<C, X>, Norm<C, X>, Add<C, X>>;

/// Empty child state for attention, in layer order.
pub type LayerState = ();

/// Per-head projections, unit-gain Q/K normalization, one-span attention and output projection.
pub type Attention<C = Chips, X = Dram> = attention::Attention<
    attention::Positioned<
        attention::NormalizedQkv<
            qkv::Projection<C, X>,
            UnitDivision<HeadWidth, EPSILON>,
            UnitDivision<HeadWidth, EPSILON>,
        >,
        First,
    >,
    Identity,
    Attend<PhantomData<Heads>, F32<SCALE>>,
    Linear<AttentionWidth, Hidden, C, X>,
    "out_proj",
>;

/// Packed gate/up projection, BF16 SiLU then product, and the BF16 down projection.
pub type Mlp<C = Chips, X = Dram> = feedforward::Mlp<
    Linear<Hidden, GateUp<Intermediate>, C, X>,
    SwiGlu,
    Linear<Intermediate, Hidden, C, X>,
>;

/// Ordinary BF16 coefficients and a BF16-rounded FP32 bias, retaining generic storage.
pub type Linear<In, Out, C = Chips, X = Dram> = parameters::Dense<In, Out, C, X>;

/// RMS normalization into BF16, with a `1e-5` stabilizer.
pub type Norm<C = Chips, X = Dram> = RmsNorm<
    Hidden,
    EPSILON,
    C,
    Parameter<m![Hidden], C, <X as Memory>::Tensor<bf16, C, m![Hidden]>>,
>;

/// BF16-rounded learned FP32 gate applied to the branch before the FP32 residual add.
pub type Add<C = Chips, X = Dram> = parameters::Scale<C, X>;

/// Final BF16 LayerNorm parameters and an FP32 `1e-5` epsilon on every chip.
pub type FinalNorm<C = Chips, X = Dram> = parameters::FinalNorm<
    C,
    <X as Memory>::Tensor<bf16, C, m![Hidden]>,
    <X as Memory>::Tensor<f32, C, m![1]>,
>;

/// BF16 coefficients and rounded FP32 bias, with FP32 sums returned by public `Unrounded`.
pub type Head<C = Chips, X = Dram> = parameters::Readout<Hidden, Patch, C, X>;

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
