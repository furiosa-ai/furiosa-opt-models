//! MiniMax H3's 36-layer video decoder over one 7 × 16 × 16 latent tile per chip.
//!
//! Weights load relative to the physical video component supplied by the parent. This family
//! consumes `post_quant_conv.*` and `decoder.*`. Every latent is visible during decoding.
//! The parent pipeline accounts for unused `decoder.mask_token`, encoder, and `quant_conv` keys.
//! Rotation and key visibility belong to the call's [`Context`], separately from the weight tree.
//! The residual stream stays FP32; normalization and branch outputs round to BF16 before each
//! learned FP32 scaled add. Output rows retain the registers and padding: only the first
//! [`TOKENS`] rows are pixel patches. Tile extraction, stitching and blending are caller work.
//!
//! The post-quantization convolution folds into the input projection: each source value rounds
//! through BF16 before the FP64 affine fold, whose coefficients narrow once to FP32, then split into
//! BF16 parts `[w_hi | w_hi | w_lo | 0]` against the caller's `[z_hi | z_lo | z_hi | 0]` rows. The
//! bias remains FP32, and no latent statistics transform is applied.

use super::transformer::tile;
use super::transformer::{Chips, span};
pub use super::transformer::{Key, Visible, span::Rows};
use crate::Module;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::elementwise::mul;
use crate::functional::embedding::scatter;
use crate::functional::embedding::scatter::At;
pub use crate::functional::embedding::scatter::{RegisterShape, Run};
use crate::modules::activation::SwiGlu;
use crate::modules::identity::{First, Identity};
use crate::modules::normalization::{LayerNorm, RmsNorm};
use crate::modules::{attention, elementwise, feedforward, linear, rotary};
use crate::tensor::layout::Single;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::prelude::*;
use crate::tensor::scalar::F32;
use crate::tensor::{Chip, Parameter};
use std::borrow::Borrow;
use std::fmt;
use std::marker::PhantomData;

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
    Input<C, X>,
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
            Projection<C, X>,
            RmsNorm<HeadWidth, F32<EPSILON>, C, ()>,
            RmsNorm<HeadWidth, F32<EPSILON>, C, ()>,
        >,
        First,
    >,
    Identity,
    Attend,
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
pub type Linear<In, Out, C = Chips, X = Dram> = Dense<In, Out, C, X>;

/// RMS normalization into BF16, with a `1e-5` stabilizer.
pub type Norm<C = Chips, X = Dram> = RmsNorm<
    Hidden,
    F32<EPSILON>,
    C,
    Parameter<m![Hidden], C, <X as Memory>::Tensor<bf16, C, m![Hidden]>>,
>;

/// BF16-rounded learned FP32 gate applied to the branch before the FP32 residual add.
pub type Add<C = Chips, X = Dram> = Scale<C, X>;

/// Final BF16 LayerNorm parameters and an FP32 `1e-5` epsilon on every chip.
pub type FinalNorm<C = Chips, X = Dram> =
    OutputNorm<C, <X as Memory>::Tensor<bf16, C, m![Hidden]>, <X as Memory>::Tensor<f32, C, m![1]>>;

/// BF16 coefficients and rounded FP32 bias, whose FP32 sums come out unrounded.
pub type Head<C = Chips, X = Dram> = Readout<Hidden, Patch, C, X>;

/// Split-BF16 latent parts; callers initialize padding rows to finite zero values.
pub type Latent<C = Chips> = HbmTensor<bf16, C, m![Rows, Parts]>;
/// FP32 residual stream including register, class and padding rows.
pub type Residual<C = Chips> = HbmTensor<f32, C, m![Rows, Hidden]>;
/// Normalized or projected branch rows.
pub type Normalized<C = Chips> = HbmTensor<bf16, C, m![Rows, Hidden]>;
/// Per-head Q/K/V and attended rows, 32 heads of 64 features.
pub type Major<C = Chips> = tile::Major<bf16, AttentionWidth, Rows, HeadWidth, C>;
/// Each row's rotation of a head.
pub type Rotation<C = Chips> = rotary::Rotation<HeadWidth, C, Rows>;
/// Each token's channel-major 4 × 16 × 16 RGB patch, with trailing rows retained.
pub type Pixels<C = Chips> = HbmTensor<f32, C, m![Rows, Patch]>;

axes![
    AttentionWidth = 2048,
    Heads = 32,
    HeadWidth = 64,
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
/// Score multiplier of the heads, the inverse root of their width.
const SCALE: f32 = 0.125;

// # Input projection

/// The folded input projection with both leaves in memory `X`, replicated on chips `C`.
pub type Input<C = Chip, X = Dram> = Folded<
    C,
    <X as Memory>::Tensor<bf16, C, InputLayout>,
    <X as Memory>::Tensor<f32, C, InputBiasLayout>,
>;

/// A folded BF16 coefficient image and FP32 bias, owned or borrowed.
///
/// Load relative to the video component, where `post_quant_conv.*` and
/// `decoder.x_embedder.*` live. The parent supplies the physical checkpoint scope and
/// accounts for the rest of the decoder. This leaf ignores no checkpoint prefixes.
/// Quantization weight/bias shapes are `[24, 24, 1, 1, 1]`/`[24]`; embedding
/// weight/bias shapes are `[2048, 24]`/`[2048]`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Folded<
    C: M = Chip,
    T = HbmTensor<bf16, C, InputLayout>,
    B = HbmTensor<f32, C, InputBiasLayout>,
> {
    pub weight: T,
    pub bias: B,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, B> fmt::Debug for Folded<C, T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Folded").finish_non_exhaustive()
    }
}

/// One contraction over the split-BF16 parts, whose sums stay FP32.
impl<'x, R: AxisName, C: M, T, B> Module<&'x HbmTensor<bf16, C, m![R, Parts]>> for Folded<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, InputLayout>>,
    B: Borrow<HbmTensor<f32, C, InputBiasLayout>>,
{
    type Output = HbmTensor<f32, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &'x HbmTensor<bf16, C, m![R, Parts]>,
    ) -> Self::Output {
        let weight: &HbmTensor<bf16, C, InputLayout> = self.weight.borrow();
        let bias: &HbmTensor<f32, C, InputBiasLayout> = self.bias.borrow();
        tile::affine::<Parts, Hidden, R, _, _>(device, input, weight, bias)
    }
}

/// A composition can pass owned rows through the same borrowed execution path.
impl<R: AxisName, C: M, T, B> Module<HbmTensor<bf16, C, m![R, Parts]>> for Folded<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, InputLayout>>,
    B: Borrow<HbmTensor<f32, C, InputBiasLayout>>,
{
    type Output = HbmTensor<f32, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        input: HbmTensor<bf16, C, m![R, Parts]>,
    ) -> Self::Output {
        self.forward(device, &input)
    }
}

/// Folded coefficients by output, then input part.
pub type InputLayout = m![Hidden, Parts];

/// One FP32 bias for each decoder hidden feature.
pub type InputBiasLayout = m![Hidden];

// The video model re-exports these axes so its rows have the same nominal types.
axes![Parts = 128, Hidden = 2048];

// # Attention projections

/// Three projections replicated on `C`, each retained in the memory selected by `X`.
pub type Projection<C = Chips, X = Dram> = Fused<
    C,
    <X as Memory>::Tensor<bf16, C, QkvWeightLayout>,
    <X as Memory>::Tensor<f32, C, QkvBiasLayout>,
>;

/// Biased projections whose output rows come out head-major, each head's features in order.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Fused<C: M, T, B> {
    pub projection: attention::Projection<linear::Linear<T, B>>,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, B> fmt::Debug for Fused<C, T, B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Fused").finish_non_exhaustive()
    }
}

impl<C: M, T, B> Module<&Normalized<C>> for Fused<C, T, B>
where
    T: Borrow<HbmTensor<bf16, C, QkvWeightLayout>>,
    B: Borrow<HbmTensor<f32, C, QkvBiasLayout>>,
{
    type Output = (Major<C>, Major<C>, Major<C>);

    fn forward(&self, device: &mut Device, input: &Normalized<C>) -> Self::Output {
        let project = |device: &mut Device, part: &linear::Linear<T, B>| -> Major<C> {
            let (weight, bias) = (part.weight.borrow(), part.bias.borrow());
            tile::heads::<Hidden, AttentionWidth, Rows, _, _>(device, input, weight, bias)
        };
        let attention::Projection {
            q_proj,
            k_proj,
            v_proj,
        } = &self.projection;
        let query = project(&mut *device, q_proj);
        let key = project(&mut *device, k_proj);
        (query, key, project(device, v_proj))
    }
}

/// Softmax attention over the visible tokens, each row's query and key turned by its rotation.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Attend;

impl<C: M> Module<(&Major<C>, &Major<C>, &Major<C>, (&Rotation<C>, &Visible<C>))> for Attend {
    type Output = Major<C>;

    fn forward(
        &self,
        device: &mut Device,
        (query, key, value, (rotation, visible)): (
            &Major<C>,
            &Major<C>,
            &Major<C>,
            (&Rotation<C>, &Visible<C>),
        ),
    ) -> Self::Output {
        let query = mul(device, (query, rotation.halves()));
        let key = mul(device, (key, rotation.halves()));
        let heads = [&query, &key, value];
        span::major::<HeadWidth, _, _, { HeadWidth::SIZE }>(device, SCALE, heads, visible)
    }
}

pub type QkvWeightLayout = m![AttentionWidth, Hidden];
pub type QkvBiasLayout = m![AttentionWidth];

// # Checkpoint conversions

/// BF16 `[Out, In]` weights and a BF16-rounded FP32 `[Out]` bias.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Dense<In: AxisName, Out: AxisName, C: M + 'static, X: Memory = Dram> {
    pub weight: X::Tensor<bf16, C, m![Out, In]>,
    pub bias: Bf16Rounded<C, m![Out], X>,
    pub shape: PhantomData<fn() -> (In, Out, C)>,
}

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> fmt::Debug for Dense<In, Out, C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Dense").finish_non_exhaustive()
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M + 'static, X: Memory>
    Module<&HbmTensor<bf16, C, m![R, In]>> for Dense<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    X::Tensor<f32, C, m![Out]>: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    type Output = HbmTensor<bf16, C, m![R, Out]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, C, m![R, In]>) -> Self::Output {
        let bias: &HbmTensor<f32, C, m![Out]> = self.bias.borrow();
        tile::affine::<In, Out, R, _, _>(device, input, self.weight.borrow(), bias)
    }
}

/// Head-major rows.
impl<C: M + 'static, X: Memory> Module<&Major<C>> for Dense<AttentionWidth, Hidden, C, X>
where
    X::Tensor<bf16, C, m![Hidden, AttentionWidth]>:
        Borrow<HbmTensor<bf16, C, m![Hidden, AttentionWidth]>>,
    X::Tensor<f32, C, m![Hidden]>: Borrow<HbmTensor<f32, C, m![Hidden]>>,
{
    type Output = Normalized<C>;

    fn forward(&self, device: &mut Device, input: &Major<C>) -> Self::Output {
        let bias: &HbmTensor<f32, C, m![Hidden]> = self.bias.borrow();
        tile::join::<AttentionWidth, Hidden, Rows, _, _>(device, input, self.weight.borrow(), bias)
    }
}

/// The same converted affine parameters, whose sums come out unrounded.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Readout<In: AxisName, Out: AxisName, C: M + 'static, X: Memory = Dram>(
    pub Dense<In, Out, C, X>,
);

impl<In: AxisName, Out: AxisName, C: M + 'static, X: Memory> fmt::Debug for Readout<In, Out, C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Readout").finish_non_exhaustive()
    }
}

impl<In: AxisName, Out: AxisName, R: AxisName, C: M + 'static, X: Memory>
    Module<&HbmTensor<bf16, C, m![R, In]>> for Readout<In, Out, C, X>
where
    X::Tensor<bf16, C, m![Out, In]>: Borrow<HbmTensor<bf16, C, m![Out, In]>>,
    X::Tensor<f32, C, m![Out]>: Borrow<HbmTensor<f32, C, m![Out]>>,
{
    type Output = HbmTensor<f32, C, m![R, Out]>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<bf16, C, m![R, In]>) -> Self::Output {
        let bias: &HbmTensor<f32, C, m![Out]> = self.0.bias.borrow();
        tile::affine::<In, Out, R, _, _>(device, input, self.0.weight.borrow(), bias)
    }
}

/// Learned per-feature scale, stored as the shared FP32 residual add's single-row gate.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Scale<C: M + 'static, X: Memory = Dram> {
    pub weight: Bf16Rounded<C, m![Hidden], X, Gate>,
}

impl<C: M + 'static, X: Memory> fmt::Debug for Scale<C, X> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Scale").finish_non_exhaustive()
    }
}

impl<C: M + 'static, X: Memory> Module<(&Residual<C>, &Normalized<C>)> for Scale<C, X>
where
    X::Tensor<f32, C, Gate>: Borrow<HbmTensor<f32, C, Gate>>,
{
    type Output = Residual<C>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch): (&Residual<C>, &Normalized<C>),
    ) -> Self::Output {
        elementwise::Add.forward(device, (input, branch, self.weight.borrow()))
    }
}

/// The final LayerNorm, with source BF16 rounding and a replicated generated epsilon.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct OutputNorm<C: M, T, E> {
    pub norm: LayerNorm<T, E, EPSILON>,
    pub shape: PhantomData<fn() -> C>,
}

impl<C: M, T, E> fmt::Debug for OutputNorm<C, T, E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("OutputNorm").finish_non_exhaustive()
    }
}

impl<C: M, T, E> Module<&Residual<C>> for OutputNorm<C, T, E>
where
    T: Borrow<HbmTensor<bf16, C, m![Hidden]>>,
    E: Borrow<HbmTensor<f32, C, m![1]>>,
{
    type Output = Normalized<C>;

    fn forward(&self, device: &mut Device, input: &Residual<C>) -> Self::Output {
        let weight: &HbmTensor<bf16, C, m![Hidden]> = self.norm.weight.borrow();
        let bias: &HbmTensor<bf16, C, m![Hidden]> = self.norm.bias.borrow();
        let epsilon: &HbmTensor<f32, C, m![1]> = self.norm.epsilon.borrow();
        let norm: LayerNorm<_, _, EPSILON> = LayerNorm::new(weight, bias, epsilon);
        norm.forward(device, input)
    }
}

/// A feature scale represented as one row for the public gated residual add.
pub type Gate = m![Single, Hidden];

/// A tensor whose FP32 storage holds BF16-rounded values, held in memory `X`.
/// `S` is the logical element mapping, and `E` is the element mapping on each chip of `C`.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Bf16Rounded<C: M + 'static, S: M + 'static, X: Memory = Dram, E: M + 'static = S>(
    pub X::Tensor<f32, C, E>,
    PhantomData<fn() -> (C, S, E)>,
);

impl<C: M + 'static, S: M + 'static, X: Memory, E: M + 'static> Bf16Rounded<C, S, X, E> {
    /// Holds `tensor`, whose values are already rounded to BF16.
    pub const fn new(tensor: X::Tensor<f32, C, E>) -> Self {
        Self(tensor, PhantomData)
    }
}

impl<C: M + 'static, S: M + 'static, X: Memory, E: M + 'static> fmt::Debug
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("Bf16Rounded").field(&self.0).finish()
    }
}

impl<C: M + 'static, S: M + 'static, E: M + 'static, X: Memory> Borrow<HbmTensor<f32, C, E>>
    for Bf16Rounded<C, S, X, E>
where
    X::Tensor<f32, C, E>: Borrow<HbmTensor<f32, C, E>>,
{
    fn borrow(&self) -> &HbmTensor<f32, C, E> {
        self.0.borrow()
    }
}

// # Learned rows

/// `N` learned rows written over rows `AT..AT + N` of a stream, after its `AT` tokens: the rows of
/// its checkpoint tensor, then zero rows, held as `T`, the HBM tensor or a borrow of it.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Registers<
    W: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M = m![1],
    T = HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>,
    const SHAPE: RegisterShape = { RegisterShape::Flattened },
> {
    pub rows: T,
    pub shape: PhantomData<fn() -> (W, Chips)>,
}

impl<
    W: AxisName,
    R: AxisName,
    const AT: usize,
    const N: usize,
    Chips: M,
    T,
    const SHAPE: RegisterShape,
> Module<HbmTensor<f32, Chips, m![R, W]>> for Registers<W, AT, N, Chips, T, SHAPE>
where
    T: Borrow<HbmTensor<f32, Chips, m![{ Symbol<Run<N>> }, W]>>,
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        stream: HbmTensor<f32, Chips, m![R, W]>,
    ) -> Self::Output {
        scatter(device, (stream, self.rows.borrow(), At::<AT>))
    }
}

// # Rotary tables and visibility

/// Rotation and visible keys of the 2,048-row tile, separately owned from decoder weights.
/// The first 1,792 rows are latent tokens; four registers and the zero class row follow them.
/// Every layer reads these same tables. They hold no latent statistics or mutable scratch.
#[derive(DeviceSend)]
pub struct Context<C: M = Chips> {
    pub rotation: Rotation<C>,
    pub visible: Visible<C>,
}

impl<C: M> fmt::Debug for Context<C> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Context")
            .field("rotation", &self.rotation)
            .field("visible", &self.visible)
            .finish()
    }
}

/// Each layer borrows the tile's rotation and visibility for full attention.
pub type LayerContext<'a, C = Chips> =
    attention::Context<(), (), (&'a Rotation<C>, &'a Visible<C>)>;

impl<C: M> Context<C> {
    /// Borrow the existing tile tables without transferring or duplicating them.
    pub fn layer(&self) -> LayerContext<'_, C> {
        LayerContext {
            positions: (),
            write: (),
            read: (&self.rotation, &self.visible),
        }
    }
}
