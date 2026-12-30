//! Gemma 4's dense text function: a scaled token embedding, sliding and full attention layers
//! interleaved in checkpoint order, and a softcapped tied vocabulary head.
//!
//! - Its two attention kinds are a [`decoder::Config`] each, [`sliding::CONFIG`] and [`full::CONFIG`]; both
//!   and every default are the served checkpoint's.

use crate::Module;
use crate::functional::activation::NewGelu;
use crate::functional::activation::Tanh;
use crate::functional::activation::elementwise::add;
use crate::functional::activation::elementwise::multiply;
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::attention::table::History;
use crate::functional::embedding;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::{Affine, fp8::ChannelScaled};
use crate::functional::normalization::{RmsNorm, UnitRmsNorm};
use crate::functional::rotary::Rotary;
use crate::models::decoder;
use crate::modules::attention;
use crate::modules::{language, transformer};
use crate::tensor::cache::Blocks;
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{
    Activations, GroupScales, Quantization, ScalePoint, Scaled, TensorScale,
};
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

pub mod windowed;

/// Scaled embedding, `S` sliding and `F` full attention layers, final norm and softcapped
/// vocabulary logits, its attention projections FP8 and its feed-forward ones NVFP4.
pub type Model<const S: usize = SLIDING, const F: usize = FULL> = Gemma4ForCausalLM<
    Embedding<Vocabulary, Hidden>,
    Qkv<sliding::QueryWidth, sliding::KvWidth, sliding::Heads, sliding::Head>,
    Rotary<sliding::Head, sliding::Head>,
    decoder::Attend<sliding::Heads, sliding::Groups, sliding::Head, UNSCALED>,
    ChannelScaled<sliding::QueryWidth, Hidden>,
    Qkv<full::QueryWidth, full::KvWidth, full::Heads, full::Head>,
    Rotary<full::Head, full::Rotated>,
    decoder::Attend<full::Heads, full::Groups, full::Head, UNSCALED>,
    ChannelScaled<full::QueryWidth, Hidden>,
    Scatter,
    (),
    decoder::FeedForward<Nvfp4<Hidden, Intermediate>, NewGelu, Nvfp4<Intermediate, Hidden>>,
    RmsNorm<Hidden>,
    add::Add,
    Scale,
    Head<Vocabulary, Hidden>,
    S,
    F,
>;

/// Scaled embedding and interleaved decoder layers followed by final RMS normalization.
pub type Body<const S: usize = SLIDING, const F: usize = FULL> = Model<S, F>::Body;

/// Source: vLLM `vllm/model_executor/models/gemma4.py`.
/// The dense decoder: sliding and full attention layers, each normalized before and after both
/// branches and scaled by its `layer_scalar`; per-layer inputs, shared KV and experts are absent.
pub type Gemma4ForCausalLM<
    Embedding,
    SlidingQkv,
    SlidingPosition,
    SlidingAttend,
    SlidingProject,
    FullQkv,
    FullPosition,
    FullAttend,
    FullProject,
    Write,
    Read,
    Mlp,
    Norm,
    Add,
    Scale,
    Head,
    const SLIDING_LAYERS: usize,
    const FULL_LAYERS: usize,
> = language::Decoder<
    Embedding,
    Layers<
        [ScaledLayer<
            transformer::SandwichNorm<
                attention::Cached<
                    SlidingQkv,
                    SlidingPosition,
                    Write,
                    Read,
                    SlidingAttend,
                    SlidingProject,
                >,
                Mlp,
                Norm,
                Add,
            >,
            Scale,
        >; SLIDING_LAYERS],
        [ScaledLayer<
            transformer::SandwichNorm<
                attention::Cached<FullQkv, FullPosition, Write, Read, FullAttend, FullProject>,
                Mlp,
                Norm,
                Add,
            >,
            Scale,
        >; FULL_LAYERS],
    >,
    Norm,
    Head,
>;

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ScaledEmbedding<Table, Scale> {
    pub table: Table,
    pub scale: Scale,
}

impl<Args, Embedded, O, Table, Scale> Module<Args> for ScaledEmbedding<Table, Scale>
where
    Table: Module<Args, Output = Embedded>,
    Scale: for<'e> Module<&'e Embedded, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let embedded = self.table.forward(&mut *device, args);
        self.scale.forward(device, &embedded)
    }
}

/// Token lookup scaled by the factor its configuration fixes.
pub type Embedding<Vocabulary, Hidden> =
    ScaledEmbedding<embedding::Embedding<Vocabulary, Hidden>, Scale>;

/// An attention's query, key and value projections into heads: queries and keys
/// normalized by learned gains, values by unit gain.
pub type Qkv<QueryWidth, KvWidth, Heads, Head> = attention::Projection<
    decoder::NormalizedHeads<ChannelScaled<Hidden, QueryWidth>, Queries, Head, RmsNorm<Head>>,
    decoder::NormalizedHeads<ChannelScaled<Hidden, KvWidth>, Heads, Head, RmsNorm<Head>>,
    decoder::NormalizedHeads<ChannelScaled<Hidden, KvWidth>, Heads, Head, UnitRmsNorm<Head>>,
>;

#[derive(DeviceSend)]
pub struct SoftcappedHead<Projection, Scale> {
    pub projection: Projection,
    pub reciprocal: Scale,
    pub cap: Scale,
}

impl<Args, Logits, Scaled, Capped, O, Projection, Scale> Module<Args>
    for SoftcappedHead<Projection, Scale>
where
    Projection: Module<Args, Output = Logits>,
    Scale: for<'l> Module<&'l Logits, Output = Scaled> + for<'c> Module<&'c Capped, Output = O>,
    Tanh: for<'x> Module<&'x Scaled, Output = Capped>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let logits = self.projection.forward(&mut *device, args);
        let scaled = self.reciprocal.forward(&mut *device, &logits);
        let capped = Tanh.forward(&mut *device, &scaled);
        self.cap.forward(device, &capped)
    }
}

/// Tied vocabulary projection whose logits `z` become `c * tanh(z / c)`.
pub type Head<Vocabulary, Hidden> =
    SoftcappedHead<Affine<HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>, ()>, Scale>;

/// Token id, semantic attention context and writable sliding/full layer-cache arrays.
pub type Context<'a, const ALIGNED: bool = true, const S: usize = SLIDING, const F: usize = FULL> = (
    Value,
    attention::Context<&'a Value, &'a Value, History<'a, ALIGNED>>,
    (
        &'a mut [Blocks<sliding::Heads, sliding::Head>; S],
        &'a mut [Blocks<full::Heads, full::Head>; F],
    ),
);

/// Sliding and full attention layer counts of the served checkpoint.
pub const SLIDING: usize = sliding::CONFIG.layers;
pub const FULL: usize = full::CONFIG.layers;

/// Every sixth layer attends over its full history, the ones before it over a sliding window.
pub const PERIOD: usize = 6;

pub type Hidden = geometry::Hidden<{ sliding::CONFIG.hidden }>;
pub type Intermediate = swiglu::Intermediate<{ sliding::CONFIG.intermediate }>;
pub type Vocabulary = geometry::Vocabulary<{ sliding::CONFIG.vocabulary }>;
pub type Queries = geometry::QueryHeads<{ sliding::CONFIG.query_heads() }>;

/// Sliding attention geometry: 256-wide heads and three cache windows.
pub mod sliding {
    use crate::functional::attention::geometry;
    use crate::models::decoder::Config;

    pub const CONFIG: Config = Config {
        hidden: 3840,
        intermediate: 15360,
        vocabulary: 262144,
        compiled_vocabulary: 262144,
        kv_heads: 8,
        head_dim: 256,
        groups: 2,
        rotated: 256,
        windows: 3,
        layers: 40,
        tempered: false,
    };

    pub type Head = geometry::Head<{ CONFIG.head_dim }>;
    pub type Heads = geometry::Heads<{ CONFIG.kv_heads }>;
    pub type Groups = geometry::QueryGroups<{ CONFIG.groups }>;
    pub type QueryWidth = geometry::QueryWidth<{ CONFIG.query_width() }>;
    pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;
}

/// Full attention geometry: 512-wide heads, 128 rotated coordinates and 512 cache windows.
pub mod full {
    use super::sliding;
    use crate::functional::attention::geometry;
    use crate::models::decoder::Config;

    pub const CONFIG: Config = Config {
        kv_heads: 1,
        head_dim: 512,
        groups: 16,
        rotated: 128,
        windows: 512,
        layers: 8,
        ..sliding::CONFIG
    };

    pub type Head = geometry::Head<{ CONFIG.head_dim }>;
    pub type Heads = geometry::Heads<{ CONFIG.kv_heads }>;
    pub type Groups = geometry::QueryGroups<{ CONFIG.groups }>;
    pub type QueryWidth = geometry::QueryWidth<{ CONFIG.query_width() }>;
    pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;
    pub type Rotated = geometry::Rotated<{ CONFIG.rotated }>;
}

/// The sliding and the full attention layers, each kind in checkpoint order: a full layer follows
/// each equal run of sliding ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layers<Sliding, Full> {
    pub sliding: Sliding,
    pub full: Full,
}

impl<Sliding, Full, const S: usize, const F: usize> Layers<[Sliding; S], [Full; F]> {
    /// Where the checkpoint holds the layers of each kind.
    pub const POSITIONS: ([usize; S], [usize; F]) = {
        assert!(S.is_multiple_of(F));
        let run = S / F;
        let (mut sliding, mut full) = ([0; S], [0; F]);
        let mut at = 0;
        while at < S {
            sliding[at] = at + at / run;
            at += 1;
        }
        let mut at = 0;
        while at < F {
            full[at] = at * (run + 1) + run;
            at += 1;
        }
        (sliding, full)
    };
}

/// The env and the state hold one part for the sliding layers and one for the full.
impl<
    X,
    Sliding,
    Full,
    SlidingEnv: Copy,
    FullEnv: Copy,
    SlidingState,
    FullState,
    const S: usize,
    const F: usize,
>
    Module<(
        X,
        (SlidingEnv, FullEnv),
        &mut ([SlidingState; S], [FullState; F]),
    )> for Layers<[Sliding; S], [Full; F]>
where
    Sliding: for<'l> Module<(X, SlidingEnv, &'l mut SlidingState), Output = X>,
    Full: for<'l> Module<(X, FullEnv, &'l mut FullState), Output = X>,
{
    type Output = X;

    fn forward(
        &self,
        device: &mut Device,
        (mut hidden, (sliding_env, full_env), (sliding, full)): (
            X,
            (SlidingEnv, FullEnv),
            &mut ([SlidingState; S], [FullState; F]),
        ),
    ) -> X {
        const { assert!(S.is_multiple_of(F)) };
        let run = const { S / F };
        for period in 0..F {
            #[unroll]
            for offset in 0..run {
                let layer = period * run + offset;
                hidden = self.sliding[layer]
                    .forward(&mut *device, (hidden, sliding_env, &mut sliding[layer]));
            }
            hidden = self.full[period].forward(&mut *device, (hidden, full_env, &mut full[period]));
        }
        hidden
    }
}

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ScaledLayer<Layer, Scale> {
    pub layer: Layer,
    pub scale: Scale,
}

impl<Args, Hidden, O, Layer, Scale> Module<Args> for ScaledLayer<Layer, Scale>
where
    Layer: Module<Args, Output = Hidden>,
    Scale: for<'h> Module<&'h Hidden, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let hidden = self.layer.forward(&mut *device, args);
        self.scale.forward(device, &hidden)
    }
}

/// An NVFP4 projection, as the served checkpoint stores its feed-forward.
type Nvfp4<In, Out> = Affine<
    Scaled<
        HbmTensor<f4e2m1, Chip, m![Out, In]>,
        HbmTensor<f8e4m3, Chip, GroupScales<In, Out>>,
        { Quantization::nvfp4(Activations::Bf16, ScalePoint::Early) },
        TensorScale,
    >,
    (),
>;

type Scale = multiply::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;

type Chip = m![1];

/// Normalized queries and keys make scores need no multiplier.
const UNSCALED: usize = 1.0_f32.to_bits() as usize;
