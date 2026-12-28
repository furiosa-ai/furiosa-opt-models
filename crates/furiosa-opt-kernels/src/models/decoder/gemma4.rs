//! Gemma 4's dense text function: a scaled token embedding, sliding and full attention layers
//! interleaved in checkpoint order, and a softcapped tied vocabulary head.
//!
//! - A size's [`Shape`] declares its axes, the sliding group first, and each projection form is a
//!   [`decoder::Form`]; every default is the served 12B checkpoint.

use crate::Module;
use crate::models::decoder::{self, Attention, Shape, form};
use crate::modules::attention;
use crate::modules::{language, transformer};
use crate::ops::functional::activation::NewGelu;
use crate::ops::functional::activation::Tanh;
use crate::ops::functional::activation::elementwise::add;
use crate::ops::functional::activation::elementwise::multiply;
use crate::ops::functional::attention::table::History;
use crate::ops::functional::embedding;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::normalization::{RmsNorm, UnitRmsNorm};
use crate::tensor::cache::Blocks;
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

pub mod large;

/// Scaled embedding, `S` sliding and `F` full attention layers, final norm and softcapped
/// vocabulary logits, at size `G` with attention projections in form `P` and feed-forward
/// projections in form `Q`.
pub type Model<
    G = Size<"12B">,
    P = AttentionForm,
    Q = FeedForwardForm,
    const S: usize = SLIDING,
    const F: usize = FULL,
> = Gemma4ForCausalLM<
    Embedding<<G as Shape>::Vocabulary, <G as Shape>::Hidden>,
    Qkv<<G as Shape>::Hidden, <G as Shape>::Queries, <G as Shape>::First, P>,
    decoder::Position<<G as Shape>::First>,
    decoder::Attend<<G as Shape>::First, UNSCALED>,
    decoder::Output<P, <G as Shape>::Hidden, <G as Shape>::First>,
    Qkv<<G as Shape>::Hidden, <G as Shape>::Queries, <G as Shape>::Second, P>,
    decoder::Position<<G as Shape>::Second>,
    decoder::Attend<<G as Shape>::Second, UNSCALED>,
    decoder::Output<P, <G as Shape>::Hidden, <G as Shape>::Second>,
    Scatter,
    (),
    decoder::FeedForward<Q, Q, <G as Shape>::Hidden, <G as Shape>::Intermediate, NewGelu>,
    RmsNorm<<G as Shape>::Hidden>,
    add::Add,
    Scale,
    Head<<G as Shape>::Vocabulary, <G as Shape>::Hidden>,
    S,
    F,
>;

/// Scaled embedding and interleaved decoder layers followed by final RMS normalization.
pub type Body<
    G = Size<"12B">,
    P = AttentionForm,
    Q = FeedForwardForm,
    const S: usize = SLIDING,
    const F: usize = FULL,
> = Model<G, P, Q, S, F>::Body;

#[derive(DeviceSend)]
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

type Scale = multiply::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;

type Chip = m![1];

/// Normalized queries and keys make scores need no multiplier.
const UNSCALED: usize = 1.0_f32.to_bits() as usize;

/// Group `A`'s query, key and value projections in form `P` into heads: queries and keys
/// normalized by learned gains, values by unit gain.
pub type Qkv<Hidden, Queries, A, P> = attention::Projection<
    decoder::NormalizedHeads<
        P,
        Hidden,
        <A as Attention>::QueryWidth,
        Queries,
        <A as Attention>::Head,
        RmsNorm<<A as Attention>::Head>,
    >,
    decoder::NormalizedHeads<
        P,
        Hidden,
        <A as Attention>::KvWidth,
        <A as Attention>::Heads,
        <A as Attention>::Head,
        RmsNorm<<A as Attention>::Head>,
    >,
    decoder::NormalizedHeads<
        P,
        Hidden,
        <A as Attention>::KvWidth,
        <A as Attention>::Heads,
        <A as Attention>::Head,
        UnitRmsNorm<<A as Attention>::Head>,
    >,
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
pub type Context<
    'a,
    const ALIGNED: bool = true,
    G = Size<"12B">,
    const S: usize = SLIDING,
    const F: usize = FULL,
> = (
    Value,
    attention::Context<&'a Value, &'a Value, History<'a, ALIGNED>>,
    (
        &'a mut [Blocks<
            <<G as Shape>::First as Attention>::Heads,
            <<G as Shape>::First as Attention>::Head,
            bf16,
            Chip,
        >; S],
        &'a mut [Blocks<
            <<G as Shape>::Second as Attention>::Heads,
            <<G as Shape>::Second as Attention>::Head,
            bf16,
            Chip,
        >; F],
    ),
);

/// Sliding and full attention layer counts of the served checkpoint.
pub const SLIDING: usize = 40;
pub const FULL: usize = 8;

/// Every sixth layer attends over its full history, the ones before it over a sliding window.
pub const PERIOD: usize = 6;

axes![
    Hidden = 3840,
    Intermediate = 15360,
    Vocabulary = 262144,
    Queries = 16
];

/// A published Gemma 4 checkpoint size, by its hub spelling.
pub struct Size<const N: &'static str>;

impl Shape for Size<"12B"> {
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type Compiled = Vocabulary;
    type Queries = Queries;
    type First = sliding::Group;
    type Second = full::Group;
}

/// FP8 per-channel attention projections, as the served checkpoint stores them.
pub type AttentionForm = form::ChannelScaled;

/// NVFP4 feed-forward projections, as the served checkpoint stores them.
pub type FeedForwardForm = form::Nvfp4;

/// The served checkpoint's projection forms by role.
pub type Quantized = decoder::Projections<
    AttentionForm,
    AttentionForm,
    AttentionForm,
    AttentionForm,
    FeedForwardForm,
>;

/// Sliding attention geometry: 256-wide heads and three cache windows.
pub mod sliding {
    use crate::models::decoder;
    use furiosa_opt_std::prelude::*;

    axes![
        Head = 256,
        Heads = 8,
        Groups = 2,
        QueryWidth = 4096,
        KvWidth = 2048,
        Windows = 3
    ];

    pub type Group = decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Head, Windows>;
}

/// Full attention geometry: 512-wide heads, 128 rotated coordinates and 512 cache windows.
pub mod full {
    use crate::models::decoder;
    use furiosa_opt_std::prelude::*;

    axes![
        Head = 512,
        Heads = 1,
        Groups = 16,
        QueryWidth = 8192,
        KvWidth = 512,
        Rotated = 128,
        Windows = 512
    ];

    pub type Group = decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>;
}

/// The sliding and the full attention layers, each kind in checkpoint order: a full layer follows
/// each equal run of sliding ones.
#[derive(DeviceSend)]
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

#[derive(DeviceSend)]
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
> = language::CausalLm<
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
