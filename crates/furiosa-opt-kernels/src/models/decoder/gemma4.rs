//! Gemma 4's dense text function: a scaled token embedding, sliding and full attention layers
//! interleaved in checkpoint order, and a softcapped tied vocabulary head.
//!
//! - A size is a [`decoder::Geometry`] of the model axes with the sliding group first, and each
//!   projection form is a [`decoder::Form`]; every default is the served 12B checkpoint, whose
//!   axes this module declares.

use crate::Module;
use crate::models::decoder::{self, Attention, Shape, form};
use crate::modules::attention;
use crate::modules::generic::Branch;
use crate::modules::{language, multimodal, transformer};
use crate::ops::attention::gqa::Cache;
use crate::ops::embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::index::table::History;
use crate::ops::linear::Affine;
use crate::ops::normalization::{RmsNorm, UnitRmsNorm};
use crate::ops::pointwise::activation::NewGelu;
use crate::ops::pointwise::activation::Tanh;
use crate::ops::pointwise::add;
use crate::ops::pointwise::multiply;
use crate::tensor::cache::Blocks;
use crate::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData, num::NonZeroUsize};

/// Scaled embedding, `S` sliding and `F` full attention layers in order `O`, final norm and
/// softcapped vocabulary logits, at geometry `G` with attention projections in form `P` and
/// feed-forward projections in form `Q`.
pub type Model<
    G = Sizes,
    P = AttentionForm,
    Q = FeedForwardForm,
    const S: usize = SLIDING,
    const F: usize = FULL,
    const O: &'static [Branch] = ORDER,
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
    O,
>;

/// Scaled embedding and interleaved decoder layers followed by final RMS normalization.
pub type Body<
    G = Sizes,
    P = AttentionForm,
    Q = FeedForwardForm,
    const S: usize = SLIDING,
    const F: usize = FULL,
    const O: &'static [Branch] = ORDER,
> = Model<G, P, Q, S, F, O>::Body;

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
    G = Sizes,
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

/// Every sixth layer of the served checkpoint attends over its full history.
pub const ORDER: &[Branch] = &Branch::periodic::<{ SLIDING + FULL }>(6);

/// The layer types a checkpoint names its sliding and full attention layers by.
const LAYER_TYPES: [&str; 2] = ["sliding_attention", "full_attention"];

axes![
    Hidden = 3840,
    Intermediate = 15360,
    Vocabulary = 262144,
    Queries = 16
];

/// The served checkpoint's geometry.
pub type Sizes =
    decoder::Geometry<Hidden, Intermediate, Vocabulary, Queries, sliding::Group, full::Group>;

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
    const ORDER: &'static [Branch],
> = language::Hybrid<
    Embedding,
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
    Norm,
    Head,
    ORDER,
>;
