//! Mistral NeMo's dense decoder of separate query, key and value projections, sized by type data;
//! every default is the served checkpoint, whose projections are independently scaled FP8.

pub mod nemo;
use crate::models::decoder::attention::{Qwen2ForCausalLM, Qwen2Layer};
use crate::models::decoder::{self, Attention, Envelope, Forms, Query, Shape, form};
use crate::modules::{attention, language};
use crate::ops::attention::gqa::Read;
use crate::ops::embedding::Embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::index::table::Offset;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::pointwise::multiply::{QueryScale, Temperature};
use crate::ops::rotary::PairFrequencies;
use crate::ops::rotary::Rotation;
use crate::ops::swiglu;
use crate::ops::{attention::geometry, normalization::RmsNorm};
use crate::tensor::cache::Blocks;
use crate::tensor::{
    axis::Single,
    parallel::{Parallel, Parallelism as Placement},
};
use furiosa_opt_std::prelude::*;
use std::{io, marker::PhantomData};

// --8<-- [start:composition]
/// Mistral's decoder: cache scalar `D`, placement `P`, geometry `G`, projection forms `F`, `N`
/// layers, norm `EPSILON` and score `SCALE` as FP32 bits, query pass `Q` and call rows `R`.
pub type Model<
    D = bf16,
    P = Parallel<1>,
    G = Sizes,
    F = Quantized,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
    Q = (),
    R = Single,
> = Qwen2ForCausalLM<
    Embedding<<G as Shape>::Vocabulary, <G as Shape>::Hidden, <P as Placement>::Chip>,
    Qkv<<G as Shape>::Hidden, <G as Shape>::Queries, <G as Shape>::First, F, D, P, R>,
    <Q as Query>::Position<decoder::Position<<G as Shape>::First, D, <P as Placement>::Chip>>,
    Scatter,
    (),
    decoder::Attend<<G as Shape>::First, SCALE, P>,
    decoder::Output<F, <G as Shape>::Hidden, <G as Shape>::First, P>,
    decoder::FeedForward<F, <G as Shape>::Hidden, <G as Shape>::Intermediate, Silu, P>,
    Norm<<G as Shape>::Hidden, P, EPSILON>,
    Add,
    <R as Envelope>::Head<G, P>,
    N,
>;

/// Token embedding and decoder layers followed by final RMS normalization.
pub type Body<
    D = bf16,
    P = Parallel<1>,
    G = Sizes,
    F = Quantized,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
    Q = (),
    R = Single,
> = Model<D, P, G, F, N, EPSILON, SCALE, Q, R>::Body;
// --8<-- [end:composition]

type Qkv<Hidden, Queries, A, F, D, P, R> = attention::Projection<
    decoder::Heads<
        <F as Forms>::Query,
        Hidden,
        <A as Attention>::QueryWidth,
        <R as Envelope>::Queries<
            <P as Placement>::Local<Queries>,
            <P as Placement>::Local<<A as Attention>::Heads>,
            <A as Attention>::Groups,
            <A as Attention>::Head,
        >,
        bf16,
        P,
    >,
    decoder::Heads<
        <F as Forms>::Key,
        Hidden,
        <A as Attention>::KvWidth,
        decoder::HeadView<<P as Placement>::Local<<A as Attention>::Heads>, <A as Attention>::Head>,
        bf16,
        P,
    >,
    decoder::Heads<
        <F as Forms>::Value,
        Hidden,
        <A as Attention>::KvWidth,
        decoder::HeadView<<P as Placement>::Local<<A as Attention>::Heads>, <A as Attention>::Head>,
        D,
        P,
    >,
>;

type Norm<Hidden, P = Parallel<1>, const EPSILON: usize = NORM_EPSILON> =
    RmsNorm<Hidden, EPSILON, <P as Placement>::Chip>;

/// Token embedding byte offset, then mutable paged cache and per-layer attention contexts.
pub type Context<'a, D = bf16, const N: usize = LAYERS, P = Parallel<1>> = (
    Offset<<P as Placement>::Chip>,
    (
        &'a mut [Blocks<<P as Placement>::Local<Heads>, Head, D, <P as Placement>::Chip>; N],
        [attention::Context<
            Rotation<Head, <P as Placement>::Chip>,
            HbmTensor<i32, <P as Placement>::Chip, m![1]>,
            Read<Windows, <P as Placement>::Chip>,
        >; N],
    ),
);

// --8<-- [start:entry]
/// Device-call bound for a decoder producing one BF16 row on the selected placement.
pub trait Decoder<D, P: Placement = Parallel<1>, const N: usize = LAYERS, V: AxisName = Vocabulary> =
    for<'a, 'b> crate::Module<
            &'a mut Context<'b, D, N, P>,
            Output = HbmTensor<bf16, P::Chip, m![V]>,
        >;

// --8<-- [end:entry]

// Literal entries collapse when the SDK accepts a const chip count.
pub mod stages {
    use super::*;

    pub mod first {
        use super::super::*;
        use super::Layer;

        pub type Model<D = bf16> = language::Backbone<
            Embedding<Vocabulary, Hidden>,
            crate::modules::generic::Layers<[Layer<D>; LAYERS]>,
        >;

        pub type Context<'a, D = bf16> = super::super::Context<'a, D, LAYERS>;

        pub const LAYERS: usize = super::super::LAYERS / 2;
    }

    pub mod last {
        use super::super::*;
        use super::Layer;
        use super::first;

        pub type Model<D = bf16> = language::Readout<
            language::Normalized<crate::modules::generic::Layers<[Layer<D>; LAYERS]>, Norm<Hidden>>,
            decoder::Logits<Hidden, Vocabulary>,
        >;

        pub type Context<'a, 'b, D = bf16> = (
            HbmTensor<bf16, m![1], m![Hidden]>,
            &'a mut (
                &'b mut [Blocks<Heads, Head, D, m![1]>; LAYERS],
                [attention::Context<Rotation<Head>, HbmTensor<i32, m![1], m![1]>, Read<Windows>>;
                    LAYERS],
            ),
        );

        pub const LAYERS: usize = super::super::LAYERS - first::LAYERS;
    }

    /// A stage holds part of `Model`'s layers, so it names the single-chip layer itself.
    type Layer<D> = Qwen2Layer<
        Qkv<Hidden, Queries, Group, Quantized, D, Parallel<1>, Single>,
        decoder::Position<Group, D>,
        Scatter,
        (),
        decoder::Attend<Group, SCORE_SCALE>,
        decoder::Output<Quantized, Hidden, Group>,
        decoder::FeedForward<Quantized, Hidden, Intermediate, Silu>,
        Norm<Hidden>,
        Add,
    >;
}

/// Decoder layer count in checkpoint order.
pub const LAYERS: usize = 40;

/// FP32 bits of the served checkpoint's norm epsilon.
pub const NORM_EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// FP32 bits of the score multiplier of 128-wide heads.
pub const SCORE_SCALE: usize = geometry::scale(Head::SIZE);

/// Hidden feature width.
pub type Hidden = geometry::Hidden<5120>;

/// SwiGLU intermediate width per gate and up projection.
pub type Intermediate = swiglu::Intermediate<14336>;

/// Combined query projection width before head reshaping.
pub type QueryWidth = geometry::QueryWidth<4096>;

// The combined key or value projection width before head reshaping, the scalar coordinates in
// one attention head, and the key/value head count before tensor-parallel splitting.
axes![KvWidth = 1024, Head = 128, KvHeads = 8];

/// Key/value head count before tensor-parallel splitting.
pub type Heads = KvHeads;

/// Query heads sharing each key/value head.
pub type Groups = geometry::QueryGroups<4>;

axes![Queries = 32, Vocabulary = 131072, Windows = 32];

/// The served checkpoint's attention group.
pub type Group = decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Head, Windows>;

/// The served checkpoint's geometry.
pub type Sizes = decoder::Geometry<Hidden, Intermediate, Vocabulary, Queries, Group>;

/// Static per-tensor FP8 projections, as the served checkpoint stores them.
pub type Quantized = decoder::Projections<form::TensorScaled>;
