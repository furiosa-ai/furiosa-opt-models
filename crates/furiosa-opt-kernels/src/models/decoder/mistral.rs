//! Mistral's dense decoder of separate query, key and value projections, sized by type data;
//! every default is the served checkpoint, whose projections are independently scaled FP8.

use crate::models::decoder::{self, Attention, Envelope, ProjectedHeads, Query, Shape};
use crate::modules::attention;
use crate::modules::language;
use crate::modules::transformer::PreNorm;
use crate::ops::embedding::Embedding;
use crate::ops::index::scatter::Scatter;
use crate::ops::linear::fp8;
use crate::ops::pointwise::activation::Silu;
use crate::ops::pointwise::add::Add;
use crate::ops::swiglu;
use crate::ops::{attention::geometry, normalization::RmsNorm};
use crate::tensor::live::Single;
use furiosa_opt_std::prelude::*;

// --8<-- [start:composition]
/// Mistral's decoder: cache scalar `D`, axes `G`, `N` layers, norm `EPSILON` and score `SCALE` as
/// FP32 bits, query pass `Q` and call rows `R`.
pub type MistralForCausalLM<
    D = bf16,
    G = Dimensions,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
    Q = (),
    R = Single,
> = language::Decoder<
    Embedding<<G as Shape>::Vocabulary, <G as Shape>::Hidden>,
    [PreNorm<
        attention::Cached<
            Qkv<<G as Shape>::Hidden, <G as Shape>::Queries, <G as Shape>::First, D, R>,
            <Q as Query>::Position<decoder::Position<<G as Shape>::First, D>>,
            Scatter,
            (),
            decoder::Attend<<G as Shape>::First, SCALE>,
            Scaled<<<G as Shape>::First as Attention>::QueryWidth, <G as Shape>::Hidden>,
        >,
        decoder::FeedForward<
            Scaled<<G as Shape>::Hidden, <G as Shape>::Intermediate>,
            Silu,
            Scaled<<G as Shape>::Intermediate, <G as Shape>::Hidden>,
        >,
        Norm<<G as Shape>::Hidden, EPSILON>,
        Add,
    >; N],
    Norm<<G as Shape>::Hidden, EPSILON>,
    <R as Envelope>::Head<G>,
>;

/// Token embedding and decoder layers followed by final RMS normalization.
pub type Body<
    D = bf16,
    G = Dimensions,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
    Q = (),
    R = Single,
> = MistralForCausalLM<D, G, N, EPSILON, SCALE, Q, R>::Body;
// --8<-- [end:composition]

type Qkv<Hidden, Queries, A, D, R> = attention::Projection<
    ProjectedHeads<
        Scaled<Hidden, <A as Attention>::QueryWidth>,
        <R as Envelope>::Queries<
            Queries,
            <A as Attention>::Heads,
            <A as Attention>::Groups,
            <A as Attention>::Head,
        >,
    >,
    KvHeadsOf<Hidden, A, bf16>,
    KvHeadsOf<Hidden, A, D>,
>;

/// The key or value heads, of scalar `D`.
type KvHeadsOf<Hidden, A, D> = ProjectedHeads<
    Scaled<Hidden, <A as Attention>::KvWidth, D>,
    decoder::HeadView<<A as Attention>::Heads, <A as Attention>::Head>,
>;

/// A static per-tensor FP8 projection of `In` inputs to `Out` outputs of scalar `D`,
/// as the served checkpoint stores it.
type Scaled<In, Out, D = bf16> = fp8::TensorScaled<In, Out, D>;

type Norm<Hidden, const EPSILON: usize = NORM_EPSILON> = RmsNorm<Hidden, EPSILON>;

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

/// The served checkpoint's axes.
pub type Dimensions =
    decoder::Dimensions<Hidden, Intermediate, Vocabulary, Vocabulary, Queries, Group>;

/// The Mistral a launch serves over the paged cache: Llama's binding over a 32768-token vocabulary.
pub mod paged {
    use crate::models::decoder::{self, llama};
    use crate::ops::attention::geometry::QueryHeads;
    use furiosa_opt_std::prelude::*;

    axes![Vocabulary = 32768];

    /// The model's axes, Llama's but for the vocabulary.
    pub type Dimensions = decoder::Dimensions<
        llama::Hidden,
        llama::Intermediate,
        Vocabulary,
        Vocabulary,
        QueryHeads<32>,
        llama::Group,
    >;

    /// The causal model of `N` layers over `S`'s axes and projections `P`, whose tree is Llama's.
    pub type MistralForCausalLM<S, P, const N: usize> = llama::LlamaForCausalLM<S, P, N>;
}
