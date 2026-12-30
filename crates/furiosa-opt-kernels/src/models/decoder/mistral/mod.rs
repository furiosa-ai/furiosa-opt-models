//! Mistral's dense decoder of separate query, key and value projections, sized by its [`CONFIG`];
//! every default is the served checkpoint, whose projections are independently scaled FP8.

use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::{Silu, swiglu};
use crate::functional::attention::geometry;
use crate::functional::embedding::Embedding;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::normalization::RmsNorm;
use crate::functional::rotary::Rotary;
use crate::models::decoder;
use crate::models::decoder::{Config, ProjectedHeads};
use crate::modules::linear::scaled::TensorScaled;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use furiosa_opt_std::prelude::*;

pub mod ministral;
pub mod nemo;
mod schedule;

// --8<-- [start:composition]
/// Mistral's decoder: cache scalar `D`, `N` layers, norm `EPSILON` and score `SCALE` as FP32 bits.
pub type MistralForCausalLM<
    D = bf16,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
> = language::Decoder<
    Embedding<Vocabulary, Hidden>,
    [PreNorm<
        attention::Cached<
            Qkv<D>,
            Rotary<Head, Head, D>,
            Scatter,
            (),
            decoder::Attend<Heads, Groups, Head, SCALE>,
            Scaled<QueryWidth, Hidden>,
        >,
        decoder::FeedForward<Scaled<Hidden, Intermediate>, Silu, Scaled<Intermediate, Hidden>>,
        Norm<Hidden, EPSILON>,
        Add,
    >; N],
    Norm<Hidden, EPSILON>,
    decoder::Logits<Hidden, Vocabulary>,
>;

/// Token embedding and decoder layers followed by final RMS normalization.
pub type Body<
    D = bf16,
    const N: usize = LAYERS,
    const EPSILON: usize = NORM_EPSILON,
    const SCALE: usize = SCORE_SCALE,
> = MistralForCausalLM<D, N, EPSILON, SCALE>::Body;
// --8<-- [end:composition]

type Qkv<D> = attention::Projection<
    ProjectedHeads<Scaled<Hidden, QueryWidth>, m![Queries, Head]>,
    KvHeadsOf<bf16>,
    KvHeadsOf<D>,
>;

/// The key or value heads, of scalar `D`.
type KvHeadsOf<D> = ProjectedHeads<Scaled<Hidden, KvWidth, D>, decoder::HeadView<Heads, Head>>;

/// A static per-tensor FP8 projection of `In` inputs to `Out` outputs of scalar `D`,
/// as the served checkpoint stores it.
type Scaled<In, Out, D = bf16> = TensorScaled<In, Out, D>;

type Norm<Hidden, const EPSILON: usize = NORM_EPSILON> = RmsNorm<Hidden, EPSILON>;

/// The served checkpoint's dimensions.
pub const CONFIG: Config = Config {
    hidden: 5120,
    intermediate: 14336,
    vocabulary: 131072,
    compiled_vocabulary: 131072,
    kv_heads: 8,
    head_dim: 128,
    groups: 4,
    rotated: 128,
    windows: 32,
    layers: 40,
    tempered: false,
};

/// Decoder layer count in checkpoint order.
pub const LAYERS: usize = CONFIG.layers;

/// FP32 bits of the served checkpoint's norm epsilon.
pub const NORM_EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// FP32 bits of the score multiplier of 128-wide heads.
pub const SCORE_SCALE: usize = geometry::scale(CONFIG.head_dim);

/// Hidden feature width.
pub type Hidden = geometry::Hidden<{ CONFIG.hidden }>;

/// SwiGLU intermediate width per gate and up projection.
pub type Intermediate = swiglu::Intermediate<{ CONFIG.intermediate }>;

/// Combined query projection width before head reshaping.
pub type QueryWidth = geometry::QueryWidth<{ CONFIG.query_width() }>;

/// Combined key or value projection width before head reshaping.
pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;

/// Scalar coordinates in one attention head.
pub type Head = geometry::Head<{ CONFIG.head_dim }>;

/// Key/value head count.
pub type Heads = geometry::Heads<{ CONFIG.kv_heads }>;

/// Query heads sharing each key/value head.
pub type Groups = geometry::QueryGroups<{ CONFIG.groups }>;

/// Query head count.
pub type Queries = geometry::QueryHeads<{ CONFIG.query_heads() }>;

pub type Vocabulary = geometry::Vocabulary<{ CONFIG.vocabulary }>;

/// The Mistral a launch serves over the paged cache: Llama's binding over a 32768-token vocabulary.
pub mod paged {
    use crate::models::decoder::{Config, llama};

    /// The model's dimensions, Llama's but for the vocabulary.
    pub const CONFIG: Config = Config {
        vocabulary: 32768,
        compiled_vocabulary: 32768,
        ..llama::CONFIG
    };

    /// The causal model of dimensions `C` and `N` layers `L`, whose tree is Llama's.
    pub type MistralForCausalLM<const C: Config, L, const N: usize> =
        llama::LlamaForCausalLM<C, L, N>;
}
