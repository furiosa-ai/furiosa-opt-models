//! Mistral's dense decoders: thin aliases over Llama's single-chip and two-chip bindings, sized by
//! their [`CONFIG`]s.

use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::linear::fp8::TensorWeight;
use crate::models::decoder::{self, Config, ProjectedHeads};
use crate::modules::activation::Silu;
use crate::modules::elementwise::Add;
use crate::modules::indexing::Scatter;
use crate::modules::language::Embedding;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::tensor::{prelude::*, scalar::F32};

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
        attention::Attention<
            attention::Positioned<Qkv<D>, Rotary<Head, Head, D>>,
            attention::KeyValue<Scatter, ()>,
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

type KvHeadsOf<D> = ProjectedHeads<Scaled<Hidden, KvWidth, D>, decoder::HeadView<Heads, Head>>;

type Scaled<In, Out, D = bf16> = TensorWeight<In, Out, D>;

type Norm<Hidden, const EPSILON: usize = NORM_EPSILON> = RmsNorm<Hidden, F32<EPSILON>>;

// --8<-- [start:config]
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
// --8<-- [end:config]

pub const LAYERS: usize = CONFIG.layers;
pub const NORM_EPSILON: usize = 1e-5_f32.to_bits() as usize;
pub const SCORE_SCALE: usize = geometry::scale(CONFIG.head_dim);

pub type Hidden = geometry::Hidden<{ CONFIG.hidden }>;
pub type Intermediate = swiglu::Intermediate<{ CONFIG.intermediate }>;
pub type QueryWidth = geometry::QueryWidth<{ CONFIG.query_width() }>;
pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;
pub type Head = geometry::Head<{ CONFIG.head_dim }>;
pub type Heads = geometry::Heads<{ CONFIG.kv_heads }>;
pub type Groups = geometry::QueryGroups<{ CONFIG.groups }>;
pub type Queries = geometry::QueryHeads<{ CONFIG.query_heads() }>;
pub type Vocabulary = geometry::Vocabulary<{ CONFIG.vocabulary }>;

/// Mistral 7B over the paged cache: Llama's binding over a 32768-token vocabulary.
pub mod paged {
    use crate::models::decoder::{Config, llama};

    pub const CONFIG: Config = Config {
        vocabulary: 32768,
        compiled_vocabulary: 32768,
        ..llama::CONFIG
    };

    pub const EPSILON: usize = llama::EPSILON;

    pub type Dense<const C: Config> = llama::Dense<C>;

    pub type MistralForCausalLM<const C: Config, L, const N: usize> =
        llama::LlamaForCausalLM<C, L, N>;
}

/// Mistral NeMo FP8 on two chips: Llama's sharded binding at [`CONFIG`].
pub mod nemo {
    use super::{CONFIG, LAYERS, NORM_EPSILON};
    use crate::models::decoder::llama::sharded;
    use crate::tensor::memory::{Depth, Dram};
    pub use sharded::{
        AttnBlocks, Chips, DecodeShape, LocalKvHeads, MaxRows, ScaleScalar, Tokens, Wide,
        fused_head,
    };

    pub const DEPTH: usize = LAYERS;
    pub const THETA: f32 = 1e6;
    pub const EPSILON: usize = NORM_EPSILON;

    pub type AttnWindows = sharded::AttnWindows<CONFIG>;
    pub type QkvScaleElem = sharded::QkvScaleElem<CONFIG>;
    pub type AttnPages = sharded::AttnPages<CONFIG>;
    pub type DecodeItems = sharded::DecodeItems<CONFIG>;
    pub type Layers<X> = sharded::Layers<CONFIG, X>;
    pub type ForCausalLM<X = Dram, Stack = Layers<(Depth<DEPTH>, X)>> =
        sharded::ForCausalLM<CONFIG, DEPTH, EPSILON, X, Stack>;
    pub type Operands = sharded::Operands<CONFIG>;
}
