//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply causal positions and each layer's KV cache separately from the weight tree.

use super::config::TextEncoder;
use crate::load::Named;
use crate::models::decoder::{self, attention::Geometry, form::ShardedAffine};
use crate::models::vision_language::qwen3_vl;
use crate::modules::{attention, language::Backbone, transformer};
use crate::ops::{
    embedding,
    normalization::{PerRow, RmsNorm},
    pointwise::{activation::Silu, add::Add},
};
use crate::tensor::{
    form::Weight,
    memory::{Hbm, Memory},
    parallel::{Parallel, Parallelism},
};
use crate::{Layers, Rolled};
use furiosa_opt_std::prelude::*;

pub mod launch;
pub mod position;
pub mod request;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/encoder.py
/// The upstream encoder contract reads the first 50 language layers, before final normalization.
/// The encoder's language body, without final normalization or a vocabulary readout.
/// Arrays retain independently loadable layers; `N` also permits a one-layer launch.
pub type Body<P = Parallel<4>, X = Hbm, const N: usize = LAYERS> =
    Backbone<Named<"embed_tokens", Embedding<P, X>>, Layers<[Layer<P, X>; N], Rolled>>;

/// The complete token table, replicated on the four chips.
pub type Embedding<P = Parallel<4>, X = Hbm> = embedding::Embedding<
    Vocabulary,
    Hidden,
    Chips<P>,
    Weight<
        m![Vocabulary, Hidden],
        Chips<P>,
        <X as Memory>::Tensor<bf16, Chips<P>, m![Vocabulary, Hidden]>,
    >,
>;

/// One ordinary pre-norm Qwen3 layer; its state carries its own causal KV cache.
pub type Layer<P = Parallel<4>, X = Hbm> =
    transformer::PreNorm<Attention<P, X>, Mlp<P, X>, Norm<Hidden, P, X>, Add>;

/// Separate Q/K/V projections with the checkpoint's independent per-head Q/K gains.
pub type Attention<P = Parallel<4>, X = Hbm> = attention::Cached<
    attention::NormalizedQkv<
        attention::Projection<
            Named<"q_proj", Heads<QueryWidth, Queries, P, X>>,
            Named<"k_proj", Heads<KvWidth, KvHeads, P, X>>,
            Named<"v_proj", Heads<KvWidth, KvHeads, P, X>>,
        >,
        Named<"q_norm", PerRow<Norm<Head, P, X>>>,
        Named<"k_norm", PerRow<Norm<Head, P, X>>>,
    >,
    decoder::Position<Group, bf16, Chips<P>>,
    crate::ops::index::scatter::Scatter,
    (),
    decoder::Attend<Group, SCALE, P>,
    Named<"o_proj", decoder::Output<Projections, Hidden, Group, P, X>>,
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<P = Parallel<4>, X = Hbm> =
    decoder::FeedForward<Projections, Hidden, Intermediate, Silu, P, X>;

type Projections = decoder::Projections<
    ShardedAffine<Hidden, QueryWidth>,
    ShardedAffine<Hidden, KvWidth>,
    ShardedAffine<Hidden, KvWidth>,
    ShardedAffine<QueryWidth, Hidden>,
    ShardedAffine<Hidden, Intermediate>,
    ShardedAffine<Hidden, Intermediate>,
    ShardedAffine<Intermediate, Hidden>,
>;

type Chips<P> = <P as Parallelism>::Chip;
type Local<P, W> = <P as Parallelism>::Local<W>;
type Norm<W, P, X> = RmsNorm<
    W,
    EPSILON,
    Chips<P>,
    Weight<m![W], Chips<P>, <X as Memory>::Tensor<bf16, Chips<P>, m![W]>>,
>;
type Heads<Width, Count, P, X> = decoder::Heads<
    ShardedAffine<Hidden, Width>,
    Hidden,
    Width,
    decoder::HeadView<Local<P, Count>, Head>,
    bf16,
    P,
    X,
>;

/// One-row, full-head rotation and paged causal attention geometry.
pub type Group =
    decoder::Group<KvHeads, Head, Groups, QueryWidth, KvWidth, Head, decoder::attention::Chunks>;
type Language = qwen3_vl::Size<"32B">;
pub type Hidden = <Language as Geometry>::Hidden;
pub type Intermediate = <Language as Geometry>::Intermediate;
pub type Groups = <Language as decoder::Attention>::Groups;
pub type QueryWidth = <Language as decoder::Attention>::QueryWidth;
pub(crate) type Head = <Language as decoder::Attention>::Head;
pub(crate) type KvHeads = <Language as decoder::Attention>::Heads;

pub type Queries = decoder::attention::qwen3::QueryHeads<Language>;
pub type KvWidth = crate::ops::attention::geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![Vocabulary = 151936];
pub const LAYERS: usize = TextEncoder::READ_LAYERS;
const EPSILON: usize = <Language as Geometry>::EPSILON;
const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);
