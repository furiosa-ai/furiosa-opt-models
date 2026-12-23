//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.

use super::config::TextEncoder;
use crate::Module;
use crate::load::{Load, Named};
use crate::models::decoder::{self, attention::Geometry, form::ShardedAffine};
use crate::models::vision_language::qwen3_vl;
use crate::modules::{attention, language::Backbone, transformer};
use crate::ops::{
    attention::gqa::causal::Causal,
    embedding,
    linear::Blocked,
    normalization::{Chunk as NormChunk, PerRow, RmsNorm},
    pointwise::{activation::Silu, add::Add},
};
use crate::tensor::{
    form::Weight,
    mapping::Reshape,
    memory::{Hbm, Memory, residency::Residency},
    parallel::{Parallel, Parallelism},
};
use crate::{Layers, Rolled};
use furiosa_opt_std::prelude::*;

pub mod launch;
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

/// One pre-norm Qwen3 encoder layer over a full prompt.
pub type Layer<P = Parallel<4>, X = Hbm> =
    transformer::PreNorm<Attention<P, X>, Mlp<P, X>, Norm<Hidden, P, X>, Add>;

/// Separate Q/K/V projections, per-head Q/K gains, rotary positions, and causal self-attention.
pub type Attention<P = Parallel<4>, X = Hbm> = attention::Full<
    attention::Positioned<
        DeferredQkv<
            attention::NormalizedQkv<
                attention::Projection<
                    Named<"q_proj", BlockedHeads<QueryWidth, Queries, P, X>>,
                    Named<"k_proj", Heads<KvWidth, KvHeads, P, X>>,
                    Named<"v_proj", Heads<KvWidth, KvHeads, P, X>>,
                >,
                Named<"q_norm", PerRow<Norm<Head, P, X>>>,
                Named<"k_norm", PerRow<Norm<Head, P, X>>>,
            >,
        >,
        decoder::Position<Group, bf16, Chips<P>>,
    >,
    Causal<Chips<P>, launch::ChunkRows, Local<P, KvHeads>, Groups, Head, SCALE>,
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
/// Bridges borrowed attention inputs to owned Q/K normalization on panel-resident heads.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Qkv))]
pub struct DeferredQkv<Qkv>(pub Qkv);

impl<X, O, Qkv> Module<&X> for DeferredQkv<Qkv>
where
    Qkv: for<'x> Module<(&'x X,), Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, hidden: &X) -> O {
        self.0.forward(device, (hidden,))
    }
}

/// Projects blocked hidden rows and reshapes the local width into attention heads.
#[derive(DeviceSend, Load, Residency)]
#[residency(children(Projection))]
pub struct BlockedHeadProjection<Projection, View> {
    #[load(rename = "")]
    pub projection: Projection,
    #[load(rename = "")]
    pub reshape: Reshape<View>,
}

impl<I, Y, O, Projection, View> Module<I> for BlockedHeadProjection<Projection, View>
where
    Projection: Module<I, Output = Y>,
    Reshape<View>: Module<Y, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        self.reshape.forward(device, projected)
    }
}

type BlockedHeads<Width, Count, P, X> = BlockedHeadProjection<
    Blocked<
        decoder::Projection<
            ShardedAffine<Hidden, Width>,
            Hidden,
            Local<P, Width>,
            bf16,
            Chips<P>,
            X,
        >,
        NormChunk<Head>,
    >,
    decoder::HeadView<Local<P, Count>, Head>,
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

/// Full-head rotation and grouped-query attention geometry.
pub type Group =
    decoder::Group<KvHeads, Head, Groups, QueryWidth, KvWidth, Head, decoder::attention::Chunks>;
type Language = qwen3_vl::Size<"32B">;
pub type Hidden = <Language as Geometry>::Hidden;
pub type Intermediate = <Language as Geometry>::Intermediate;
pub type Groups = <Language as Geometry>::Groups;
pub type QueryWidth = <Language as Geometry>::Queries;
pub(crate) type Head = <Language as Geometry>::Head;
pub(crate) type KvHeads = <Language as Geometry>::KvHeads;

pub type Queries = decoder::attention::qwen3::QueryHeads<Language>;
pub type KvWidth = crate::ops::attention::geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![Vocabulary = 151936];
pub const LAYERS: usize = TextEncoder::READ_LAYERS;
const EPSILON: usize = <Language as Geometry>::EPSILON;
const SCALE: usize = crate::ops::attention::geometry::scale(Head::SIZE);
