//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.

use crate::Module;
use crate::models::decoder;
use crate::models::decoder::catalog::Geometry;
use crate::models::decoder::form::ShardedAffine;
use crate::models::vision_language::qwen3_vl;
use crate::modules::generic::{Layers, Named, Rolled};
use crate::modules::language::Backbone;
use crate::modules::{attention, transformer};
use crate::ops::functional::activation::Silu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::attention::gqa::causal::Causal;
use crate::ops::functional::embedding;
use crate::ops::functional::linear::Blocked;
use crate::ops::functional::normalization::{Chunk as NormChunk, PerRow, RmsNorm};
use crate::tensor::Weight;
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use std::fmt;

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
    Named<"o_proj", decoder::Output<ShardedAffine<QueryWidth, Hidden>, Hidden, Group, P, X>>,
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<P = Parallel<4>, X = Hbm> = decoder::FeedForward<
    ShardedAffine<Hidden, Intermediate>,
    ShardedAffine<Intermediate, Hidden>,
    Hidden,
    Intermediate,
    Silu,
    P,
    X,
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
#[derive(Debug, DeviceSend)]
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
#[derive(DeviceSend)]
pub struct BlockedHeadProjection<Projection, View> {
    pub projection: Projection,
    pub reshape: Reshape<View>,
}

impl<Projection: fmt::Debug, View> fmt::Debug for BlockedHeadProjection<Projection, View> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockedHeadProjection")
            .field("projection", &self.projection)
            .field("reshape", &self.reshape)
            .finish()
    }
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
pub type Group = decoder::Group<KvHeads, Head, Groups, QueryWidth, KvWidth, Head, decoder::Chunks>;
type Language = qwen3_vl::Size<"32B">;
pub type Hidden = <Language as Geometry>::Hidden;
pub type Intermediate = <Language as Geometry>::Intermediate;
pub type Groups = <Language as Geometry>::Groups;
pub type QueryWidth = <Language as Geometry>::Queries;
pub(crate) type Head = <Language as Geometry>::Head;
pub(crate) type KvHeads = <Language as Geometry>::KvHeads;

pub type Queries = decoder::qwen3::QueryHeads<Language>;
pub type KvWidth =
    crate::ops::functional::attention::geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![Vocabulary = 151936];
pub const LAYERS: usize = 50;
const EPSILON: usize = <Language as Geometry>::EPSILON;
const SCALE: usize = crate::ops::functional::attention::geometry::scale(Head::SIZE);
