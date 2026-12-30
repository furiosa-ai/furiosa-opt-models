//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.

use crate::Module;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::{Silu, swiglu};
use crate::functional::attention::geometry;
use crate::functional::attention::gqa::causal::Causal;
use crate::functional::linear::Blocked;
use crate::functional::linear::sharded::Sharded;
use crate::functional::normalization::{Chunk as NormChunk, PerRow, RmsNorm};
use crate::functional::rotary::Rotary;
use crate::functional::shape::Reshape;
use crate::functional::{embedding, linear};
use crate::models::decoder;
pub use crate::models::decoder::{Head, KvHeads};
use crate::modules::language::Backbone;
use crate::modules::parallel::RowParallel;
use crate::modules::{attention, transformer};
use crate::tensor::Parameter;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::parallel::{Parallel, Parallelism};
use furiosa_opt_std::prelude::*;
use std::fmt;

pub mod request;

/// Source: https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/encoder.py
/// The upstream encoder contract reads the first 50 language layers, before final normalization.
/// The encoder's language body, without final normalization or a vocabulary readout.
/// Arrays retain independently loadable layers; `N` also permits a one-layer launch.
pub type Body<P = Parallel<4>, X = Dram, const N: usize = LAYERS> =
    Backbone<Embedding<P, X>, [Layer<P, X>; N]>;

/// The complete token table, replicated on the four chips.
pub type Embedding<P = Parallel<4>, X = Dram> = embedding::Embedding<
    Vocabulary,
    Hidden,
    Chips<P>,
    Parameter<
        m![Vocabulary, Hidden],
        Chips<P>,
        <X as Memory>::Tensor<bf16, Chips<P>, m![Vocabulary, Hidden]>,
    >,
>;

/// One pre-norm Qwen3 encoder layer over a full prompt.
pub type Layer<P = Parallel<4>, X = Dram> =
    transformer::PreNorm<Attention<P, X>, Mlp<P, X>, Norm<Hidden, P, X>, Add>;

/// Separate Q/K/V projections, per-head Q/K gains, rotary positions, and causal self-attention.
pub type Attention<P = Parallel<4>, X = Dram> = attention::Full<
    attention::Positioned<
        DeferredQkv<
            attention::NormalizedQkv<
                attention::Projection<
                    BlockedHeads<QueryWidth, Queries, P, X>,
                    Heads<KvWidth, KvHeads, P, X>,
                    Heads<KvWidth, KvHeads, P, X>,
                >,
                PerRow<Norm<Head, P, X>>,
                PerRow<Norm<Head, P, X>>,
            >,
        >,
        Rotary<Head, Head, bf16, Chips<P>>,
    >,
    Causal<Chips<P>, request::ChunkRows, Local<P, KvHeads>, Groups, Head, SCALE>,
    RowParallel<Affine<Local<P, QueryWidth>, Hidden, QueryWidth, Hidden, P, X>, P>,
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<P = Parallel<4>, X = Dram> = decoder::FeedForward<
    Affine<Hidden, Local<P, Intermediate>, Hidden, Intermediate, P, X>,
    Silu,
    RowParallel<Affine<Local<P, Intermediate>, Hidden, Intermediate, Hidden, P, X>, P>,
>;

/// A chip's `In` inputs projected to its `Out` outputs, their weight stored over the whole axes.
type Affine<In, Out, WholeIn, WholeOut, P, X> =
    linear::Affine<Sharded<In, Out, WholeIn, WholeOut, Chips<P>, X>, ()>;

type Chips<P> = <P as Parallelism>::Chip;
type Local<P, W> = <P as Parallelism>::Local<W>;
type Norm<W, P, X> = RmsNorm<
    W,
    EPSILON,
    Chips<P>,
    Parameter<m![W], Chips<P>, <X as Memory>::Tensor<bf16, Chips<P>, m![W]>>,
>;
/// Bridges borrowed attention inputs to owned Q/K normalization on panel-resident heads.
#[derive(Debug, DeviceSend, Transfer)]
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
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct BlockedHeadProjection<Projection, View> {
    pub projection: Projection,
    #[transfer(skip)]
    pub reshape: Reshape<View>,
}

impl<Projection: fmt::Debug, View> fmt::Debug for BlockedHeadProjection<Projection, View> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BlockedHeadProjection")
            .field("projection", &self.projection)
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
    Blocked<Affine<Hidden, Local<P, Width>, Hidden, Width, P, X>, NormChunk<Head>>,
    decoder::HeadView<Local<P, Count>, Head>,
>;
type Heads<Width, Count, P, X> = decoder::ProjectedHeads<
    Affine<Hidden, Local<P, Width>, Hidden, Width, P, X>,
    decoder::HeadView<Local<P, Count>, Head>,
>;

pub type Hidden = geometry::Hidden<5120>;
pub type Intermediate = swiglu::Intermediate<25600>;
pub type Groups = geometry::QueryGroups<8>;
pub type QueryWidth = geometry::QueryWidth<8192>;
pub type KvWidth = geometry::KvWidth<{ KvHeads::SIZE * Head::SIZE }>;

axes![Queries = 64, Vocabulary = 151936];
pub const LAYERS: usize = 50;
/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
const EPSILON: usize = 1e-6_f32.to_bits() as usize;
const SCALE: usize = geometry::scale(Head::SIZE);
