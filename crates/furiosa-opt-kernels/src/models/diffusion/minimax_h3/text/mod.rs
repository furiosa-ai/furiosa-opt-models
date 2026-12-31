//! H3's text-only Qwen3-VL encoder, read after layer 50 and before the final norm.
//!
//! The language subtree loads relative to `text_encoder.model.language_model`.
//! The pipeline accounts for the unused vision tower, later layers, final norm and head.
//! Every chip holds the embedding, norms and residual rows; projections partition attention
//! heads and MLP features, and row-parallel outputs sum those parts. Independent layer owners
//! support the pipeline's shared weight residency without changing the numerical composition.
//! Callers supply the prompt's rotary table and diagonal causal mask separately from the weight tree.

use crate::Module;
use crate::functional::activation::swiglu;
use crate::functional::attention::geometry;
use crate::functional::collective::Part;
use crate::functional::linear::sharded::Sharded;
use crate::functional::normalization::Chunk as NormChunk;
use crate::models::decoder;
pub use crate::models::decoder::{Head, KvHeads};
use crate::models::diffusion::minimax_h3::embeddings::Chips;
use crate::modules::activation::Silu;
use crate::modules::collective::AllReduce;
use crate::modules::elementwise::Add;
use crate::modules::identity::Identity;
use crate::modules::language::Backbone;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::shape::Reshape;
use crate::modules::{attention, language, linear, transformer};
use crate::tensor::Parameter;
use crate::tensor::memory::{Dram, Memory, Transfer};
use crate::tensor::scalar::F32;
use causal::Causal;
use furiosa_opt_std::prelude::*;
use sharded::Blocked;
use std::fmt;

pub(crate) mod causal;
pub mod request;
mod sharded;

/// Source: <https://github.com/vllm-project/vllm-omni/blob/6daf5b30f07cc0b3db87766d22fdf433f8a1a7c9/vllm_omni/diffusion/models/minimax_h3/encoder.py>
/// The upstream encoder contract reads the first 50 language layers, before final normalization.
/// The encoder's language body, without final normalization or a vocabulary readout.
/// Arrays retain independently loadable layers; `N` also permits a one-layer launch.
pub type Body<X = Dram, const N: usize = LAYERS> = Backbone<Embedding<X>, [Layer<X>; N]>;

/// The complete token table, replicated on the four chips.
pub type Embedding<X = Dram> = language::Embedding<
    Vocabulary,
    Hidden,
    Chips,
    Parameter<
        m![Vocabulary, Hidden],
        Chips,
        <X as Memory>::Tensor<bf16, Chips, m![Vocabulary, Hidden]>,
    >,
>;

/// One pre-norm Qwen3 encoder layer over a full prompt.
pub type Layer<X = Dram> = transformer::PreNorm<Attention<X>, Mlp<X>, Norm<Hidden, X>, Add>;

/// Separate Q/K/V projections, per-head Q/K gains, rotary positions, and causal self-attention.
pub type Attention<X = Dram> = attention::Attention<
    attention::Positioned<
        DeferredQkv<
            attention::NormalizedQkv<
                attention::Projection<
                    BlockedHeads<QueryWidth, Queries, X>,
                    Heads<KvWidth, KvHeads, X>,
                    Heads<KvWidth, KvHeads, X>,
                >,
                Norm<Head, X>,
                Norm<Head, X>,
            >,
        >,
        Rotary<Head, Head, bf16, Chips>,
    >,
    Identity,
    Causal<Chips, request::ChunkRows, Local<KvHeads>, Groups, Head, SCALE>,
    Summed<Projection<Local<QueryWidth>, Hidden, QueryWidth, Hidden, X>>,
    "out_proj",
>;

/// The checkpoint's separate gate/up matrices, BF16 SiLU/product, then a summed down projection.
pub type Mlp<X = Dram> = decoder::FeedForward<
    Projection<Hidden, Local<Intermediate>, Hidden, Intermediate, X>,
    Silu,
    Summed<Projection<Local<Intermediate>, Hidden, Intermediate, Hidden, X>>,
>;

/// A chip's `In` inputs projected to its `Out` outputs, their weight stored over the whole axes.
type Projection<In, Out, WholeIn, WholeOut, X> =
    linear::Linear<Sharded<In, Out, WholeIn, WholeOut, Chips, X>, ()>;

type Local<W> = Part<W, 4>;
type Norm<W, X> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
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

/// The chips' partial products of a projection of their inputs, summed on every chip.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct Summed<L>(pub L);

impl<I, O, Y, L> Module<I> for Summed<L>
where
    L: Module<I, Output = O>,
    AllReduce<4>: Module<O, Output = Y>,
{
    type Output = Y;

    fn forward(&self, device: &mut Device, input: I) -> Y {
        let partial = self.0.forward(&mut *device, input);
        AllReduce::<4>.forward(device, partial)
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

type BlockedHeads<Width, Count, X> = BlockedHeadProjection<
    Blocked<Projection<Hidden, Local<Width>, Hidden, Width, X>, NormChunk<Head>>,
    decoder::HeadView<Local<Count>, Head>,
>;
type Heads<Width, Count, X> = decoder::ProjectedHeads<
    Projection<Hidden, Local<Width>, Hidden, Width, X>,
    decoder::HeadView<Local<Count>, Head>,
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
