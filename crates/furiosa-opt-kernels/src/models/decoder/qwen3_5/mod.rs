//! Qwen3.5: three gated-delta layers, then one of attention, over and over, each before a gated
//! MLP.
//!
//! The tree holds one of two chips' halves of every head and of the MLP's width.

use crate::functional::attention::geometry;
use crate::functional::normalization;
use crate::modules::activation::Silu;
use crate::modules::attention;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::elementwise::{Add, Multiply};
use crate::modules::feedforward::Mlp;
use crate::modules::language::{Decoder, Embedding, Readout};
use crate::modules::linear::Linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::transformer::PreNorm;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::{Parameter, prelude::*, scalar::F32};
use std::marker::PhantomData;

pub use ffn::few::Chips;
use ffn::map::Stored;
pub use ffn::map::{Channels, Packed, Pass};
pub use ffn::{Expand, Hidden, Inner, Mixed, Output, Reduce};
pub use recurrent::map::{Dk, Dv, Part, Tap};
pub use recurrent::proj::{BaCodes, DecayCodes, Head, KvHead, QHead, Qgkv, Qkvz, VHead};
pub use schedule::{
    Constants, DeltaTables, DeviceContext, HiddenHbm, Input, KvBlocks, KvTables, MaxRows,
    Memory as States, Offsets, Owner, PerChip, ShardRows1k, Zeros,
};
#[doc(hidden)]
pub use schedule::{
    arithmetic, axis, bias, causal, ffn, gqa, heads, moments, per_chip, quantized, readout,
    recurrent, score, transpose, turn, weighted,
};
pub use score::ByPass;

mod schedule;

pub const PERIODS: usize = 16;
pub const DELTA_LAYERS: usize = PERIODS * 3;
pub const ATTN_LAYERS: usize = PERIODS;
const EPSILON: usize = normalization::EPSILON;
const SCALE: usize = geometry::scale(Head::SIZE);

axes![
    Vocabulary = 248320,
    // A chip scores its half of the vocabulary, padded to equal passes of the head.
    LocalVocabulary = 126720,
    KHead = 8,
    Rep = 3,
    Groups = 6,
    Rotated = 64,
];

type Tensor<X, D, E> = <X as Memory>::Tensor<D, Chips, E>;

pub type Norm<W, X = Dram, D = bf16> =
    RmsNorm<W, F32<EPSILON>, Chips, Parameter<m![W], Chips, Tensor<X, D, m![W]>>>;

/// A gated-delta mixer whose projections of a row to queries, keys, values and output gates are
/// one, under a scale for every output.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct DeltaMixer<X: Memory = Dram> {
    pub in_proj_qkvz: Stored<Qkvz, Chips, X>,
    /// The projections of each value head's decay, then of its write strength.
    pub in_proj_ba: Tensor<X, bf16, BaCodes>,
    /// The time-step bias of each value head, then its negated decay rate.
    pub decay_consts: Tensor<X, f32, DecayCodes>,
    /// The causal filter of each channel.
    pub conv1d: Tensor<X, bf16, m![Part, Tap, KHead, Dk]>,
    pub norm: Tensor<X, bf16, m![Dv]>,
    pub out_proj: Stored<Output, Chips, X>,
}

/// Gated attention whose queries, gates, keys and values are one projection.
pub type Mixer<X = Dram> = attention::Attention<
    Stored<Qgkv, Chips, X>,
    DotProduct<PhantomData<(KvHead, Groups, Head)>, F32<SCALE>>,
    Stored<Output, Chips, X>,
    "o_proj",
    Rotary<Head, Head, bf16>,
    (),
    Norm<Head, X, f32>,
    Norm<Head, X, f32>,
>;

/// The gate's projection holds the up projection too.
pub type Ffn<X = Dram> = Mlp<
    (),
    Silu,
    Stored<Reduce, Chips, X>,
    Stored<Expand, Chips, X>,
    Multiply,
    "up_proj",
    "down_proj",
>;

pub type DeltaLayer<X = Dram> = PreNorm<DeltaMixer<X>, Ffn<X>, Norm<Hidden, X>, Add>;
pub type AttnLayer<X = Dram> = PreNorm<Mixer<X>, Ffn<X>, Norm<Hidden, X>, Add>;

/// The attention and the recurrent layers of a hybrid decoder, each kind in checkpoint order.
#[derive(DeviceSend, Transfer)]
pub struct HybridLayers<Attention, Recurrent> {
    pub attention: Attention,
    pub recurrent: Recurrent,
}

/// `LG` recurrent layers and `LA` of attention.
pub type Layers<const LG: usize, const LA: usize, X = Dram> =
    HybridLayers<AttnLayer<(Depth<LA>, X)>, DeltaLayer<(Depth<LG>, X)>>;

/// A head of `V` of the vocabulary's tokens on each chip of `C`, in the order its passes stream,
/// with the rank of each token.
pub type Projected<H, V, C, X = Dram> =
    Linear<<X as Memory>::Tensor<bf16, C, ByPass<H, V>>, <X as Memory>::Tensor<f32, C, m![V]>>;

pub type Catalog<X = Dram> = Decoder<
    Embedding<
        Vocabulary,
        Hidden,
        Chips,
        Parameter<m![Vocabulary, Hidden], Chips, Tensor<X, bf16, m![Vocabulary, Hidden]>>,
    >,
    Layers<DELTA_LAYERS, ATTN_LAYERS, X>,
    Norm<Hidden, X>,
    Readout<Projected<Hidden, LocalVocabulary, Chips, X>, Tensor<X, i32, m![LocalVocabulary]>>,
>;

#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<Model = Catalog> {
    pub model: Model,
}
