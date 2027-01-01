//! Qwen4-Exp: three gated-delta layers, then one of indexed attention, over and over, each before a
//! mixture of experts. Four residual streams pass a gate around every mixer, and a lookup adds the
//! token's own embedding to them.
//!
//! The tree holds one of four chips' part of every head and expert.

use crate::modules::elementwise::Add;
use crate::modules::language::{Decoder, Embedding, Readout};
use crate::modules::transformer::PreNorm;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::{Parameter, prelude::*};

use super::qwen3_5::{HybridLayers, Projected};
#[doc(hidden)]
pub use super::qwen3_5::{
    arithmetic, axis, bias, causal, ffn, gqa, heads, moments, per_chip, quantized, readout,
    recurrent, score, transpose, turn, weighted,
};
use super::qwen3_5_moe::Gdn;
#[doc(hidden)]
pub use super::qwen3_5_moe::{attend, moe, pooled, rates};
use experts::near::{self, Local};
use experts::{Mid, SideCodes};
pub use gates::Sums;
use hyper::{Down, Up};
pub use hyper::{Gain, Stream};
use ple::Side;
pub use ple::{Share, Taps};
pub use qsa::{Head, IxDim, Token};
pub use schedule::{
    Constants, Input, Kept as KvPages, KeyedNumbers, PerChip, Picked, Places, Recurrent, Row,
    Selected, State as States, Table, Zeros, delta, few, indexed, lookup,
};
#[doc(hidden)]
pub use schedule::{experts, gates, hyper, lots, passes, ple, qsa, rows};

mod schedule;

pub const PERIODS: usize = 12;
pub const DELTA_LAYERS: usize = PERIODS * 3;
pub const ATTN_LAYERS: usize = PERIODS;

axes![
    FourChips = 4,
    Vocabulary = 248320,
    // A chip's quarter of the vocabulary, padded to equal passes of the head.
    LocalVocabulary = 63488,
    Hidden = 2560,
    Expert = 512,
    Inter = 640,
    TopK = 10,
    // The chip whose rows a table holds.
    Owner = 4,
    Convolved = 2560,
    Recalled = 1536,
    Pairs = 4096,
    Values = 2048,
    KHead = 4,
    Rep = 3,
    // Features of a residual stream that share a block of its gate.
    Feature = 80,
    // The rank of a mixer's gate with the rows of its shares, and that behind the last layer.
    Low = 352,
    Rank = 320,
    Pages = 4,
    Block = 1024,
];

pub type Chips = m![FourChips];
type Tensor<X, D, E> = <X as Memory>::Tensor<D, Chips, E>;

/// BF16 weights of `I` inputs for each of `O` outputs.
pub type Matrix<O, I, X = Dram> = Tensor<X, bf16, m![O, I]>;

pub type DeltaMixer<X = Dram> = Gdn<
    Chips,
    KHead,
    Matrix<Convolved, Hidden, X>,
    Matrix<Recalled, Hidden, X>,
    Matrix<Sums, Hidden, X>,
    Matrix<Hidden, Recalled, X>,
    X,
>;

/// Attention over the tokens that its index selects.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Attention<X: Memory = Dram> {
    /// Queries, then their output gates.
    pub in_proj_qg: Matrix<Pairs, Hidden, X>,
    /// Key, value, index queries and index key; the last features are zero.
    pub in_proj_kv: Matrix<Values, Hidden, X>,
    /// One plus the checkpoint's gains, the queries' over `sqrt(256)`.
    pub q_norm: Tensor<X, f32, m![Head]>,
    pub k_norm: Tensor<X, f32, m![Head]>,
    pub index_q_norm: Tensor<X, f32, m![IxDim]>,
    pub index_k_norm: Tensor<X, f32, m![IxDim]>,
    pub o_proj: Matrix<Hidden, Values, X>,
}

/// A mixture on four chips that hold a quarter of the routed experts each, and a quarter of the
/// width of the one every row uses.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SparseMoe<X: Memory = Dram> {
    /// The router, then the shared expert's gate and up projections.
    pub side: Tensor<X, bf16, SideCodes>,
    pub shared_down: Tensor<X, bf16, m![Hidden, Mid]>,
    pub up: Tensor<X, f8e4m3, Pair<m![Local], near::UpCodes>>,
    pub down: Tensor<X, f8e4m3, Pair<m![Local], near::DownCodes>>,
    pub scales: Tensor<X, f32, Pair<m![Local], near::Scales>>,
}

/// The gate of a mixer, or behind the last one: `L` holds its rank, and the shares' rows if any.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct HyperConnection<L: AxisName, X: Memory = Dram> {
    pub hc_norm: Tensor<X, f32, Gain>,
    /// The down projection, then that to the shares of the mixer's output.
    pub input_mix_weight_down: Tensor<X, bf16, Down<L>>,
    pub input_mix_weight_up: Tensor<X, bf16, Up<L>>,
}

/// The lookup of a token's own embedding, which one layer adds to every stream.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Lookup<X: Memory = Dram> {
    /// The projections of an embedded row to a key for each stream, then to their value.
    pub proj: Tensor<X, bf16, m![Side, Share, Hidden]>,
    /// Over the root of the width.
    pub norm_key: Tensor<X, f32, Gain>,
    pub norm_query: Tensor<X, f32, Gain>,
    pub norm_conv: Tensor<X, f32, Gain>,
    pub conv1d: Tensor<X, f32, Taps>,
}

pub type DeltaLayer<X = Dram> = PreNorm<DeltaMixer<X>, SparseMoe<X>, HyperConnection<Low, X>, Add>;
pub type AttnLayer<X = Dram> = PreNorm<Attention<X>, SparseMoe<X>, HyperConnection<Low, X>, Add>;

/// `LG` recurrent layers and `LA` of attention.
pub type Layers<const LG: usize, const LA: usize, X = Dram> =
    HybridLayers<AttnLayer<(Depth<LA>, X)>, DeltaLayer<(Depth<LG>, X)>>;

/// The gate behind the last layer takes the place of a final norm.
pub type Catalog<X = Dram> = Decoder<
    Embedding<
        Vocabulary,
        Hidden,
        Chips,
        Parameter<m![Vocabulary, Hidden], Chips, Tensor<X, bf16, m![Vocabulary, Hidden]>>,
    >,
    Layers<DELTA_LAYERS, ATTN_LAYERS, X>,
    HyperConnection<Rank, X>,
    Readout<Projected<Hidden, LocalVocabulary, Chips, X>, Tensor<X, i32, m![LocalVocabulary]>>,
>;

/// The table of per-token embeddings stays on the host.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<Model = Catalog, Table = Lookup> {
    pub model: Model,
    pub lookup: Table,
}
