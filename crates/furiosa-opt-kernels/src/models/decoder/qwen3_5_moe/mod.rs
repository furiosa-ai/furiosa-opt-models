//! Qwen3.5-MoE: three gated-delta layers, then one of attention, over and over, each before a
//! mixture of experts.
//!
//! The tree holds one of two chips' halves of every head and expert.

use crate::functional::normalization;
use crate::modules::elementwise::Add;
use crate::modules::language::{Decoder, Embedding, Readout};
use crate::modules::normalization::RmsNorm;
use crate::modules::transformer::PreNorm;
use crate::tensor::memory::{Depth, Dram, Memory, Transfer};
use crate::tensor::quantization::{Quantization, Scaled};
use crate::tensor::{Parameter, prelude::*, scalar::F32};

use super::qwen3_5::{HybridLayers, Projected};
#[doc(hidden)]
pub use super::qwen3_5::{
    arithmetic, axis, bias, causal, ffn, gqa, heads, moments, per_chip, quantized, readout,
    recurrent, score, transpose, turn, weighted,
};
use moe::blocks::{DownCodes, DownScales, WideCodes, WideScales};
use moe::shared::{DownBlocks, WideBlocks};
use recurrent::map::{Dk, Dv, Part, Tap};
use recurrent::strengths::{Gates, Kind as Sides};
pub use schedule::{
    Block16, Constants, Eight, HalfRows, HiddenHbm, Input, KvBlocks, Lots, Mask9, Numbers, Offsets,
    Owner, PerChip, Places, Positions, PromptTiles, Rows, Seat, Slots, States, T, Tokens, Turns, U,
    W16, Window, Windows, Zeros,
};
#[doc(hidden)]
pub use schedule::{attend, moe, passes, pooled, rates};

mod schedule;

pub const PERIODS: usize = 10;
pub const DELTA_LAYERS: usize = PERIODS * 3;
pub const ATTN_LAYERS: usize = PERIODS;
const EPSILON: usize = normalization::EPSILON;

axes![
    TwoChips = 2,
    Hidden = 2048,
    Expert = 256,
    // A chip's half of an expert's width.
    Inter = 256,
    TopK = 8,
    Vocabulary = 248320,
    // A chip scores its half of the vocabulary, padded to equal passes of the head.
    LocalVocabulary = 126720,
    Convolved = 4096,
    Values = 2048,
    QueryGate = 4096,
    KeyValues = 512,
    KHead = 8,
    VHead = 16,
    Rep = 2,
    Kind = 2,
    Lane = 8,
    QHead = 8,
    KvHead = 1,
    Groups = 8,
    Head = 256,
    Rotated = 64,
];

pub type Chips = m![TwoChips];
type Tensor<X, D, E> = <X as Memory>::Tensor<D, Chips, E>;

pub type Norm<W, X = Dram> =
    RmsNorm<W, F32<EPSILON>, Chips, Parameter<m![W], Chips, Tensor<X, bf16, m![W]>>>;

/// E4M3 codes of a projection in blocks of 128 outputs by 128 inputs, under a scale a block.
pub type Blocked<O, I, X = Dram> = Scaled<
    Tensor<X, f8e4m3, m![O / 128, I / 128, O % 128, I % 128]>,
    Tensor<X, f32, m![O / 128, I / 128, Lane]>,
    { Quantization::FP8_BLOCK },
>;

/// [`Blocked`] in tiles of 16 outputs, so that the few slices that hold a short projection take
/// turns.
pub type Tiled<O, I, X = Dram> = Scaled<
    Tensor<X, f8e4m3, m![O / 16, I / 128, O % 16, I % 128]>,
    Tensor<X, f32, m![O / 16, I / 128, Lane]>,
    { Quantization::FP8_BLOCK },
>;

/// The projections of each value head's decay, then of its write strength, by blocks of inputs.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Strengths<X: Memory = Dram>(
    pub Tensor<X, bf16, m![Kind, Hidden / 128, VHead % 8, VHead / 8, Hidden % 128]>,
);

/// A gated-delta mixer whose chip of `C` holds `K` key heads: its projections of a row to queries,
/// keys and values, to output gates and to strengths, and that of its output.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Gdn<C: M + 'static, K: AxisName, Qkv, Z, Ba, Out, X: Memory = Dram> {
    pub in_proj_qkv: Qkv,
    pub in_proj_z: Z,
    /// The projections of each value head's decay, then of its write strength; the rest is zero.
    pub in_proj_ba: Ba,
    /// The time-step bias of each value head, then its negated decay rate.
    pub decay_consts: X::Tensor<f32, C, m![Sides, Gates / 2]>,
    /// The causal filter of each channel.
    pub conv1d: X::Tensor<bf16, C, m![Part, Tap, K, Dk]>,
    pub norm: X::Tensor<bf16, C, m![Dv]>,
    pub out_proj: Out,
}

/// Eight key heads of two value heads each on a chip.
pub type DeltaMixer<X = Dram> = Gdn<
    Chips,
    KHead,
    Blocked<Convolved, Hidden, X>,
    Blocked<Values, Hidden, X>,
    Strengths<X>,
    Blocked<Hidden, Values, X>,
    X,
>;

/// Gated attention of eight query heads that share the chip's one key and value head.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Attention<X: Memory = Dram> {
    /// Queries, then their output gates.
    pub q_gate_proj: Blocked<QueryGate, Hidden, X>,
    /// The key, then the value.
    pub kv_proj: Tiled<KeyValues, Hidden, X>,
    pub q_norm: Tensor<X, f32, m![Head]>,
    pub k_norm: Tensor<X, f32, m![Head]>,
    pub o_proj: Blocked<Hidden, Values, X>,
}

/// The router and the routed experts of a layer.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Experts<X: Memory = Dram> {
    pub router: Tensor<X, bf16, m![Expert, Hidden]>,
    pub gate_proj: Tensor<X, f8e4m3, Pair<m![Expert], WideCodes>>,
    pub gate_scale: Tensor<X, f32, Pair<m![Expert], WideScales>>,
    pub up_proj: Tensor<X, f8e4m3, Pair<m![Expert], WideCodes>>,
    pub up_scale: Tensor<X, f32, Pair<m![Expert], WideScales>>,
    pub down_proj: Tensor<X, f8e4m3, Pair<m![Expert], DownCodes>>,
    pub down_scale: Tensor<X, f32, Pair<m![Expert], DownScales>>,
}

/// 256 routed experts and the one every row uses, half of every width a chip.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct SparseMoe<X: Memory = Dram> {
    pub experts: Experts<X>,
    pub shared_gate_proj: Tensor<X, f8e4m3, WideBlocks>,
    pub shared_gate_scale: Tensor<X, f32, WideScales>,
    pub shared_up_proj: Tensor<X, f8e4m3, WideBlocks>,
    pub shared_up_scale: Tensor<X, f32, WideScales>,
    pub shared_down_proj: Tensor<X, f8e4m3, DownBlocks>,
    pub shared_down_scale: Tensor<X, f32, DownScales>,
    pub shared_expert_gate: Tensor<X, bf16, m![Hidden]>,
}

pub type DeltaLayer<X = Dram> = PreNorm<DeltaMixer<X>, SparseMoe<X>, Norm<Hidden, X>, Add>;
pub type AttnLayer<X = Dram> = PreNorm<Attention<X>, SparseMoe<X>, Norm<Hidden, X>, Add>;

/// `LG` recurrent layers and `LA` of attention.
pub type Layers<const LG: usize, const LA: usize, X = Dram> =
    HybridLayers<AttnLayer<(Depth<LA>, X)>, DeltaLayer<(Depth<LG>, X)>>;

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
