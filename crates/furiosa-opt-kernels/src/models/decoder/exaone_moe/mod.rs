//! K-EXAONE NVFP4A16. Four chips split query and KV heads and all feed-forward
//! intermediate dimensions. Wide prefill also partitions residual rows.

use crate::ops::linear::sharded::Sharded;
use crate::ops::{
    attention::gqa::{Pages, Stream},
    linear::Affine,
    normalization::RmsNorm,
    rotary::Rotation,
};
use crate::tensor::memory::{Hbm, Memory};
use crate::tensor::{
    axis::{Rows, Single},
    cache::Blocks,
    parallel::{Parallel, Parallelism},
};
use furiosa_opt_std::prelude::*;

pub mod head;

/// Source: https://github.com/huggingface/transformers/blob/f324707307757d9c0b8dac1c4462eceff911fa2f/src/transformers/models/exaone_moe/modeling_exaone_moe.py
/// Causal generation uses only the main stack. The multi-token prediction sidecar
/// has separate embeddings, parameters and training objectives.
#[derive(DeviceSend)]
pub struct ForCausalLM<
    E = crate::modules::feedforward::exaone::Routed<Hidden>,
    H = head::Head,
    X: Memory = Hbm,
> {
    pub model: Model<E, X>,
    pub lm_head: H,
}

/// One contiguous quarter of each BF16 embedding row lives on each chip.
/// Gather the selected rows before exchanging the four parts.
#[derive(DeviceSend)]
pub struct Embeddings<V: AxisName = Vocabulary, X: Memory = Hbm> {
    pub weight: Sharded<LocalHidden, V, Hidden, V, Chips, X>,
}

/// The dense first layer and the remaining sparse layers have different weight trees.
#[derive(DeviceSend)]
pub struct Model<E, X: Memory = Hbm> {
    pub embed_tokens: Embeddings<Vocabulary, X>,
    pub layers: Layers<E, X>,
    pub norm: Norm<Hidden, X>,
}

#[derive(DeviceSend)]
pub struct Layers<E, X: Memory = Hbm> {
    pub dense: Layer<Mlp<Dense, DenseLocal, X>, X>,
    pub sparse: [Layer<Moe<E, X>, X>; DEPTH - 1],
}

#[derive(DeviceSend)]
pub struct Layer<F, X: Memory = Hbm> {
    pub input_layernorm: Norm<Hidden, X>,
    pub self_attn: Attention<X>,
    pub post_attention_layernorm: Norm<Hidden, X>,
    pub mlp: F,
}

/// Local attention rotates normalized queries and keys. Global attention uses no
/// positional rotation. Both paths store the normalized keys and raw values.
#[derive(DeviceSend)]
pub struct Attention<X: Memory = Hbm> {
    pub q_proj: Column<Query, LocalQuery, X>,
    pub k_proj: Column<Kv, LocalKv, X>,
    pub v_proj: Column<Kv, LocalKv, X>,
    pub q_norm: Norm<Head, X>,
    pub k_norm: Norm<Head, X>,
    pub o_proj: Row<Query, LocalQuery, X>,
}

#[derive(DeviceSend)]
pub struct Moe<E, X: Memory = Hbm> {
    pub routed: E,
    pub shared_experts: Mlp<Shared, LocalShared, X>,
}

#[derive(DeviceSend)]
pub struct Mlp<W: AxisName, L: AxisName, X: Memory = Hbm> {
    pub gate_proj: Column<W, L, X>,
    pub up_proj: Column<W, L, X>,
    pub down_proj: Row<W, L, X>,
}

pub type Column<W, L, X = Hbm> = Projection<Hidden, L, Hidden, W, X>;
pub type Row<W, L, X = Hbm> = Projection<L, Hidden, W, Hidden, X>;
pub type Projection<I, O, WI, WO, X = Hbm> = Affine<Sharded<I, O, WI, WO, Chips, X>, ()>;
pub type Norm<W, X = Hbm> = RmsNorm<
    W,
    EPSILON,
    Chips,
    crate::tensor::Weight<m![W], Chips, <X as Memory>::Tensor<bf16, Chips, m![W]>>,
>;

/// One launch. IDs are token indices. Slots, history tables and selected hidden
/// rows use byte offsets in the corresponding tensors on each chip.
#[derive(DeviceSend)]
pub struct Input<R: AxisName, Keep: AxisName = R> {
    pub ids: Tokens<R>,
    pub rotation: Rotation<Head, Chips, R>,
    pub slots: Tokens<R>,
    pub sliding: Pages<R, Sliding, Chips>,
    pub full: Stream<R, Windows, Chips>,
    /// Zero permits arbitrary histories. One means the final 16 histories
    /// in each 128-row tile cover all earlier queries in their columns.
    /// For 256 consecutive queries sharing one packed list at offset zero,
    /// two plus the number of preceding full windows permits a broadcast.
    pub shared_prefix: HbmTensor<i32, Chips, m![1]>,
    /// Sliding prefill has 16 pairs of adjacent lanes. A one means
    /// the next-to-last page list of each pair covers every earlier
    /// prefix in that pair. The final row always has a separate read.
    /// Two selects a permutation grouping seven compatible queries
    /// per lane. The final query in each lane is independent.
    /// Three retains the original pairs for local attention and uses
    /// the permutation for global attention only.
    pub shared_local_prefix: HbmTensor<i32, Chips, m![1]>,
    /// Byte offsets into projected queries for grouped attention.
    /// The same offsets put attended rows back in original prompt order.
    pub grouped_offsets: Tokens<R>,
    pub keep: Tokens<Keep>,
    /// Number of real rows, including those whose tokens are discarded.
    /// A padded suffix repeats the final query but must never write KV.
    pub live: HbmTensor<i32, Chips, m![1]>,
}

/// Ordered prefill chunks share one expert dispatch. Each has its
/// own causal history and prefix guards. The selected byte offsets index
/// the concatenated hidden rows and supersede the per-chunk selections.
#[derive(DeviceSend)]
pub struct Segmented<K: AxisName = Single, const N: usize = 2, C: AxisName = Rows<256>> {
    pub chunks: [Input<C, Single>; N],
    pub keep: Tokens<K>,
}

pub type Tokens<R> = HbmTensor<i32, Chips, m![R]>;
pub type Cache = [Blocks<LocalKvHeads, Head, bf16, Chips>; DEPTH];
pub type Chips = <Parallel<4> as Parallelism>::Chip;

pub const DEPTH: usize = 48;
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;
pub const THETA: f32 = 1_000_000.;
pub const WINDOW: usize = 128;
axes![
    Hidden = 6144,
    LocalHidden = 1536,
    Vocabulary = 153600,
    Dense = 18432,
    DenseLocal = 4608,
    Shared = 2048,
    LocalShared = 512,
    Head = 128,
    Groups = 8,
    LocalKvHeads = 2,
    Query = 8192,
    LocalQuery = 2048,
    Kv = 1024,
    LocalKv = 256,
    Windows = 512, // 262,144 keys in partitions of 512
    Sliding = 1
];
