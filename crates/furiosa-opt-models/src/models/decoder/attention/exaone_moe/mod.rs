//! K-EXAONE NVFP4A16. Four chips split query and KV heads and all feed-forward
//! intermediate dimensions. Wide prefill also partitions residual rows.

use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::models::{Class, Family, Implements};
use crate::ops::{
    attention::gqa::{Pages, Stream},
    linear::Affine,
    normalization::RmsNorm,
    rotary::Rotation,
};
use crate::tensor::{
    axis::{Rows, Single},
    cache::Blocks,
    form::sharded::Sharded,
    parallel::{Parallel, Parallelism},
};
use furiosa_opt_std::prelude::*;

pub use config::Size;
mod config;
pub mod head;

/// Source: https://github.com/huggingface/transformers/blob/f324707307757d9c0b8dac1c4462eceff911fa2f/src/transformers/models/exaone_moe/modeling_exaone_moe.py
/// Causal generation uses only the main stack. The multi-token prediction sidecar
/// has separate embeddings, parameters and training objectives.
#[derive(DeviceSend, Load)]
#[load(ignore = "mtp")]
pub struct ForCausalLM<E = crate::modules::feedforward::exaone::Routed<Hidden>, H = head::Head> {
    pub model: Model<E>,
    pub lm_head: H,
}

/// One contiguous quarter of each BF16 embedding row lives on each chip.
/// Gather the selected rows before exchanging the four parts.
#[derive(DeviceSend, Load)]
pub struct Embeddings<V: AxisName = Vocabulary> {
    pub weight:
        Sharded<LocalHidden, V, Hidden, V, Chips, HbmTensor<bf16, Chips, m![V, LocalHidden]>>,
}

/// The dense first layer and the remaining sparse layers have different weight trees.
#[derive(DeviceSend, Load)]
pub struct Model<E> {
    pub embed_tokens: Embeddings,
    pub layers: Layers<E>,
    pub norm: Norm<Hidden>,
}

#[derive(DeviceSend, Load)]
#[load(tree)]
pub struct Layers<E> {
    pub dense: Layer<Mlp<Dense, DenseLocal>>,
    pub sparse: [Layer<Moe<E>>; DEPTH - 1],
}

impl<'a, E: Load<&'a Checkpoint>> Load<&'a Checkpoint> for Layers<E> {
    fn load(cx: &mut Context<'_>, from: &'a Checkpoint) -> Result<Self, LoadError> {
        cx.checkpoint(from, |cx| {
            let dense = cx.field("dense", "0", |cx| Layer::load(cx, from))?;
            let sparse = (1..DEPTH)
                .map(|i| {
                    cx.field(&format!("sparse.{}", i - 1), &i.to_string(), |cx| {
                        Layer::load(cx, from)
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Self {
                dense,
                sparse: sparse.try_into().ok().expect("one sparse layer per index"),
            })
        })
    }
}

#[derive(DeviceSend, Load)]
pub struct Layer<F> {
    pub input_layernorm: Norm<Hidden>,
    pub self_attn: Attention,
    pub post_attention_layernorm: Norm<Hidden>,
    pub mlp: F,
}

/// Local attention rotates normalized queries and keys. Global attention uses no
/// positional rotation. Both paths store the normalized keys and raw values.
#[derive(DeviceSend, Load)]
pub struct Attention {
    pub q_proj: Column<Query, LocalQuery>,
    pub k_proj: Column<Kv, LocalKv>,
    pub v_proj: Column<Kv, LocalKv>,
    pub q_norm: Norm<Head>,
    pub k_norm: Norm<Head>,
    pub o_proj: Row<Query, LocalQuery>,
}

#[derive(DeviceSend, Load)]
pub struct Moe<E> {
    #[load(rename = "")]
    pub routed: E,
    pub shared_experts: Mlp<Shared, LocalShared>,
}

#[derive(DeviceSend, Load)]
pub struct Mlp<W: AxisName, L: AxisName> {
    pub gate_proj: Column<W, L>,
    pub up_proj: Column<W, L>,
    pub down_proj: Row<W, L>,
}

pub type Column<W, L> = Projection<Hidden, L, Hidden, W>;
pub type Row<W, L> = Projection<L, Hidden, W, Hidden>;
pub type Projection<I, O, WI, WO> =
    Affine<Sharded<I, O, WI, WO, Chips, HbmTensor<bf16, Chips, m![O, I]>>, ()>;
pub type Norm<W> = RmsNorm<W, EPSILON, Chips>;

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
    pub shared_local_prefix: HbmTensor<i32, Chips, m![1]>,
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

impl<E, H> Implements for ForCausalLM<E, H> {
    const SIZE: &'static str = "236B-A23B";
    const CLASS: Class = Class {
        family: "exaone_moe",
        name: "ForCausalLM",
    };

    fn scope(source: &Checkpoint) -> Result<&'static str, LoadError> {
        Size::parse(source.config()).map_err(|error| {
            let name = "config.json".into();
            let reason = error.to_string();
            match error.kind() {
                std::io::ErrorKind::Unsupported => LoadError::Unsupported { name, reason },
                _ => LoadError::InvalidData { name, reason },
            }
        })?;
        Ok("")
    }
}
