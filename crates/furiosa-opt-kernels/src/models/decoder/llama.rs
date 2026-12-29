//! Llama 3: Qwen3's binding over Llama's [`Dimensions`], each row's query, key and value heads
//! taken as projected.
//!
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use crate::models::decoder::{self, Chunks, Head, KvHeads, Tiled, TokenScaled};
use crate::ops::attention::geometry::{self, QueryGroups, QueryHeads, QueryWidth};
use crate::ops::swiglu;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

// 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows; 131072
// leave 4096, 16 passes of 256.
axes![Vocabulary = 131072];

pub type Hidden = geometry::Hidden<4096>;
pub type Intermediate = swiglu::Intermediate<14336>;
pub type Groups = QueryGroups<4>;
/// Features of every query head together.
pub type QWidth = QueryWidth<4096>;
/// Features of every key or value head together.
pub type KvWidth = geometry::KvWidth<1024>;

/// The model's attention group.
pub type Group = decoder::Group<KvHeads, Head, Groups, QWidth, KvWidth, Head, Chunks>;

/// The model's axes.
pub type Dimensions =
    decoder::Dimensions<Hidden, Intermediate, Vocabulary, Vocabulary, QueryHeads<32>, Group>;

/// `num_hidden_layers`.
pub const DEPTH: usize = 32;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

/// Llama's causal model of `N` layers over `S`'s axes and projections `P`: each row's query and key
/// heads rotate as projected, unnormalized.
pub type LlamaForCausalLM<S, P, const N: usize> = decoder::Model<S, P, (), N, EPSILON>;

/// The causal model over [`Tiled`] projections with BF16 activations and cache. `BATCH_INVARIANT`
/// fixes the projections' tiling, so a row keeps its bits whatever rows run with it; otherwise the
/// live row count selects it.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<
    const BATCH_INVARIANT: bool = false,
    Model = LlamaForCausalLM<Dimensions, Tiled<Dimensions>, DEPTH>,
> {
    pub model: Model,
    pub calibration: Calibration,
}

/// The checkpoint's cache scales, checked and dropped: a BF16 cache reads neither.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Calibration;

/// The causal model over [`TokenScaled`] projections, whose launch keeps the codes a checkpoint
/// stores and gathers a lone row's scores.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct TokenScaledForCausalLM<
    Model = LlamaForCausalLM<Dimensions, TokenScaled<Dimensions>, DEPTH>,
> {
    pub model: Model,
}
