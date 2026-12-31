//! Llama 3: Qwen3's binding over Llama's [`CONFIG`], each row's query, key and value heads taken as
//! projected.
//!
//! - The vocabulary compiles as 131072 rows, `vocab_size` 128256 padded; the head's bias lowers the
//!   padded rows.

use crate::models::decoder::{self, Config, Head, KvHeads, QueryHeads, qwen3};
use crate::ops::attention::geometry;
use crate::ops::linear::{Affine, nvfp4::tiled, output, query};
use crate::ops::swiglu::spans;
use crate::tensor::memory::Transfer;
use furiosa_opt_std::prelude::*;

/// Llama's causal model of dimensions `C` and `N` layers `L`.
pub type LlamaForCausalLM<const C: Config, L, const N: usize> = decoder::Model<C, L, N, EPSILON>;

/// The causal model over [`Tiled`] layers with BF16 activations and cache. `BATCH_INVARIANT`
/// fixes the projections' tiling, so a row keeps its bits whatever rows run with it; otherwise the
/// live row count selects it.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct ForCausalLM<
    const BATCH_INVARIANT: bool = false,
    Model = LlamaForCausalLM<CONFIG, Tiled, DEPTH>,
> {
    pub model: Model,
    pub calibration: Calibration,
}

/// The checkpoint's cache scales, checked and dropped: a BF16 cache reads neither.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Calibration;

/// The causal model over [`TokenScaled`] layers, whose launch keeps the codes a checkpoint
/// stores and gathers a lone row's scores.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
pub struct TokenScaledForCausalLM<Model = LlamaForCausalLM<CONFIG, TokenScaled, DEPTH>> {
    pub model: Model,
}

/// The layer of BF16 weights.
pub type Dense<const C: Config> = qwen3::Dense<C, (), EPSILON>;

/// The layer of E4M3 weights with one BF16 scale per output channel, over activations that quantize
/// per token at run time.
pub type TokenScaled = qwen3::Layer<
    CONFIG,
    Affine<query::fp8::channel::WeightsIn<Hidden, QueryHeads<CONFIG>, Head>, ()>,
    Affine<query::fp8::channel::WeightsIn<Hidden, KvHeads, Head>, ()>,
    Affine<query::fp8::channel::WeightsIn<Hidden, KvHeads, Head>, ()>,
    output::fp8::channel::StoredIn<Hidden, QWidth>,
    spans::fp8::channel::GateUpWeights<Hidden, Intermediate>,
    spans::fp8::channel::DownWeights<Hidden, Intermediate>,
    (),
    EPSILON,
>;

/// The layer of E2M1 weights with one E4M3 scale per 16 inputs, packed as their tiled kernels read
/// them, over BF16 activations.
pub type Tiled = qwen3::Layer<
    CONFIG,
    tiled::qkv::QkvProjection<Hidden, QWidth>,
    tiled::qkv::QkvProjection<Hidden, KvWidth>,
    tiled::qkv::QkvProjection<Hidden, KvWidth>,
    tiled::output::Output<QWidth, Hidden>,
    tiled::mlp::GateUp<Hidden, Intermediate>,
    tiled::mlp::Down<Intermediate, Hidden>,
    (),
    EPSILON,
>;

/// Llama 3 8B's dimensions.
pub const CONFIG: Config = Config {
    hidden: 4096,
    intermediate: 14336,
    vocabulary: 128256,
    // 128256 rows leave each of a head's slices 4008, which split only into 167 passes of 24 rows;
    // 131072 leave 4096, 16 passes of 256.
    compiled_vocabulary: 131072,
    kv_heads: 8,
    head_dim: 128,
    groups: 4,
    rotated: 128,
    windows: 80,
    layers: 32,
};

/// `num_hidden_layers`.
pub const DEPTH: usize = CONFIG.layers;

/// `rms_norm_eps` 1e-5, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

pub type Hidden = decoder::Hidden<CONFIG>;
pub type Intermediate = decoder::Intermediate<CONFIG>;
pub type Groups = decoder::Groups<CONFIG>;
/// Features of every query head together.
pub type QWidth = decoder::QueryWidth<CONFIG>;
/// Features of every key or value head together.
pub type KvWidth = geometry::KvWidth<{ CONFIG.kv_width() }>;
