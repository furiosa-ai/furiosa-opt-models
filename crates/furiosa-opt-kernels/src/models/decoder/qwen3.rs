//! Qwen3: Llama's binding over this family's [`Config`]s, whose roots a launch runs.
//!
//! - Every checkpoint format chooses only the six projections of a layer: [`Dense`],
//!   [`ChannelScaled`] or [`RowScaled`].
//! - Its layers normalize each query and key head by [`HeadNorm`]; Llama's take them as projected.
//! - Every model has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use crate::models::decoder::llama::{self, CodedLayer, CodedProjections, Norm};
use crate::models::decoder::{self, Config, Head};
use crate::modules::attention::NormalizedQkv;

/// Qwen3's causal model of dimensions `C` and `N` layers `L`, its head tied when `TIED`.
pub type Qwen3ForCausalLM<const C: Config, L, const N: usize, const TIED: bool> =
    decoder::Model<C, L, N, EPSILON, TIED>;

/// Qwen3's base model of dimensions `C` and `N` layers `L`.
pub type Qwen3Model<const C: Config, L, const N: usize> = decoder::Base<C, L, N, EPSILON>;

/// Qwen3's sequence classifier of dimensions `C` and `N` layers `L`.
pub type Qwen3ForSequenceClassification<const C: Config, L, const N: usize> =
    decoder::Classifier<C, L, N, EPSILON>;

/// The layer of BF16 weights.
pub type Dense<const C: Config> = llama::Dense<C, HeadNorm, EPSILON>;

/// The layer of E4M3 weights with one FP32 scale per output channel.
pub type ChannelScaled<const C: Config> = llama::WeightScaled<C, HeadNorm, EPSILON>;

/// The layer of a block-scaled E4M3 checkpoint, whose block scales a load folds into one an output
/// row; its activations quantize per token at run time.
///
/// APPROX: the published checkpoint scales its codes by blocks of 128 x 128 and activations by blocks
/// of 128. A load folds each output row's blocks into the row's largest scale, and a launch scales a
/// token's activation once.
pub type RowScaled = CodedLayer<
    QWEN3_8B,
    NormalizedQkv<CodedProjections<QWEN3_8B>, Norm<Head, EPSILON>, Norm<Head, EPSILON>>,
    EPSILON,
>;

/// The norm of each query and key head, its gain replicated over the slices.
pub type HeadNorm = llama::HeadNorm<EPSILON>;

pub const QWEN3_0_6B: Config = Config {
    hidden: 1024,
    intermediate: 3072,
    vocabulary: 151936,
    compiled_vocabulary: 152064,
    kv_heads: 8,
    head_dim: 128,
    groups: 2,
    rotated: 128,
    windows: 256,
    layers: 28,
    tempered: false,
};

pub const QWEN3_1_7B: Config = Config {
    hidden: 2048,
    intermediate: 6144,
    ..QWEN3_0_6B
};

pub const QWEN3_4B: Config = Config {
    hidden: 2560,
    intermediate: 9728,
    groups: 4,
    layers: 36,
    ..QWEN3_0_6B
};

pub const QWEN3_8B: Config = Config {
    hidden: 4096,
    intermediate: 12288,
    windows: 80,
    ..QWEN3_4B
};

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;
