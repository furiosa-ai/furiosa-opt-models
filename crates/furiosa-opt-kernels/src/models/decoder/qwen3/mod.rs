//! Qwen3: the [`CatalogBody`] binding over a model's [`Config`] and its layer, whose roots a launch
//! runs.
//!
//! - [`CatalogBody`] is the one body of [`Qwen3ForCausalLM`] every checkpoint format instantiates:
//!   the format chooses only the six projections of its [`Layer`], [`Dense`], [`ChannelScaled`] or
//!   [`BlockScaled`].
//! - Its layers normalize each query and key head by [`HeadNorm`]; Llama's take them as projected.
//! - Every model has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use std::marker::PhantomData;

use crate::models::decoder::{
    self, Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryHeads, QueryWidth, Vocabulary,
    Windows,
};
use crate::modules::attention::{self, NormalizedQkv};
use crate::modules::language::{self, Greedy};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::{self, head::Replicated, paged};
use crate::ops::attention::geometry::scale;
use crate::ops::embedding::Embedding;
use crate::ops::index::gather::Gather;
use crate::ops::index::scatter::Scatter;
use crate::ops::linear::{Affine, Linear, fp8, output, query};
use crate::ops::normalization::{RmsNorm, span::Tiled};
use crate::ops::pointwise::add::Add;
use crate::ops::rotary::Rotary;
use crate::ops::swiglu::{self, GateUp, spans};
use crate::tensor::Parameter;
use crate::tensor::live;
use crate::tensor::memory::{Depth, Dram, Transfer};
use crate::tensor::parallel::Chip;
use crate::tensor::quantization::Cancelled;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

/// The score multiplier of Qwen3's 128-feature heads.
const SCALE: usize = scale(Head::SIZE);

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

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

impl<const C: Config> Tiled for Hidden<C> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<const C: Config> = Greedy<Hidden<C>, Vocabulary<C>>;

/// The norm of each query and key head, its gain replicated over the slices.
pub type HeadNorm = full::HeadNorm<Head, Chip, Parameter<Replicated<Head>, Chip>, F32<EPSILON>>;

/// One layer of the binding, `model.layers.N`, a subtree that loads alone: its query, key, value,
/// output, packed gate/up and down projections. `H` norms each query and key head, or is `()` where
/// the family takes them as projected; `E` is its norms' epsilon, as FP32 bits.
pub type Layer<const C: Config, Query, Key, Value, Output, GateUp, Down, H, const E: usize> =
    PreNorm<
        attention::Cached<
            NormalizedQkv<attention::Projection<Query, Key, Value>, H, H>,
            Rotary<Head>,
            Scatter,
            Gather,
            full::Attention<PhantomData<(KvHeads, Groups<C>, Head)>, F32<SCALE>>,
            Output,
        >,
        swiglu::Mlp<Hidden<C>, Intermediate<C>, GateUp, Down>,
        RmsNorm<Hidden<C>, E, Chip>,
        Add,
    >;

/// The layer of BF16 weights.
pub type Dense<const C: Config, H = HeadNorm, const E: usize = EPSILON> = Layer<
    C,
    DenseHeads<Hidden<C>, QueryHeads<C>>,
    DenseHeads<Hidden<C>, KvHeads>,
    DenseHeads<Hidden<C>, KvHeads>,
    Affine<HbmTensor<bf16, Chip, m![{ Symbol<Hidden<C>> }, { Symbol<QueryWidth<C>> }]>, ()>,
    Linear<Hidden<C>, GateUp<Intermediate<C>>, Chip>,
    Linear<Intermediate<C>, Hidden<C>, Chip>,
    H,
    E,
>;

/// The layer of E4M3 weights with one FP32 scale per output channel.
pub type ChannelScaled<const C: Config> = Layer<
    C,
    query::matrix::ChannelScaled<Hidden<C>, QueryHeads<C>, Head>,
    query::matrix::ChannelScaled<Hidden<C>, KvHeads, Head>,
    query::matrix::ChannelScaled<Hidden<C>, KvHeads, Head>,
    output::matrix::ChannelScaled<QueryWidth<C>, Hidden<C>>,
    Linear<
        Hidden<C>,
        GateUp<Intermediate<C>>,
        Chip,
        fp8::ChannelScaled<Hidden<C>, GateUp<Intermediate<C>>>,
    >,
    Linear<Intermediate<C>, Hidden<C>, Chip, fp8::ChannelScaled<Intermediate<C>, Hidden<C>>>,
    HeadNorm,
    EPSILON,
>;

/// The layer of E4M3 weights with one scale per 128 x 128 block, over activations that quantize per
/// 128 inputs at run time. The head norms cancel the queries' and keys' head scales, so only the
/// values hold theirs.
pub type BlockScaled<const C: Config> = Layer<
    C,
    Affine<query::fp8::WeightsIn<Hidden<C>, QueryHeads<C>, Head, Cancelled>, ()>,
    Affine<query::fp8::WeightsIn<Hidden<C>, KvHeads, Head, Cancelled>, ()>,
    Affine<
        query::fp8::WeightsIn<Hidden<C>, KvHeads, Head, query::fp8::HeadScales<KvHeads, Head>>,
        (),
    >,
    output::fp8::StoredIn<Hidden<C>, QueryWidth<C>>,
    spans::fp8::GateUpWeights<Hidden<C>, Intermediate<C>>,
    spans::fp8::DownWeights<Hidden<C>, Intermediate<C>>,
    HeadNorm,
    EPSILON,
>;

type DenseHeads<In, Count> = Affine<HbmTensor<bf16, Chip, m![Count, Head, In]>, ()>;

/// The binding's body of dimensions `C` and `N` layers `L`: the embedding, the layers stacked leaf by
/// leaf and the final norm.
pub type CatalogBody<const C: Config, L, const N: usize, const E: usize> = language::Normalized<
    language::Backbone<
        Embedding<Vocabulary<C>, Hidden<C>, Chip>,
        <L as Transfer>::In<(Depth<N>, Dram)>,
    >,
    RmsNorm<Hidden<C>, E, Chip>,
>;

/// Qwen3's causal model of dimensions `C` and `N` layers `L`, its head tied when `TIED`.
pub type Qwen3ForCausalLM<const C: Config, L, const N: usize, const TIED: bool> =
    decoder::Model<C, L, N, EPSILON, TIED>;

/// Qwen3's base model of dimensions `C` and `N` layers `L`.
pub type Qwen3Model<const C: Config, L, const N: usize> = decoder::Base<C, L, N, EPSILON>;

/// Qwen3's sequence classifier of dimensions `C` and `N` layers `L`.
pub type Qwen3ForSequenceClassification<const C: Config, L, const N: usize> =
    decoder::Classifier<C, L, N, EPSILON>;

/// The wide tiles of the work of dimensions `C`: as many as a call of its rows takes when every row
/// attends the whole context `C` is compiled for, so its call's work holds whatever it admits.
pub(crate) const fn tiles<const C: Config>() -> usize {
    assert!(C.kv_heads == KvHeads::SIZE && C.head_dim == Head::SIZE && C.rotated == C.head_dim);
    paged::Plan::waves::<Groups<C>>(decoder::rows::<Windows<C>>(), decoder::Positions::<C>::SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::index::table::FIELDS;

    /// A call of a model's rows, each attending its whole compiled context, plans within the tiles
    /// the model's launch work is compiled for, under either tiling.
    #[test]
    fn plans_every_row_over_the_whole_context() {
        fn rows<const C: Config>() -> Vec<[i32; FIELDS]> {
            let keys = decoder::Positions::<C>::SIZE;
            let row = |at: usize| [at, 1, keys - 1, 0, keys.div_ceil(16)].map(|f| f as i32);
            (0..decoder::rows::<Windows<C>>()).map(row).collect()
        }
        let ids = vec![1; 1 << 18];
        let small = rows::<QWEN3_0_6B>();
        let grouped = rows::<QWEN3_4B>();
        let large = rows::<QWEN3_8B>();
        for tiling in [paged::Tiling::Adaptive, paged::Tiling::Fixed] {
            decoder::Work::<QWEN3_0_6B>::sequential::<live::Rows<16>>(&small, &ids, tiling)
                .unwrap();
            decoder::Work::<QWEN3_4B>::sequential::<live::Rows<16>>(&grouped, &ids, tiling)
                .unwrap();
            decoder::Work::<QWEN3_8B>::sequential::<live::Rows<64>>(&large, &ids, tiling).unwrap();
        }
    }
}
