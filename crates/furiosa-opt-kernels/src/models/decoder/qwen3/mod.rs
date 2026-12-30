//! Qwen3: the [`CatalogBody`] binding over a model's [`Config`] and its layer, whose roots a launch
//! runs.
//!
//! - [`CatalogBody`] is the one body of [`Qwen3ForCausalLM`] every checkpoint format instantiates:
//!   the format chooses only the six projections of its [`Layer`], [`Dense`], [`ChannelScaled`] or
//!   [`RowScaled`].
//! - Its layers normalize each query and key head by [`HeadNorm`]; Llama's take them as projected.
//! - Every model has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use crate::functional::F32;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::swiglu;
use crate::functional::activation::swiglu::GateUp;
use crate::functional::attention::full;
use crate::functional::attention::full::head::Replicated;
use crate::functional::attention::full::paged;
use crate::functional::attention::geometry::scale;
use crate::functional::embedding::Embedding;
use crate::functional::embedding::gather::Gather;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::{Affine, Linear, fp8, output, query};
use crate::functional::normalization::RmsNorm;
use crate::functional::normalization::span::Tiled;
use crate::functional::rotary::Rotary;
use crate::models::decoder;
use crate::models::decoder::{
    Config, Groups, Head, Hidden, Intermediate, KvHeads, QueryHeads, QueryWidth, Vocabulary,
    Windows,
};
use crate::modules::attention::NormalizedQkv;
use crate::modules::language::Greedy;
use crate::modules::transformer::PreNorm;
use crate::modules::{attention, language};
use crate::tensor::memory::{Depth, Dram, Transfer};
use crate::tensor::{Chip, Parameter, live};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

mod schedule;

pub use schedule::RowScaled;

/// Qwen3's causal model of dimensions `C` and `N` layers `L`, its head tied when `TIED`.
pub type Qwen3ForCausalLM<const C: Config, L, const N: usize, const TIED: bool> =
    decoder::Model<C, L, N, EPSILON, TIED>;

/// Qwen3's base model of dimensions `C` and `N` layers `L`.
pub type Qwen3Model<const C: Config, L, const N: usize> = decoder::Base<C, L, N, EPSILON>;

/// Qwen3's sequence classifier of dimensions `C` and `N` layers `L`.
pub type Qwen3ForSequenceClassification<const C: Config, L, const N: usize> =
    decoder::Classifier<C, L, N, EPSILON>;

/// The binding's body of dimensions `C` and `N` layers `L`: the embedding, the layers stacked leaf by
/// leaf and the final norm.
pub type CatalogBody<const C: Config, L, const N: usize, const E: usize> = language::Normalized<
    language::Backbone<
        Embedding<Vocabulary<C>, Hidden<C>, Chip>,
        <L as Transfer>::In<(Depth<N>, Dram)>,
    >,
    RmsNorm<Hidden<C>, E, Chip>,
>;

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

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<const C: Config> = Greedy<Hidden<C>, Vocabulary<C>>;

/// The norm of each query and key head, its gain replicated over the slices.
pub type HeadNorm = full::HeadNorm<Head, Chip, Parameter<Replicated<Head>, Chip>, F32<EPSILON>>;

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

impl<const C: Config> Tiled for Hidden<C> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

type DenseHeads<In, Count> = Affine<HbmTensor<bf16, Chip, m![Count, Head, In]>, ()>;

/// The score multiplier of Qwen3's 128-feature heads.
const SCALE: usize = scale(Head::SIZE);

/// The wide tiles of the work of dimensions `C`: as many as a call of its rows takes when every row
/// attends the whole context `C` is compiled for, so its call's work holds whatever it admits.
pub(crate) const fn tiles<const C: Config>() -> usize {
    assert!(C.kv_heads == KvHeads::SIZE && C.head_dim == Head::SIZE && C.rotated == C.head_dim);
    paged::Packing::waves::<Groups<C>>(decoder::rows::<Windows<C>>(), decoder::Positions::<C>::SIZE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::functional::attention::table::FIELDS;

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
