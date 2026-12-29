//! Qwen3: the [`CatalogBody`] binding over a model's [`Dimensions`] and the [`HeadMajorForm`] of
//! its projections, whose roots a launch runs.
//!
//! - [`CatalogBody`] is the one body of [`Qwen3ForCausalLM`] every projection form instantiates: a
//!   [`HeadMajorForm`] chooses only the six projection weights, BF16 dense matrices, channel-scaled
//!   E4M3 or block-scaled E4M3.
//! - Its layers normalize each query and key head by [`HeadNorm`]; Llama's take them as projected.
//! - Every model has eight key and value heads of 128 features, and its vocabulary compiles as
//!   152064 rows.

use std::marker::PhantomData;

use crate::models::decoder::{
    self, Attention, Head, HeadMajorForm, KvHeads, PaddedVocabulary, Shape,
};
use crate::modules::attention::{self, NormalizedQkv};
use crate::modules::language::{self, Greedy};
use crate::modules::transformer::PreNorm;
use crate::ops::attention::full::{self, head::Replicated, paged};
use crate::ops::attention::geometry::{self, KvWidth, QueryGroups, QueryWidth, scale};
use crate::ops::embedding::Embedding;
use crate::ops::index::gather::Gather;
use crate::ops::index::scatter::Scatter;
use crate::ops::linear::Affine;
use crate::ops::normalization::{RmsNorm, span::Tiled};
use crate::ops::pointwise::add::Add;
use crate::ops::reduction::Argmax;
use crate::ops::rotary::Rotary;
use crate::ops::swiglu;
use crate::tensor::Weight;
use crate::tensor::live;
use crate::tensor::memory::{Depth, Memory, Transfer};
use crate::tensor::parallel::Chip;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;

pub mod fp8;

/// The greedy head over the vocabulary rows: the projection whose bias lowers the padded rows, and
/// the first maximum of each row's scores.
pub type LmHead<S, X> = Greedy<
    Hidden<S>,
    Vocabulary<S>,
    Affine<
        <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
        <X as Memory>::Tensor<f32, Chip, m![{ Symbol<Vocabulary<S>> }]>,
    >,
    Argmax<Vocabulary<S>, Chip, <X as Memory>::Tensor<i32, Chip, m![{ Symbol<Vocabulary<S>> }]>>,
>;

type Hidden<S> = <S as Shape>::Hidden;
type Vocabulary<S> = <S as Shape>::Compiled;
type Groups<S> = <<S as Shape>::First as Attention>::Groups;

type Intermediate<S> = <S as Shape>::Intermediate;

/// The score multiplier of Qwen3's 128-feature heads.
const SCALE: usize = scale(Head::SIZE);

/// The norm of `W` features whose `rms_norm_eps` is `E`, as the bits of the FP32 nearest to it.
type Norm<W, const E: usize, X> =
    RmsNorm<W, E, Chip, Weight<m![W], Chip, <X as Memory>::Tensor<bf16, Chip, m![W]>>>;

/// `rms_norm_eps` 1e-6, as the bits of the FP32 nearest to it.
pub const EPSILON: usize = 1e-6_f32.to_bits() as usize;

/// Qwen3's axes: `HIDDEN` features of a row, `INTERMEDIATE` of its feed-forward, and `QUERIES`
/// query heads of `WIDTH` features together, `GROUPS` for each key and value head, each row
/// attending at most `W` windows of history.
pub type Dimensions<
    const HIDDEN: usize,
    const INTERMEDIATE: usize,
    const QUERIES: usize,
    const GROUPS: usize,
    const WIDTH: usize,
    W,
> = decoder::Dimensions<
    geometry::Hidden<HIDDEN>,
    swiglu::Intermediate<INTERMEDIATE>,
    PaddedVocabulary,
    PaddedVocabulary,
    geometry::QueryHeads<QUERIES>,
    decoder::Group<KvHeads, Head, QueryGroups<GROUPS>, QueryWidth<WIDTH>, KvWidth<1024>, Head, W>,
>;

impl Tiled for geometry::Hidden<1024> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

impl Tiled for geometry::Hidden<2048> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

impl Tiled for geometry::Hidden<2560> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

impl Tiled for geometry::Hidden<4096> {
    type Capacity = live::Rows<126>;
    type Last = live::Rows<4>;
}

/// The query heads of a row of axes `S`.
pub type QueryHeads<S> = <S as Shape>::Queries;

type HeadOf<S> = <<S as Shape>::First as Attention>::Head;
type KvHeadsOf<S> = <<S as Shape>::First as Attention>::Heads;

/// The norm of each query and key head, its gain replicated over the slices.
pub type HeadNorm<S> = full::HeadNorm<
    <<S as Shape>::First as Attention>::Head,
    Chip,
    Weight<Replicated<<<S as Shape>::First as Attention>::Head>, Chip>,
    F32<EPSILON>,
>;

type Embed<S, X> = Embedding<
    Vocabulary<S>,
    Hidden<S>,
    Chip,
    Weight<
        m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }],
        Chip,
        <X as Memory>::Tensor<bf16, Chip, m![{ Symbol<Vocabulary<S>> }, { Symbol<Hidden<S>> }]>,
    >,
>;

/// A layer's query, key and value projections in form `P` and the norm `H` of its query and key
/// heads.
type Heads<S, P, H, X> =
    NormalizedQkv<Qkv<S, P, X>, <H as Transfer>::In<X>, <H as Transfer>::In<X>>;

type Qkv<S, P, X> = attention::Projection<
    <P as HeadMajorForm>::Query<Hidden<S>, QueryHeads<S>, HeadOf<S>, X>,
    <P as HeadMajorForm>::Key<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X>,
    <P as HeadMajorForm>::Value<Hidden<S>, KvHeadsOf<S>, HeadOf<S>, X>,
>;

type Attend<S> = full::Attention<
    PhantomData<(
        <<S as Shape>::First as Attention>::Heads,
        Groups<S>,
        <<S as Shape>::First as Attention>::Head,
    )>,
    F32<SCALE>,
>;

type Ffn<S, P, X> = swiglu::Mlp<
    Hidden<S>,
    Intermediate<S>,
    <P as HeadMajorForm>::GateUp<Hidden<S>, Intermediate<S>, X>,
    <P as HeadMajorForm>::Down<Hidden<S>, Intermediate<S>, X>,
>;

/// One layer of the binding, `model.layers.N`: a subtree that loads alone. `H` norms each query and
/// key head, or is `()` where the family takes them as projected.
pub type Layer<S, P, C, H, const E: usize, X> = PreNorm<
    attention::Cached<
        Heads<S, P, H, X>,
        Rotary<HeadOf<S>, HeadOf<S>, C>,
        Scatter,
        Gather,
        Attend<S>,
        <P as HeadMajorForm>::Output<<<S as Shape>::First as Attention>::QueryWidth, Hidden<S>, X>,
    >,
    Ffn<S, P, X>,
    Norm<Hidden<S>, E, X>,
    Add,
>;

/// The binding's body of `N` layers over `S`'s axes in `P` form, with `C` rotary values over memory
/// `X`: the embedding, the layers and the final norm.
pub type CatalogBody<S, P, C, H, const N: usize, const E: usize, X> = language::Normalized<
    language::Backbone<Embed<S, X>, Layer<S, P, C, H, E, (Depth<N>, X)>>,
    Norm<Hidden<S>, E, X>,
>;

/// Qwen3's causal model of `N` layers over `S`'s axes in form `P`, its head tied when `TIED`.
pub type Qwen3ForCausalLM<S, P, const N: usize, const TIED: bool> =
    decoder::Model<S, P, HeadNorm<S>, N, EPSILON, TIED>;

/// Qwen3's base model of `N` layers over `S`'s axes in form `P`.
pub type Qwen3Model<S, P, const N: usize> = decoder::Base<S, P, HeadNorm<S>, N, EPSILON>;

/// Qwen3's sequence classifier of `N` layers over `S`'s axes in form `P`.
pub type Qwen3ForSequenceClassification<S, P, const N: usize> =
    decoder::Classifier<S, P, HeadNorm<S>, N, EPSILON>;

/// The wide tiles of the work over axes `S`: as many as a call of its rows takes when every row
/// attends the whole context `S` is compiled for, so its call's work holds whatever it admits.
pub(crate) const fn tiles<S: Shape>() -> usize {
    assert!(S::CONSISTENT);
    paged::Plan::waves::<<S::First as Attention>::Groups>(
        decoder::rows::<<S::First as Attention>::Windows>(),
        decoder::Positions::<S>::SIZE,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::decoder::{Chunks, Windows};
    use crate::ops::index::table::FIELDS;

    /// A call of a model's rows, each attending its whole compiled context, plans within the tiles
    /// the model's launch work is compiled for, under either tiling.
    #[test]
    fn plans_every_row_over_the_whole_context() {
        fn rows<S: Shape>(keys: usize) -> Vec<[i32; FIELDS]> {
            let row = |at: usize| [at, 1, keys - 1, 0, keys.div_ceil(16)].map(|f| f as i32);
            (0..decoder::rows::<<S::First as Attention>::Windows>())
                .map(row)
                .collect()
        }
        fn context<S: Shape>() -> usize {
            decoder::Positions::<S>::SIZE
        }
        let ids = vec![1; 1 << 18];
        type Pairs = Dimensions<1024, 3072, 16, 2, 2048, Windows<256>>;
        type Quads = Dimensions<2560, 9728, 32, 4, 4096, Windows<256>>;
        type Short = Dimensions<4096, 12288, 32, 4, 4096, Chunks>;
        let small = rows::<Pairs>(context::<Pairs>());
        let grouped = rows::<Quads>(context::<Quads>());
        let large = rows::<Short>(context::<Short>());
        for tiling in [paged::Tiling::Adaptive, paged::Tiling::Fixed] {
            decoder::Work::<Pairs>::sequential::<live::Rows<16>>(&small, &ids, tiling).unwrap();
            decoder::Work::<Quads>::sequential::<live::Rows<16>>(&grouped, &ids, tiling).unwrap();
            decoder::Work::<Short>::sequential::<live::Rows<64>>(&large, &ids, tiling).unwrap();
        }
    }
}
