//! Gemma 4 31B: BF16 attention and an NVFP4 feed-forward, up to eight rows a launch.

use super::{Gemma4ForCausalLM, ScaledEmbedding, Size};
use crate::models::decoder::rows::{self, Capacity, Each, Every, Together};
use crate::models::decoder::{self, ProjectedHeads, Shape, form};
use crate::modules::attention::Projection;
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::Greedy;
use crate::ops::functional::activation::NewGelu;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::{self, Multiply};
use crate::ops::functional::attention::{Attention, Strategy};
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Linear;
use crate::ops::functional::normalization::{PerRow, RmsNorm, UnitRmsNorm};
use crate::ops::functional::rotary::{Rotary, Rotation};
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::tensor::parallel::Chip;
use crate::tensor::quant::BlockScaled;
use crate::tensor::quant::nvfp4::{Late, Scales, W4A4};
use crate::tensor::scalar::F32;
use crate::{Module, Optimized};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

pub use super::Vocabulary;

axes![Hidden = 5376, Intermediate = 21504, Queries = 32];

/// Layers whose rows attend [`WINDOW`] positions, and those that attend all of them.
pub const SLIDING: usize = 50;
pub const FULL: usize = 10;

/// Positions a row of a sliding layer attends, its own among them.
pub const WINDOW: usize = 1024;

/// The rotary bases of the sliding layers and of the full ones.
pub const THETA: [f32; 2] = [1e4, 1e6];

impl Shape for Size<"31B"> {
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type Compiled = Vocabulary;
    type Queries = Queries;
    type First = sliding::Group;
    type Second = full::Group;
}

/// The projections as the checkpoint stores them.
pub type Projections = decoder::Projections<
    form::Affine,
    form::Affine,
    form::Affine,
    form::Affine,
    form::Nvfp4BlockScaled,
>;

/// Sliding attention geometry.
pub mod sliding {
    pub use super::super::sliding::{Groups, Head, Windows};
    use furiosa_opt_std::prelude::*;

    axes![Heads = 16, QueryWidth = 8192, KvWidth = 4096];

    pub type Group =
        crate::models::decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Head, Windows>;
}

/// Full attention geometry.
pub mod full {
    pub use super::super::full::{Head, Rotated, Windows};
    use furiosa_opt_std::prelude::*;

    axes![Heads = 4, Groups = 8, QueryWidth = 16384, KvWidth = 2048];

    pub type Group =
        crate::models::decoder::Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>;
}

type Scale = multiply::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;

type Project<I, O> = Together<Linear<I, O>>;
type Quantized<I, O> = Together<BlockScaled<I, O, f4e2m1, f8e4m3, Scales<I, O>, Late<W4A4>, Chip>>;

/// `Count` heads a row, projected and normalized by `Norm`.
type Heads<Count, Width, Head, Norm> = decoder::HeadNorm<
    ProjectedHeads<Project<Hidden, Width>, m![{ Symbol<Every<Count>> }, Head]>,
    Norm,
>;

/// Values projected by the key weight, under which their projection loads.
#[derive(DeviceSend)]
pub struct ByKey<Heads>(pub Heads);

impl<Args, Heads: Module<Args>> Module<Args> for ByKey<Heads> {
    type Output = Heads::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}

/// Group `A`'s keys, or values, normalized by `Norm`.
type KvHeads<A, Norm> = Heads<
    <A as decoder::Attention>::Heads,
    <A as decoder::Attention>::KvWidth,
    <A as decoder::Attention>::Head,
    Norm,
>;

/// Group `A`'s queries, its keys normalized by `Key`, and its values `Value`.
type Qkv<A, Key, Value> = Projection<
    Heads<
        Queries,
        <A as decoder::Attention>::QueryWidth,
        <A as decoder::Attention>::Head,
        RmsNorm<<A as decoder::Attention>::Head>,
    >,
    KvHeads<A, Key>,
    Value,
>;

type Position<A> =
    Each<Rotary<<A as decoder::Attention>::Head, <A as decoder::Attention>::Rotated>>;

/// Attention whose normalized queries and keys need no score multiplier.
type Attend<A> = Each<
    Attention<
        PhantomData<(
            <A as decoder::Attention>::Heads,
            <A as decoder::Attention>::Groups,
            <A as decoder::Attention>::Head,
        )>,
        F32<{ super::UNSCALED }>,
        { Strategy::Windows },
    >,
>;

type Output<A> = Project<<A as decoder::Attention>::QueryWidth, Hidden>;

/// The causal model. The head's logits are not soft-capped: that keeps their order, and a launch
/// returns each row's greatest. Full layers project their values by the key weight.
pub type Model = Gemma4ForCausalLM<
    ScaledEmbedding<Together<Embedding<Vocabulary, Hidden>>, Scale>,
    Qkv<
        sliding::Group,
        RmsNorm<sliding::Head>,
        KvHeads<sliding::Group, UnitRmsNorm<sliding::Head>>,
    >,
    Position<sliding::Group>,
    Attend<sliding::Group>,
    Output<sliding::Group>,
    // A launch's 32 keys do not fill a tile of the norm that streams rows.
    Qkv<
        full::Group,
        PerRow<RmsNorm<full::Head>>,
        ByKey<KvHeads<full::Group, PerRow<UnitRmsNorm<full::Head>>>>,
    >,
    Position<full::Group>,
    Attend<full::Group>,
    Output<full::Group>,
    Each<Scatter>,
    (),
    Glu<
        Quantized<Hidden, Intermediate>,
        NewGelu,
        Quantized<Hidden, Intermediate>,
        Multiply,
        Quantized<Intermediate, Hidden>,
    >,
    PerRow<RmsNorm<Hidden>>,
    Add,
    Scale,
    Together<Greedy<Hidden, Vocabulary>>,
    SLIDING,
    FULL,
>;

/// The checkpoint's language model.
#[derive(DeviceSend)]
pub struct ForCausalLM<Tree = Model>(pub Tree);

/// Each row's rotation in the sliding layers, then in the full ones.
#[derive(DeviceSend)]
pub struct Rotations {
    pub sliding: Rotation<sliding::Head, Chip, Capacity>,
    pub full: Rotation<full::Rotated, Chip, Capacity>,
}

pub type Input = rows::Input<Rotations, sliding::Windows, full::Windows>;

/// The sliding layers' caches and the full ones', each in layer order.
pub type Caches<'c> = (
    &'c mut [Blocks<sliding::Heads, sliding::Head>; SLIDING],
    &'c mut [Blocks<full::Heads, full::Head>; FULL],
);

/// Each row's next token; rows past the live ones are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![Capacity]>;

impl<'i, 'c> Module<(&'i Input, Caches<'c>)> for Optimized<&ForCausalLM> {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input, Caches<'c>),
    ) -> Tokens {
        let live = Live::<(), Capacity>::read(&input.live);
        let contexts = (
            &input.sliding.context(&input.rotation.sliding, live),
            &input.full.context(&input.rotation.full, live),
        );
        let mut layers = (sliding.each_mut(), full.each_mut());
        self.0
            .0
            .forward(device, (&input.tokens, contexts, &mut layers))
    }
}
