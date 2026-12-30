//! Gemma 4 windowed decoder: BF16 attention and an NVFP4 feed-forward, up to eight rows a launch.

pub use super::Vocabulary;
use super::{Gemma4ForCausalLM, ScaledEmbedding};
use crate::Module;
use crate::functional::F32;
use crate::functional::activation::NewGelu;
use crate::functional::activation::elementwise::add::Add;
use crate::functional::activation::elementwise::multiply;
use crate::functional::activation::elementwise::multiply::Multiply;
use crate::functional::attention::{Attention, Strategy};
use crate::functional::embedding::Embedding;
use crate::functional::embedding::scatter::Scatter;
use crate::functional::linear::Linear;
use crate::functional::normalization::{PerRow, RmsNorm, UnitRmsNorm};
use crate::functional::rotary::{Rotary, Rotation};
use crate::models::decoder;
use crate::models::decoder::rows::{Capacity, Each, Every, Together};
use crate::models::decoder::{ProjectedHeads, rows};
use crate::modules::attention::Projection;
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::Greedy;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{
    Activations, GroupScales, InputScales, Quantization, ScalePoint, TensorScale,
};
use crate::tensor::{Chip, quantization};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![Hidden = 5376, Intermediate = 21504, Queries = 32];

/// Layers whose rows attend [`WINDOW`] positions, and those that attend all of them.
pub const SLIDING: usize = 50;
pub const FULL: usize = 10;

/// Positions a row of a sliding layer attends, its own among them.
pub const WINDOW: usize = 1024;

/// The rotary bases of the sliding layers and of the full ones.
pub const THETA: [f32; 2] = [1e4, 1e6];

/// How the checkpoint stores the feed-forward's projections; the others are BF16.
pub const FEED_FORWARD: Quantization = Quantization::nvfp4(Activations::Fp4, ScalePoint::Late);

/// Sliding attention geometry.
pub mod sliding {
    use super::super::sliding::CONFIG;
    pub use super::super::sliding::{Groups, Head};
    use crate::functional::attention::geometry;
    use furiosa_opt_std::prelude::*;

    axes![Heads = 16, QueryWidth = 8192, KvWidth = 4096];

    pub type Windows = geometry::Windows<{ CONFIG.windows }>;
}

/// Full attention geometry.
pub mod full {
    use super::super::full::CONFIG;
    pub use super::super::full::{Head, Rotated};
    use crate::functional::attention::geometry;
    use furiosa_opt_std::prelude::*;

    axes![Heads = 4, Groups = 8, QueryWidth = 16384, KvWidth = 2048];

    pub type Windows = geometry::Windows<{ CONFIG.windows }>;
}

type Scale = multiply::Scale<HbmTensor<f32, Chip, m![1 # 8]>>;

type Project<I, O> = Together<Linear<I, O>>;
type Quantized<I, O> = Together<
    quantization::Scaled<
        HbmTensor<f4e2m1, Chip, m![O, I]>,
        HbmTensor<f8e4m3, Chip, GroupScales<I, O>>,
        { FEED_FORWARD },
        (TensorScale, InputScales),
    >,
>;

/// `Count` heads a row, projected and normalized by `Norm`.
type Heads<Count, Width, Head, Norm> = decoder::HeadNorm<
    ProjectedHeads<Project<Hidden, Width>, m![{ Symbol<Every<Count>> }, Head]>,
    Norm,
>;

/// Values projected by the key weight, under which their projection loads.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ByKey<Heads>(pub Heads);

impl<Args, Heads: Module<Args>> Module<Args> for ByKey<Heads> {
    type Output = Heads::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        self.0.forward(device, args)
    }
}

/// Queries of `Width` features, normalized, keys of `KvWidth` normalized by `Key`, and values `Value`.
type Qkv<Width, KvHeads, KvWidth, Head, Key, Value> = Projection<
    Heads<Queries, Width, Head, RmsNorm<Head>>,
    Heads<KvHeads, KvWidth, Head, Key>,
    Value,
>;

/// Attention whose normalized queries and keys need no score multiplier.
type Attend<Heads, Groups, Head> = Each<
    Attention<PhantomData<(Heads, Groups, Head)>, F32<{ super::UNSCALED }>, { Strategy::Windows }>,
>;

/// The causal model. The head's logits are not soft-capped: that keeps their order, and a launch
/// returns each row's greatest. Full layers project their values by the key weight.
pub type Model = Gemma4ForCausalLM<
    ScaledEmbedding<Together<Embedding<Vocabulary, Hidden>>, Scale>,
    Qkv<
        sliding::QueryWidth,
        sliding::Heads,
        sliding::KvWidth,
        sliding::Head,
        RmsNorm<sliding::Head>,
        Heads<sliding::Heads, sliding::KvWidth, sliding::Head, UnitRmsNorm<sliding::Head>>,
    >,
    Each<Rotary<sliding::Head, sliding::Head>>,
    Attend<sliding::Heads, sliding::Groups, sliding::Head>,
    Project<sliding::QueryWidth, Hidden>,
    // A launch's 32 keys do not fill a tile of the norm that streams rows.
    Qkv<
        full::QueryWidth,
        full::Heads,
        full::KvWidth,
        full::Head,
        PerRow<RmsNorm<full::Head>>,
        ByKey<Heads<full::Heads, full::KvWidth, full::Head, PerRow<UnitRmsNorm<full::Head>>>>,
    >,
    Each<Rotary<full::Head, full::Rotated>>,
    Attend<full::Heads, full::Groups, full::Head>,
    Project<full::QueryWidth, Hidden>,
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
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<Tree = Model>(pub Tree);

/// A launch takes every row through the tree at once.
impl<'i, 'c> Module<(&'i Input, Caches<'c>)> for ForCausalLM {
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
            .forward(device, (&input.tokens, contexts, &mut layers))
    }
}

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
