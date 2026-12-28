//! Muse Glimmer's language model in block-scaled FP8: rotary sliding layers and unrotated full
//! ones, each a gated attention and a SwiGLU between norms on both sides of their branches.

use super::catalog::MuseGlimmerForCausalLM;
use super::rows::{self, Capacity, Each, Every, Together};
use crate::modules::attention::Projection;
use crate::modules::feedforward::glu::Glu;
use crate::modules::generic::{Branch, Named};
use crate::modules::language::Greedy;
use crate::ops::functional::activation::elementwise::add::Add;
use crate::ops::functional::activation::elementwise::multiply::{Multiply, Scale};
use crate::ops::functional::activation::{Sigmoid, Silu};
use crate::ops::functional::attention::geometry::{self, QueryGroups, QueryWidth};
use crate::ops::functional::attention::{Attention, Strategy};
use crate::ops::functional::embedding::Embedding;
use crate::ops::functional::embedding::scatter::Scatter;
use crate::ops::functional::linear::Affine;
use crate::ops::functional::linear::argmax::Argmax;
use crate::ops::functional::normalization::{Centered, PerRow, Rms, RmsNorm};
use crate::ops::functional::rotary::{Rotary, Rotation};
use crate::tensor::Weight;
use crate::tensor::cache::Blocks;
use crate::tensor::live::Live;
use crate::tensor::mapping::Reshape;
use crate::tensor::parallel::Chip;
use crate::tensor::quant::BlockScaled;
use crate::tensor::quant::fp8::{Block, Scales};
use crate::tensor::scalar::F32;
use crate::{Module, Optimized};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

axes![
    Intermediate = 19968,
    Vocabulary = 202048,
    Padded = 202752, // vocabulary rows the head computes, a whole number of its passes
    Queries = 32,
    KvHeads = 2,
    KvWidth = 256,
    Head = 128,
    SlidingWindows = 5, // 512-token windows that hold any 2048 positions of whole blocks
    FullWindows = 256,
];

pub type Hidden = geometry::Hidden<6656>;

/// The sliding layers' attention group, and the full ones', whose heads nothing rotates.
pub type SlidingGroup =
    super::Group<KvHeads, Head, QueryGroups<16>, QueryWidth<4096>, KvWidth, Head, SlidingWindows>;
pub type FullGroup =
    super::Group<KvHeads, Head, QueryGroups<16>, QueryWidth<4096>, KvWidth, Head, FullWindows>;

/// Layers whose rows attend [`WINDOW`] positions, and those that attend all of them.
pub const SLIDING: usize = 39;
pub const FULL: usize = 13;

/// Every fourth layer attends all positions.
pub const ORDER: &[Branch] = &Branch::periodic::<{ SLIDING + FULL }>(4);

/// Positions a row of a sliding layer attends, its own among them.
pub const WINDOW: usize = 2048;

pub const THETA: f32 = 500_000.0;

/// The epsilon of the final norm, as FP32 bits.
pub const EPSILON: usize = 1e-5_f32.to_bits() as usize;

type Linear<I, O> = Together<BlockScaled<I, O, f8e4m3, f32, Scales<I, O>, Block, Chip>>;
type Heads<Count, Width> =
    super::ProjectedHeads<Linear<Hidden, Width>, m![{ Symbol<Every<Count>> }, Head]>;
type Table = Weight<m![Vocabulary, Hidden], Chip, HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>>;
type Scalar = HbmTensor<f32, Chip, m![1 # 8]>;

/// The causal model. The head's logits are neither scaled nor soft-capped: both
/// keep their order, and a launch returns each row's greatest.
pub type Model = MuseGlimmerForCausalLM<
    Named<"embed_tokens", Together<Embedding<Vocabulary, Hidden, Chip, Table>>>,
    Rms<(), Scalar>,
    Projection<
        Named<"q_proj", Heads<Queries, QueryWidth<4096>>>,
        Named<"k_proj", Heads<KvHeads, KvWidth>>,
        Named<"v_proj", Heads<KvHeads, KvWidth>>,
    >,
    Rms<(), Scalar>,
    Scale<Scalar>,
    Each<Rotary<Head>>,
    Each<Scatter>,
    (),
    Each<
        Attention<
            PhantomData<(KvHeads, QueryGroups<16>, Head)>,
            F32<{ geometry::scale(Head::SIZE) }>,
            { Strategy::Windows },
        >,
    >,
    Reshape<m![Capacity, { Symbol<QueryWidth<4096>> }]>,
    Named<"gate_proj", Linear<Hidden, QueryWidth<4096>>>,
    Sigmoid,
    Multiply,
    Named<"o_proj", Linear<QueryWidth<4096>, Hidden>>,
    Glu<
        Linear<Hidden, Intermediate>,
        Silu,
        Linear<Hidden, Intermediate>,
        Multiply,
        Linear<Intermediate, Hidden>,
    >,
    Rms<Centered<HbmTensor<bf16, Chip, m![Hidden]>>, Scalar>,
    Add,
    PerRow<
        RmsNorm<Hidden, EPSILON, Chip, Weight<m![Hidden], Chip, HbmTensor<bf16, Chip, m![Hidden]>>>,
    >,
    Together<
        Greedy<
            Hidden,
            Padded,
            Affine<HbmTensor<bf16, Chip, m![Padded, Hidden]>, HbmTensor<f32, Chip, m![Padded]>>,
            Argmax<Padded, Chip, HbmTensor<i32, Chip, m![Padded]>>,
        >,
    >,
    SLIDING,
    FULL,
    ORDER,
>;

/// The checkpoint's language model.
#[derive(DeviceSend)]
pub struct ForCausalLM<Tree = Model>(pub Tree);

pub type Input = rows::Input<Rotation<Head, Chip, Capacity>, SlidingWindows, FullWindows>;

/// The sliding layers' caches and the full ones', each in layer order.
pub type Caches<'c> = (
    &'c mut [Blocks<KvHeads, Head>; SLIDING],
    &'c mut [Blocks<KvHeads, Head>; FULL],
);

/// Each row's next token; rows past the live ones are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![Capacity]>;

impl<'i, 'c> Module<(&'i Input, Caches<'c>)> for Optimized<&ForCausalLM> {
    type Output = Tokens;

    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input, Caches<'c>),
    ) -> Tokens {
        let live = Live::<(), Capacity>::read(&input.live);
        let contexts = (
            &input.sliding.context(&input.rotation, live),
            &input.full.context((), live),
        );
        let mut layers = (sliding.each_mut(), full.each_mut());
        self.0
            .0
            .forward(device, (&input.tokens, contexts, &mut layers))
    }
}
