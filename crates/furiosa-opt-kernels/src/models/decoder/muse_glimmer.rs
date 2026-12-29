//! Muse Glimmer's language model in block-scaled FP8: rotary sliding layers and unrotated full
//! ones, each a gated attention and a SwiGLU between norms on both sides of their branches.

use super::gemma4::Layers;
use super::rows::{self, Capacity, Each, Every, Together};
use crate::modules::attention::{self, NormalizedQkv, Projection};
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::{self, Greedy};
use crate::modules::transformer::SandwichNorm;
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
pub const PERIOD: usize = 4;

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

/// Heads that nothing rotates.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct NoPosition;

impl<X, Y> Module<(X, Y)> for NoPosition {
    type Output = X;

    fn forward(&self, _: &mut Device, (heads, _): (X, Y)) -> X {
        heads
    }
}

/// A token lookup whose rows pass a norm of their own.
#[derive(DeviceSend)]
pub struct NormalizedEmbedding<Embedding, Norm>(pub Embedding, pub Norm);

impl<Args, Embedded, O, Embedding, Norm> Module<Args> for NormalizedEmbedding<Embedding, Norm>
where
    Embedding: Module<Args, Output = Embedded>,
    Norm: for<'e> Module<&'e Embedded, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, args: Args) -> O {
        let embedded = self.0.forward(&mut *device, args);
        self.1.forward(device, &embedded)
    }
}

/// A norm of the queries whose rows then scale by one factor.
#[derive(DeviceSend)]
pub struct ScaledQueryNorm<Norm, Scale>(pub Norm, pub Scale);

impl<I, Normalized, O, Norm, Scale> Module<I> for ScaledQueryNorm<Norm, Scale>
where
    Norm: Module<I, Output = Normalized>,
    Scale: for<'n> Module<&'n Normalized, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let normalized = self.0.forward(&mut *device, input);
        self.1.forward(device, &normalized)
    }
}

/// A projection of the attention's input through an activation.
#[derive(DeviceSend)]
pub struct ActivatedGate<Gate, Activation>(pub Gate, pub Activation);

impl<I, Projected, O, Gate, Activation> Module<I> for ActivatedGate<Gate, Activation>
where
    Gate: Module<I, Output = Projected>,
    Activation: for<'p> Module<&'p Projected, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.0.forward(&mut *device, input);
        self.1.forward(device, &projected)
    }
}

/// An attention whose heads multiply by a gate of its input before they project.
#[derive(DeviceSend)]
pub struct GatedAttention<Attention, Gate, Multiply, Project> {
    pub attention: Attention,
    pub gate: Gate,
    pub multiply: Multiply,
    pub project: Project,
}

impl<'x, 's, X, Heads, GateOut, Gated, O, AttentionState, Attention, Gate, Multiply, Project, Env>
    Module<(&'x X, Env, &'s mut AttentionState)>
    for GatedAttention<Attention, Gate, Multiply, Project>
where
    Attention: Module<(&'x X, Env, &'s mut AttentionState), Output = Heads>,
    Gate: Module<&'x X, Output = GateOut>,
    Multiply: for<'a> Module<(&'a Heads, &'a GateOut), Output = Gated>,
    Project: for<'g> Module<&'g Gated, Output = O>,
{
    type Output = O;

    fn forward(
        &self,
        device: &mut Device,
        (input, env, attention): (&'x X, Env, &'s mut AttentionState),
    ) -> O {
        let heads = self
            .attention
            .forward(&mut *device, (input, env, attention));
        let gate = self.gate.forward(&mut *device, input);
        let gated = self.multiply.forward(&mut *device, (&heads, &gate));
        self.project.forward(device, &gated)
    }
}

/// A layer whose heads turn by `Position`.
type Layer<Position> = SandwichNorm<
    GatedAttention<
        attention::Cached<
            NormalizedQkv<
                Projection<
                    Heads<Queries, QueryWidth<4096>>,
                    Heads<KvHeads, KvWidth>,
                    Heads<KvHeads, KvWidth>,
                >,
                ScaledQueryNorm<Rms<(), Scalar>, Scale<Scalar>>,
                Rms<(), Scalar>,
            >,
            Position,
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
        >,
        ActivatedGate<Linear<Hidden, QueryWidth<4096>>, Sigmoid>,
        Multiply,
        Linear<QueryWidth<4096>, Hidden>,
    >,
    Glu<
        Linear<Hidden, Intermediate>,
        Silu,
        Linear<Hidden, Intermediate>,
        Multiply,
        Linear<Intermediate, Hidden>,
    >,
    Rms<Centered<HbmTensor<bf16, Chip, m![Hidden]>>, Scalar>,
    Add,
>;

/// Source: vLLM `vllm/model_executor/models/muse_glimmer.py`.
/// The causal model. The head's logits are neither scaled nor soft-capped: both
/// keep their order, and a launch returns each row's greatest.
pub type Model = language::CausalLm<
    NormalizedEmbedding<Together<Embedding<Vocabulary, Hidden, Chip, Table>>, Rms<(), Scalar>>,
    Layers<[Layer<Each<Rotary<Head>>>; SLIDING], [Layer<NoPosition>; FULL]>,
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

    #[inline]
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
