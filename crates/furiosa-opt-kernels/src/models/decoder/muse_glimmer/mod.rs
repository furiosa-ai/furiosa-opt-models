//! Muse Glimmer's language model in block-scaled FP8: rotary sliding layers and unrotated full
//! ones, each a gated attention and a SwiGLU between norms on both sides of their branches, up to
//! 64 rows a launch.

use super::gemma4::Layers;
use crate::Module;
use crate::functional::activation;
use crate::functional::attention::geometry::QueryGroups;
use crate::functional::attention::{Strategy, geometry};
use crate::functional::normalization::Centered;
use crate::functional::rotary::Rotation;
use crate::models::decoder::rows::{Capacity, Each, Every, Together};
use crate::models::decoder::{Input, rows};
use crate::modules::activation::Silu;
use crate::modules::attention::dot_product::DotProduct;
use crate::modules::attention::{NormalizedQkv, Projection};
use crate::modules::elementwise::{Add, Multiply, Scale};
use crate::modules::feedforward::glu::Glu;
use crate::modules::identity::First;
use crate::modules::indexing::Scatter;
use crate::modules::language::{Argmax, Embedding, Greedy};
use crate::modules::linear;
use crate::modules::normalization::RmsNorm;
use crate::modules::rotary::Rotary;
use crate::modules::shape::Reshape;
use crate::modules::transformer::SandwichNorm;
use crate::modules::{attention, language};
use crate::primitives::{Transport, contramap};
use crate::tensor::cache::Blocks;
use crate::tensor::layout::Sixteen;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::quantization::{BlockScales, Quantization, Scaled};
use crate::tensor::scalar::F32;
use crate::tensor::{Chip, Parameter};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

mod schedule;

axes![
    Batch = 64, // the rows of a launch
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
pub type QueryWidth = geometry::QueryWidth<4096>;

/// Rows that attend together at most.
pub type Pass = Sixteen;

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

type Linear<I, O> = Together<
    Scaled<
        HbmTensor<f8e4m3, Chip, m![O, I]>,
        HbmTensor<f32, Chip, BlockScales<I, O>>,
        { Quantization::FP8_BLOCK },
    >,
>;
type Heads<Count, Width> =
    super::ProjectedHeads<Linear<Hidden, Width>, m![{ Symbol<Every<Count>> }, Head]>;
type Table = Parameter<m![Vocabulary, Hidden], Chip, HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>>;
type Scalar = HbmTensor<f32, Chip, m![1 # 8]>;

/// A token lookup whose rows pass a norm of their own.
#[derive(DeviceSend, Transfer)]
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
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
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
#[derive(DeviceSend, Transfer)]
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
#[derive(DeviceSend, Transfer)]
pub struct GatedAttention<Attention, Gate, Multiply, Project> {
    #[transfer(flatten)]
    pub attention: Attention,
    pub gate_proj: Gate,
    #[transfer(flatten)]
    pub multiply: Multiply,
    pub o_proj: Project,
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
        let gate = self.gate_proj.forward(&mut *device, input);
        let gated = self.multiply.forward(&mut *device, (&heads, &gate));
        self.o_proj.forward(device, &gated)
    }
}

/// A layer whose heads turn by `Position`.
type Layer<Position> = SandwichNorm<
    GatedAttention<
        attention::Attention<
            attention::Positioned<
                NormalizedQkv<
                    Projection<
                        Heads<Queries, QueryWidth>,
                        Heads<KvHeads, KvWidth>,
                        Heads<KvHeads, KvWidth>,
                    >,
                    ScaledQueryNorm<RmsNorm<Head, Scalar, Chip, ()>, Scale<Scalar>>,
                    RmsNorm<Head, Scalar, Chip, ()>,
                >,
                Position,
            >,
            attention::KeyValue<Each<Scatter>, ()>,
            Each<
                DotProduct<
                    PhantomData<(KvHeads, QueryGroups<16>, Head)>,
                    F32<{ geometry::scale(Head::SIZE) }>,
                    { Strategy::Windows },
                >,
            >,
            Reshape<m![Capacity, QueryWidth]>,
        >,
        ActivatedGate<Linear<Hidden, QueryWidth>, Sigmoid>,
        Multiply,
        Linear<QueryWidth, Hidden>,
    >,
    Glu<
        Linear<Hidden, Intermediate>,
        Silu,
        Linear<Hidden, Intermediate>,
        Multiply,
        Linear<Intermediate, Hidden>,
    >,
    RmsNorm<Hidden, Scalar, Chip, Centered<HbmTensor<bf16, Chip, m![Hidden]>>>,
    Add,
>;

/// Source: vLLM `vllm/model_executor/models/muse_glimmer.py`.
/// The causal model. The head's logits are neither scaled nor soft-capped: both
/// keep their order, and a launch returns each row's greatest.
pub type Model = language::Decoder<
    NormalizedEmbedding<
        Together<Embedding<Vocabulary, Hidden, Chip, Table>>,
        RmsNorm<Hidden, Scalar, Chip, ()>,
    >,
    Layers<[Layer<Each<Rotary<Head>>>; SLIDING], [Layer<First>; FULL]>,
    RmsNorm<
        Hidden,
        F32<EPSILON>,
        Chip,
        Parameter<m![Hidden], Chip, HbmTensor<bf16, Chip, m![Hidden]>>,
    >,
    Together<
        Greedy<
            Hidden,
            Padded,
            linear::Linear<
                HbmTensor<bf16, Chip, m![Padded, Hidden]>,
                HbmTensor<f32, Chip, m![Padded]>,
            >,
            Argmax<Padded, Chip, HbmTensor<i32, Chip, m![Padded]>>,
        >,
    >,
>;

/// The checkpoint's language model.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<Tree = Model>(pub Tree);

/// A launch takes eight rows at a time through the tree. Rows of one prompt read the keys of those
/// before them, which an earlier tile has written.
impl<'i, 'c> Module<(&'i Input<Operands, Batch>, Caches<'c>)> for ForCausalLM {
    type Output = Tokens;

    #[inline]
    fn forward(
        &self,
        device: &mut Device,
        (input, (sliding, full)): (&'i Input<Operands, Batch>, Caches<'c>),
    ) -> Tokens {
        let live = Live::<(), Batch>::read(&input.live);
        let rows = &input.attention.rows;
        let mut chosen = Tokens::new();
        for tile in 0..live.count::<Capacity>() {
            let within = live.within::<Capacity>(tile);
            let rotation = rows::turns(&rows.rotation, tile);
            let (own, global) = (rows.sliding.tile(tile), rows.full.tile(tile));
            let contexts = (&own.context(&rotation, within), &global.context((), within));
            let mut layers = (sliding.each_mut(), full.each_mut());
            let ids = rows::ids(&input.tokens, tile);
            let tokens = self.0.forward(&mut *device, (&ids, contexts, &mut layers));
            contramap::<_, { Transport::Tdma }, (), _>(
                device,
                (
                    // SAFETY: a tile's rows are eight of the launch's in order.
                    unsafe { tokens.view().reshape::<Chip, m![Batch % 8]>() },
                    chosen
                        .view_mut()
                        .tile::<m![Batch / 8], 1, m![Batch / 8 = 1 #{!} (Batch / 8), Batch % 8]>(
                            tile,
                        ),
                ),
            );
        }
        chosen
    }
}

/// What the attention of a launch's rows reads, and the most windows after its first that a row of each sixteen attends:
/// of the sliding layers, then of the full ones.
#[derive(DeviceSend)]
pub struct Operands {
    pub rows: rows::Operands<Rotation<Head, Chip, Batch>, SlidingWindows, FullWindows, Batch>,
    pub longest: [HbmTensor<i32, Chip, m![Batch / Pass]>; 2],
}

/// The sliding layers' caches and the full ones', each in layer order.
pub type Caches<'c> = (
    &'c mut [Blocks<KvHeads, Head>; SLIDING],
    &'c mut [Blocks<KvHeads, Head>; FULL],
);

/// Each row's next token; rows past the live ones are unspecified.
pub type Tokens = HbmTensor<i32, Chip, m![Batch]>;

/// 1 / (1 + exp(-x)), preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Sigmoid;

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&HbmTensor<D, Chips, S>> for Sigmoid
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::sigmoid(device, input)
    }
}
