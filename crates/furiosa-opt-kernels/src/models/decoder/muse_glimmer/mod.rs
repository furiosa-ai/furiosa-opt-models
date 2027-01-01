//! Muse Glimmer's language model in block-scaled FP8: rotary sliding layers and unrotated full
//! ones, each a gated attention and a SwiGLU between norms on both sides of their branches, up to
//! 64 rows a launch.

use crate::Module;
use crate::functional::activation;
use crate::functional::attention::geometry::{self, QueryGroups};
use crate::functional::attention::table::BlockIndex;
use crate::functional::rotary::Rotation;
use crate::models::decoder::{HeadView, ProjectedHeads};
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
use crate::tensor::quantization::{BlockScales, Quantization, Scaled};
use crate::tensor::scalar::{F32, Float};
use crate::tensor::{
    Chip, Parameter, cache::Blocks, layout::Sixteen, memory::Transfer, prelude::*,
};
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
    Keys = 512,         // the cached keys of a window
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

type Linear<I, O> = Scaled<
    HbmTensor<f8e4m3, Chip, m![O, I]>,
    HbmTensor<f32, Chip, BlockScales<I, O>>,
    { Quantization::FP8_BLOCK },
>;
type Heads<Count, Width> = ProjectedHeads<Linear<Hidden, Width>, HeadView<Count, Head>>;
type Table = Parameter<m![Vocabulary, Hidden], Chip, HbmTensor<bf16, Chip, m![Vocabulary, Hidden]>>;
type Scalar = HbmTensor<f32, Chip, m![1 # 8]>;

/// The sliding and the full attention layers, each kind in checkpoint order: a full layer follows
/// each equal run of sliding ones.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct Layers<Sliding, Full> {
    pub sliding: Sliding,
    pub full: Full,
}

impl<Sliding, Full, const S: usize, const F: usize> Layers<[Sliding; S], [Full; F]> {
    /// Where the checkpoint holds the layers of each kind.
    pub const POSITIONS: ([usize; S], [usize; F]) = {
        assert!(S.is_multiple_of(F));
        let run = S / F;
        let (mut sliding, mut full) = ([0; S], [0; F]);
        let mut at = 0;
        while at < S {
            sliding[at] = at + at / run;
            at += 1;
        }
        let mut at = 0;
        while at < F {
            full[at] = at * (run + 1) + run;
            at += 1;
        }
        (sliding, full)
    };
}

/// A learned gain stored as its offset from one: the norm multiplies by `1 + w`, summed in FP32.
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Centered<W>(pub W);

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
            attention::KeyValue<Scatter, ()>,
            DotProduct<
                PhantomData<(KvHeads, QueryGroups<16>, Head)>,
                F32<{ geometry::scale(Head::SIZE) }>,
            >,
            Reshape<m![QueryWidth]>,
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
        Embedding<Vocabulary, Hidden, Chip, Table>,
        RmsNorm<Hidden, Scalar, Chip, ()>,
    >,
    Layers<[Layer<Rotary<Head>>; SLIDING], [Layer<First>; FULL]>,
    RmsNorm<
        Hidden,
        F32<EPSILON>,
        Chip,
        Parameter<m![Hidden], Chip, HbmTensor<bf16, Chip, m![Hidden]>>,
    >,
    Greedy<
        Hidden,
        Padded,
        linear::Linear<HbmTensor<bf16, Chip, m![Padded, Hidden]>, HbmTensor<f32, Chip, m![Padded]>>,
        Argmax<Padded, Chip, HbmTensor<i32, Chip, m![Padded]>>,
    >,
>;

/// The checkpoint's language model.
#[derive(DeviceSend, Transfer)]
#[transfer(manual)]
pub struct ForCausalLM<Tree = Model>(pub Tree);

/// What the attention of a launch's rows reads: requests' appended tokens, each request's in position
/// order.
#[derive(DeviceSend)]
pub struct Operands {
    pub rotation: Rotation<Head, Chip, Batch>,
    pub sliding: Reads<SlidingWindows>,
    pub full: Reads<FullWindows>,
}

/// Where each row of a launch stands in the cache of one kind of layer: the slot it writes and the
/// blocks it attends over.
#[derive(DeviceSend)]
pub struct Reads<Windows: AxisName> {
    /// The byte offset of the row's own key and value.
    pub slots: HbmTensor<i32, Chip, m![Batch]>,
    /// Block byte offsets in logical window order; every entry names a readable block.
    pub blocks: HbmTensor<i32, Chip, m![Batch, Windows, BlockIndex]>,
    /// Blocks each window reads.
    pub lengths: HbmTensor<i32, Chip, m![Batch, Windows]>,
    /// Additive mask of each key of each window.
    pub bias: HbmTensor<f32, Chip, m![Batch, Windows, Keys]>,
    /// The most windows after its first that a row of each pass attends.
    pub longest: HbmTensor<i32, Chip, m![Batch / Pass]>,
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

impl<D: Float, S: Cells, Chips: M> Module<&HbmTensor<D, Chips, S>> for Sigmoid {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        activation::sigmoid(device, input)
    }
}
