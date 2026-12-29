//! A compiled decoder's geometry and cache support.
//!
//! - A family's published sizes implement [`Geometry`] or, with their attention groups as types,
//!   [`Shape`]; [`Projections`] holds each projection's parameter [`Form`].
//! - A [`Group`]'s `Rotated` axis is the leading coordinates of each head its positions turn.
//! - [`ForCausalLM`], [`ForSequenceClassification`] and [`BaseModel`] are the roots every size
//!   shares; their fields carry Hugging Face's names, so a checkpoint loads into them by name.
//! - A launch runs a [`Model`], [`Base`] or [`Classifier`] over its [`Input`] and its state.

use crate::Module;
#[doc(inline)]
pub use crate::modules::attention::key_value::History;
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::{self, Greedy};
#[doc(inline)]
pub use crate::modules::lora::{RANK, Rank, States};
use crate::modules::parallel::RowParallel;
use crate::modules::{attention, transformer};
use crate::ops;
use crate::ops::attention::Strategy;
#[doc(inline)]
pub use crate::ops::attention::full::paged::{Tiling, chunks::Masks};
use crate::ops::collective::AllGather;
#[doc(inline)]
pub use crate::ops::index::table::{BlockIndex, FIELDS};
#[doc(inline)]
pub use crate::ops::linear::affine::{COLUMNS, Columns};
use crate::ops::linear::{self, fp8};
#[doc(inline)]
pub use crate::ops::pointwise::multiply::Temperature;
use crate::ops::pointwise::multiply::{Multiply, QueryScale};
use crate::ops::rotary;
use crate::tensor::axis;
use crate::tensor::mapping::Reshape;
use crate::tensor::parallel::Chip;
use crate::tensor::{
    axis::Single,
    memory::{Hbm, Layered, Memory, StackedMemory},
    parallel::{Parallel, Parallelism},
    scalar::F32,
};
use furiosa_opt_std::prelude::*;
use std::fmt::{self, Debug};
use std::marker::PhantomData;
#[doc(hidden)]
pub use step::{
    Adapted, Adapter, Body, Context, Layer, Operands, Over, Positions, Selection, Selections,
    Stack, State, Terms, Waves, Work, adapted,
};
pub use step::{Base, Capacity, Classifier, Ids, Input, Model, Scores, Tokens, Values};

pub mod bamba;
pub mod deepseek_v2;
pub mod gemma4;
pub mod llama;
pub mod mamba;
pub mod mamba2;
pub mod mistral;
pub mod mixtral;
pub mod olmoe;
pub mod qwen3;
pub mod qwen3_moe;
mod step;

axes![
    KvHeads = 8,
    Head = 128,
    Chunks = 80,
    PaddedVocabulary = 152064
];

/// `N` windows of 512 cached keys: the history a row attends at most, for a model compiled for
/// another context than the shared [`Chunks`].
#[derive(Clone, Debug)]
pub struct Windows<const N: usize>;

impl<const N: usize> AxisName for Windows<N> {
    const NAME: Ident = Ident::new("Windows");
    const SIZE: usize = N;
}

/// A published size of an attention decoder: its axes and the config values its type fixes.
pub trait Geometry {
    /// Features of a row: `hidden_size`.
    type Hidden: AxisName;

    /// Features of the feed-forward: `intermediate_size`.
    type Intermediate: AxisName;

    /// Rows of the embedding and of the head as compiled: `vocab_size` tokens at most.
    type Vocabulary: AxisName;

    /// Key and value heads: `num_key_value_heads`.
    type KvHeads: AxisName;

    /// Query heads each key and value head serves: `num_attention_heads / num_key_value_heads`.
    type Groups: AxisName;

    /// Features of a head: `head_dim`.
    type Head: AxisName;

    /// Features of every query head together: `num_attention_heads * head_dim`.
    type Queries: AxisName;

    /// `num_hidden_layers` layers of `L`.
    type Layers<L>;

    /// A norm of `W` features of memory `Space` with the size's `rms_norm_eps`.
    type Norm<W: AxisName, Space: Memory>;

    /// The hub spelling of the size, as `"0.6B"`.
    const SIZE: &'static str;

    /// The model type whose classes the size is of, as `"qwen3"`.
    const MODEL_TYPE: &'static str;

    /// `num_hidden_layers`.
    const LAYERS: usize;

    /// `rms_norm_eps`, as the bits of the FP32 nearest to it.
    const EPSILON: usize;

    /// `tie_word_embeddings`: the head reads the embedding's table.
    const TIED_EMBEDDINGS: bool;
}

/// A causal language model of size `G` whose projections hold form `P`: the base model, then the
/// head that reads its rows.
#[derive(DeviceSend)]
pub struct ForCausalLM<G: Geometry, Model, Head, P = form::Affine> {
    size: PhantomData<G>,
    /// The form of the body's projections, by which a line's scope admits a checkpoint.
    form: PhantomData<P>,
    pub model: Model,
    pub lm_head: Head,
}

impl<G: Geometry, Model, Head, P> ForCausalLM<G, Model, Head, P> {
    pub const fn new(model: Model, lm_head: Head) -> Self {
        Self {
            size: PhantomData,
            form: PhantomData,
            model,
            lm_head,
        }
    }
}

impl<G: Geometry, Model: fmt::Debug, Head: fmt::Debug, P> fmt::Debug
    for ForCausalLM<G, Model, Head, P>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForCausalLM")
            .field("model", &self.model)
            .field("lm_head", &self.lm_head)
            .finish()
    }
}

/// The base model of size `G` whose projections hold form `P`: the body, and the constants that
/// prepare each call's attention context.
#[derive(DeviceSend)]
pub struct BaseModel<G: Geometry, Body, Rotary, P = form::Affine> {
    size: PhantomData<G>,
    /// The form of the body's projections, by which a line's scope admits a checkpoint.
    form: PhantomData<P>,
    pub body: Body,
    pub rotary_emb: Rotary,
}

impl<G: Geometry, Body, Rotary, P> BaseModel<G, Body, Rotary, P> {
    pub const fn new(body: Body, rotary_emb: Rotary) -> Self {
        Self {
            size: PhantomData,
            form: PhantomData,
            body,
            rotary_emb,
        }
    }
}

impl<G: Geometry, Body: fmt::Debug, Rotary: fmt::Debug, P> fmt::Debug
    for BaseModel<G, Body, Rotary, P>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BaseModel")
            .field("body", &self.body)
            .field("rotary_emb", &self.rotary_emb)
            .finish()
    }
}

/// A sequence classifier of size `G` whose projections hold form `P`: the base model, then the
/// scores of its last row.
#[derive(DeviceSend)]
pub struct ForSequenceClassification<G: Geometry, Model, Score, P = form::Affine> {
    size: PhantomData<G>,
    /// The form of the body's projections, by which a line's scope admits a checkpoint.
    form: PhantomData<P>,
    pub model: Model,
    pub score: Score,
}

impl<G: Geometry, Model, Score, P> ForSequenceClassification<G, Model, Score, P> {
    pub const fn new(model: Model, score: Score) -> Self {
        Self {
            size: PhantomData,
            form: PhantomData,
            model,
            score,
        }
    }
}

impl<G: Geometry, Model: fmt::Debug, Score: fmt::Debug, P> fmt::Debug
    for ForSequenceClassification<G, Model, Score, P>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForSequenceClassification")
            .field("model", &self.model)
            .field("score", &self.score)
            .finish()
    }
}

/// One Qwen2 decoder layer.
pub type Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add> =
    transformer::PreNorm<
        attention::Cached<Qkv, Position, Write, Read, Attend, Project>,
        Mlp,
        Norm,
        Add,
    >;

/// Source: vLLM `vllm/model_executor/models/qwen2.py`.
pub type Qwen2ForCausalLM<
    Embedding,
    Qkv,
    Position,
    Write,
    Read,
    Attend,
    Project,
    Mlp,
    Norm,
    Add,
    Head,
    const DEPTH: usize,
> = language::Decoder<
    Embedding,
    [Qwen2Layer<Qkv, Position, Write, Read, Attend, Project, Mlp, Norm, Add>; DEPTH],
    Norm,
    Head,
>;

/// How a decode call of a model is compiled today, by the model's size: the rows of a call, the
/// history each row attends, and the envelope one launch of the model is compiled for.
pub trait Decode {
    /// The rows a call runs at most when each attends its whole history as a work item.
    type Rows: AxisName;
    /// The 512-key windows of history a row attends at most: the context the model is compiled
    /// for.
    type Windows: AxisName;
    /// The rows of a launch; a runtime count of them is live.
    type Capacity: AxisName;
    /// The rows attention reads and writes: a chunk's last query tile reaches up to one tile past
    /// the launch's rows.
    type Reach: AxisName;
    /// The prompt chunks of a launch.
    type Sequences: AxisName;
    /// The rotary tiles of a launch's rows.
    type Slots: AxisName;
}

/// The rows one call runs, one or an envelope whose live rows the call counts; it selects the views
/// a composition's leaves take them in and the vocabulary head that reads them.
pub trait Envelope: AxisName {
    /// `Queries` query heads of `Head` coordinates, `Groups` of them for each of `Heads` key/value
    /// heads, as one projection's features are read.
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName>: M;

    /// The vocabulary head of a decoder of geometry `G` on the chips of `P`.
    type Head<G: Shape, P: Parallelism>;
}

/// One row reads its query heads in projection order, and its head scores the checkpoint's tokens
/// on every chip of the placement.
impl Envelope for Single {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Queries, Head];

    type Head<G: Shape, P: Parallelism> = Logits<<G as Shape>::Hidden, <G as Shape>::Vocabulary, P>;
}

/// Several rows hold each key/value head's query heads together, as their attention reads them;
/// their head projects onto the compiled vocabulary and selects among the checkpoint's tokens.
impl<const N: usize> Envelope for axis::Rows<N> {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Heads, Groups, Head];

    type Head<G: Shape, P: Parallelism> = Greedy<<G as Shape>::Hidden, <G as Shape>::Compiled>;
}

/// Projects each chip's part of the vocabulary and gathers the parts on every chip of `P`.
#[derive(DeviceSend)]
pub struct GatheredLogits<Projection, P = Parallel<1>> {
    pub projection: Projection,
    placement: PhantomData<P>,
}

impl<Projection, P> GatheredLogits<Projection, P> {
    pub const fn new(projection: Projection) -> Self {
        Self {
            projection,
            placement: PhantomData,
        }
    }
}

impl<Projection: Debug, P> Debug for GatheredLogits<Projection, P> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GatheredLogits")
            .field("projection", &self.projection)
            .finish()
    }
}

impl<I, O, Projection, P> Module<I> for GatheredLogits<Projection, P>
where
    Projection: Module<I>,
    AllGather<P>: Module<Projection::Output, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let partial = self.projection.forward(&mut *device, input);
        AllGather::<P>::default().forward(device, partial)
    }
}

/// Each row's scores of the `Vocabulary` tokens: each chip of `P` projects its part, and the parts
/// gather on every chip.
pub type Logits<Hidden, Vocabulary, P = Parallel<1>> = GatheredLogits<
    linear::Affine<
        HbmTensor<
            bf16,
            <P as Parallelism>::Chip,
            m![{ Symbol<<P as Parallelism>::Local<Vocabulary>> }, Hidden],
        >,
        (),
    >,
    P,
>;

/// What each row's queries pass after their rotation: nothing, or [`QueryScale`], which
/// multiplies them by the temperature of the row's position.
pub trait Query: 'static {
    /// The position op of a group that positions its queries and keys with `Op`.
    type Position<Op>;

    /// What the op reads from the checkpoint: nothing, or the temperature of every position.
    type Parameter: Copy + Send + Debug;

    /// The parameter of a checkpoint that declares `temperature`; a temperature the op does not
    /// read, or a missing one it does, is refused.
    fn bind(temperature: Option<Temperature>) -> Result<Self::Parameter, crate::Error>;
}

impl Query for () {
    type Position<Op> = Op;

    type Parameter = ();

    fn bind(temperature: Option<Temperature>) -> Result<(), crate::Error> {
        match temperature {
            None => Ok(()),
            Some(temperature) => Err(crate::Error::Unsupported(format!(
                "found query temperature {temperature:?}, compiled unscaled queries"
            ))),
        }
    }
}

impl Query for QueryScale {
    type Position<Op> = Scaled<Op>;

    type Parameter = Temperature;

    fn bind(temperature: Option<Temperature>) -> Result<Temperature, crate::Error> {
        temperature.ok_or_else(|| {
            crate::Error::Unsupported(
                "found no query temperature, compiled queries that scale by one".into(),
            )
        })
    }
}

/// Positions queries and keys with `Op`, then scales the queries by their rows' temperatures: the
/// positions hold the rotation's operand, then the temperatures.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Scaled<Op>(pub Op);

impl<'x, Q, K, R, T, Y, Z, Op> Module<((Q, K), &'x (R, T))> for Scaled<Op>
where
    Op: Module<((Q, K), &'x R), Output = Y>,
    QueryScale: Module<(Y, &'x T), Output = Z>,
{
    type Output = Z;

    fn forward(
        &self,
        device: &mut Device,
        (heads, (rotation, temperatures)): ((Q, K), &'x (R, T)),
    ) -> Z {
        let rotated = self.0.forward(&mut *device, (heads, rotation));
        QueryScale.forward(device, (rotated, temperatures))
    }
}

/// One attention group: `Heads` key/value heads of `Head`, `Groups` query heads each, both
/// projection widths, each head's `Rotated` axis and the `Windows` of cache blocks a row reads.
pub struct Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>(
    PhantomData<(Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows)>,
);

marker!(
    [Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows]
    Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>
);

/// A [`Group`]'s axes by role.
pub trait Attention: 'static {
    type Heads: AxisName;
    type Head: AxisName;
    type Groups: AxisName;
    type QueryWidth: AxisName;
    type KvWidth: AxisName;
    /// The leading coordinates of each head that rotary positions turn.
    type Rotated: AxisName;
    type Windows: AxisName;

    /// Whether the widths are the head products the attention kernels assume.
    const CONSISTENT: bool = Self::Groups::SIZE * Self::Heads::SIZE * Self::Head::SIZE
        == Self::QueryWidth::SIZE
        && Self::Heads::SIZE * Self::Head::SIZE == Self::KvWidth::SIZE
        && Self::Rotated::SIZE <= Self::Head::SIZE
        && Self::Windows::SIZE > 0;
}

impl<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows> Attention
    for Group<Heads, Head, Groups, QueryWidth, KvWidth, Rotated, Windows>
where
    Heads: AxisName,
    Head: AxisName,
    Groups: AxisName,
    QueryWidth: AxisName,
    KvWidth: AxisName,
    Rotated: AxisName,
    Windows: AxisName,
{
    type Heads = Heads;
    type Head = Head;
    type Groups = Groups;
    type QueryWidth = QueryWidth;
    type KvWidth = KvWidth;
    type Rotated = Rotated;
    type Windows = Windows;
}

/// A published size of a decoder of one or two attention groups: its hidden, feed-forward and
/// vocabulary widths, its query head count and its groups; one group is both `First` and `Second`.
pub trait Shape: 'static {
    type Hidden: AxisName;
    type Intermediate: AxisName;
    type Vocabulary: AxisName;
    /// The checkpoint's tokens, then the zero rows that let the head tile.
    type Compiled: AxisName;
    type Queries: AxisName;
    type First: Attention;
    type Second: Attention;

    /// Whether each group's widths are the products the attention kernels assume and each
    /// group's key/value heads, times their query groups, are the decoder's query heads.
    const CONSISTENT: bool = Self::First::CONSISTENT
        && Self::Second::CONSISTENT
        && <Self::First as Attention>::Heads::SIZE * <Self::First as Attention>::Groups::SIZE
            == Self::Queries::SIZE
        && <Self::Second as Attention>::Heads::SIZE * <Self::Second as Attention>::Groups::SIZE
            == Self::Queries::SIZE;
}

/// A projection's parameter form: the leaf that projects `In`-wide rows to `Out` features of
/// scalar `D` on chips `Chips`, its weight's stored values held as `V` and its other leaves in
/// memory `Space`. A form without a scalar or chip choice ignores them.
pub trait Form: 'static {
    /// The scalar a weight stores its values in: BF16 values, or the codes its scales restore.
    type Stored: MaterializableScalar;

    type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V>;
}

/// A [`Form`] that also binds the six projections of a head-major decoder layer, each over the
/// axes it projects and the memory `Space` of its leaves.
pub trait HeadMajorForm: Form {
    /// The projection of `Hidden` rows to `Heads` query heads of `Head` features.
    type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory>;

    /// The projection of `Hidden` rows to `Heads` key heads of `Head` features.
    type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory>;

    /// The projection of `Hidden` rows to `Heads` value heads of `Head` features.
    type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory>;

    /// The projection of the attended `Queries` features back to `Hidden` rows.
    type Output<Queries: AxisName, Hidden: AxisName, Space: Memory>;

    /// The packed gate and up projections of `Hidden` rows to `Intermediate` features each.
    type GateUp<Hidden: AxisName, Intermediate: AxisName, Space: Memory>;

    /// The projection of `Intermediate` features back to `Hidden` rows.
    type Down<Hidden: AxisName, Intermediate: AxisName, Space: Memory>;
}

/// The projection in form `F` whose weight a checkpoint stores as one `[Out, In]` tensor, every
/// leaf in memory `Space`.
pub type Projection<F, In, Out, D = bf16, Chips = Chip, Space = Hbm> = <F as Form>::Of<
    In,
    Out,
    D,
    Chips,
    Space,
    <Space as Memory>::Tensor<<F as Form>::Stored, Chips, m![Out, In]>,
>;

pub(crate) trait SliceForm: HeadMajorForm {
    fn query<
        Hidden: AxisName,
        Heads: AxisName,
        Head: AxisName,
        Space: StackedMemory,
        const N: usize,
    >(
        from: &Self::Query<Hidden, Heads, Head, Layered<N, Space>>,
        index: usize,
    ) -> Self::Query<Hidden, Heads, Head, Hbm>;

    fn key<
        Hidden: AxisName,
        Heads: AxisName,
        Head: AxisName,
        Space: StackedMemory,
        const N: usize,
    >(
        from: &Self::Key<Hidden, Heads, Head, Layered<N, Space>>,
        index: usize,
    ) -> Self::Key<Hidden, Heads, Head, Hbm>;

    fn value<
        Hidden: AxisName,
        Heads: AxisName,
        Head: AxisName,
        Space: StackedMemory,
        const N: usize,
    >(
        from: &Self::Value<Hidden, Heads, Head, Layered<N, Space>>,
        index: usize,
    ) -> Self::Value<Hidden, Heads, Head, Hbm>;

    fn output<Queries: AxisName, Hidden: AxisName, Space: StackedMemory, const N: usize>(
        from: &Self::Output<Queries, Hidden, Layered<N, Space>>,
        index: usize,
    ) -> Self::Output<Queries, Hidden, Hbm>;

    fn gate_up<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
        from: &Self::GateUp<Hidden, Intermediate, Layered<N, Space>>,
        index: usize,
    ) -> Self::GateUp<Hidden, Intermediate, Hbm>;

    fn down<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
        from: &Self::Down<Hidden, Intermediate, Layered<N, Space>>,
        index: usize,
    ) -> Self::Down<Hidden, Intermediate, Hbm>;
}

/// The projection parameter forms a checkpoint can store.
pub mod form {
    use super::{
        Form, HeadMajorForm, Layered, Memory, PhantomData, Projection, SliceForm, StackedMemory,
        fp8, linear,
    };
    use crate::ops::linear::{output, query};
    use crate::ops::swiglu;
    use crate::tensor;
    use crate::tensor::Weight;
    use crate::tensor::memory::Hbm;
    use crate::tensor::parallel::Chip;
    use crate::tensor::quant::BlockScaled as BlockWeight;
    use crate::tensor::quant::fp8::{Block, Cancelled, Scales};
    use crate::tensor::quant::nvfp4::{self, Early, Late, Summed, W4A4, W4A16};
    use furiosa_opt_std::prelude::*;

    /// BF16 weights.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Affine;

    /// BF16 weights stored over the full input and output axes of a sharded projection.
    pub struct ShardedAffine<WholeIn, WholeOut>(PhantomData<fn() -> (WholeIn, WholeOut)>);

    marker!([WholeIn, WholeOut] ShardedAffine<WholeIn, WholeOut>);

    impl<WholeIn: AxisName, WholeOut: AxisName> Form for ShardedAffine<WholeIn, WholeOut> {
        type Stored = bf16;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            linear::Affine<linear::sharded::Sharded<In, Out, WholeIn, WholeOut, Chips, Space>, ()>;
    }

    /// FP8 weights with one FP32 scale per output channel.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct ChannelScaled;

    /// Native channel-scaled E4M3 weights and dynamically quantized complete-token activations.
    /// Runtime token scales remain FP32; this is distinct from the undeclared W8A16 form above.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TokenScaled;

    /// FP8 weights and activations with static per-tensor scales.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct TensorScaled;

    /// FP8 weights with one scale per 128 x 128 block, and activations that quantize per 128
    /// inputs at run time.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct BlockScaled;

    /// FP4 weights with per-16 FP8 block scales and one global scale.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Nvfp4;

    /// [`Nvfp4`]'s weights under the experimental summed contract: a row's FP32 sum divides by the
    /// global scale, so no coefficient rounds to BF16. Opt in by naming it in place of [`Nvfp4`];
    /// it projects one row at a time so far, the live rows of a launch a todo.
    #[doc(hidden)]
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct Nvfp4Summed;

    /// FP4 weights with per-16 FP8 block scales under a late FP32 tensor scale, whose inputs enter
    /// in form `A`: quantized at run time as the weights are, or as the BF16 they are.
    pub struct Nvfp4BlockScaled<A = W4A4>(PhantomData<A>);

    marker!([A] Nvfp4BlockScaled<A>);

    impl Form for Affine {
        type Stored = bf16;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            linear::Affine<V, ()>;
    }

    impl HeadMajorForm for Affine {
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            linear::Affine<Space::Tensor<bf16, Chip, m![Heads, Head, Hidden]>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            linear::Affine<Space::Tensor<bf16, Chip, m![Heads, Head, Hidden]>, ()>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Key<Hidden, Heads, Head, Space>;
        type Output<Queries: AxisName, Hidden: AxisName, Space: Memory> =
            linear::Affine<Space::Tensor<bf16, Chip, m![Hidden, Queries]>, ()>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, Space: Memory> = linear::Linear<
            Hidden,
            swiglu::GateUp<Intermediate>,
            Chip,
            Space::Tensor<bf16, Chip, m![{ Symbol<swiglu::GateUp<Intermediate>> }, Hidden]>,
        >;
        type Down<Hidden: AxisName, Intermediate: AxisName, Space: Memory> = linear::Linear<
            Intermediate,
            Hidden,
            Chip,
            Space::Tensor<bf16, Chip, m![Hidden, Intermediate]>,
        >;
    }

    impl SliceForm for Affine {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(Space::slice(&from.weight, index), ())
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(Space::slice(&from.weight, index), ())
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::key::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, Space>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(Space::slice(&from.weight, index), ())
        }

        fn gate_up<
            Hidden: AxisName,
            Intermediate: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(Space::slice(&from.affine.weight, index)))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(Space::slice(&from.affine.weight, index)))
        }
    }

    impl Form for ChannelScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            fp8::ChannelScaled<In, Out, Space>;
    }

    impl HeadMajorForm for ChannelScaled {
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            query::matrix::ChannelScaled<Hidden, Heads, Head, Space>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Query<Hidden, Heads, Head, Space>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Key<Hidden, Heads, Head, Space>;
        type Output<Queries: AxisName, Hidden: AxisName, Space: Memory> =
            output::matrix::ChannelScaled<Queries, Hidden, Space>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, Space: Memory> = linear::Linear<
            Hidden,
            swiglu::GateUp<Intermediate>,
            Chip,
            Projection<Self, Hidden, swiglu::GateUp<Intermediate>, bf16, Chip, Space>,
        >;
        type Down<Hidden: AxisName, Intermediate: AxisName, Space: Memory> = linear::Linear<
            Intermediate,
            Hidden,
            Chip,
            Projection<Self, Intermediate, Hidden, bf16, Chip, Space>,
        >;
    }

    impl SliceForm for ChannelScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            Weight::new(BlockWeight::new(
                Space::slice(&from.tensor.weight, index),
                Space::slice(&from.tensor.weight_scale, index),
                (),
            ))
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::key::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, Space>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            Weight::new(BlockWeight::new(
                Space::slice(&from.tensor.weight, index),
                Space::slice(&from.tensor.weight_scale, index),
                (),
            ))
        }

        fn gate_up<
            Hidden: AxisName,
            Intermediate: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(BlockWeight::new(
                Space::slice(&from.affine.weight.weight, index),
                Space::slice(&from.affine.weight.weight_scale, index),
                (),
            )))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(BlockWeight::new(
                Space::slice(&from.affine.weight.weight, index),
                Space::slice(&from.affine.weight.weight_scale, index),
                (),
            )))
        }
    }

    impl Form for TokenScaled {
        type Stored = f8e4m3;
        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            linear::Affine<
                tensor::quant::fp8::ChannelScaled<
                    m![In],
                    m![Out],
                    V,
                    Space::Tensor<f32, Chips, m![Out]>,
                    tensor::quant::fp8::Channel,
                >,
                (),
            >;
    }

    impl HeadMajorForm for TokenScaled {
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            linear::Affine<query::fp8::channel::WeightsIn<Hidden, Heads, Head, Space>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Query<Hidden, Heads, Head, Space>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Query<Hidden, Heads, Head, Space>;
        type Output<Queries: AxisName, Hidden: AxisName, Space: Memory> =
            output::fp8::channel::StoredIn<Hidden, Queries, Space>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, Space: Memory> =
            swiglu::spans::fp8::channel::GateUpWeights<Hidden, Intermediate, Space>;
        type Down<Hidden: AxisName, Intermediate: AxisName, Space: Memory> =
            swiglu::spans::fp8::channel::DownWeights<Hidden, Intermediate, Space>;
    }

    impl SliceForm for TokenScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                tensor::quant::fp8::ChannelScaled::new(
                    Space::slice(&from.weight.0, index),
                    Space::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, Space>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(
                tensor::quant::fp8::ChannelScaled::new(
                    Space::slice(&from.weight.0, index),
                    Space::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn gate_up<
            Hidden: AxisName,
            Intermediate: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            tensor::quant::fp8::ChannelScaled::new(
                Space::slice(&from.0, index),
                Space::slice(&from.1, index),
            )
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            tensor::quant::fp8::ChannelScaled::new(
                (
                    Space::slice(&from.0.0, index),
                    Space::slice(&from.0.1, index),
                ),
                Space::slice(&from.1, index),
            )
        }
    }

    impl Form for TensorScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            fp8::TensorScaled<In, Out, D, Chips, V, Space::Tensor<f32, Chips, m![1 # 8]>>;
    }

    impl Form for BlockScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            tensor::quant::BlockScaled<In, Out, f8e4m3, f32, Scales<In, Out>, Block, Chips, Space>;
    }

    impl HeadMajorForm for BlockScaled {
        /// Each run of heads spread over the slices, the values' with their heads' scales (the head
        /// norms cancel the queries' and keys'), in memory `Space`.
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            linear::Affine<query::fp8::WeightsIn<Hidden, Heads, Head, Cancelled, Space>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            Self::Query<Hidden, Heads, Head, Space>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, Space: Memory> =
            linear::Affine<
                query::fp8::WeightsIn<
                    Hidden,
                    Heads,
                    Head,
                    query::fp8::HeadScalesIn<Heads, Head, f32, Space>,
                    Space,
                >,
                (),
            >;
        type Output<Queries: AxisName, Hidden: AxisName, Space: Memory> =
            output::fp8::StoredIn<Hidden, Queries, Block, f32, Space>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, Space: Memory> =
            swiglu::spans::fp8::GateUpWeights<Hidden, Intermediate, Space>;
        type Down<Hidden: AxisName, Intermediate: AxisName, Space: Memory> =
            swiglu::spans::fp8::DownWeights<Hidden, Intermediate, Space>;
    }

    impl SliceForm for BlockScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                tensor::quant::fp8::ChannelScaled::new(
                    Space::slice(&from.weight.0, index),
                    Cancelled,
                ),
                (),
            )
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, Space, N>(from, index)
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, Space>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                tensor::quant::fp8::ChannelScaled::new(
                    Space::slice(&from.weight.0, index),
                    Space::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn output<Queries: AxisName, Hidden: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, Space>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(
                tensor::quant::fp8::ChannelScaled::new(
                    Space::slice(&from.weight.0, index),
                    Space::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn gate_up<
            Hidden: AxisName,
            Intermediate: AxisName,
            Space: StackedMemory,
            const N: usize,
        >(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            swiglu::spans::fp8::GateUpWeights(
                Space::slice(&from.0, index),
                Space::slice(&from.1, index),
            )
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, Space: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, Space>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            swiglu::spans::fp8::DownWeights(
                Space::slice(&from.0, index),
                Space::slice(&from.1, index),
            )
        }
    }

    impl Form for Nvfp4 {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            linear::Affine<
                tensor::quant::BlockScaled<
                    In,
                    Out,
                    f4e2m1,
                    f8e4m3,
                    nvfp4::Scales<In, Out>,
                    Early<W4A16, Space>,
                    Chip,
                    Space,
                >,
                (),
            >;
    }

    impl Form for Nvfp4Summed {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            tensor::quant::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Summed<W4A16, Space>,
                Chip,
                Space,
            >;
    }

    impl Form for Nvfp4BlockScaled {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            tensor::quant::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Late<W4A4<Space>, Space>,
                Chip,
                Space,
            >;
    }

    impl Form for Nvfp4BlockScaled<W4A16> {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, Space: Memory, V> =
            tensor::quant::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Late<W4A16, Space>,
                Chip,
                Space,
            >;
    }
}

/// The parameter form of each projection a decoder layer holds; each role defaults to the one
/// before it, so `Projections<F>` stores every projection in form `F`.
pub struct Projections<
    Query,
    Key = Query,
    Value = Key,
    Output = Value,
    Gate = Output,
    Up = Gate,
    Down = Up,
>(PhantomData<(Query, Key, Value, Output, Gate, Up, Down)>);

marker!(
    [Query, Key, Value, Output, Gate, Up, Down]
    Projections<Query, Key, Value, Output, Gate, Up, Down>
);

/// Projects rows and views their contiguous features as `View`.
#[derive(DeviceSend)]
pub struct ProjectedHeads<Projection, View> {
    pub projection: Projection,
    view: PhantomData<View>,
}

impl<Projection, View> ProjectedHeads<Projection, View> {
    pub const fn new(projection: Projection) -> Self {
        Self {
            projection,
            view: PhantomData,
        }
    }
}

impl<Projection: Debug, View> Debug for ProjectedHeads<Projection, View> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProjectedHeads")
            .field("projection", &self.projection)
            .finish()
    }
}

impl<I, O, Projection, View> Module<I> for ProjectedHeads<Projection, View>
where
    Projection: Module<I>,
    Reshape<View>: Module<Projection::Output, Output = O>,
{
    type Output = O;

    fn forward(&self, device: &mut Device, input: I) -> O {
        let projected = self.projection.forward(&mut *device, input);
        Reshape::<View>::default().forward(device, projected)
    }
}

/// `Hidden` rows projected in form `F` to `Width` features of scalar `D`, each chip of placement
/// `P` holding its part of them, read as `View`.
pub type Heads<F, Hidden, Width, View, D = bf16, P = Parallel<1>, Space = Hbm> = ProjectedHeads<
    Projection<F, Hidden, <P as Parallelism>::Local<Width>, D, <P as Parallelism>::Chip, Space>,
    View,
>;

/// `Count` heads of `Head` coordinates, as the projection of [`Heads`] reads its features.
pub type HeadView<Count, Head> = m![Count, Head];

/// Projected heads followed by per-head normalization.
#[derive(Debug, DeviceSend)]
pub struct HeadNorm<Heads, Norm> {
    pub heads: Heads,
    pub norm: Norm,
}

impl<I, Y, Z, Heads, Norm> Module<I> for HeadNorm<Heads, Norm>
where
    Heads: Module<I, Output = Y>,
    Norm: for<'y> Module<&'y Y, Output = Z>,
{
    type Output = Z;

    fn forward(&self, device: &mut Device, input: I) -> Z {
        let projected = self.heads.forward(&mut *device, input);
        self.norm.forward(device, &projected)
    }
}

/// [`Heads`] of `Count` heads of `Head` coordinates followed by their norm.
pub type NormalizedHeads<F, Hidden, Width, Count, Head, Norm> =
    HeadNorm<Heads<F, Hidden, Width, HeadView<Count, Head>>, Norm>;

/// The op that positions group `A`'s queries and keys of scalar `D` on chips `Chips`.
pub type Position<A, D = bf16, Chips = Chip> =
    rotary::Rotary<<A as Attention>::Head, <A as Attention>::Rotated, D, Chips>;

/// Grouped-query attention of group `A` over each chip's heads of placement `P`, its scores
/// multiplied by `SCALE` (FP32 bits), over the windows of history a call pages.
pub type Attend<A, const SCALE: usize, P = Parallel<1>> = ops::attention::Attention<
    PhantomData<(
        <P as Parallelism>::Local<<A as Attention>::Heads>,
        <A as Attention>::Groups,
        <A as Attention>::Head,
    )>,
    F32<SCALE>,
    { Strategy::Windows },
>;

/// Group `A`'s attended heads projected back to `Hidden` rows in form `F`, the chips of placement
/// `P` summing their parts.
pub type Output<F, Hidden, A, P = Parallel<1>, Space = Hbm> = RowParallel<
    Projection<
        F,
        <P as Parallelism>::Local<<A as Attention>::QueryWidth>,
        Hidden,
        bf16,
        <P as Parallelism>::Chip,
        Space,
    >,
    P,
>;

/// The `Activation` of the gate projection times the up projection, both in form `GateUp`,
/// projected back to `Hidden` in form `Down`; each chip of `P` holds its part of the features.
pub type FeedForward<GateUp, Down, Hidden, Intermediate, Activation, P = Parallel<1>, Space = Hbm> =
    Glu<
        Projection<
            GateUp,
            Hidden,
            <P as Parallelism>::Local<Intermediate>,
            bf16,
            <P as Parallelism>::Chip,
            Space,
        >,
        Activation,
        Projection<
            GateUp,
            Hidden,
            <P as Parallelism>::Local<Intermediate>,
            bf16,
            <P as Parallelism>::Chip,
            Space,
        >,
        Multiply,
        RowParallel<
            Projection<
                Down,
                <P as Parallelism>::Local<Intermediate>,
                Hidden,
                bf16,
                <P as Parallelism>::Chip,
                Space,
            >,
            P,
        >,
    >;
