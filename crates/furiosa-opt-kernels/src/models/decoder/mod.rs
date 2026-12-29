//! A compiled decoder's geometry and cache support.
//!
//! - A model's axes are its [`Dimensions`], read by role through [`Shape`]; its [`Projections`] are
//!   the leaves its layers project with.
//! - A [`Group`]'s `Rotated` axis is the leading coordinates of each head its positions turn.
//! - [`ForCausalLM`], [`ForSequenceClassification`] and [`BaseModel`] are the roots every size
//!   shares; their fields carry Hugging Face's names, so a checkpoint loads into them by name.
//! - A launch runs a [`Model`], [`Base`] or [`Classifier`] over its [`Input`] and its state.

use crate::Module;
#[doc(inline)]
pub use crate::modules::attention::key_value::HistoryTables;
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::Greedy;
#[doc(inline)]
pub use crate::modules::lora::States;
use crate::modules::parallel::RowParallel;
use crate::ops;
use crate::ops::attention::Strategy;
#[doc(inline)]
pub use crate::ops::attention::full::paged::{Tiling, chunks::Masks};
use crate::ops::collective::AllGather;
#[doc(inline)]
pub use crate::ops::index::table::{BlockIndex, FIELDS};
use crate::ops::linear;
#[doc(inline)]
pub use crate::ops::linear::affine::{COLUMNS, Columns};
#[doc(inline)]
pub use crate::ops::linear::lora::{RANK, Rank};
#[doc(inline)]
pub use crate::ops::pointwise::multiply::Temperature;
use crate::ops::pointwise::multiply::{Multiply, QueryScale};
use crate::ops::rotary;
use crate::tensor::live::{self, Single};
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::Chip;
use crate::tensor::parallel::{Parallel, Parallelism};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
pub use projections::{BlockScaled, ChannelScaled, Dense, Leaves, Projections, TokenScaled};
#[doc(hidden)]
pub use schedule::launch::{
    Adapted, Adapter, Body, Context, Layer, Operands, Over, Positions, Reach, Selection,
    Selections, Sequences, Stack, State, Terms, Waves, Work, adapted, rows,
};
pub use schedule::launch::{Base, Capacity, Classifier, Ids, Input, Model, Scores, Tokens, Values};
use std::fmt::{self, Debug};
use std::marker::PhantomData;

pub mod bamba;
pub mod deepseek_v2;
pub mod gemma4;
pub mod llama;
pub mod mamba;
pub mod mamba2;
pub mod mistral;
pub mod mixtral;
pub mod olmoe;
pub(crate) mod projections;
pub mod qwen3;
pub mod qwen3_moe;
pub(crate) mod schedule;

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

/// A causal language model of axes `G` of projections `P`: the base model, then the
/// head that reads its rows. `TIED` is `tie_word_embeddings`: the head reads the embedding's table.
#[derive(DeviceSend, Transfer)]
pub struct ForCausalLM<G: Shape, Model, Head, P = (), const TIED: bool = false> {
    size: PhantomData<G>,
    /// The body's projections, which its type names only in the memory of its leaves.
    projections: PhantomData<P>,
    pub model: Model,
    pub lm_head: Head,
}

impl<G: Shape, Model, Head, P, const TIED: bool> ForCausalLM<G, Model, Head, P, TIED> {
    pub const fn new(model: Model, lm_head: Head) -> Self {
        Self {
            size: PhantomData,
            projections: PhantomData,
            model,
            lm_head,
        }
    }
}

impl<G: Shape, Model: fmt::Debug, Head: fmt::Debug, P, const TIED: bool> fmt::Debug
    for ForCausalLM<G, Model, Head, P, TIED>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForCausalLM")
            .field("model", &self.model)
            .field("lm_head", &self.lm_head)
            .finish()
    }
}

/// The base model of axes `G` and `LAYERS` layers of projections `P` and whose query
/// and key heads `H` norms: the body, and the constants that prepare each call's attention context.
#[derive(DeviceSend, Transfer)]
pub struct BaseModel<G: Shape, Body, Rotary, const LAYERS: usize, P = (), H = ()> {
    size: PhantomData<G>,
    /// The body's projections, which its type names only in the memory of its leaves.
    projections: PhantomData<P>,
    /// The norm of the body's heads, which its type names only in the memory of its leaves.
    head_norm: PhantomData<H>,
    #[transfer(flatten)]
    pub body: Body,
    pub rotary_emb: Rotary,
}

impl<G: Shape, Body, Rotary, const LAYERS: usize, P, H> BaseModel<G, Body, Rotary, LAYERS, P, H> {
    pub const fn new(body: Body, rotary_emb: Rotary) -> Self {
        Self {
            size: PhantomData,
            projections: PhantomData,
            head_norm: PhantomData,
            body,
            rotary_emb,
        }
    }
}

impl<G: Shape, Body: fmt::Debug, Rotary: fmt::Debug, const LAYERS: usize, P, H> fmt::Debug
    for BaseModel<G, Body, Rotary, LAYERS, P, H>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BaseModel")
            .field("body", &self.body)
            .field("rotary_emb", &self.rotary_emb)
            .finish()
    }
}

/// A sequence classifier of axes `G` of projections `P`: the base model, then the
/// scores of its last row.
#[derive(DeviceSend, Transfer)]
pub struct ForSequenceClassification<G: Shape, Model, Score, P = ()> {
    size: PhantomData<G>,
    /// The body's projections, which its type names only in the memory of its leaves.
    projections: PhantomData<P>,
    pub model: Model,
    pub score: Score,
}

impl<G: Shape, Model, Score, P> ForSequenceClassification<G, Model, Score, P> {
    pub const fn new(model: Model, score: Score) -> Self {
        Self {
            size: PhantomData,
            projections: PhantomData,
            model,
            score,
        }
    }
}

impl<G: Shape, Model: fmt::Debug, Score: fmt::Debug, P> fmt::Debug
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
impl<const N: usize> Envelope for live::Rows<N> {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Heads, Groups, Head];

    type Head<G: Shape, P: Parallelism> = Greedy<<G as Shape>::Hidden, <G as Shape>::Compiled>;
}

/// Projects each chip's part of the vocabulary and gathers the parts on every chip of `P`.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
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
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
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

/// The axes of a decoder of one or two attention groups; one group is both `First` and `Second`.
pub struct Dimensions<Hidden, Intermediate, Vocabulary, Compiled, Queries, First, Second = First>(
    PhantomData<(
        Hidden,
        Intermediate,
        Vocabulary,
        Compiled,
        Queries,
        First,
        Second,
    )>,
);

/// [`Dimensions`] by role.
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

impl<Hidden, Intermediate, Vocabulary, Compiled, Queries, First, Second> Shape
    for Dimensions<Hidden, Intermediate, Vocabulary, Compiled, Queries, First, Second>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Vocabulary: AxisName,
    Compiled: AxisName,
    Queries: AxisName,
    First: Attention,
    Second: Attention,
{
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type Compiled = Compiled;
    type Queries = Queries;
    type First = First;
    type Second = Second;
}

/// Projects rows and views their contiguous features as `View`.
#[derive(DeviceSend, Transfer)]
#[transfer(flatten)]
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

/// `Count` heads of `Head` coordinates, as [`ProjectedHeads`] reads its features.
pub type HeadView<Count, Head> = m![Count, Head];

/// Projected heads followed by per-head normalization.
#[derive(Debug, DeviceSend, Transfer)]
#[transfer(flatten)]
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

/// The rows `Projection` gives, read as `Count` heads of `Head` coordinates and followed by their
/// norm.
pub type NormalizedHeads<Projection, Count, Head, Norm> =
    HeadNorm<ProjectedHeads<Projection, HeadView<Count, Head>>, Norm>;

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

/// The `Activation` of the gate projection times the up projection, both of leaf `GateUp`,
/// projected back by `Down`, whose parts the chips of `P` sum.
pub type FeedForward<GateUp, Activation, Down, P = Parallel<1>> =
    Glu<GateUp, Activation, GateUp, Multiply, RowParallel<Down, P>>;
