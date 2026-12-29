//! A compiled decoder's geometry and cache support.
//!
//! - A model's sizes are its [`Config`], a const parameter its axes read. A layer's type names the
//!   leaves it projects with, so a weight format is another layer type.
//! - [`ForCausalLM`], [`ForSequenceClassification`] and [`BaseModel`] are the roots every size
//!   shares; their fields carry Hugging Face's names, so a checkpoint loads into them by name.
//! - A launch runs a [`Model`], [`Base`] or [`Classifier`] over its [`Input`] and its state.

use crate::Module;
#[doc(inline)]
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
use crate::ops::lanes::Single;
use crate::ops::linear;
#[doc(inline)]
pub use crate::ops::linear::affine::{COLUMNS, Columns};
#[doc(inline)]
pub use crate::ops::linear::lora::{RANK, Rank};
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::swiglu;
use crate::tensor::live;
use crate::tensor::mapping::Reshape;
use crate::tensor::memory::Transfer;
use crate::tensor::parallel::Chip;
use crate::tensor::parallel::{Parallel, Parallelism};
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
#[doc(hidden)]
pub use schedule::launch::{
    Adapted, Adapter, Body, Context, Layer, Operands, Over, Positions, Reach, Selection,
    Selections, Sequences, Stack, State, Terms, Waves, Work, adapted, rows,
};
pub use schedule::launch::{Base, Capacity, Classifier, Ids, Input, Model, Scores, Tokens, Values};
use std::fmt::{self, Debug};
use std::marker::{ConstParamTy, PhantomData};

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
pub(crate) mod schedule;

axes![KvHeads = 8, Head = 128, Chunks = 80];

/// The dimensions of a decoder; its other widths follow from them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, ConstParamTy)]
pub struct Config {
    pub hidden: usize,
    pub intermediate: usize,
    /// The checkpoint's tokens.
    pub vocabulary: usize,
    /// The checkpoint's tokens, then the zero rows that let the head tile.
    pub compiled_vocabulary: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Query heads for each key/value head.
    pub groups: usize,
    /// The leading coordinates of each head that rotary positions turn.
    pub rotated: usize,
    /// The windows of 512 cached keys a row attends at most.
    pub windows: usize,
    pub layers: usize,
}

impl Config {
    pub const fn query_heads(self) -> usize {
        self.kv_heads * self.groups
    }

    /// Features of every query head together.
    pub const fn query_width(self) -> usize {
        self.query_heads() * self.head_dim
    }

    /// Features of every key head, or every value head, together.
    pub const fn kv_width(self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// Features of a row.
#[derive(Clone, Debug)]
pub struct Hidden<const C: Config>;

impl<const C: Config> AxisName for Hidden<C> {
    const NAME: Ident = Ident::new("Hidden");
    const SIZE: usize = C.hidden;
}

/// Features of the feed-forward.
#[derive(Clone, Debug)]
pub struct Intermediate<const C: Config>;

impl<const C: Config> AxisName for Intermediate<C> {
    const NAME: Ident = Ident::new("Intermediate");
    const SIZE: usize = C.intermediate;
}

impl<const C: Config> AxisName for swiglu::Down<Intermediate<C>> {
    const NAME: Ident = Intermediate::<C>::NAME;
    const SIZE: usize = C.intermediate;
}

/// Rows the vocabulary compiles as.
#[derive(Clone, Debug)]
pub struct Vocabulary<const C: Config>;

impl<const C: Config> AxisName for Vocabulary<C> {
    const NAME: Ident = Ident::new("Vocabulary");
    const SIZE: usize = C.compiled_vocabulary;
}

/// Query heads of a row.
#[derive(Clone, Debug)]
pub struct QueryHeads<const C: Config>;

impl<const C: Config> AxisName for QueryHeads<C> {
    const NAME: Ident = Ident::new("QueryHeads");
    const SIZE: usize = C.query_heads();
}

/// Query heads for each key/value head.
#[derive(Clone, Debug)]
pub struct Groups<const C: Config>;

impl<const C: Config> AxisName for Groups<C> {
    const NAME: Ident = Ident::new("Groups");
    const SIZE: usize = C.groups;
}

/// Features of every query head together.
#[derive(Clone, Debug)]
pub struct QueryWidth<const C: Config>;

impl<const C: Config> AxisName for QueryWidth<C> {
    const NAME: Ident = Ident::new("QWidth");
    const SIZE: usize = C.query_width();
}

/// Windows of cached keys a row attends at most.
#[derive(Clone, Debug)]
pub struct Windows<const C: Config>;

impl<const C: Config> AxisName for Windows<C> {
    const NAME: Ident = Ident::new("Windows");
    const SIZE: usize = C.windows;
}

/// A causal language model of dimensions `C`: the base model, then the head that reads its rows.
/// `TIED` is `tie_word_embeddings`: the head reads the embedding's table.
#[derive(DeviceSend, Transfer)]
pub struct ForCausalLM<const C: Config, Model, Head, const TIED: bool = false> {
    pub model: Model,
    pub lm_head: Head,
}

impl<const C: Config, Model, Head, const TIED: bool> ForCausalLM<C, Model, Head, TIED> {
    pub const fn new(model: Model, lm_head: Head) -> Self {
        Self { model, lm_head }
    }
}

impl<const C: Config, Model: fmt::Debug, Head: fmt::Debug, const TIED: bool> fmt::Debug
    for ForCausalLM<C, Model, Head, TIED>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ForCausalLM")
            .field("model", &self.model)
            .field("lm_head", &self.lm_head)
            .finish()
    }
}

/// The base model of dimensions `C` and `LAYERS` layers `L`: the body, and the constants that prepare
/// each call's attention context.
#[derive(DeviceSend, Transfer)]
pub struct BaseModel<const C: Config, Body, Rotary, const LAYERS: usize, L = ()> {
    /// The body's layer, whose leaves the body holds stacked.
    layer: PhantomData<L>,
    #[transfer(flatten)]
    pub body: Body,
    pub rotary_emb: Rotary,
}

impl<const C: Config, Body, Rotary, const LAYERS: usize, L> BaseModel<C, Body, Rotary, LAYERS, L> {
    pub const fn new(body: Body, rotary_emb: Rotary) -> Self {
        Self {
            layer: PhantomData,
            body,
            rotary_emb,
        }
    }
}

impl<const C: Config, Body: fmt::Debug, Rotary: fmt::Debug, const LAYERS: usize, L> fmt::Debug
    for BaseModel<C, Body, Rotary, LAYERS, L>
{
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BaseModel")
            .field("body", &self.body)
            .field("rotary_emb", &self.rotary_emb)
            .finish()
    }
}

/// A sequence classifier of dimensions `C`: the base model, then the scores of its last row.
#[derive(DeviceSend, Transfer)]
pub struct ForSequenceClassification<const C: Config, Model, Score> {
    pub model: Model,
    pub score: Score,
}

impl<const C: Config, Model, Score> ForSequenceClassification<C, Model, Score> {
    pub const fn new(model: Model, score: Score) -> Self {
        Self { model, score }
    }
}

impl<const C: Config, Model: fmt::Debug, Score: fmt::Debug> fmt::Debug
    for ForSequenceClassification<C, Model, Score>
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

    /// The vocabulary head of `Hidden` features on the chips of `P`: over the checkpoint's
    /// `Vocabulary`, or the `Compiled` rows that pad it.
    type Head<Hidden: AxisName, Vocabulary: AxisName, Compiled: AxisName, P: Parallelism>;
}

/// One row reads its query heads in projection order, and its head scores the checkpoint's tokens
/// on every chip of the placement.
impl Envelope for Single {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Queries, Head];

    type Head<Hidden: AxisName, Vocabulary: AxisName, Compiled: AxisName, P: Parallelism> =
        Logits<Hidden, Vocabulary, P>;
}

/// Several rows hold each key/value head's query heads together, as their attention reads them;
/// their head projects onto the compiled vocabulary and selects among the checkpoint's tokens.
impl<const N: usize> Envelope for live::Rows<N> {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Heads, Groups, Head];

    type Head<Hidden: AxisName, Vocabulary: AxisName, Compiled: AxisName, P: Parallelism> =
        Greedy<Hidden, Compiled>;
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

/// Grouped-query attention of `Heads` key/value heads of `Head`, `Groups` query heads each, over each
/// chip's heads of placement `P`, its scores multiplied by `SCALE` (FP32 bits), over the windows of
/// history a call pages.
pub type Attend<Heads, Groups, Head, const SCALE: usize, P = Parallel<1>> =
    ops::attention::Attention<
        PhantomData<(<P as Parallelism>::Local<Heads>, Groups, Head)>,
        F32<SCALE>,
        { Strategy::Windows },
    >;

/// The `Activation` of the gate projection times the up projection, both of leaf `GateUp`,
/// projected back by `Down`, whose parts the chips of `P` sum.
pub type FeedForward<GateUp, Activation, Down, P = Parallel<1>> =
    Glu<GateUp, Activation, GateUp, Multiply, RowParallel<Down, P>>;
