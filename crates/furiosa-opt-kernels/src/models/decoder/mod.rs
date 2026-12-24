//! A compiled decoder's geometry and cache support.
//!
//! - A decoder's sizes are type data: a [`Geometry`] holds the model axes and the [`Group`] of
//!   each attention group, and [`Projections`] holds each projection's parameter [`Form`].
//! - [`Model`] declares a decoder of one attention group, [`Interleaved`] one whose layers
//!   interleave two; a family's configuration names the declaration its checkpoint compiles to.
//! - A group's [`Rotation`] is the coordinates its positions turn: the leading `R` of each head
//!   for an axis `R`.
//! - [`catalog`] holds the decoder families' shared catalog types and architecture aliases.

use crate::Module;
use crate::modules::feedforward::glu::Glu;
use crate::modules::language::Greedy;
use crate::modules::parallel::RowParallel;
use crate::ops;
use crate::ops::attention::Strategy;
use crate::ops::collective::AllGather;
use crate::ops::linear::{self, fp8};
use crate::ops::pointwise::multiply::Multiply;
use crate::ops::pointwise::multiply::{QueryScale, Temperature};
use crate::ops::rotary;
use crate::tensor::axis;
use crate::tensor::mapping::Reshape;
use crate::tensor::parallel::Chip;
use crate::tensor::{
    axis::Single,
    memory::{Hbm, Layered, Memory, StackedMemory},
    parallel::{Parallel, Parallelism as Placement},
    scalar::F32,
};
pub use catalog::{
    Chunks, ForCausalLM, ForSequenceClassification, Head, KvHeads, LayerType, NoPosition,
    PaddedVocabulary, Windows,
};
use furiosa_opt_std::prelude::*;
use std::fmt::Debug;
use std::{io, marker::PhantomData};

pub mod bamba;
pub mod catalog;
pub mod deepseek_v2;
pub mod gemma4;
pub mod launch;
pub mod llama;
pub mod mamba;
pub mod mamba2;
pub mod mistral;
pub mod mixtral;
pub mod olmoe;
pub mod qwen3;
pub mod qwen3_moe;

/// How a decode call of a model is compiled today, by the model's size: the rows of a call, the
/// history each row attends, and the envelope one launch of the catalog model is compiled for.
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

/// A decoder's declaration, holding no parameters: its geometry, cache scalar, placement `P`, the
/// [`Query`] pass, rotated coordinates, call [`Envelope`] and loaded `Composition`.
pub struct Model<
    Heads,
    Head,
    Windows,
    const LAYERS: usize,
    CacheScalar,
    Hidden,
    Vocabulary,
    Composition,
    P = Parallel<1>,
    Query = (),
    Rotated = Head,
    Rows = Single,
>(
    PhantomData<(
        Heads,
        Head,
        Windows,
        CacheScalar,
        Hidden,
        Vocabulary,
        Composition,
        P,
        Query,
        Rotated,
        Rows,
    )>,
);

/// The rows one call runs, one or an envelope whose live rows the call counts; it selects the views
/// a composition's leaves take them in and the vocabulary head that reads them.
pub trait Envelope: AxisName {
    /// `Queries` query heads of `Head` coordinates, `Groups` of them for each of `Heads` key/value
    /// heads, as one projection's features are read.
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName>: M;

    /// The vocabulary head of a decoder of geometry `G` on the chips of `P`.
    type Head<G: Shape, P: Placement>;
}

/// One row reads its query heads in projection order, and its head scores the checkpoint's tokens
/// on every chip of the placement.
impl Envelope for Single {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Queries, Head];

    type Head<G: Shape, P: Placement> = Logits<<G as Shape>::Hidden, <G as Shape>::Vocabulary, P>;
}

/// Several rows hold each key/value head's query heads together, as their attention reads them;
/// their head projects onto the compiled vocabulary and selects among the checkpoint's tokens.
impl<const N: usize> Envelope for axis::Rows<N> {
    type Queries<Queries: AxisName, Heads: AxisName, Groups: AxisName, Head: AxisName> =
        m![Heads, Groups, Head];

    type Head<G: Shape, P: Placement> = Greedy<<G as Shape>::Hidden, <G as Shape>::Compiled>;
}

/// Projects each chip's part of the vocabulary and gathers the parts on every chip of `P`.
#[derive(DeviceSend)]
pub struct GatheredLogits<Projection, P = Parallel<1>> {
    pub projection: Projection,
    pub placement: PhantomData<P>,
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
            <P as Placement>::Chip,
            m![{ Symbol<<P as Placement>::Local<Vocabulary>> }, Hidden],
        >,
        (),
    >,
    P,
>;

/// What each row's queries pass after their rotation: nothing, or [`QueryScale`], which
/// multiplies them by the temperature of the row's position.
pub trait Query: 'static {
    /// The position op of a group whose [`Rotation`] positions its queries and keys with `Op`.
    type Position<Op>;

    /// What the op reads from the checkpoint: nothing, or the temperature of every position.
    type Parameter: Copy + Send + Debug;

    /// The parameter of a checkpoint that declares `temperature`; a temperature the op does not
    /// read, or a missing one it does, is refused.
    fn bind(temperature: Option<Temperature>) -> io::Result<Self::Parameter>;
}

impl Query for () {
    type Position<Op> = Op;

    type Parameter = ();

    fn bind(temperature: Option<Temperature>) -> io::Result<()> {
        match temperature {
            None => Ok(()),
            Some(temperature) => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("found query temperature {temperature:?}, compiled unscaled queries"),
            )),
        }
    }
}

impl Query for QueryScale {
    type Position<Op> = Scaled<Op>;

    type Parameter = Temperature;

    fn bind(temperature: Option<Temperature>) -> io::Result<Temperature> {
        temperature.ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::Unsupported,
                "found no query temperature, compiled queries that scale by one",
            )
        })
    }
}

/// Positions queries and keys with `Op`, then scales the queries by their rows' temperatures: the
/// positions hold the rotation's operand, then the temperatures.
#[derive(Clone, Copy, Default, DeviceSend)]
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

/// Declares a decoder whose layers interleave `FIRST` layers of `G`'s first attention group and
/// `SECOND` of its second, with cache scalar `Cache`; `Composition` is the loaded body/readout.
pub struct Interleaved<G, const FIRST: usize, const SECOND: usize, Cache, Composition>(
    PhantomData<(G, Cache, Composition)>,
);

/// One attention group: `Heads` key/value heads of `Head`, `Groups` query heads each, both
/// projection widths, the heads' [`Rotation`] and the `Windows` of cache blocks a row reads.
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
    type Rotated: Rotation;
    type Windows: AxisName;

    /// Whether the widths are the head products the attention kernels assume.
    const CONSISTENT: bool = Self::Groups::SIZE * Self::Heads::SIZE * Self::Head::SIZE
        == Self::QueryWidth::SIZE
        && Self::Heads::SIZE * Self::Head::SIZE == Self::KvWidth::SIZE
        && Self::Rotated::COORDINATES <= Self::Head::SIZE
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
    Rotated: Rotation,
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

/// The coordinates of each head that a group's positions turn, which decide how its layers
/// position queries and keys and what a call prepares for them.
pub trait Rotation: 'static {
    /// Rotated coordinates of each head.
    const COORDINATES: usize;

    /// The op that positions a group's queries and keys of `Head` coordinates.
    type Position<Head: AxisName, D: Scalar, Chips: M>;
}

/// Rotary positions turn the leading `R` coordinates of each head.
impl<R: AxisName> Rotation for R {
    const COORDINATES: usize = R::SIZE;

    type Position<Head: AxisName, D: Scalar, Chips: M> = rotary::Rotary<Head, R, D, Chips>;
}

/// A decoder's hidden, feed-forward and vocabulary widths, its query head count, its attention
/// groups and the vocabulary rows its head computes; a decoder of one group uses `First` only.
pub struct Geometry<
    Hidden,
    Intermediate,
    Vocabulary,
    Queries,
    First,
    Second = First,
    Compiled = Vocabulary,
>(
    PhantomData<(
        Hidden,
        Intermediate,
        Vocabulary,
        Queries,
        First,
        Second,
        Compiled,
    )>,
);

/// A [`Geometry`]'s axes by role.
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

impl<Hidden, Intermediate, Vocabulary, Queries, First, Second, Compiled> Shape
    for Geometry<Hidden, Intermediate, Vocabulary, Queries, First, Second, Compiled>
where
    Hidden: AxisName,
    Intermediate: AxisName,
    Vocabulary: AxisName,
    Queries: AxisName,
    First: Attention,
    Second: Attention,
    Compiled: AxisName,
{
    type Hidden = Hidden;
    type Intermediate = Intermediate;
    type Vocabulary = Vocabulary;
    type Compiled = Compiled;
    type Queries = Queries;
    type First = First;
    type Second = Second;
}

/// A projection's parameter form: the leaf that projects `In`-wide rows to `Out` features of
/// scalar `D` on chips `Chips`, its weight's stored values held as `V` and its other leaves in
/// memory `X`. A form without a scalar or chip choice ignores them.
///
/// A head-major decoder layer binds its six projections through the form's own items, each over
/// the axes it projects and the memory `X` of its leaves; a form without them leaves [`Absent`].
pub trait Form: 'static {
    /// The scalar a weight stores its values in: BF16 values, or the codes its scales restore.
    type Stored: MaterializableScalar;

    type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V>;

    /// The projection of `Hidden` rows to `Heads` query heads of `Head` features.
    type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> = Absent;

    /// The projection of `Hidden` rows to `Heads` key heads of `Head` features.
    type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> = Absent;

    /// The projection of `Hidden` rows to `Heads` value heads of `Head` features.
    type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> = Absent;

    /// The projection of the attended `Queries` features back to `Hidden` rows.
    type Output<Queries: AxisName, Hidden: AxisName, X: Memory> = Absent;

    /// The packed gate and up projections of `Hidden` rows to `Intermediate` features each.
    type GateUp<Hidden: AxisName, Intermediate: AxisName, X: Memory> = Absent;

    /// The projection of `Intermediate` features back to `Hidden` rows.
    type Down<Hidden: AxisName, Intermediate: AxisName, X: Memory> = Absent;

    /// The KV-cache scalars a value projection of this form writes: `(bf16,)`, or
    /// `(bf16, CacheScalar)` for a form that also writes `CacheScalar`.
    type Caches;
}

/// The projection a [`Form`] does not provide: no value has this type, so no tree holds one.
pub enum Absent {}

/// The projection in form `F` whose weight a checkpoint stores as one `[Out, In]` tensor, every
/// leaf in memory `X`.
pub type Projection<F, In, Out, D = bf16, Chips = Chip, X = Hbm> = <F as Form>::Of<
    In,
    Out,
    D,
    Chips,
    X,
    <X as Memory>::Tensor<<F as Form>::Stored, Chips, m![Out, In]>,
>;

pub(crate) trait SliceForm: Form {
    fn query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::Query<Hidden, Heads, Head, Layered<N, X>>,
        index: usize,
    ) -> Self::Query<Hidden, Heads, Head, Hbm>;

    fn key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::Key<Hidden, Heads, Head, Layered<N, X>>,
        index: usize,
    ) -> Self::Key<Hidden, Heads, Head, Hbm>;

    fn value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::Value<Hidden, Heads, Head, Layered<N, X>>,
        index: usize,
    ) -> Self::Value<Hidden, Heads, Head, Hbm>;

    fn output<Queries: AxisName, Hidden: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::Output<Queries, Hidden, Layered<N, X>>,
        index: usize,
    ) -> Self::Output<Queries, Hidden, Hbm>;

    fn gate_up<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::GateUp<Hidden, Intermediate, Layered<N, X>>,
        index: usize,
    ) -> Self::GateUp<Hidden, Intermediate, Hbm>;

    fn down<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
        from: &Self::Down<Hidden, Intermediate, Layered<N, X>>,
        index: usize,
    ) -> Self::Down<Hidden, Intermediate, Hbm>;
}

/// The projection parameter forms a checkpoint can store.
pub mod form {
    use super::{
        Form, Layered, Memory, PhantomData, Projection, SliceForm, StackedMemory, fp8, linear,
    };
    use crate::ops::linear::{output, query};
    use crate::ops::swiglu;
    use crate::tensor;
    use crate::tensor::form::fp8::{Block, Cancelled, Rows, Scales};
    use crate::tensor::form::nvfp4::{self, Early, Late, Summed, W4A4, W4A16};
    use crate::tensor::form::{BlockScaled as BlockWeight, Weight};
    use crate::tensor::memory::Hbm;
    use crate::tensor::parallel::Chip;
    use furiosa_opt_std::prelude::*;

    /// BF16 weights.
    pub struct Affine;

    /// BF16 weights stored over the full input and output axes of a sharded projection.
    pub struct ShardedAffine<WholeIn, WholeOut>(PhantomData<fn() -> (WholeIn, WholeOut)>);

    impl<WholeIn: AxisName, WholeOut: AxisName> Form for ShardedAffine<WholeIn, WholeOut> {
        type Stored = bf16;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            linear::Affine<
                tensor::form::sharded::Sharded<
                    In,
                    Out,
                    WholeIn,
                    WholeOut,
                    Chips,
                    X::Tensor<bf16, Chips, m![Out, In]>,
                >,
                (),
            >;

        type Caches = (bf16,);
    }

    /// FP8 weights with one FP32 scale per output channel.
    pub struct ChannelScaled;

    /// Native channel-scaled E4M3 weights and dynamically quantized complete-token activations.
    /// Runtime token scales remain FP32; this is distinct from the undeclared W8A16 form above.
    pub struct TokenScaled;

    /// FP8 weights and activations with static per-tensor scales.
    pub struct TensorScaled;

    /// FP8 weights with one scale per 128 x 128 block, and activations that quantize per 128
    /// inputs at run time.
    pub struct BlockScaled;

    /// FP4 weights with per-16 FP8 block scales and one global scale.
    pub struct Nvfp4;

    /// [`Nvfp4`]'s weights under the experimental summed contract: a row's FP32 sum divides by the
    /// global scale, so no coefficient rounds to BF16. Opt in by naming it in place of [`Nvfp4`];
    /// it projects one row at a time so far, the live rows of a launch a todo.
    pub struct Nvfp4Summed;

    /// FP4 weights with per-16 FP8 block scales under a late FP32 tensor scale, whose inputs enter
    /// in form `A`: quantized at run time as the weights are, or as the BF16 they are.
    pub struct Nvfp4BlockScaled<A = W4A4>(PhantomData<A>);

    impl Form for Affine {
        type Stored = bf16;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            linear::Affine<V, ()>;

        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            linear::Affine<X::Tensor<bf16, Chip, m![Heads, Head, Hidden]>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            linear::Affine<(X::Tensor<bf16, Chip, m![Heads, Head, Hidden]>, ()), ()>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            Self::Key<Hidden, Heads, Head, X>;
        type Output<Queries: AxisName, Hidden: AxisName, X: Memory> =
            linear::Affine<X::Tensor<bf16, Chip, m![Hidden, Queries]>, ()>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, X: Memory> = linear::Linear<
            Hidden,
            swiglu::GateUp<Intermediate>,
            Chip,
            X::Tensor<bf16, Chip, m![{ Symbol<swiglu::GateUp<Intermediate>> }, Hidden]>,
        >;
        type Down<Hidden: AxisName, Intermediate: AxisName, X: Memory> = linear::Linear<
            Intermediate,
            Hidden,
            Chip,
            X::Tensor<bf16, Chip, m![Hidden, Intermediate]>,
        >;

        type Caches = (bf16,);
    }

    impl SliceForm for Affine {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(X::slice(&from.weight, index), ())
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            linear::Affine::new((X::slice(&from.weight.0, index), ()), ())
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::key::<Hidden, Heads, Head, X, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, X>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(X::slice(&from.weight, index), ())
        }

        fn gate_up<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(X::slice(&from.affine.weight, index)))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(X::slice(&from.affine.weight, index)))
        }
    }

    impl Form for ChannelScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            fp8::ChannelScaled<In, Out, V, X::Tensor<f32, Chip, m![Out, 1 # 8]>>;

        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            query::matrix::ChannelScaled<Hidden, Heads, Head, X>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            (Self::Query<Hidden, Heads, Head, X>, ());
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            Self::Key<Hidden, Heads, Head, X>;
        type Output<Queries: AxisName, Hidden: AxisName, X: Memory> =
            output::matrix::ChannelScaled<Queries, Hidden, X>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, X: Memory> = linear::Linear<
            Hidden,
            swiglu::GateUp<Intermediate>,
            Chip,
            Projection<Self, Hidden, swiglu::GateUp<Intermediate>, bf16, Chip, X>,
        >;
        type Down<Hidden: AxisName, Intermediate: AxisName, X: Memory> = linear::Linear<
            Intermediate,
            Hidden,
            Chip,
            Projection<Self, Intermediate, Hidden, bf16, Chip, X>,
        >;

        type Caches = (bf16,);
    }

    impl SliceForm for ChannelScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            Weight::new(BlockWeight::new(
                X::slice(&from.tensor.weight, index),
                X::slice(&from.tensor.weight_scale, index),
                (),
            ))
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            (Self::query::<Hidden, Heads, Head, X, N>(&from.0, index), ())
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::key::<Hidden, Heads, Head, X, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, X>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            Weight::new(BlockWeight::new(
                X::slice(&from.tensor.weight, index),
                X::slice(&from.tensor.weight_scale, index),
                (),
            ))
        }

        fn gate_up<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(BlockWeight::new(
                X::slice(&from.affine.weight.weight, index),
                X::slice(&from.affine.weight.weight_scale, index),
                (),
            )))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            linear::Linear::new(Weight::new(BlockWeight::new(
                X::slice(&from.affine.weight.weight, index),
                X::slice(&from.affine.weight.weight_scale, index),
                (),
            )))
        }
    }

    impl Form for TokenScaled {
        type Stored = f8e4m3;
        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            linear::Affine<
                tensor::form::fp8::Rows<
                    m![In],
                    m![Out],
                    V,
                    X::Tensor<f32, Chips, m![Out]>,
                    tensor::form::fp8::Channel,
                >,
                (),
            >;
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            linear::Affine<query::fp8::channel::WeightsIn<Hidden, Heads, Head, X>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            Self::Query<Hidden, Heads, Head, X>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            Self::Query<Hidden, Heads, Head, X>;
        type Output<Queries: AxisName, Hidden: AxisName, X: Memory> =
            output::fp8::channel::StoredIn<Hidden, Queries, X>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, X: Memory> =
            swiglu::spans::fp8::channel::GateUpWeights<Hidden, Intermediate, X>;
        type Down<Hidden: AxisName, Intermediate: AxisName, X: Memory> =
            swiglu::spans::fp8::channel::DownWeights<Hidden, Intermediate, X>;
        type Caches = (bf16,);
    }

    impl SliceForm for TokenScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                Rows::new(
                    X::slice(&from.weight.0, index),
                    X::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, X, N>(from, index)
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            Self::query::<Hidden, Heads, Head, X, N>(from, index)
        }

        fn output<Queries: AxisName, Hidden: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, X>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(
                Rows::new(
                    X::slice(&from.weight.0, index),
                    X::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn gate_up<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            Rows::new(X::slice(&from.0, index), X::slice(&from.1, index))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            Rows::new(
                (X::slice(&from.0.0, index), X::slice(&from.0.1, index)),
                X::slice(&from.1, index),
            )
        }
    }

    impl Form for TensorScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            fp8::TensorScaled<In, Out, D, Chips, V, X::Tensor<f32, Chips, m![1 # 8]>>;

        type Caches = (bf16, f8e4m3);
    }

    impl Form for BlockScaled {
        type Stored = f8e4m3;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            tensor::form::BlockScaled<
                In,
                Out,
                f8e4m3,
                f32,
                Scales<In, Out>,
                Block,
                Chips,
                V,
                X::Tensor<f32, Chips, Scales<In, Out>>,
            >;

        /// Each run of heads spread over the slices, the values' with their heads' scales (the head
        /// norms cancel the queries' and keys'), in memory `X`.
        type Query<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            linear::Affine<query::fp8::WeightsIn<Hidden, Heads, Head, Cancelled, X>, ()>;
        type Key<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> =
            linear::Affine<(query::fp8::WeightsIn<Hidden, Heads, Head, Cancelled, X>, ()), ()>;
        type Value<Hidden: AxisName, Heads: AxisName, Head: AxisName, X: Memory> = linear::Affine<
            query::fp8::WeightsIn<
                Hidden,
                Heads,
                Head,
                query::fp8::HeadScalesIn<Heads, Head, f32, X>,
                X,
            >,
            (),
        >;
        type Output<Queries: AxisName, Hidden: AxisName, X: Memory> =
            output::fp8::StoredIn<Hidden, Queries, Block, f32, X>;
        type GateUp<Hidden: AxisName, Intermediate: AxisName, X: Memory> =
            swiglu::spans::fp8::GateUpWeights<Hidden, Intermediate, X>;
        type Down<Hidden: AxisName, Intermediate: AxisName, X: Memory> =
            swiglu::spans::fp8::DownWeights<Hidden, Intermediate, X>;

        type Caches = (bf16,);
    }

    impl SliceForm for BlockScaled {
        fn query<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Query<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Query<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(Rows::new(X::slice(&from.weight.0, index), Cancelled), ())
        }

        fn key<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Key<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Key<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                (Rows::new(X::slice(&from.weight.0.0, index), Cancelled), ()),
                (),
            )
        }

        fn value<
            Hidden: AxisName,
            Heads: AxisName,
            Head: AxisName,
            X: StackedMemory,
            const N: usize,
        >(
            from: &Self::Value<Hidden, Heads, Head, Layered<N, X>>,
            index: usize,
        ) -> Self::Value<Hidden, Heads, Head, Hbm> {
            linear::Affine::new(
                Rows::new(
                    X::slice(&from.weight.0, index),
                    X::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn output<Queries: AxisName, Hidden: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Output<Queries, Hidden, Layered<N, X>>,
            index: usize,
        ) -> Self::Output<Queries, Hidden, Hbm> {
            linear::Affine::new(
                Rows::new(
                    X::slice(&from.weight.0, index),
                    X::slice(&from.weight.1, index),
                ),
                (),
            )
        }

        fn gate_up<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::GateUp<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::GateUp<Hidden, Intermediate, Hbm> {
            swiglu::spans::fp8::GateUpWeights(X::slice(&from.0, index), X::slice(&from.1, index))
        }

        fn down<Hidden: AxisName, Intermediate: AxisName, X: StackedMemory, const N: usize>(
            from: &Self::Down<Hidden, Intermediate, Layered<N, X>>,
            index: usize,
        ) -> Self::Down<Hidden, Intermediate, Hbm> {
            swiglu::spans::fp8::DownWeights(X::slice(&from.0, index), X::slice(&from.1, index))
        }
    }

    impl Form for Nvfp4 {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            linear::Affine<
                tensor::form::BlockScaled<
                    In,
                    Out,
                    f4e2m1,
                    f8e4m3,
                    nvfp4::Scales<In, Out>,
                    Early<W4A16, X>,
                    Chip,
                    V,
                    X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>,
                >,
                (),
            >;

        type Caches = (bf16,);
    }

    impl Form for Nvfp4Summed {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            tensor::form::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Summed<W4A16, X>,
                Chip,
                V,
                X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>,
            >;

        type Caches = (bf16,);
    }

    impl Form for Nvfp4BlockScaled {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            tensor::form::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Late<W4A4<X>, X>,
                Chip,
                V,
                X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>,
            >;

        type Caches = (bf16,);
    }

    impl Form for Nvfp4BlockScaled<W4A16> {
        type Stored = f4e2m1;

        type Of<In: AxisName, Out: AxisName, D: Scalar, Chips: M + 'static, X: Memory, V> =
            tensor::form::BlockScaled<
                In,
                Out,
                f4e2m1,
                f8e4m3,
                nvfp4::Scales<In, Out>,
                Late<W4A16, X>,
                Chip,
                V,
                X::Tensor<f8e4m3, Chip, nvfp4::Scales<In, Out>>,
            >;

        type Caches = (bf16,);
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

/// A [`Projections`]' forms by role.
pub trait Forms: 'static {
    type Query: Form;
    type Key: Form;
    type Value: Form;
    type Output: Form;
    type Gate: Form;
    type Up: Form;
    type Down: Form;
}

impl<Query: Form, Key: Form, Value: Form, Output: Form, Gate: Form, U: Form, Down: Form> Forms
    for Projections<Query, Key, Value, Output, Gate, U, Down>
{
    type Query = Query;
    type Key = Key;
    type Value = Value;
    type Output = Output;
    type Gate = Gate;
    type Up = U;
    type Down = Down;
}

/// Projects rows and views their contiguous features as `View`.
#[derive(DeviceSend)]
pub struct ProjectedHeads<Projection, View> {
    pub projection: Projection,
    pub view: PhantomData<View>,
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
pub type Heads<F, Hidden, Width, View, D = bf16, P = Parallel<1>, X = Hbm> = ProjectedHeads<
    Projection<F, Hidden, <P as Placement>::Local<Width>, D, <P as Placement>::Chip, X>,
    View,
>;

/// `Count` heads of `Head` coordinates, as the projection of [`Heads`] reads its features.
pub type HeadView<Count, Head> = m![Count, Head];

/// Projected heads followed by per-head normalization.
#[derive(DeviceSend)]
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
    <<A as Attention>::Rotated as Rotation>::Position<<A as Attention>::Head, D, Chips>;

/// Grouped-query attention of group `A` over each chip's heads of placement `P`, its scores
/// multiplied by `SCALE` (FP32 bits), over the windows of history a call pages.
pub type Attend<A, const SCALE: usize, P = Parallel<1>> = ops::attention::Attention<
    PhantomData<(
        <P as Placement>::Local<<A as Attention>::Heads>,
        <A as Attention>::Groups,
        <A as Attention>::Head,
    )>,
    F32<SCALE>,
    { Strategy::Windows },
>;

/// Group `A`'s attended heads projected back to `Hidden` rows in `F`'s output form, the chips of
/// placement `P` summing their parts.
pub type Output<F, Hidden, A, P = Parallel<1>, X = Hbm> = RowParallel<
    Projection<
        <F as Forms>::Output,
        <P as Placement>::Local<<A as Attention>::QueryWidth>,
        Hidden,
        bf16,
        <P as Placement>::Chip,
        X,
    >,
    P,
>;

/// The `Activation` of the gate projection times the up projection, projected back to `Hidden`;
/// each chip of placement `P` holds its part of the intermediate features.
pub type FeedForward<F, Hidden, Intermediate, Activation, P = Parallel<1>, X = Hbm> = Glu<
    Projection<
        <F as Forms>::Gate,
        Hidden,
        <P as Placement>::Local<Intermediate>,
        bf16,
        <P as Placement>::Chip,
        X,
    >,
    Activation,
    Projection<
        <F as Forms>::Up,
        Hidden,
        <P as Placement>::Local<Intermediate>,
        bf16,
        <P as Placement>::Chip,
        X,
    >,
    Multiply,
    RowParallel<
        Projection<
            <F as Forms>::Down,
            <P as Placement>::Local<Intermediate>,
            Hidden,
            bf16,
            <P as Placement>::Chip,
            X,
        >,
        P,
    >,
>;
