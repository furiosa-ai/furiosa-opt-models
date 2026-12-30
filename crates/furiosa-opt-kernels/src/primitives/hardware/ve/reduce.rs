//! The engine's reductions of FP32 and of I32 lanes, and as stages of a longer function.

use furiosa_opt_std::prelude::stage::VeOrder::{self, InterFirst, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceReduce, IntraSliceStage, Standalone,
};
use furiosa_opt_std::prelude::*;

use super::value::{Eight, Fetched, Past8, Stream, Value};

/// How a reduction combines values: an associative operator and its identity. A sum of I32
/// saturates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, core::marker::ConstParamTy)]
pub enum Monoid {
    Max,
    Min,
    Sum,
}

/// A number known at run time: every aligned run of `2^n` slices combines, and all of its slices
/// hold the result.
#[derive(Clone, Copy, Debug)]
pub struct Span(pub usize);

/// A stream four lanes wide.
pub(crate) type Four<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Lane,
    D,
    Stashed,
    const ORDER: VeOrder = { IntraFirst },
> = Stream<'l, T, Stage, X, C, S, Time, Lane, D, Stashed, Standalone, ORDER, { Way4 }>;

/// What slices combined to.
pub(crate) type Combined<'l, const T: Tu, X, C, S, Time, Packet, D, const ORDER: VeOrder> =
    Past8<'l, T, InterSliceReduce, X, C, S, Time, Packet, D, Fresh, ORDER>;

impl Monoid {
    /// Within a slice, and over slices.
    const fn floats(self) -> (IntraSliceReduceOpF32, InterSliceReduceOpF32) {
        match self {
            Self::Max => (IntraSliceReduceOpF32::Max, InterSliceReduceOpF32::Max),
            Self::Min => (IntraSliceReduceOpF32::Min, InterSliceReduceOpF32::Min),
            Self::Sum => (IntraSliceReduceOpF32::Add, InterSliceReduceOpF32::Add),
        }
    }

    /// [`floats`](Self::floats) of I32.
    const fn words(self) -> (IntraSliceReduceOpI32, InterSliceReduceOpI32) {
        match self {
            Self::Max => (IntraSliceReduceOpI32::Max, InterSliceReduceOpI32::Max),
            Self::Min => (IntraSliceReduceOpI32::Min, InterSliceReduceOpI32::Min),
            Self::Sum => (IntraSliceReduceOpI32::AddSat, InterSliceReduceOpI32::AddSat),
        }
    }
}

/// A scalar whose lanes the engine reduces.
pub(crate) trait Reduced: VeScalar {
    /// Combines `Axis` within a slice, to `Rows` packets of `Lane`.
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        const ORDER: VeOrder,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Four<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed, ORDER>,
    ) -> Four<'l, T, IntraSliceReduce, X, C, S, Rows, Lane, Self, Stashed, ORDER>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>;

    /// Combines the slices that `To` does not tell apart, after the stages within each.
    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { IntraFirst }>
    where
        Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>;

    /// [`across`](Self::across) before any stage within a slice.
    fn first<
        'l,
        const BY: Monoid,
        const T: Tu,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, X, C, S, Time, Packet>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { InterFirst }>;
}

impl Reduced for f32 {
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        const ORDER: VeOrder,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Four<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed, ORDER>,
    ) -> Four<'l, T, IntraSliceReduce, X, C, S, Rows, Lane, Self, Stashed, ORDER>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    {
        Value((stream.0).vector_intra_slice_reduce::<Axis, Rows, Lane>(const { BY.floats().0 }))
    }

    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { IntraFirst }>
    where
        Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    {
        Value((stream.0).vector_inter_slice_reduce::<To, Rows>(const { BY.floats().1 }))
    }

    fn first<
        'l,
        const BY: Monoid,
        const T: Tu,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, X, C, S, Time, Packet>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { InterFirst }> {
        Value(stream.vector_inter_slice_reduce::<To, Rows>(const { BY.floats().1 }))
    }
}

impl Reduced for i32 {
    fn within<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        Time: M,
        Packet: M,
        Stashed: StashState,
        const ORDER: VeOrder,
        Axis: AxisName,
        Rows: M,
        Lane: M,
    >(
        stream: Four<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed, ORDER>,
    ) -> Four<'l, T, IntraSliceReduce, X, C, S, Rows, Lane, Self, Stashed, ORDER>
    where
        Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    {
        Value((stream.0).vector_intra_slice_reduce::<Axis, Rows, Lane>(const { BY.words().0 }))
    }

    fn across<
        'l,
        const BY: Monoid,
        const T: Tu,
        Stage,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
        Stashed: StashState,
    >(
        stream: Eight<'l, T, Stage, X, C, S, Time, Packet, Self, Stashed>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { IntraFirst }>
    where
        Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    {
        Value((stream.0).vector_inter_slice_reduce::<To, Rows>(const { BY.words().1 }))
    }

    fn first<
        'l,
        const BY: Monoid,
        const T: Tu,
        X: M,
        C: M,
        S: M,
        To: M,
        Time: M,
        Rows: M,
        Packet: M,
    >(
        stream: VectorInitTensor<'l, T, Self, X, C, S, Time, Packet>,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, Self, { InterFirst }> {
        Value(stream.vector_inter_slice_reduce::<To, Rows>(const { BY.words().1 }))
    }
}

/// The reductions as stages of a longer function, such as that of a contraction's sums.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
> Stream<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>
{
    /// The values of `Axis` combined within the slice, to `Rows` packets of `Lane`.
    pub(crate) fn reduce<const BY: Monoid, Axis: AxisName, Rows: M, Lane: M>(
        self,
    ) -> Stream<'l, T, IntraSliceReduce, X, C, S, Rows, Lane, D, Stashed>
    where
        D: Reduced,
    {
        D::within::<BY, _, _, _, _, _, _, _, _, _, Axis, _, _>(self)
    }
}

impl<
    'l,
    const T: Tu,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>
{
    /// The slices that `To` does not tell apart, combined to `Rows` packets.
    pub(crate) fn reduce_slices<const BY: Monoid, To: M, Rows: M>(
        self,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, D, { IntraFirst }>
    where
        D: Reduced,
    {
        D::across::<BY, _, _, _, _, _, _, _, _, _, _>(self)
    }
}

impl<'l, const T: Tu, X: M, C: M, S: M, Time: M, Packet: M> Fetched<'l, T, X, C, S, Time, Packet> {
    /// The slices that `To` does not tell apart, combined to `Rows` packets before any other stage.
    pub fn reduce_slices<const BY: Monoid, To: M, Rows: M>(
        self,
    ) -> Combined<'l, T, X, C, To, Rows, Packet, f32, { InterFirst }> {
        f32::first::<BY, _, _, _, _, _, _, _, _>(self.0)
    }

    /// Every aligned run of `2^span` slices combined, a number known at run time.
    pub fn reduce_span<const BY: Monoid>(
        self,
        span: Span,
    ) -> Combined<'l, T, X, C, S, Time, Packet, f32, { InterFirst }> {
        Value(
            self.0
                .vector_inter_slice_reduce_span(const { BY.floats().1 }, span.0),
        )
    }
}
