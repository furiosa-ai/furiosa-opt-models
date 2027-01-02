//! What a pass does between its fetch and its commit: a stage function, in the lanes it takes.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::{Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Commitable, Narrow, Standalone, Tag, Widen, Zipped,
};
use furiosa_opt_std::prelude::*;

use super::stream::{Eight, Stream};
use super::{Lays, Order, Sink};

/// A stage function `F`, what it takes, and what opens the stream that it takes.
///
/// `Operands` is `()` for the stream alone and `((),)` for operands beside it. Of two streams told
/// apart by `Axis`, it is `(Axis, ())` and `(Axis, ((),))`.
///
/// `Opening` is:
///
/// - `PhantomData<Narrow>`, the engine's own split, for four lanes;
/// - [`TagMode<As>`], the tags of its values, for eight of `As`;
/// - `()`, nothing, for eight that it tags itself.
#[derive(Clone, Copy, Debug)]
pub struct Function<F, Operands, Opening> {
    f: F,
    opening: Opening,
    operands: PhantomData<Operands>,
}

impl<F, Operands, Opening> Function<F, Operands, Opening> {
    pub(crate) const fn new(opening: Opening, f: F) -> Self {
        Self {
            f,
            opening,
            operands: PhantomData,
        }
    }
}

/// What a pass does between its fetch and its commit: from a stream of `As` to one of `D`, whose
/// slices `To` hold `Rows` packets of `Lanes`, with the operands `Held` of the call.
pub(crate) trait Stages<
    const T: Tu,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    To: M,
    Rows: M,
    Lanes: M,
    D: VeScalar,
    Held,
>: Sized
{
    type As: VeScalar;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, Self::As, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, X, C, To, Rows, Lanes>;

    /// The pass over what `begun` reads in the order `O`, stored in `sink` as `Kept` lays it: the one
    /// body of every primitive of the vector engine.
    fn run<O, Kept, Elem, Out, In, Begun, Source, K>(
        self,
        begun: BeginTensor<'_, T, In, X, C, S, Begun, Source>,
        held: Held,
        sink: K,
    ) -> K::Output
    where
        O: Order<
                In,
                (),
                T,
                Time = Time,
                Packet = Packet,
                Element: FetchCast<Self::As>,
                Position: CanApplyFetchCast,
            >,
        Kept: Lays<Out, Lanes>,
        Elem: M,
        Out: CommitScalar<Lane = D>,
        In: MaterializableScalar,
        Begun: M,
        Source: M,
        K: Sink<Out, X, C, To, Elem>,
    {
        let stream = self.apply(O::read(begun), held);
        Kept::lay::<_, _, _, _, _, _, Elem, _>(stream, sink)
    }
}

/// Packets of eight in halves, one after the other.
pub(crate) type Quarter<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Packet,
    Stashed = Fresh,
    Context = Standalone,
> = Stream<
    'l,
    T,
    Stage,
    X,
    C,
    S,
    m![{ Time }, { Packet } / 4],
    m![{ Packet } % 4],
    f32,
    Stashed,
    Context,
>;

/// [`Quarter`] of the elements `Elem` in their own order.
pub(crate) type OwnQuarter<'l, const T: Tu, Stage, X, C, S, Elem, Stashed = Fresh> =
    Quarter<'l, T, Stage, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8], Stashed>;

/// Two streams of `As` in packets of eight.
pub(crate) type EightPair<'l, const T: Tu, As, X, C, S, Rows, Packet> =
    VectorTensorPair<'l, T, As, Tag, X, C, S, Rows, Packet, { Way8 }>;

/// Two streams, each in packets of eight in halves, one after the other.
pub(crate) type QuarterPair<'l, const T: Tu, X, C, S, Rows, Packet> = VectorTensorPair<
    'l,
    T,
    f32,
    Narrow,
    X,
    C,
    S,
    m![{ Rows }, { Packet } / 4],
    m![{ Packet } % 4],
    { Way4 },
>;

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()>
    for Function<F, (), PhantomData<Narrow>>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, X, C, S, Time, Packet>,
    ) -> Quarter<'l, T, Stage, X, C, S, Time, Packet, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        let stream = stream
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split();
        (self.f)(stream).vector_widen_concat().vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, Held, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, Held>
    for Function<F, ((),), PhantomData<Narrow>>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, X, C, S, Time, Packet>,
        Held,
    ) -> Quarter<'l, T, Stage, X, C, S, Time, Packet, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        let stream = stream
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split();
        (self.f)(stream, held).vector_widen_concat().vector_final()
    }
}

impl<const T: Tu, X, C, S, Time, Packet, Rows, Axis, F, Stage>
    Stages<T, X, C, S, Time, Packet, S, Rows, Packet, f32, ()>
    for Function<F, (Axis, ()), PhantomData<Narrow>>
where
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Rows: M,
    Axis: AxisName,
    F: for<'l> Fn(
        QuarterPair<'l, T, X, C, S, Rows, Packet>,
    ) -> Quarter<'l, T, Stage, X, C, S, Rows, Packet, Fresh, Zipped>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Rows, Packet> {
        let halves = stream
            .vector_intra_slice_unzip::<Axis, Rows>()
            .vector_narrow_split();
        (self.f)(halves).vector_widen_concat().vector_final()
    }
}

impl<const T: Tu, X, C, S, Time, Packet, Rows, Axis, Held, F, Stage>
    Stages<T, X, C, S, Time, Packet, S, Rows, Packet, f32, Held>
    for Function<F, (Axis, ((),)), PhantomData<Narrow>>
where
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Rows: M,
    Axis: AxisName,
    F: for<'l> Fn(
        QuarterPair<'l, T, X, C, S, Rows, Packet>,
        Held,
    ) -> Quarter<'l, T, Stage, X, C, S, Rows, Packet, Fresh, Zipped>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Rows, Packet> {
        let halves = stream
            .vector_intra_slice_unzip::<Axis, Rows>()
            .vector_narrow_split();
        (self.f)(halves, held).vector_widen_concat().vector_final()
    }
}

impl<const T: Tu, X, C, S, Time, Packet, Rows, Axis, D, As, F, Stage, Stashed, Context>
    Stages<T, X, C, S, Time, Packet, S, Rows, Packet, D, ()>
    for Function<F, (Axis, ()), TagMode<As>>
where
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Rows: M,
    Axis: AxisName,
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        EightPair<'l, T, As, X, C, S, Rows, Packet>,
    ) -> Eight<'l, T, Stage, X, C, S, Rows, Packet, D, Stashed, Context>,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: Commitable,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Rows, Packet> {
        (self.f)(stream.vector_intra_slice_unzip::<Axis, Rows>()).vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D, As, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, D, ()> for Function<F, (), TagMode<As>>
where
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet, As>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Time, Packet> {
        (self.f)(stream.vector_intra_slice_tag(self.opening)).vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D, As, Held, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, D, Held> for Function<F, ((),), TagMode<As>>
where
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet, As>,
        Held,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = As;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Time, Packet> {
        (self.f)(stream.vector_intra_slice_tag(self.opening), held).vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, Held, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, Held> for Function<F, ((),), ()>
where
    F: for<'l> Fn(
        VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        Held,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        (self.f)(stream, held).vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()> for Function<F, (), ()>
where
    F: for<'l> Fn(
        VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        (self.f)(stream).vector_final()
    }
}
