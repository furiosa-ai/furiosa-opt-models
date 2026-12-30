//! What a pass does between its fetch and its commit: a stage function, in the lanes it takes.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Commitable, Narrow, Tag, Way, Widen, Zipped,
};
use furiosa_opt_std::prelude::*;

use super::pair::Pair as Streams;
use super::value::{Eight, Fetched, Stream, Value};
use super::{Alone, Beside, Lays, Order, Sink, Stored, read};

/// The comparisons that tag every value of a stream of `D`, if it takes any.
pub(crate) type Tags<D> = Option<[Cmp<D>; 4]>;

/// The stages of a pass that take four lanes, between the engine's own split and join.
pub struct Fours<F, Operands>(pub(crate) F, pub(crate) PhantomData<Operands>);

/// The stages of a pass that take eight lanes of `As`, under tags.
pub struct Eights<F, Operands, As: VeScalar> {
    pub(crate) f: F,
    pub(crate) tags: Tags<As>,
    pub(crate) operands: PhantomData<Operands>,
}

/// The stages of a pass that take eight lanes and tag them themselves.
#[derive(Clone, Copy, Debug)]
pub struct Untagged<F>(pub(crate) F);

/// The operands of a stage function that takes two streams, told apart by `Axis`, and what lies
/// beside them.
pub struct Halves<Axis>(PhantomData<Axis>);

impl<F, Operands, As: VeScalar> Eights<F, Operands, As> {
    pub(crate) const fn new(tags: Tags<As>, f: F) -> Self {
        Self {
            f,
            tags,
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
>
{
    type As: VeScalar;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, Self::As, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, X, C, To, Rows, Lanes>;
}

/// The four lanes of `Elem` in its own order, split from packets of eight.
pub(crate) type Quarter<'l, const T: Tu, Stage, X, C, S, Elem, Stashed = Fresh> =
    Stream<'l, T, Stage, X, C, S, m![{ Elem } / 4], m![{ Elem } % 4], f32, Stashed>;

impl<const T: Tu, X: M, C: M, S: M, Elem: M, F, Stage, Stashed>
    Stages<
        T,
        X,
        C,
        S,
        m![{ Elem } / 8],
        m![{ Elem } % 8],
        S,
        m![{ Elem } / 8],
        m![{ Elem } % 8],
        f32,
        (),
    > for Fours<F, Alone>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, X, C, S, Elem>,
    ) -> Quarter<'l, T, Stage, X, C, S, Elem, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]> {
        let stream = stream
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split();
        (self.0)(Value(stream))
            .0
            .vector_widen_concat()
            .vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Elem: M, Held, F, Stage, Stashed>
    Stages<
        T,
        X,
        C,
        S,
        m![{ Elem } / 8],
        m![{ Elem } % 8],
        S,
        m![{ Elem } / 8],
        m![{ Elem } % 8],
        f32,
        Held,
    > for Fours<F, Beside>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, X, C, S, Elem>,
        Held,
    ) -> Quarter<'l, T, Stage, X, C, S, Elem, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]> {
        let stream = stream
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split();
        (self.0)(Value(stream), held)
            .0
            .vector_widen_concat()
            .vector_final()
    }
}

/// The packets that each of two streams has: `WIDTH` values of `Elem` lie together.
pub(crate) type Rounds<Outer, Inner, Elem, const WIDTH: usize> =
    m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 8];

/// [`Rounds`] four lanes wide.
pub(crate) type Quarters<Outer, Inner, Elem, const WIDTH: usize> =
    m![{ Outer }, { Inner }, { Elem } % { WIDTH } / 4];

/// Two streams before any stage.
pub(crate) type Both<'l, const T: Tu, X, C, S, Time, Packet, As> =
    Streams<'l, T, Tag, X, C, S, Time, Packet, As, { Way::Way8 }>;

/// Two streams four lanes wide, and the one they join in.
pub(crate) type Split<'l, const T: Tu, X, C, S, Time, Elem> =
    Streams<'l, T, Narrow, X, C, S, Time, m![{ Elem } % 4]>;
pub(crate) type Joined<'l, const T: Tu, Stage, X, C, S, Time, Elem> =
    Stream<'l, T, Stage, X, C, S, Time, m![{ Elem } % 4], f32, Fresh, Zipped>;

impl<
    const T: Tu,
    X: M,
    C: M,
    S: M,
    Time: M,
    Outer: M,
    Inner: M,
    Elem: M,
    const WIDTH: usize,
    Axis: AxisName,
    Held,
    F,
    Stage,
>
    Stages<
        T,
        X,
        C,
        S,
        Time,
        m![{ Elem } % 8],
        S,
        Rounds<Outer, Inner, Elem, WIDTH>,
        m![{ Elem } % 8],
        f32,
        Held,
    > for Fours<F, Halves<Axis>>
where
    F: for<'l> Fn(
        Split<'l, T, X, C, S, Quarters<Outer, Inner, Elem, WIDTH>, Elem>,
        Held,
    ) -> Joined<'l, T, Stage, X, C, S, Quarters<Outer, Inner, Elem, WIDTH>, Elem>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, m![{ Elem } % 8]>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Rounds<Outer, Inner, Elem, WIDTH>, m![{ Elem } % 8]>
    {
        let halves = stream
            .vector_intra_slice_unzip::<Axis, Rounds<Outer, Inner, Elem, WIDTH>>()
            .vector_narrow_split();
        (self.0)(Streams(halves), held)
            .0
            .vector_widen_concat()
            .vector_final()
    }
}

impl<const T: Tu, X, C, S, Time, Packet, Rows, Axis, D, As, Held, F, Stage, Stashed, Context>
    Stages<T, X, C, S, Time, Packet, S, Rows, Packet, D, Held> for Eights<F, Halves<Axis>, As>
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
        Both<'l, T, X, C, S, Rows, Packet, As>,
        Held,
    ) -> Eight<'l, T, Stage, X, C, S, Rows, Packet, D, Stashed, Context>,
    Stage: stage::Stage,
    Stashed: StashState,
    Context: Commitable,
{
    type As = As;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Rows, Packet> {
        let halves = Streams(stream.vector_intra_slice_unzip::<Axis, Rows>());
        (self.f)(halves, held).0.vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D, As, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, D, ()> for Eights<F, Alone, As>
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

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Time, Packet> {
        (self.f)(Value(stream.vector_intra_slice_tag(tagging(self.tags))))
            .0
            .vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, D, As, Held, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, D, Held> for Eights<F, Beside, As>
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

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, X, C, S, Time, Packet> {
        let stream = Value(stream.vector_intra_slice_tag(tagging(self.tags)));
        (self.f)(stream, held).0.vector_final()
    }
}

impl<const T: Tu, X: M, C: M, S: M, Time: M, Packet: M, Held, F, Stage, Stashed>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, Held> for Untagged<F>
where
    F: for<'l> Fn(
        Fetched<'l, T, X, C, S, Time, Packet>,
        Held,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        (self.0)(Value(stream), held).0.vector_final()
    }
}

/// How a slice's stream is tagged before its first stage.
pub(crate) const fn tagging<D: VeScalar>(tags: Tags<D>) -> TagMode<D> {
    match tags {
        Some(comparisons) => TagMode::Comparison(comparisons),
        None => TagMode::Zero,
    }
}

/// The pass of `stages` over what `begun` reads, stored as `Kept` lays it: the one body of every
/// primitive of the vector engine.
pub(crate) fn run<
    const T: Tu,
    O,
    Kept,
    Out,
    Elem,
    In,
    X,
    C,
    S,
    Begun,
    Source,
    To,
    Rows,
    Lanes,
    B,
    Held,
    K,
>(
    begun: BeginTensor<'_, T, In, X, C, S, Begun, Source>,
    (stages, held): (&B, Held),
    sink: K,
) -> K::Output
where
    O: Order<In>,
    Kept: Lays<Out, Lanes>,
    B: Stages<T, X, C, S, O::Time, O::Packet, To, Rows, Lanes, Out::Lane, Held>,
    K: Sink<Out, X, C, To, Elem>,
    In: MaterializableScalar + FetchCast<B::As>,
    Out: Stored,
    X: M,
    C: M,
    S: M,
    Begun: M,
    Source: M,
    To: M,
    Rows: M,
    Lanes: M,
    Elem: M,
{
    let stream = stages.run(read::<T, O, _, _, _, _, _, _, _>(begun), held);
    Kept::lay::<_, _, _, _, _, _, Elem, _>(stream, sink)
}
