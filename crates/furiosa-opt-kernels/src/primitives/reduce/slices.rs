//! [`Slices`]: a reduction over slices, before any stage within one.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::InterFirst;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceStage, Standalone, Tag,
};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Eight, Lays, Order, Packets, Sink, Stages};

/// An axis held a value a slice, read in `Order`: the slices that the destination does not tell
/// apart combine theirs.
///
/// - A destination of registers holds `Rows` packets.
/// - Where `Rows` is an [`Along`](super::Along), the packets that the slices leave are those of its
///   order, and its axis is then reduced within each slice. The slices of an axis whose rows go to a
///   slice each read a packet to the next owner of the rows each: one whose packets all came in a row
///   would hold the others up in its float stage.
pub struct Slices<Order, Rows = ()>(PhantomData<fn() -> (Order, Rows)>);

impl<const BY: ReduceOp, const T: Tu, Dst, Time: M, Packet: M, Kept, Wide, Fetch, Rows>
    Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T>
{
    /// Combines the slices' values as they are.
    pub const fn new()
    -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, ((), (), ())>
    {
        Reduce(((), (), ()), PhantomData)
    }

    /// Combines `f` of the slices' values.
    pub const fn before<X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, (F, (), ())>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Reduce((f, (), ()), PhantomData)
    }

    /// Combines the slices' values, then maps the result by `g`.
    pub const fn after<X: M, C: M, S: M, G, Stage, Stashed>(
        g: G,
    ) -> Reduce<BY, Dst, Slices<Packets<Time, Packet, Kept, Wide, Fetch>, Rows>, T, ((), G, ())>
    where
        G: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, f32, Fresh, Standalone, { InterFirst }>,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            Time,
            Packet,
            f32,
            Stashed,
            Standalone,
            { InterFirst },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Reduce(((), g, ()), PhantomData)
    }
}

impl<const BY: ReduceOp, const T: Tu, Dst, Over, G> Reduce<BY, Dst, Over, T, ((), G, ())> {
    /// Combines each aligned run of `2^span` slices, a number known at run time, and not all: every
    /// slice of a run holds the result.
    pub fn within(self, span: usize) -> Reduce<BY, Dst, Over, T, ((), G, usize)> {
        Reduce(((), self.0.1, span), PhantomData)
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Over,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    D: VeScalar,
> Stages<T, X, C, S, Time, Packet, To, Time, Packet, D, ()>
    for Reduce<BY, Dst, Slices<O, Over>, T, ((), (), ())>
{
    type As = D;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, D, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, X, C, To, Time, Packet> {
        stream.reduce_slices::<BY, _, _>().vector_final()
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Over,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    G,
    Stage,
    Stashed,
> Stages<T, X, C, S, Time, Packet, To, Time, Packet, f32, ()>
    for Reduce<BY, Dst, Slices<O, Over>, T, ((), G, ())>
where
    G: for<'l> Fn(
        Eight<'l, T, Tag, X, C, To, Time, Packet, f32, Fresh, Standalone, { InterFirst }>,
    ) -> Eight<
        'l,
        T,
        Stage,
        X,
        C,
        To,
        Time,
        Packet,
        f32,
        Stashed,
        Standalone,
        { InterFirst },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, To, Time, Packet> {
        let whole: Eight<'_, _, _, _, _, To, Time, _, _, _, _, _> =
            stream.reduce_slices::<BY, _, _>();
        (self.0.1)(whole.plain()).vector_final()
    }
}

impl<const BY: ReduceOp, const T: Tu, Dst, O, Over, X: M, C: M, S: M, Time: M, Packet: M>
    Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()>
    for Reduce<BY, Dst, Slices<O, Over>, T, ((), (), usize)>
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        stream.reduce_span::<BY>(self.0.2).vector_final()
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Over,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    G,
    Stage,
    Stashed,
> Stages<T, X, C, S, Time, Packet, S, Time, Packet, f32, ()>
    for Reduce<BY, Dst, Slices<O, Over>, T, ((), G, usize)>
where
    G: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet, f32, Fresh, Standalone, { InterFirst }>,
    ) -> Eight<
        'l,
        T,
        Stage,
        X,
        C,
        S,
        Time,
        Packet,
        f32,
        Stashed,
        Standalone,
        { InterFirst },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, S, Time, Packet> {
        let whole: Eight<'_, _, _, _, _, S, Time, _, _, _, _, _> =
            stream.reduce_span::<BY>(self.0.2);
        (self.0.1)(whole.plain()).vector_final()
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Over,
    X: M,
    C: M,
    S: M,
    To: M,
    Time: M,
    Packet: M,
    Rows: M,
    F,
    Stage,
    Stashed,
> Stages<T, X, C, S, Time, Packet, To, Rows, Packet, f32, ()>
    for Reduce<BY, Dst, Slices<O, Over>, T, (F, (), ())>
where
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, S, Time, Packet>,
    ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed>,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, To, Rows, Packet> {
        (self.0.0)(stream.vector_intra_slice_tag(TagMode::Zero))
            .reduce_slices::<BY, To, Rows>()
            .vector_final()
    }
}

impl<'a, const T: Tu, const BY: ReduceOp, K, R, As, In, Out, X, C, S, To, Source, Elem, O, F>
    Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Reduce<BY, DmTensor<Out, X, C, To, Elem>, Slices<O>, T, F>
where
    Self: Stages<T, X, C, S, O::Time, O::Packet, To, O::Time, O::Packet, Out::Lane, (), As = As>,
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, To, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<
            In,
            (),
            T,
            Kept: Lays<Out, <O as Order<In, (), T>>::Packet>,
            Element: FetchCast<As>,
            Position: CanApplyFetchCast,
        >,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.run::<O, O::Kept, Elem, _, _, _, _, _>(begun, (), sink)
    }
}

impl<'a, const BY: ReduceOp, As, In, X, C, S, To, Source, Elem, O, Rows, F>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Reduce<BY, VrfTensor<f32, X, C, To, Elem>, Slices<O, Rows>, { Tu::Main }, F>
where
    Self: Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, To, Rows, O::Packet, f32, (), As = As>,
    As: VeScalar,
    In: MaterializableScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Rows: M,
{
    type Output = VrfTensor<f32, X, C, To, Elem>;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = O::read(device.main.begin(source));
        self.apply(stream, ()).to_vrf(&mut device.sub)
    }
}
