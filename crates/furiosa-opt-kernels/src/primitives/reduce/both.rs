//! A reduction over slices, then of an axis within each: [`Slices`] followed by an
//! [`Along`](super::Along).

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::InterFirst;
use furiosa_opt_std::prelude::stage::{CanTransitionTo, IntraSliceReduce, Standalone, Tag};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use super::intra::Within;
use super::slices::Slices;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{Eight, Four, Lays, Order, Packets, Sink, Stages};

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Axis,
    Time: M,
    Lanes: M,
    Mid: M,
    Rows: M,
    Packet: M,
    Kept,
>
    Reduce<
        BY,
        Dst,
        Slices<O, Within<Axis, Packets<Time, Lanes>, Mid, Rows, Packet, Kept, false>>,
        T,
    >
{
    /// Combines the slices' values, reduces `f` of the result and maps what that leaves by `g`.
    pub const fn on<X: M, C: M, S: M, F, G, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Slices<O, Within<Axis, Packets<Time, Lanes>, Mid, Rows, Packet, Kept, false>>,
        T,
        (F, G, ()),
    >
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Lanes, f32, Fresh, Standalone, { InterFirst }>,
        )
            -> Four<'l, T, First, X, C, S, Part, Few, f32, Stashed, { InterFirst }>,
        G: for<'l> Fn(
            Four<
                'l,
                T,
                IntraSliceReduce,
                X,
                C,
                S,
                Mid,
                m![{ Packet } % 4],
                f32,
                Stashed,
                { InterFirst },
            >,
        ) -> Eight<
            'l,
            T,
            Last,
            X,
            C,
            S,
            Rows,
            Packet,
            f32,
            Stashed,
            Standalone,
            { InterFirst },
        >,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce((f, g, ()), PhantomData)
    }
}

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    O,
    Axis,
    X: M,
    C: M,
    S: M,
    To: M,
    Read: M,
    Time: M,
    Lanes: M,
    Mid: M,
    Rows: M,
    Packet: M,
    Kept,
    F,
    G,
    First,
    Last,
    Part,
    Few,
    Stashed,
> Stages<T, X, C, S, Read, Lanes, To, Rows, Packet, f32, ()>
    for Reduce<
        BY,
        Dst,
        Slices<O, Within<Axis, Packets<Time, Lanes>, Mid, Rows, Packet, Kept, false>>,
        T,
        (F, G, ()),
    >
where
    Axis: AxisName,
    F: for<'l> Fn(
        Eight<'l, T, Tag, X, C, To, Time, Lanes, f32, Fresh, Standalone, { InterFirst }>,
    ) -> Four<'l, T, First, X, C, To, Part, Few, f32, Stashed, { InterFirst }>,
    G: for<'l> Fn(
        Four<
            'l,
            T,
            IntraSliceReduce,
            X,
            C,
            To,
            Mid,
            m![{ Packet } % 4],
            f32,
            Stashed,
            { InterFirst },
        >,
    ) -> Eight<
        'l,
        T,
        Last,
        X,
        C,
        To,
        Rows,
        Packet,
        f32,
        Stashed,
        Standalone,
        { InterFirst },
    >,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Part: M,
    Few: M,
    Stashed: StashState,
{
    type As = f32;

    fn apply<'l>(
        self,
        stream: VectorInitTensor<'l, T, f32, X, C, S, Read, Lanes>,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, X, C, To, Rows, Packet> {
        let (f, g, ()) = self.0;
        let whole: Eight<'_, _, _, _, _, To, Time, _, _, _, _, _> =
            stream.reduce_slices::<BY, _, _>();
        g(f(whole.plain()).reduce::<BY, Axis, _, _>()).vector_final()
    }
}

impl<
    'a,
    const T: Tu,
    const BY: ReduceOp,
    K,
    R,
    As,
    In,
    Out,
    X,
    C,
    S,
    To,
    Source,
    Elem,
    O,
    Axis,
    Read,
    Mid,
    Rows,
    Packet,
    Kept,
    F,
> Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Reduce<
        BY,
        DmTensor<Out, X, C, To, Elem>,
        Slices<O, Within<Axis, Read, Mid, Rows, Packet, Kept, false>>,
        T,
        F,
    >
where
    Self: Stages<T, X, C, S, O::Time, O::Packet, To, Rows, Packet, Out::Lane, (), As = As>,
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
    O: Order<In, (), T, Element: FetchCast<As>, Position: CanApplyFetchCast>,
    Rows: M,
    Packet: M,
    Kept: Lays<Out, Packet>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.run::<O, Kept, Elem, _, _, _, _, _>(begun, (), sink)
    }
}
