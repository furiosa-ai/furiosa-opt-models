//! Reductions within a slice: [`Along`] and [`Down`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::VeOrder::IntraFirst;
use furiosa_opt_std::prelude::stage::{IntraSliceReduce, Tag, VeOrder};
use furiosa_opt_std::prelude::*;

use super::Reduce;
use super::around::Around;
use crate::primitives::Command;
use crate::primitives::hardware::ve::{
    Alone, Call, Eight, Fetched, Four, Lays, Order, Packets, Stages, Tags, VeOutput, read, run,
};

/// Axis `Axis` reduced to one value for each of `Rows`, the lanes of a packet too.
///
/// - The destination stores `Kept` of the eight places a row has, or lays the rows as
///   [`Dense`](crate::primitives::hardware::ve::Dense) or
///   [`Turned`](crate::primitives::hardware::ve::Turned).
/// - `Reach` is `()` for a reduction within a slice. With `Everywhere`, the slices that the
///   destination does not tell apart then combine theirs, so all of them hold the result.
///
/// Its stage functions are `f` before the reduction and `g` after it.
pub type Along<Axis, Order, Rows, Kept = m![1 # 8], Reach = ()> =
    Within<Axis, Order, Rows, Rows, m![1 # 8], Kept, Reach>;

/// Axis `Axis` reduced in every lane by itself, into `Rows` packets of `Packet`.
pub type Down<Axis, Order, Rows, Packet, Reach = ()> =
    Within<Axis, Order, m![{ Rows }, { Packet } / 4], Rows, Packet, Packet, Reach>;

/// `Axis`, read in `Order`, reduced to `Left` packets of four lanes, which the last stages make
/// `Rows` packets of `Packet`, laid as `Kept`.
pub struct Within<Axis, Order, Left, Rows, Packet, Kept, Reach>(
    PhantomData<fn() -> (Axis, Order, Left, Rows, Packet, Kept, Reach)>,
);

/// A reduction over slices too.
pub(crate) struct Everywhere;

/// The rows that a reduction leaves, four lanes wide.
pub(super) type Left<
    'l,
    const T: Tu,
    X,
    C,
    S,
    Time,
    Packet,
    D,
    Stashed,
    const ORDER: VeOrder = { IntraFirst },
> = Four<'l, T, IntraSliceReduce, X, C, S, Time, m![{ Packet } % 4], D, Stashed, ORDER>;

impl<
    const BY: ReduceOp,
    const T: Tu,
    Dst,
    Axis,
    Time: M,
    Lanes: M,
    Laid,
    Wide,
    Fetch,
    Mid: M,
    Rows: M,
    Packet: M,
    Kept,
    Reach,
>
    Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
        T,
    >
{
    /// Reduces an FP32 stream of the source.
    pub const fn on<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
        T,
        Around<
            BY,
            Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
            Tags<f32>,
            F,
            G,
        >,
    >
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Lanes, f32>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce(Around::new(None, f, g), PhantomData)
    }

    /// Reduces an I32 stream of the source.
    pub const fn words<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
        T,
        Around<
            BY,
            Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
            Tags<i32>,
            F,
            G,
        >,
    >
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Lanes, i32>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce(Around::new(None, f, g), PhantomData)
    }

    /// Reduces an FP32 stream that `f` tags itself, as by a register of tags.
    pub const fn untagged<X: M, C: M, S: M, F, G, D, Lane, First, Last, Part, Few, Stashed>(
        f: F,
        g: G,
    ) -> Reduce<
        BY,
        Dst,
        Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
        T,
        Around<
            BY,
            Within<Axis, Packets<Time, Lanes, Laid, Wide, Fetch>, Mid, Rows, Packet, Kept, Reach>,
            (),
            F,
            G,
        >,
    >
    where
        F: for<'l> Fn(
            Fetched<'l, T, X, C, S, Time, Lanes>,
        ) -> Four<'l, T, First, X, C, S, Part, Few, D, Stashed>,
        G: for<'l> Fn(
            Left<'l, T, X, C, S, Mid, Packet, D, Stashed>,
        ) -> Eight<'l, T, Last, X, C, S, Rows, Packet, Lane, Stashed>,
        D: VeScalar,
        Lane: VeScalar,
        First: stage::Stage,
        Last: stage::Stage,
        Part: M,
        Few: M,
        Stashed: StashState,
    {
        Reduce(Around::new((), f, g), PhantomData)
    }
}

impl<
    'a,
    const T: Tu,
    const BY: ReduceOp,
    Args,
    K,
    R,
    In,
    Out,
    X,
    C,
    S,
    To,
    Source,
    Elem,
    Axis,
    O,
    Mid,
    Rows,
    Packet,
    Kept,
    Reach,
    F,
> Command<Args>
    for Reduce<
        BY,
        DmTensor<Out, X, C, To, Elem>,
        Within<Axis, O, Mid, Rows, Packet, Kept, Reach>,
        T,
        F,
    >
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, To, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In>,
    Rows: M,
    Packet: M,
    Kept: Lays<Out, Packet>,
    F: Stages<T, X, C, S, O::Time, O::Packet, To, Rows, Packet, Out::Lane, ()>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        let begun = device.tu::<T>().begin(input);
        run::<T, O, Kept, _, Elem, _, _, _, _, _, _, _, _, _, _, _, _>(begun, (&self.0, ()), sink)
    }
}

impl<
    'a,
    const BY: ReduceOp,
    In,
    Out,
    X,
    C,
    S,
    To,
    Source,
    Elem,
    Axis,
    O,
    Mid,
    Rows,
    Packet,
    Kept,
    Reach,
    F,
> Command<DmTensorView<'a, In, X, C, S, Source>>
    for Reduce<
        BY,
        VrfTensor<Out, X, C, To, Elem>,
        Within<Axis, O, Mid, Rows, Packet, Kept, Reach>,
        { Tu::Main },
        F,
    >
where
    In: MaterializableScalar + FetchCast<F::As>,
    Out: VeScalar,
    X: M,
    C: M,
    S: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order<In>,
    Rows: M,
    Packet: M,
    F: Stages<{ Tu::Main }, X, C, S, O::Time, O::Packet, To, Rows, Packet, Out, ()>,
{
    type Output = VrfTensor<Out, X, C, To, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = read::<_, O, _, _, _, _, _, _, _>(device.main.begin(input));
        self.0.run(stream, ()).to_vrf(&mut device.sub)
    }
}
