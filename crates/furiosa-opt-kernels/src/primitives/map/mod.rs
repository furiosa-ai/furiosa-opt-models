use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag};
use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::ve::{
    Eight, Function, Lays, Order, Own, OwnEight, OwnQuarter, Packets, Quarter, Routed, Sink, Stages,
};

mod convert;
mod register;
mod round;
mod table;

/// A pass of `UNIT` that ends in `Dst`, and the function of every value that it computes.
///
/// It reads the source in the order of `Dst`'s elements, FP32 four lanes wide, or in the
/// [`Packets`] of `Order`, eight lanes wide. A function of I32 values takes eight lanes in either.
/// Where `F` is `()`, the values take no stage of the vector engine.
pub struct Map<Dst, Order = (), const UNIT: Tu = { Tu::Main }, F = ()>(
    F,
    PhantomData<fn() -> (Dst, Order)>,
);

impl<const T: Tu, Out: MaterializableScalar, X: M, C: M, S: M, Elem: M>
    Map<DmTensor<Out, X, C, S, Elem>, (), T>
{
    pub const fn on<F, Stage, Stashed>(
        f: F,
    ) -> Map<DmTensor<Out, X, C, S, Elem>, Own<Elem>, T, Function<F, (), PhantomData<Narrow>>>
    where
        F: for<'l> Fn(
            OwnQuarter<'l, T, Narrow, X, C, S, Elem>,
        ) -> OwnQuarter<'l, T, Stage, X, C, S, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(PhantomData, f), PhantomData)
    }

    /// As [`on`](Self::on), over packets of eight, which the stage function tags first.
    pub const fn eights<F, Stage, Stashed>(
        f: F,
    ) -> Map<
        DmTensor<Out, X, C, S, Elem>,
        Packets<m![{ Elem } / 8], m![{ Elem } % 8]>,
        T,
        Function<F, (), ()>,
    >
    where
        F: for<'l> Fn(
            VectorInitTensor<'l, T, f32, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8]>,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new((), f), PhantomData)
    }

    /// `f` of an I32 source.
    pub const fn words<D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<
        DmTensor<Out, X, C, S, Elem>,
        Packets<m![{ Elem } / 8], m![{ Elem } % 8]>,
        T,
        Function<F, (), TagMode<i32>>,
    >
    where
        F: for<'l> Fn(
            OwnEight<'l, T, Tag, X, C, S, Elem, i32>,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }

    /// [`words`](Self::words), each value tagged by the four `comparisons` it passes, for
    /// [`select`](VectorTensor::select) and guarded operands.
    pub const fn tagged<D: VeScalar, F, Stage, Stashed>(
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> Map<
        DmTensor<Out, X, C, S, Elem>,
        Packets<m![{ Elem } / 8], m![{ Elem } % 8]>,
        T,
        Function<F, (), TagMode<i32>>,
    >
    where
        F: for<'l> Fn(
            OwnEight<'l, T, Tag, X, C, S, Elem, i32>,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(
            Function::new(TagMode::Comparison(comparisons), f),
            PhantomData,
        )
    }

    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast()
    -> Map<DmTensor<Out, X, C, S, Elem>, Packets<m![{ Elem } / 8], m![{ Elem } % 8]>, T> {
        Map((), PhantomData)
    }
}

impl<const T: Tu, X: M, C: M, S: M, Elem: M> Map<VrfTensor<f32, X, C, S, Elem>, (), T> {
    pub const fn on<F, Stage, Stashed>(
        f: F,
    ) -> Map<VrfTensor<f32, X, C, S, Elem>, Own<Elem>, T, Function<F, (), PhantomData<Narrow>>>
    where
        F: for<'l> Fn(
            OwnQuarter<'l, T, Narrow, X, C, S, Elem>,
        ) -> OwnQuarter<'l, T, Stage, X, C, S, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(PhantomData, f), PhantomData)
    }
}

impl<const T: Tu, Dst, Elem: M> Map<Dst, Own<Elem>, T> {
    /// `f` of an FP32 stream of the source, eight lanes wide.
    pub const fn on<X: M, C: M, S: M, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Own<Elem>, T, Function<F, (), TagMode<f32>>>
    where
        F: for<'l> Fn(
            OwnEight<'l, T, Tag, X, C, S, Elem, f32>,
        ) -> OwnEight<'l, T, Stage, X, C, S, Elem, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }
}

/// The passes in a named order.
impl<const T: Tu, Dst, Time: M, Packet: M, Kept, FetchTime, Fetch>
    Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T>
{
    /// `f` of an FP32 stream of the source.
    pub const fn on<X: M, C: M, S: M, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Function<F, (), TagMode<f32>>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, f32>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }

    /// As [`on`](Self::on), four lanes wide.
    pub const fn fours<X: M, C: M, S: M, F, Stage, Stashed>(
        f: F,
    ) -> Map<
        Dst,
        Packets<Time, Packet, Kept, FetchTime, Fetch>,
        T,
        Function<F, (), PhantomData<Narrow>>,
    >
    where
        F: for<'l> Fn(
            Quarter<'l, T, Narrow, X, C, S, Time, Packet>,
        ) -> Quarter<'l, T, Stage, X, C, S, Time, Packet, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(PhantomData, f), PhantomData)
    }

    /// `f` of an I32 source.
    pub const fn words<X: M, C: M, S: M, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Function<F, (), TagMode<i32>>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, i32>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }

    /// `f` of a stream whose values are tagged by the four `comparisons` they pass.
    pub const fn tagged<X: M, C: M, S: M, In: VeScalar, D: VeScalar, F, Stage, Stashed>(
        comparisons: [Cmp<In>; 4],
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Function<F, (), TagMode<In>>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, In>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(
            Function::new(TagMode::Comparison(comparisons), f),
            PhantomData,
        )
    }

    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast() -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T> {
        Map((), PhantomData)
    }
}

impl<Out: CommitScalar, X: M, C: M, To: M, Elem: M, Turn, Time: M, Packet: M, Kept, Wide, Fetch>
    Map<DmTensor<Out, X, C, To, Elem>, Routed<Turn, Packets<Time, Packet, Kept, Wide, Fetch>>>
{
    /// `f` of a stream that has passed the switch, whose packets leave it as `Turn`.
    pub const fn routed<F, Stage, Stashed>(
        f: F,
    ) -> Map<
        DmTensor<Out, X, C, To, Elem>,
        Routed<Turn, Packets<Time, Packet, Kept, Wide, Fetch>>,
        { Tu::Main },
        Function<F, (), TagMode<Out::Lane>>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, X, C, To, Time, Packet, Out::Lane>,
        )
            -> Eight<'l, { Tu::Main }, Stage, X, C, To, Time, Packet, Out::Lane, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Function::new(TagMode::Zero, f), PhantomData)
    }
}

/// A source alone makes a tensor of its own.
impl<'a, const T: Tu, In, Out, X, C, S, Source, Elem, O, F>
    Command<DmTensorView<'a, In, X, C, S, Source>> for Map<DmTensor<Out, X, C, S, Elem>, O, T, F>
where
    Self: Command<(DmTensorView<'a, In, X, C, S, Source>, ())>,
    In: Scalar,
    Out: Scalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = <Self as Command<(DmTensorView<'a, In, X, C, S, Source>, ())>>::Output;

    fn execute(
        self,
        device: &mut Device,
        source: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        self.execute(device, (source, ()))
    }
}

impl<'a, const T: Tu, K, R, As, In, Out, X, C, S, Source, Elem, O, F, Opening>
    Command<(DmTensorView<'a, In, X, C, S, Source>, K)>
    for Map<DmTensor<Out, X, C, S, Elem>, O, T, Function<F, (), Opening>>
where
    Device: AsMut<TuContext<T>>,
    K: Sink<Out, X, C, S, Elem, Output = R>,
    As: VeScalar,
    In: MaterializableScalar,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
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
    Function<F, (), Opening>:
        Stages<T, X, C, S, O::Time, O::Packet, S, O::Time, O::Packet, Out::Lane, (), As = As>,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, sink): (DmTensorView<'a, In, X, C, S, Source>, K),
    ) -> R {
        let begun = device.tu::<T>().begin(source);
        self.0
            .run::<O, O::Kept, Elem, _, _, _, _, _>(begun, (), sink)
    }
}

/// Values change slices first, at the switch of the same pass.
impl<'a, K, R, As, In, Out, X, C, S, To, Source, Elem, O, F, Opening>
    Command<(DmTensorView<'a, In, X, C, S, Source>, SwitchConfig, K)>
    for Map<DmTensor<Out, X, C, To, Elem>, O, { Tu::Main }, Function<F, (), Opening>>
where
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
            Kept: Lays<Out, <O as Order<In>>::Packet>,
            Element: FetchCast<As>,
            Position: CanApplyFetchCast,
        >,
    Function<F, (), Opening>: Stages<
            { Tu::Main },
            X,
            C,
            To,
            O::Time,
            O::Packet,
            To,
            O::Time,
            O::Packet,
            Out::Lane,
            (),
            As = As,
        >,
{
    type Output = R;

    fn execute(
        self,
        device: &mut Device,
        (source, route, sink): (DmTensorView<'a, In, X, C, S, Source>, SwitchConfig, K),
    ) -> R {
        let stream = O::fetch(device.main.begin(source))
            .fetch_cast::<As>()
            .switch::<To, O::Switched>(route)
            .collect::<O::Time, O::Packet>()
            .vector_init();
        O::Kept::lay::<_, _, _, _, _, _, Elem, _>(self.0.apply(stream, ()), sink)
    }
}

/// A function of every value of a tensor, in the pass that `pass` names.
///
/// `map(device, Map::<Dst>::on(|x| x.rsqrt()), source.view())`
///
/// `args` is the source, alone for a tensor of its own, or with the part of a tensor that takes the
/// result: `(source, place)`, or `(source, (place, prefix))` for its first rows. A pass that is
/// [`Routed`](super::order::Routed) takes the route of its switch after the source.
pub fn map<Dst, Order, const UNIT: Tu, F, Args>(
    device: &mut Device,
    pass: Map<Dst, Order, UNIT, F>,
    args: Args,
) -> <Map<Dst, Order, UNIT, F> as Command<Args>>::Output
where
    Map<Dst, Order, UNIT, F>: Command<Args>,
{
    pass.execute(device, args)
}
