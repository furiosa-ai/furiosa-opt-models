use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{Narrow, Tag};
use furiosa_opt_std::prelude::*;

use super::Command;
use super::hardware::layout::Packet as Flit;
use super::hardware::ve::{
    Alone, Call, Eight, Eights, Fours, Lays, Order, Own, Packets, Plain, Quarter, Stages, read, run,
};
use crate::primitives::hardware::ve::VeOutput;

mod round;
mod table;

/// A pass of `UNIT` that ends in `Dst`, and the function of every value that it computes.
///
/// It reads the source in the order of `Dst`'s elements, FP32 four lanes wide, or in the
/// [`Packets`] of `Order`, eight lanes wide. A function of I32 values takes eight lanes in either.
pub struct Map<Dst, Order = (), const UNIT: Tu = { Tu::Main }, F = ()>(
    F,
    PhantomData<fn() -> (Dst, Order)>,
);

/// `Order` of a pass that takes no stage of the vector engine.
pub struct Converted<Order>(PhantomData<fn() -> Order>);

impl<const T: Tu, Out: MaterializableScalar, X: M, C: M, S: M, Elem: M>
    Map<DmTensor<Out, X, C, S, Elem>, (), T>
{
    pub const fn on<F, Stage, Stashed>(
        f: F,
    ) -> Map<DmTensor<Out, X, C, S, Elem>, Own<Elem>, T, Fours<F, Alone>>
    where
        F: for<'l> Fn(
            Quarter<'l, T, Narrow, X, C, S, Elem>,
        ) -> Quarter<'l, T, Stage, X, C, S, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Fours(f, PhantomData), PhantomData)
    }

    /// `f` of an I32 source.
    pub const fn words<D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<DmTensor<Out, X, C, S, Elem>, Plain<Elem>, T, Eights<F, Alone, i32>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8], i32>,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            D,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(None, f), PhantomData)
    }

    /// [`words`](Self::words), each value tagged by the four `comparisons` it passes, for
    /// [`select`](VectorTensor::select) and guarded operands.
    pub const fn tagged<D: VeScalar, F, Stage, Stashed>(
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> Map<DmTensor<Out, X, C, S, Elem>, Plain<Elem>, T, Eights<F, Alone, i32>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8], i32>,
        ) -> Eight<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
            D,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(Some(comparisons), f), PhantomData)
    }

    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast() -> Map<DmTensor<Out, X, C, S, Elem>, Converted<Plain<Elem>>, T> {
        Map((), PhantomData)
    }
}

impl<const T: Tu, X: M, C: M, S: M, Elem: M> Map<VrfTensor<f32, X, C, S, Elem>, (), T> {
    pub const fn on<F, Stage, Stashed>(
        f: F,
    ) -> Map<VrfTensor<f32, X, C, S, Elem>, Own<Elem>, T, Fours<F, Alone>>
    where
        F: for<'l> Fn(
            Quarter<'l, T, Narrow, X, C, S, Elem>,
        ) -> Quarter<'l, T, Stage, X, C, S, Elem, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Fours(f, PhantomData), PhantomData)
    }
}

impl<X: M, C: M, S: M, Elem: M> Map<VrfTensor<i4, X, C, S, Elem>> {
    /// The tags of every value under four `comparisons`, for a stream
    /// [`tagged`](VectorInitTensor::tagged) by them.
    pub const fn tags<D: VeScalar>(
        comparisons: [Cmp<D>; 4],
    ) -> Map<VrfTensor<i4, X, C, S, Elem>, (), { Tu::Main }, [Cmp<D>; 4]> {
        Map(comparisons, PhantomData)
    }
}

/// The passes in a named order.
impl<const T: Tu, Dst, Time: M, Packet: M, Kept, FetchTime, Fetch>
    Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T>
{
    /// `f` of an FP32 stream of the source.
    pub const fn on<X: M, C: M, S: M, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Eights<F, Alone, f32>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, f32>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(None, f), PhantomData)
    }

    /// `f` of an I32 source.
    pub const fn words<X: M, C: M, S: M, D: VeScalar, F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Eights<F, Alone, i32>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, i32>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(None, f), PhantomData)
    }

    /// `f` of a stream whose values are tagged by the four `comparisons` they pass.
    pub const fn tagged<X: M, C: M, S: M, In: VeScalar, D: VeScalar, F, Stage, Stashed>(
        comparisons: [Cmp<In>; 4],
        f: F,
    ) -> Map<Dst, Packets<Time, Packet, Kept, FetchTime, Fetch>, T, Eights<F, Alone, In>>
    where
        F: for<'l> Fn(
            Eight<'l, T, Tag, X, C, S, Time, Packet, In>,
        ) -> Eight<'l, T, Stage, X, C, S, Time, Packet, D, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Eights::new(Some(comparisons), f), PhantomData)
    }

    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast() -> Map<Dst, Converted<Packets<Time, Packet, Kept, FetchTime, Fetch>>, T> {
        Map((), PhantomData)
    }
}

impl<
    'a,
    const T: Tu,
    Args,
    K,
    R,
    In,
    Out,
    X,
    C,
    S,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    Wide,
    Fetch,
    F,
> Command<Args>
    for Map<DmTensor<Out, X, C, S, Elem>, Packets<Time, Packet, Kept, Wide, Fetch>, T, F>
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: CommitScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: Lays<Out, Packet>,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
    F: Stages<T, X, C, S, Time, Packet, S, Time, Packet, Out::Lane, ()>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        let begun = device.tu::<T>().begin(input);
        run::<
            T,
            Packets<Time, Packet, Kept, Wide, Fetch>,
            Kept,
            _,
            Elem,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
        >(begun, (&self.0, ()), sink)
    }
}

impl<'a, In, D, X, C, S, Source, Elem, Time, Packet, Kept, Wide, Fetch, F>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<D, X, C, S, Elem>, Packets<Time, Packet, Kept, Wide, Fetch>, { Tu::Sub }, F>
where
    In: MaterializableScalar + FetchCast<F::As>,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
    F: Stages<{ Tu::Sub }, X, C, S, Time, Packet, S, Time, Packet, D, ()>,
{
    type Output = VrfTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = read::<_, Packets<Time, Packet, Kept, Wide, Fetch>, _, _, _, _, _, _, _>(
            device.sub.begin(input),
        );
        self.0.run(stream, ()).to_vrf()
    }
}

/// `Main` hands its result to the registers through `Sub`.
impl<'a, In, D, X, C, S, Source, Elem, Time, Packet, Kept, Wide, Fetch, F>
    Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<D, X, C, S, Elem>, Packets<Time, Packet, Kept, Wide, Fetch>, { Tu::Main }, F>
where
    In: MaterializableScalar + FetchCast<F::As>,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
    F: Stages<{ Tu::Main }, X, C, S, Time, Packet, S, Time, Packet, D, ()>,
{
    type Output = VrfTensor<D, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        let stream = read::<_, Packets<Time, Packet, Kept, Wide, Fetch>, _, _, _, _, _, _, _>(
            device.main.begin(input),
        );
        self.0.run(stream, ()).to_vrf(&mut device.sub)
    }
}

impl<'a, In, D, X, C, S, Source, Elem> Command<DmTensorView<'a, In, X, C, S, Source>>
    for Map<VrfTensor<i4, X, C, S, Elem>, (), { Tu::Main }, [Cmp<D>; 4]>
where
    In: MaterializableScalar + FetchCast<D>,
    D: VeScalar + Copy,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
{
    type Output = VrfTensor<i4, X, C, S, Elem>;

    fn execute(
        self,
        device: &mut Device,
        input: DmTensorView<'a, In, X, C, S, Source>,
    ) -> Self::Output {
        read::<_, Plain<Elem>, _, _, _, _, _, _, _>(device.main.begin(input))
            .vector_intra_slice_tag(TagMode::Comparison(self.0))
            .vector_log(&mut device.sub)
    }
}

impl<'a, const T: Tu, Args, K, R, In, Out, X, C, S, Source, Elem, Time, Packet, Kept, Wide, Fetch>
    Command<Args>
    for Map<DmTensor<Out, X, C, S, Elem>, Converted<Packets<Time, Packet, Kept, Wide, Fetch>>, T>
where
    Device: AsMut<TuContext<T>>,
    Args: Call<Alone, Inputs = DmTensorView<'a, In, X, C, S, Source>, Sink = K>,
    K: VeOutput<Elem> + CommitTarget<Out, X, C, S, <K as VeOutput<Elem>>::Element, Output = R>,
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    X: M,
    C: M,
    S: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    Packets<Time, Packet, Kept, Wide, Fetch>: Order<In, Time = Time, Packet = Packet>,
{
    type Output = R;

    fn execute(self, device: &mut Device, args: Args) -> R {
        let (input, sink) = args.split();
        device.tu::<T>()
                .begin(input)
                .fetch::<<Packets<Time, Packet, Kept, Wide, Fetch> as Order<In>>::FetchTime, <Packets<Time, Packet, Kept, Wide, Fetch> as Order<In>>::Fetch>()
                .fetch_cast::<f32>()
                .collect::<Time, Packet>()
                .cast::<Out, m![{ Packet } # ({ Symbol<Flit<Out>> })]>()
                .commit_trim::<Kept>().commit_to(sink)
    }
}

/// A function of every value of a tensor, in the pass that `pass` names.
///
/// `map(device, Map::<Dst>::on(|x| x.rsqrt()), source.view())`
///
/// `args` is the source, alone for a tensor of its own, or with the part of a tensor that takes the
/// result: `(source, place)`, or `(source, place, prefix)` for its first rows.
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
