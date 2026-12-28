use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use super::Float;
use super::float::Stored;
use super::method::{Main, Sub, TensorUnit};
use super::pass::{
    Alone, Call, Destination, Eights, Fetching, Fours, Looked, OfEights, OfFours, Order, Own,
    Plain, Sink, Stages, read, run,
};
use crate::Module;
use crate::tensor::mapping::Packet;

/// A function of every value of a tensor, in one pass of `Unit` that ends in `Dst`. An I32
/// destination maps an I32 tensor, and any other an FP32 stream of its input.
///
/// `Map::<Dst>::on(Sub, |x| x.rsqrt())`
///
/// It reads the source in the order of `Dst`'s elements, or in the [`Packets`](super::Packets) of
/// `Order`, eight lanes wide.
pub struct Map<Dst, Order = (), Unit = (), F = ()>(Unit, F, PhantomData<fn() -> (Dst, Order)>);

/// The order `Order` of a pass that only converts its values.
pub struct Converted<Order>(PhantomData<Order>);

/// The stage function of a pass that keeps the comparisons every value passes.
pub struct Compared<D: VeScalar>([Cmp<D>; 4]);

impl<Out: Float, Chip: M, Cluster: M, Slice: M, Elem: M>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Own<Elem>, Unit, Fours<F, Alone>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfFours<T, Chip, Cluster, Slice, Elem, Stage, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Fours(f, PhantomData), PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>> {
    pub const fn on<F, Stage, Stashed>(
        unit: Sub,
        f: F,
    ) -> Map<VrfTensor<f32, Chip, Cluster, Slice, Elem>, Own<Elem>, Sub, Fours<F, Alone>>
    where
        F: OfFours<{ Tu::Sub }, Chip, Cluster, Slice, Elem, Stage, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Fours(f, PhantomData), PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>> {
    /// `f` of the I32 stream, eight lanes wide.
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, Plain<Elem>, Unit, Eights<F, Alone, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Chip,
                Cluster,
                Slice,
                m![{ Elem } / 8],
                m![{ Elem } % 8],
                i32,
                i32,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(None, f), PhantomData)
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes, for
    /// [`select`](super::Lanes::select) and guarded operands.
    pub const fn tagged<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<i32>; 4],
        f: F,
    ) -> Map<DmTensor<i32, Chip, Cluster, Slice, Elem>, Plain<Elem>, Unit, Eights<F, Alone, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Chip,
                Cluster,
                Slice,
                m![{ Elem } / 8],
                m![{ Elem } % 8],
                i32,
                i32,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(Some(comparisons), f), PhantomData)
    }
}

impl<Out: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>>
{
    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast<Unit: TensorUnit>(
        unit: Unit,
    ) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Converted<Plain<Elem>>, Unit> {
        Map(unit, (), PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, Elem: M> Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>> {
    /// The tags of every value under four `comparisons`, for [`Bare::tagged`](super::Bare::tagged),
    /// in a pass of `Main`.
    pub const fn tags<D: VeScalar>(
        comparisons: [Cmp<D>; 4],
    ) -> Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>, (), Main, Compared<D>> {
        Map(Main, Compared(comparisons), PhantomData)
    }
}

/// The passes in a named order. A destination of registers takes `Sub`, or `Main`, which hands its
/// result to them.
impl<Dst: Destination, O: Order> Map<Dst, O> {
    /// `f` of a stream of what the lanes of `Dst` hold.
    pub const fn on<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<Dst, O, Unit, Eights<F, Alone, Dst::Lane>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                Dst::Lane,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(None, f), PhantomData)
    }

    /// `f` of an FP32 stream of the source, for an I32 destination.
    pub const fn floats<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<Dst, O, Unit, Eights<F, Alone, f32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                f32,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(None, f), PhantomData)
    }

    /// `f` of an I32 source, for an FP32 destination.
    pub const fn words<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Map<Dst, O, Unit, Eights<F, Alone, i32>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                i32,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(None, f), PhantomData)
    }

    /// `f` of a stream whose values are tagged by the four `comparisons` they pass, for
    /// [`select`](super::Lanes::select) and guarded operands.
    pub const fn tagged<const T: Tu, In: VeScalar, Unit, F, Stage, Stashed>(
        unit: Unit,
        comparisons: [Cmp<In>; 4],
        f: F,
    ) -> Map<Dst, O, Unit, Eights<F, Alone, In>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                In,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(unit, Eights::new(Some(comparisons), f), PhantomData)
    }
}

impl<Dst: Destination, Code, O: Order> Map<Dst, Looked<Code, O>> {
    /// `f` of a stream of the codes' values, in a pass of `Main`.
    pub const fn looked<F, Stage, Stashed>(
        f: F,
    ) -> Map<Dst, Looked<Code, O>, Main, Eights<F, Alone, Dst::Lane>>
    where
        F: OfEights<
                { Tu::Main },
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                Dst::Lane,
                Dst::Lane,
                Stage,
                Stashed,
            >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Map(Main, Eights::new(None, f), PhantomData)
    }
}

impl<Out: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M, O: Order>
    Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, O>
{
    /// Each value rounded to the destination's type, past no other stage.
    pub const fn cast<Unit: TensorUnit>(
        unit: Unit,
    ) -> Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Converted<O>, Unit> {
        Map(unit, (), PhantomData)
    }
}

impl<'a, const T: Tu, Args, S, In, Out, Chip, Cluster, Slice, Source, Elem, O, Unit, F> Module<Args>
    for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, O, Unit, F>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Order + Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: Stages<T, Chip, Cluster, Slice, O, Out::Lane, ()>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        run::<T, O, _, _, _, _, _, _, _, _, Elem, _>(
            Unit::context(device),
            &self.1,
            input,
            (),
            sink,
        )
    }
}

impl<'a, In, D, Chip, Cluster, Slice, Source, Elem, O, F>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<VrfTensor<D, Chip, Cluster, Slice, Elem>, O, Sub, F>
where
    In: MaterializableScalar + FetchCast<F::As>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    F: Stages<{ Tu::Sub }, Chip, Cluster, Slice, O, D, ()>,
{
    type Output = VrfTensor<D, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let stream = read::<_, O, _, _, _, _, _, _>(&mut device.sub, input);
        self.1.run(stream, ()).to_vrf()
    }
}

impl<'a, In, D, Chip, Cluster, Slice, Source, Elem, O, F>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<VrfTensor<D, Chip, Cluster, Slice, Elem>, O, Main, F>
where
    In: MaterializableScalar + FetchCast<F::As>,
    D: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    F: Stages<{ Tu::Main }, Chip, Cluster, Slice, O, D, ()>,
{
    type Output = VrfTensor<D, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let stream = read::<_, O, _, _, _, _, _, _>(&mut device.main, input);
        self.1.run(stream, ()).to_vrf(&mut device.sub)
    }
}

impl<'a, In, D, Chip, Cluster, Slice, Source, Elem>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Map<VrfTensor<i4, Chip, Cluster, Slice, Elem>, (), Main, Compared<D>>
where
    In: MaterializableScalar + FetchCast<D>,
    D: VeScalar + Copy,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
{
    type Output = VrfTensor<i4, Chip, Cluster, Slice, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        read::<_, Plain<Elem>, _, _, _, _, _, _>(&mut device.main, input)
            .vector_intra_slice_tag(TagMode::Comparison(self.1.0))
            .vector_log(&mut device.sub)
    }
}

impl<'a, const T: Tu, Args, S, In, Out, Chip, Cluster, Slice, Source, Elem, O, Unit> Module<Args>
    for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Converted<O>, Unit>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<f32>,
    Out: MaterializableScalar,
    f32: CastEngineCast<Out>,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        sink.store(
            Unit::context(device)
                .begin(input)
                .fetch::<O::FetchTime, O::Fetch>()
                .fetch_cast::<f32>()
                .collect::<O::Time, O::Packet>()
                .cast::<Out, m![{ O::Packet } # ({ Symbol<Packet<Out>> })]>()
                .commit_trim::<O::Kept>(),
        )
    }
}

impl<'a, Args, S, In, Code, Out, Chip, Cluster, Slice, Source, Elem, O, F> Module<Args>
    for Map<DmTensor<Out, Chip, Cluster, Slice, Elem>, Looked<Code, O>, Main, F>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar + FetchCast<F::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    F: Stages<{ Tu::Main }, Chip, Cluster, Slice, O, Out::Lane, ()>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = device
            .main
            .begin(input)
            .fetch::<O::FetchTime, O::Fetch>()
            .fetch_table_lookup::<Code>()
            .fetch_cast::<F::As>()
            .collect::<O::Time, O::Packet>()
            .vector_init();
        sink.store(Out::trim::<_, _, _, _, _, _, O::Kept>(
            self.1.run(stream, ()),
        ))
    }
}
