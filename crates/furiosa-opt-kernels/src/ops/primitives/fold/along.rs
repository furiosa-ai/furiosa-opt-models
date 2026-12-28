//! Folds that name the order of their packets: [`Along`], [`Down`] and [`Slices`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, InterSliceReduce, IntraSliceReduce, IntraSliceStage, Standalone, Tag,
    VeOrder::IntraFirst,
};
use furiosa_opt_std::prelude::*;

use super::{Fold, Monoid, Reduced};
use crate::Module;
use crate::ops::primitives::Lanes;
use crate::ops::primitives::float::{Float, Stored};
use crate::ops::primitives::fold::dot::products::Turned;
use crate::ops::primitives::method::{Main, TensorUnit};
use crate::ops::primitives::pass::{
    Alone, Beside, Call, Destination, Eight, Eights, Fetching, InterEight, OfEights, Order,
    Packets, Sink, Tags, read, tagging,
};

/// Axis `Axis` folded to one value for each of `Rows`, the lanes of a packet too.
///
/// - The destination stores `Kept` of the eight places a row has, or with [`Dense`] the rows'
///   values one after another.
/// - `Reach` is `()` for a fold within a slice. With [`Everywhere`], the slices that the
///   destination does not tell apart then combine theirs, so all of them hold the result.
///
/// Its stage functions are `f` before the fold and `g` after it:
///
/// `Fold::<{ Monoid::Sum }, Dst, Along<Width, Order, m![Row]>>::on(Main, |x| x.narrow().square(), |sum| sum.div(8.0).pad())`
pub type Along<Axis, Order, Rows, Kept = m![1 # 8], Reach = ()> =
    Folded<Axis, Order, Rows, m![(1 # 8) % 4], Rows, m![1 # 8], Kept, Reach>;

/// Axis `Axis` folded in every lane by itself, into `Rows` packets of `Packet`.
pub type Down<Axis, Order, Rows, Packet, Reach = ()> = Folded<
    Axis,
    Order,
    m![{ Rows }, { Packet } / 4],
    m![{ Packet } % 4],
    Rows,
    Packet,
    Packet,
    Reach,
>;

/// `Axis`, read in `Order`, folded to `Time` packets of the four `Lane` and written as `Rows`
/// packets of the eight `Packet`.
pub struct Folded<Axis, Order, Time, Lane, Rows, Packet, Kept, Reach>(
    PhantomData<fn() -> (Axis, Order, Time, Lane, Rows, Packet, Kept, Reach)>,
);

/// A fold over slices too.
pub struct Everywhere;

/// The rows' values one after another, eight bytes at a time.
pub struct Dense;

/// A fold across a runtime number of consecutive slices.
pub struct Span;

/// An axis held a value a slice, read in `Order`: the slices that the destination does not tell
/// apart combine theirs. With [`Dense`], the rows' values lie one after another.
pub struct Slices<Order, Kept = ()>(PhantomData<fn() -> (Order, Kept)>);

/// The stage functions of a fold: `f` before it, of a source read as `As`, and `g` after it, of
/// folded values `Mid`.
pub struct Around<As: VeScalar, Mid, F, G> {
    tags: Tags<As>,
    f: F,
    g: G,
    mid: PhantomData<Mid>,
}

impl<As: VeScalar, Mid, F, G> Around<As, Mid, F, G> {
    const fn new(tags: Tags<As>, f: F, g: G) -> Self {
        Self {
            tags,
            f,
            g,
            mid: PhantomData,
        }
    }
}

/// A stage function of what slices combined to, whose rows [`Slices`] then turns: `Kept` of the
/// packets of each lane beside each other, in `Time` packets.
pub struct Rescaled<F>(F);

pub(crate) type Mapped<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Lane, D, Stashed> =
    Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        Time,
        Lane,
        D,
        Stashed,
        Standalone,
        { IntraFirst },
        { Way4 },
    >;

pub(crate) trait Reaches<const BY: Monoid, D: VeScalar, Slice: M, To: M, Last: stage::Stage> {
    fn reach<'l, const T: Tu, Chip: M, Cluster: M, Rows: M, Packet: M, Stashed: StashState>(
        stream: Eight<'l, T, Last, Chip, Cluster, Slice, Rows, Packet, D, Stashed>,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, To, Rows, Packet>;
}

impl<const BY: Monoid, D: VeScalar, Slice: M, Last: stage::Stage> Reaches<BY, D, Slice, Slice, Last>
    for ()
{
    fn reach<'l, const T: Tu, Chip: M, Cluster: M, Rows: M, Packet: M, Stashed: StashState>(
        stream: Eight<'l, T, Last, Chip, Cluster, Slice, Rows, Packet, D, Stashed>,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, Rows, Packet> {
        stream.0.vector_final()
    }
}

impl<const BY: Monoid, D: Reduced, Slice: M, To: M, Last> Reaches<BY, D, Slice, To, Last>
    for Everywhere
where
    Last: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
{
    fn reach<'l, const T: Tu, Chip: M, Cluster: M, Rows: M, Packet: M, Stashed: StashState>(
        stream: Eight<'l, T, Last, Chip, Cluster, Slice, Rows, Packet, D, Stashed>,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, To, Rows, Packet> {
        D::across::<BY, _, _, _, _, _, To, _, _, _>(stream)
    }
}

pub(crate) trait Keeps<D: Stored, Packet: M> {
    fn keep<'s, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M, Elem: M, S>(
        stream: VectorFinalTensor<'s, T, D::Lane, Chip, Cluster, Slice, Rows, Packet>,
        sink: S,
    ) -> S::Output
    where
        S: Sink<T, D, Chip, Cluster, Slice, Elem>;
}

impl<D: Stored, Packet: M, Kept: M> Keeps<D, Packet> for Kept {
    fn keep<'s, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M, Elem: M, S>(
        stream: VectorFinalTensor<'s, T, D::Lane, Chip, Cluster, Slice, Rows, Packet>,
        sink: S,
    ) -> S::Output
    where
        S: Sink<T, D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::trim::<_, _, _, _, _, _, Kept>(stream))
    }
}

impl<D: Stored> Keeps<D, m![1 # 8]> for Dense {
    fn keep<'s, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M, Elem: M, S>(
        stream: VectorFinalTensor<'s, T, D::Lane, Chip, Cluster, Slice, Rows, m![1 # 8]>,
        sink: S,
    ) -> S::Output
    where
        S: Sink<T, D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::pack(stream))
    }
}

impl<D: Float, Packet: M, Time: M, Kept: M> Keeps<D, Packet> for Turned<(), Time, Kept> {
    fn keep<'s, const T: Tu, Chip: M, Cluster: M, Slice: M, Rows: M, Elem: M, S>(
        stream: VectorFinalTensor<'s, T, f32, Chip, Cluster, Slice, Rows, Packet>,
        sink: S,
    ) -> S::Output
    where
        S: Sink<T, D, Chip, Cluster, Slice, Elem>,
    {
        sink.store(D::turn::<_, _, _, _, _, _, _, Time, Kept>(stream))
    }
}

trait TaggedRead<const T: Tu, O: Order, As: VeScalar, Chip: M, Cluster: M> {
    type Slice: M;

    fn read<'l>(
        self,
        unit: &'l mut TuContext<T>,
        tags: Tags<As>,
    ) -> Eight<'l, T, Tag, Chip, Cluster, Self::Slice, O::Time, O::Packet, As>
    where
        Self: 'l;
}

impl<const T: Tu, O, In, As, Chip: M, Cluster: M, Slice: M, Source: M>
    TaggedRead<T, O, As, Chip, Cluster> for DmTensorView<'_, In, Chip, Cluster, Slice, Source>
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    O: Fetching<In>,
{
    type Slice = Slice;

    fn read<'l>(
        self,
        unit: &'l mut TuContext<T>,
        tags: Tags<As>,
    ) -> Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>
    where
        Self: 'l,
    {
        Lanes(read::<T, O, _, _, _, _, _, _>(unit, self).vector_intra_slice_tag(tagging(tags)))
    }
}

impl<const T: Tu, O, In, Chip: M, Cluster: M, Slice: M, Source: M, TagElem: M>
    TaggedRead<T, O, f32, Chip, Cluster>
    for (
        DmTensorView<'_, In, Chip, Cluster, Slice, Source>,
        &VrfTensor<i4, Chip, Cluster, Slice, TagElem>,
    )
where
    In: MaterializableScalar + FetchCast<f32>,
    O: Fetching<In>,
{
    type Slice = Slice;

    fn read<'l>(
        self,
        unit: &'l mut TuContext<T>,
        _tags: Tags<f32>,
    ) -> Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, f32>
    where
        Self: 'l,
    {
        Lanes(read::<T, O, _, _, _, _, _, _>(unit, self.0).vector_tagged(self.1))
    }
}

impl<
    const BY: Monoid,
    Dst: Destination,
    Axis: AxisName,
    O: Order,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept,
    Reach,
> Fold<BY, Dst, Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>>
{
    /// Folds a stream of what the lanes of `Dst` hold.
    pub const fn on<
        const T: Tu,
        Slice: M,
        Mid: VeScalar,
        Unit,
        F,
        G,
        First,
        Last,
        FourTime,
        Four,
        Stashed,
    >(
        unit: Unit,
        f: F,
        g: G,
    ) -> Fold<
        BY,
        Dst,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<Dst::Lane, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eight<'l, T, Tag, Dst::Chip, Dst::Cluster, Slice, O::Time, O::Packet, Dst::Lane>,
        ) -> Mapped<
            'l,
            T,
            First,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            FourTime,
            Four,
            Mid,
            Stashed,
        >,
        G: for<'l> Fn(
            Mapped<
                'l,
                T,
                IntraSliceReduce,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Stashed,
            >,
        ) -> Eight<
            'l,
            T,
            Last,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            Rows,
            RowPacket,
            Dst::Lane,
            Stashed,
        >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(unit, Around::new(None, f, g), PhantomData)
    }

    /// Folds an FP32 stream of the source, which `f` or `g` turns into an I32 one.
    pub const fn floats<
        const T: Tu,
        Slice: M,
        Mid: VeScalar,
        Unit,
        F,
        G,
        First,
        Last,
        FourTime,
        Four,
        Stashed,
    >(
        unit: Unit,
        f: F,
        g: G,
    ) -> Fold<
        BY,
        Dst,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<f32, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eight<'l, T, Tag, Dst::Chip, Dst::Cluster, Slice, O::Time, O::Packet>,
        ) -> Mapped<
            'l,
            T,
            First,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            FourTime,
            Four,
            Mid,
            Stashed,
        >,
        G: for<'l> Fn(
            Mapped<
                'l,
                T,
                IntraSliceReduce,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Stashed,
            >,
        ) -> Eight<
            'l,
            T,
            Last,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            Rows,
            RowPacket,
            Dst::Lane,
            Stashed,
        >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(unit, Around::new(None, f, g), PhantomData)
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes.
    pub const fn tagged<
        const T: Tu,
        Slice: M,
        Mid: VeScalar,
        Unit,
        F,
        G,
        First,
        Last,
        FourTime,
        Four,
        Stashed,
    >(
        unit: Unit,
        comparisons: [Cmp<Dst::Lane>; 4],
        f: F,
        g: G,
    ) -> Fold<
        BY,
        Dst,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<Dst::Lane, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Eight<'l, T, Tag, Dst::Chip, Dst::Cluster, Slice, O::Time, O::Packet, Dst::Lane>,
        ) -> Mapped<
            'l,
            T,
            First,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            FourTime,
            Four,
            Mid,
            Stashed,
        >,
        G: for<'l> Fn(
            Mapped<
                'l,
                T,
                IntraSliceReduce,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Stashed,
            >,
        ) -> Eight<
            'l,
            T,
            Last,
            Dst::Chip,
            Dst::Cluster,
            Slice,
            Rows,
            RowPacket,
            Dst::Lane,
            Stashed,
        >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(unit, Around::new(Some(comparisons), f, g), PhantomData)
    }
}

impl<
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    As,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Elem,
    Axis,
    O,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
    Reach,
    Unit,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Stashed,
> Module<Args>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<As, Mid, F, G>,
    >
where
    Args: Call<Alone, Sink = S>,
    Args::Inputs: TaggedRead<T, O, As, Chip, Cluster, Slice = Slice>,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    As: VeScalar,
    Mid: Reduced,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Elem: M,
    Axis: AxisName,
    O: Order,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: Keeps<Out, RowPacket>,
    Reach: Reaches<BY, Out::Lane, Slice, To, Last>,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, Mid, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, Mid, Stashed>,
    )
        -> Eight<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, Out::Lane, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    FourTime: M,
    Four: M,
    Stashed: StashState,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let Around { tags, f, g, .. } = &self.1;
        let mapped = f(input.read(Unit::context(device), *tags));
        let folded = g(Mid::within::<
            BY,
            T,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Axis,
            RowTime,
            RowLane,
        >(mapped));
        RowKept::keep::<_, _, _, _, _, Elem, _>(Reach::reach(folded), sink)
    }
}

impl<
    const BY: Monoid,
    Source,
    As,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Elem,
    Axis,
    O,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
    Reach,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Stashed,
> Module<Source>
    for Fold<
        BY,
        VrfTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Main,
        Around<As, Mid, F, G>,
    >
where
    Source: TaggedRead<{ Tu::Main }, O, As, Chip, Cluster, Slice = Slice>,
    As: VeScalar,
    Mid: Reduced,
    Out: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Elem: M,
    Axis: AxisName,
    O: Order,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    Reach: Reaches<BY, Out, Slice, To, Last>,
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
    ) -> Mapped<
        'l,
        { Tu::Main },
        First,
        Chip,
        Cluster,
        Slice,
        FourTime,
        Four,
        Mid,
        Stashed,
    >,
    G: for<'l> Fn(
        Mapped<
            'l,
            { Tu::Main },
            IntraSliceReduce,
            Chip,
            Cluster,
            Slice,
            RowTime,
            RowLane,
            Mid,
            Stashed,
        >,
    ) -> Eight<
        'l,
        { Tu::Main },
        Last,
        Chip,
        Cluster,
        Slice,
        Rows,
        RowPacket,
        Out,
        Stashed,
    >,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    FourTime: M,
    Four: M,
    Stashed: StashState,
{
    type Output = VrfTensor<Out, Chip, Cluster, To, Elem>;

    fn forward(&self, device: &mut Device, input: Source) -> Self::Output {
        let Around { tags, f, g, .. } = &self.1;
        let mapped = f(input.read(&mut device.main, *tags));
        let folded = g(Mid::within::<
            BY,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            _,
            Axis,
            RowTime,
            RowLane,
        >(mapped));
        Reach::reach(folded).to_vrf(&mut device.sub)
    }
}

impl<const BY: Monoid, Dst: Destination, O: Order, Kept> Fold<BY, Dst, Slices<O, Kept>> {
    /// Folds the slices' values directly, past no stage function.
    pub const fn new<Unit: TensorUnit>(unit: Unit) -> Fold<BY, Dst, Slices<O, Kept>, Unit> {
        Fold(unit, (), PhantomData)
    }

    /// Folds `f` of the slices' values.
    pub const fn on<const T: Tu, Slice: M, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, Dst, Slices<O, Kept>, Unit, Eights<F, Alone, Dst::Lane>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: OfEights<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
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
        Fold(unit, Eights::new(None, f), PhantomData)
    }

    /// Folds the slices' values, then maps the result with `f`.
    pub const fn after<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, Dst, Slices<O, Kept>, Unit, Rescaled<F>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            InterEight<'l, T, Tag, Dst::Chip, Dst::Cluster, Dst::Slice, O::Time, O::Packet>,
        ) -> InterEight<
            'l,
            T,
            Stage,
            Dst::Chip,
            Dst::Cluster,
            Dst::Slice,
            O::Time,
            O::Packet,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, Rescaled(f), PhantomData)
    }
}

trait PostSpan<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order> {
    fn finish<'l>(
        &self,
        stream: InterEight<'l, T, InterSliceReduce, Chip, Cluster, Slice, O::Time, O::Packet>,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, O::Time, O::Packet>;
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order> PostSpan<T, Chip, Cluster, Slice, O>
    for ()
{
    fn finish<'l>(
        &self,
        stream: InterEight<'l, T, InterSliceReduce, Chip, Cluster, Slice, O::Time, O::Packet>,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, O::Time, O::Packet> {
        stream.0.vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order, F, Stage, Stashed>
    PostSpan<T, Chip, Cluster, Slice, O> for Rescaled<F>
where
    F: for<'l> Fn(
        InterEight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet>,
    )
        -> InterEight<'l, T, Stage, Chip, Cluster, Slice, O::Time, O::Packet, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    fn finish<'l>(
        &self,
        stream: InterEight<'l, T, InterSliceReduce, Chip, Cluster, Slice, O::Time, O::Packet>,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, O::Time, O::Packet> {
        (self.0)(Lanes(stream.0.vector_intra_slice_tag(TagMode::Zero)))
            .0
            .vector_final()
    }
}

trait PlainSliceStage<
    const T: Tu,
    const BY: Monoid,
    In: Scalar,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    O: Order,
>
{
    fn fold<'l>(
        &self,
        unit: &'l mut TuContext<T>,
        input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    ) -> VectorFinalTensor<'l, T, Out::Lane, Chip, Cluster, To, O::Time, O::Packet>;
}

impl<const T: Tu, const BY: Monoid, In, Out, Chip, Cluster, Slice, To, Source, O>
    PlainSliceStage<T, BY, In, Out, Chip, Cluster, Slice, To, Source, O> for ()
where
    In: MaterializableScalar + FetchCast<Out::Lane>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    O: Fetching<In>,
{
    fn fold<'l>(
        &self,
        unit: &'l mut TuContext<T>,
        input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    ) -> VectorFinalTensor<'l, T, Out::Lane, Chip, Cluster, To, O::Time, O::Packet> {
        let stream = read::<T, O, _, Out::Lane, _, _, _, _>(unit, input);
        Out::Lane::first_across::<BY, T, _, _, _, To, _, _>(stream)
    }
}

impl<const T: Tu, const BY: Monoid, In, Out, Chip, Cluster, Slice, To, Source, O, F, Stage, Stashed>
    PlainSliceStage<T, BY, In, Out, Chip, Cluster, Slice, To, Source, O>
    for Eights<F, Alone, Out::Lane>
where
    In: MaterializableScalar + FetchCast<Out::Lane>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    O: Fetching<In>,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, Out::Lane>,
    ) -> Eight<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        O::Time,
        O::Packet,
        Out::Lane,
        Stashed,
    >,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    fn fold<'l>(
        &self,
        unit: &'l mut TuContext<T>,
        input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    ) -> VectorFinalTensor<'l, T, Out::Lane, Chip, Cluster, To, O::Time, O::Packet> {
        let input = read::<T, O, _, _, _, _, _, _>(unit, input);
        let mapped = (self.f)(Lanes(input.vector_intra_slice_tag(TagMode::Zero)));
        Out::Lane::across::<BY, T, _, _, _, _, To, _, _, _>(mapped)
    }
}

impl<const T: Tu, const BY: Monoid, In, Out, Chip, Cluster, Slice, To, Source, O, F, Stage, Stashed>
    PlainSliceStage<T, BY, In, Out, Chip, Cluster, Slice, To, Source, O> for Rescaled<F>
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    O: Fetching<In>,
    F: for<'l> Fn(
        InterEight<'l, T, Tag, Chip, Cluster, To, O::Time, O::Packet>,
    ) -> InterEight<'l, T, Stage, Chip, Cluster, To, O::Time, O::Packet, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    fn fold<'l>(
        &self,
        unit: &'l mut TuContext<T>,
        input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, To, O::Time, O::Packet> {
        let stream = read::<T, O, _, f32, _, _, _, _>(unit, input)
            .vector_inter_slice_reduce::<To, O::Time>(const { BY.across() })
            .vector_intra_slice_tag(TagMode::Zero);
        (self.0)(Lanes(stream)).0.vector_final()
    }
}

impl<
    'a,
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    O,
    Unit,
    End,
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<O>, Unit, End>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: Scalar,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    O: Order,
    Unit: TensorUnit<Context = TuContext<T>>,
    End: PlainSliceStage<T, BY, In, Out, Chip, Cluster, Slice, To, Source, O>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        sink.store(Out::trim::<_, _, _, _, _, _, O::Kept>(
            self.1.fold(Unit::context(device), input),
        ))
    }
}

impl<
    'a,
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    O,
    Unit,
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<O, Dense>, Unit>
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: MaterializableScalar + FetchCast<Out::Lane>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    O: Fetching<In> + Order<Packet = m![1 # 8]>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = read::<T, O, _, Out::Lane, _, _, _, _>(Unit::context(device), input);
        sink.store(Out::pack(
            Out::Lane::first_across::<BY, T, _, _, _, To, _, _>(stream),
        ))
    }
}

impl<
    'a,
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    O,
    Time,
    Kept,
    Unit,
    F,
    Stage,
    Stashed,
> Module<Args>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<O, Packets<Time, Kept>>,
        Unit,
        Rescaled<F>,
    >
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Time: M,
    Kept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        InterEight<'l, T, Tag, Chip, Cluster, To, O::Time, O::Packet>,
    ) -> InterEight<'l, T, Stage, Chip, Cluster, To, O::Time, O::Packet, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce::<To, O::Time>(const { BY.across() })
            .vector_intra_slice_tag(TagMode::Zero);
        sink.store(Out::turn::<_, _, _, _, _, _, _, Time, Kept>(
            (self.1.0)(Lanes(stream)).0.vector_final(),
        ))
    }
}

impl<
    'a,
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    O,
    Unit,
    End,
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Elem>, Slices<O, Span>, Unit, End>
where
    Args: Call<Beside, Inputs = (DmTensorView<'a, In, Chip, Cluster, Slice, Source>, usize), Sink = S>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
    End: PostSpan<T, Chip, Cluster, Slice, O>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((input, depth), sink) = args.split();
        let reduced = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce_span(const { BY.across() }, depth);
        sink.store(<Out as Float>::trim::<_, _, _, _, _, _, _, O::Kept>(
            self.1.finish(Lanes(reduced)),
        ))
    }
}

impl<'a, const BY: Monoid, In, Chip, Cluster, Slice, To, Source, Elem, O, Rows, F, Stage, Stashed>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Fold<
        BY,
        VrfTensor<f32, Chip, Cluster, To, Elem>,
        Slices<O, Rows>,
        Main,
        Eights<F, Alone, f32>,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    O: Fetching<In>,
    Rows: M,
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, O::Time, O::Packet>,
    ) -> Eight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        O::Time,
        O::Packet,
        f32,
        Stashed,
    >,
    Stage: IntraSliceStage + CanTransitionTo<InterSliceReduce>,
    Stashed: StashState,
{
    type Output = VrfTensor<f32, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let input = read::<_, O, _, _, _, _, _, _>(&mut device.main, input);
        (self.1.f)(Lanes(input.vector_intra_slice_tag(TagMode::Zero)))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final()
            .to_vrf(&mut device.sub)
    }
}
