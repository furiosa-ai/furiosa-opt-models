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
    Alone, Beside, Call, Destination, Eight, Eights, Fetching, OfEights, Order, Packets, Sink,
    Tags, read, tagging,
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

/// The stream of a fold past its stage function, before the fold.
type Mapped<'l, const T: Tu, Stage, Chip, Cluster, Slice, Time, Lane, D, Stashed> = Lanes<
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

/// A stage function that a fold follows.
pub trait Before<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    O: Order,
    As,
    Time: M,
    Lane: M,
    Mid,
    Stage,
    Stashed,
>:
    for<'l> Fn(
    Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
) -> Mapped<'l, T, Stage, Chip, Cluster, Slice, Time, Lane, Mid, Stashed> where
    As: VeScalar,
    Mid: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
{
}

impl<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    O: Order,
    As,
    Time: M,
    Lane: M,
    Mid,
    Stage,
    Stashed,
    F,
> Before<T, Chip, Cluster, Slice, O, As, Time, Lane, Mid, Stage, Stashed> for F
where
    As: VeScalar,
    Mid: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
    ) -> Mapped<'l, T, Stage, Chip, Cluster, Slice, Time, Lane, Mid, Stashed>,
{
}

/// A stage function that follows a fold.
pub trait After<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Lane: M,
    Mid,
    Rows: M,
    Packet: M,
    D,
    Stage,
    Stashed,
>:
    for<'l> Fn(
    Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, Time, Lane, Mid, Stashed>,
) -> Eight<'l, T, Stage, Chip, Cluster, Slice, Rows, Packet, D, Stashed> where
    Mid: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
{
}

impl<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Lane: M,
    Mid,
    Rows: M,
    Packet: M,
    D,
    Stage,
    Stashed,
    G,
> After<T, Chip, Cluster, Slice, Time, Lane, Mid, Rows, Packet, D, Stage, Stashed> for G
where
    Mid: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, Time, Lane, Mid, Stashed>,
    ) -> Eight<'l, T, Stage, Chip, Cluster, Slice, Rows, Packet, D, Stashed>,
{
}

/// How far a fold reaches: from what each of `Slice` folded to what each of `To` holds.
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

/// What a destination of `D` keeps of the `Packet` that every row of a fold leaves.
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
        F: Before<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                O,
                Dst::Lane,
                FourTime,
                Four,
                Mid,
                First,
                Stashed,
            >,
        G: After<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Rows,
                RowPacket,
                Dst::Lane,
                Last,
                Stashed,
            >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(
            unit,
            Around {
                tags: None,
                f,
                g,
                mid: PhantomData,
            },
            PhantomData,
        )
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
        F: Before<T, Dst::Chip, Dst::Cluster, Slice, O, f32, FourTime, Four, Mid, First, Stashed>,
        G: After<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Rows,
                RowPacket,
                Dst::Lane,
                Last,
                Stashed,
            >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(
            unit,
            Around {
                tags: None,
                f,
                g,
                mid: PhantomData,
            },
            PhantomData,
        )
    }

    /// As [`on`](Self::on), each value tagged by the four `comparisons` it passes.
    pub const fn tagged<
        const T: Tu,
        As: VeScalar,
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
        comparisons: [Cmp<As>; 4],
        f: F,
        g: G,
    ) -> Fold<
        BY,
        Dst,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<As, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: Before<T, Dst::Chip, Dst::Cluster, Slice, O, As, FourTime, Four, Mid, First, Stashed>,
        G: After<
                T,
                Dst::Chip,
                Dst::Cluster,
                Slice,
                RowTime,
                RowLane,
                Mid,
                Rows,
                RowPacket,
                Dst::Lane,
                Last,
                Stashed,
            >,
        First: stage::Stage,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Stashed: StashState,
    {
        Fold(
            unit,
            Around {
                tags: Some(comparisons),
                f,
                g,
                mid: PhantomData,
            },
            PhantomData,
        )
    }
}

impl<
    'a,
    const T: Tu,
    const BY: Monoid,
    Args,
    S,
    In,
    As,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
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
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Mid: Reduced,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    O: Fetching<In>,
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
        let input = read::<T, O, _, _, _, _, _, _>(Unit::context(device), input);
        let mapped = f(Lanes(input.vector_intra_slice_tag(tagging(*tags))));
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

/// The tensor with the tag of each of its values in registers, and where the fold goes: `()` for a
/// tensor of its own.
impl<
    'a,
    'b,
    const T: Tu,
    const BY: Monoid,
    S,
    Tags,
    In,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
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
>
    Module<(
        (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            &'b VrfTensor<i4, Chip, Cluster, Slice, Tags>,
        ),
        S,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        Around<f32, Mid, F, G>,
    >
where
    Tags: M,
    S: Sink<T, Out, Chip, Cluster, To, Elem>,
    In: MaterializableScalar + FetchCast<f32>,
    Mid: Reduced,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    O: Fetching<In>,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: Keeps<Out, RowPacket>,
    Reach: Reaches<BY, Out::Lane, Slice, To, Last>,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet>,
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

    fn forward(
        &self,
        device: &mut Device,
        ((input, tags), sink): (
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                &'b VrfTensor<i4, Chip, Cluster, Slice, Tags>,
            ),
            S,
        ),
    ) -> Self::Output {
        let Around { f, g, .. } = &self.1;
        let input = read::<T, O, _, _, _, _, _, _>(Unit::context(device), input);
        let mapped = f(Lanes(input.vector_tagged(tags)));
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

/// A fold on `Main` hands its result to the vector registers.
impl<
    'a,
    const BY: Monoid,
    In,
    As,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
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
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Fold<
        BY,
        VrfTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Main,
        Around<As, Mid, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Mid: Reduced,
    Out: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    O: Fetching<In>,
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

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let Around { tags, f, g, .. } = &self.1;
        let input = read::<_, O, _, _, _, _, _, _>(&mut device.main, input);
        let mapped = f(Lanes(input.vector_intra_slice_tag(tagging(*tags))));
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

impl<
    'a,
    'b,
    const BY: Monoid,
    In,
    Mid,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Tags,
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
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        &'b VrfTensor<i4, Chip, Cluster, Slice, Tags>,
    )>
    for Fold<
        BY,
        VrfTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, O, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Main,
        Around<f32, Mid, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Mid: Reduced,
    Out: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Tags: M,
    Elem: M,
    Axis: AxisName,
    O: Fetching<In>,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    Reach: Reaches<BY, Out, Slice, To, Last>,
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, O::Time, O::Packet>,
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

    fn forward(
        &self,
        device: &mut Device,
        (input, tags): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            &'b VrfTensor<i4, Chip, Cluster, Slice, Tags>,
        ),
    ) -> Self::Output {
        let Around { f, g, .. } = &self.1;
        let input = read::<_, O, _, _, _, _, _, _>(&mut device.main, input);
        let mapped = f(Lanes(input.vector_tagged(tags)));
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
    /// Folds the values as they are.
    pub const fn new<Unit: TensorUnit>(unit: Unit) -> Fold<BY, Dst, Slices<O, Kept>, Unit> {
        Fold(unit, (), PhantomData)
    }

    /// Folds `f` of a stream of what the lanes of `Dst` hold.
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

    /// Folds the values across slices on `unit`, then runs `f` on the reduced stream.
    pub const fn after<const T: Tu, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<BY, Dst, Slices<O, Kept>, Unit, Rescaled<F>>
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Lanes<
                'l,
                T,
                Tag,
                Dst::Chip,
                Dst::Cluster,
                Dst::Slice,
                O::Time,
                O::Packet,
                f32,
                Fresh,
                stage::Standalone,
                { stage::VeOrder::InterFirst },
                { stage::Way::Way8 },
            >,
        ) -> Lanes<
            'l,
            T,
            Stage,
            Dst::Chip,
            Dst::Cluster,
            Dst::Slice,
            O::Time,
            O::Packet,
            f32,
            Stashed,
            stage::Standalone,
            { stage::VeOrder::InterFirst },
            { stage::Way::Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, Rescaled(f), PhantomData)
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
    F,
    Stage,
    Stashed,
> Module<Args>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<O>,
        Unit,
        Eights<F, Alone, Out::Lane>,
    >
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
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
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
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let input = read::<T, O, _, _, _, _, _, _>(Unit::context(device), input);
        let mapped = (self.1.f)(Lanes(input.vector_intra_slice_tag(TagMode::Zero)));
        let folded = Out::Lane::across::<BY, T, _, _, _, _, To, _, _, _>(mapped);
        sink.store(Out::trim::<_, _, _, _, _, _, O::Kept>(folded))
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
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<O>, Unit>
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
    O: Fetching<In>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = read::<T, O, _, Out::Lane, _, _, _, _>(Unit::context(device), input);
        let folded = Out::Lane::first_across::<BY, T, _, _, _, To, _, _>(stream);
        sink.store(Out::trim::<_, _, _, _, _, _, O::Kept>(folded))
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
        let folded = Out::Lane::first_across::<BY, T, _, _, _, To, _, _>(stream);
        sink.store(Out::pack(folded))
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
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Elem>, Slices<O, Span>, Unit>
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
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((input, depth), sink) = args.split();
        let folded = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce_span(const { BY.across() }, depth)
            .vector_final();
        sink.store(<Out as Float>::trim::<_, _, _, _, _, _, _, O::Kept>(folded))
    }
}

/// A stage function of what slices combined to, whose rows [`Slices`] then turns: `Kept` of the
/// packets of each lane beside each other, in `Time` packets.
pub struct Rescaled<F>(F);

impl<const BY: Monoid, Out: Float, Chip: M, Cluster: M, To: M, Elem: M, O: Order, Time: M, Kept: M>
    Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<O, Packets<Time, Kept>>>
{
    /// Folds the values on `Main`, and turns `f` of the result.
    pub const fn rescaled<F, Stage, Stashed>(
        f: F,
    ) -> Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<O, Packets<Time, Kept>>,
        Main,
        Rescaled<F>,
    >
    where
        F: for<'l> Fn(
            Lanes<
                'l,
                { Tu::Main },
                Tag,
                Chip,
                Cluster,
                To,
                O::Time,
                O::Packet,
                f32,
                Fresh,
                stage::Standalone,
                { stage::VeOrder::InterFirst },
                { stage::Way::Way8 },
            >,
        ) -> Lanes<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            O::Time,
            O::Packet,
            f32,
            Stashed,
            stage::Standalone,
            { stage::VeOrder::InterFirst },
            { stage::Way::Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(Main, Rescaled(f), PhantomData)
    }
}

impl<
    'a,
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
    F,
    Stage,
    Stashed,
> Module<Args>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<O, Packets<Time, Kept>>,
        Main,
        Rescaled<F>,
    >
where
    Args: Call<Alone, Inputs = DmTensorView<'a, In, Chip, Cluster, Slice, Source>, Sink = S>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, To, Elem>,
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
    F: for<'l> Fn(
        Lanes<
            'l,
            { Tu::Main },
            Tag,
            Chip,
            Cluster,
            To,
            O::Time,
            O::Packet,
            f32,
            Fresh,
            stage::Standalone,
            { stage::VeOrder::InterFirst },
            { stage::Way::Way8 },
        >,
    ) -> Lanes<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        To,
        O::Time,
        O::Packet,
        f32,
        Stashed,
        stage::Standalone,
        { stage::VeOrder::InterFirst },
        { stage::Way::Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = read::<_, O, _, f32, _, _, _, _>(&mut device.main, input)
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
    To,
    Source,
    Elem,
    O,
    Unit,
    F,
    Stage,
    Stashed,
> Module<Args> for Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<O>, Unit, Rescaled<F>>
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
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Lanes<
            'l,
            T,
            Tag,
            Chip,
            Cluster,
            To,
            O::Time,
            O::Packet,
            f32,
            Fresh,
            stage::Standalone,
            { stage::VeOrder::InterFirst },
            { stage::Way::Way8 },
        >,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        To,
        O::Time,
        O::Packet,
        f32,
        Stashed,
        stage::Standalone,
        { stage::VeOrder::InterFirst },
        { stage::Way::Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let (input, sink) = args.split();
        let stream = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce::<To, O::Time>(const { BY.across() })
            .vector_intra_slice_tag(TagMode::Zero);
        sink.store(<Out as Float>::trim::<_, _, _, _, _, _, _, O::Kept>(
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
    F,
    Stage,
    Stashed,
> Module<Args>
    for Fold<BY, DmTensor<Out, Chip, Cluster, Slice, Elem>, Slices<O, Span>, Unit, Rescaled<F>>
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
    F: for<'l> Fn(
        Lanes<
            'l,
            T,
            Tag,
            Chip,
            Cluster,
            Slice,
            O::Time,
            O::Packet,
            f32,
            Fresh,
            stage::Standalone,
            { stage::VeOrder::InterFirst },
            { stage::Way::Way8 },
        >,
    ) -> Lanes<
        'l,
        T,
        Stage,
        Chip,
        Cluster,
        Slice,
        O::Time,
        O::Packet,
        f32,
        Stashed,
        stage::Standalone,
        { stage::VeOrder::InterFirst },
        { stage::Way::Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Output = S::Output;

    fn forward(&self, device: &mut Device, args: Args) -> Self::Output {
        let ((input, depth), sink) = args.split();
        let stream = read::<T, O, _, f32, _, _, _, _>(Unit::context(device), input)
            .vector_inter_slice_reduce_span(const { BY.across() }, depth)
            .vector_intra_slice_tag(TagMode::Zero);
        sink.store(<Out as Float>::trim::<_, _, _, _, _, _, _, O::Kept>(
            (self.1.0)(Lanes(stream)).0.vector_final(),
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
