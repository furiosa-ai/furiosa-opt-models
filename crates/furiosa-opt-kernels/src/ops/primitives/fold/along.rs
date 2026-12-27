//! Folds that name the order of their packets: [`Along`], [`Down`] and [`Slices`].

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::Way4;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, IntraSliceReduce, Standalone, VeOrder::IntraFirst,
};
use furiosa_opt_std::prelude::*;

use super::{Fold, Monoid};
use crate::Module;
use crate::ops::primitives::method::TensorUnit;
use crate::ops::primitives::packets::{Packets, Read, Tags, Written, read};
use crate::ops::primitives::{Float, Lanes, Prefix};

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
pub type Down<Axis, Order, Rows, Packet> =
    Folded<Axis, Order, m![{ Rows }, { Packet } / 4], m![{ Packet } % 4], Rows, Packet, Packet, ()>;

/// `Axis`, read in `Order`, folded to `Time` packets of the four `Lane` and written as `Rows`
/// packets of the eight `Packet`.
pub struct Folded<Axis, Order, Time, Lane, Rows, Packet, Kept, Reach>(
    PhantomData<fn() -> (Axis, Order, Time, Lane, Rows, Packet, Kept, Reach)>,
);

/// A fold over slices too.
pub struct Everywhere;

/// The rows' values one after another, eight bytes at a time.
pub struct Dense;

/// An axis held a value a slice, read in `Order`: the slices that the destination does not tell
/// apart combine theirs.
pub struct Slices<Order>(PhantomData<fn() -> Order>);

/// The stage function of a fold over slices.
pub struct Before<F>(F);

/// The stage functions of a fold: `f` before it, of a source read as `As`, and `g` after it, of
/// folded values `Mid`.
pub struct Stages<As: VeScalar, Mid, F, G> {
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

impl<
    const BY: Monoid,
    Out: Float,
    Chip: M,
    Cluster: M,
    To: M,
    Elem: M,
    Axis,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept,
    Reach,
>
    Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
    >
{
    /// Folds an FP32 stream.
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
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
        Unit,
        Stages<f32, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
        )
            -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, Mid, Stashed>,
        G: for<'l> Fn(
            Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, Mid, Stashed>,
        )
            -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, f32, Stashed>,
        First: stage::Stage,
        Last: stage::Stage,
        Stashed: StashState,
        FourTime: M,
        Four: M,
    {
        Fold(
            unit,
            Stages {
                tags: None,
                f,
                g,
                mid: PhantomData,
            },
            PhantomData,
        )
    }
}

impl<
    const BY: Monoid,
    Chip: M,
    Cluster: M,
    To: M,
    Elem: M,
    Axis,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept,
    Reach,
>
    Fold<
        BY,
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
    >
{
    /// Folds an I32 stream.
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
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
        Unit,
        Stages<i32, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, i32>,
        )
            -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, Mid, Stashed>,
        G: for<'l> Fn(
            Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, Mid, Stashed>,
        )
            -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
        First: stage::Stage,
        Last: stage::Stage,
        Stashed: StashState,
        FourTime: M,
        Four: M,
    {
        Fold(
            unit,
            Stages {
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
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
        Unit,
        Stages<f32, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
        )
            -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, Mid, Stashed>,
        G: for<'l> Fn(
            Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, Mid, Stashed>,
        )
            -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
        First: stage::Stage,
        Last: stage::Stage,
        Stashed: StashState,
        FourTime: M,
        Four: M,
    {
        Fold(
            unit,
            Stages {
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
        Slice: M,
        In: VeScalar,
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
        comparisons: [Cmp<In>; 4],
        f: F,
        g: G,
    ) -> Fold<
        BY,
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Reach,
        >,
        Unit,
        Stages<In, Mid, F, G>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, In>,
        )
            -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, Mid, Stashed>,
        G: for<'l> Fn(
            Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, Mid, Stashed>,
        )
            -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
        First: stage::Stage,
        Last: stage::Stage,
        Stashed: StashState,
        FourTime: M,
        Four: M,
    {
        Fold(
            unit,
            Stages {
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
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            (),
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded)).0.vector_final();
        Out::trim::<_, _, _, _, _, _, _, RowKept>(stream).commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            (),
        >,
        Unit,
        Stages<As, i32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, i32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, i32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.words().0 });
        let stream = g(Lanes(folded)).0.vector_final();
        stream.commit_trim::<RowKept>().commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, Slice, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            m![1 # 8],
            Dense,
            (),
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, m![1 # 8], f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded)).0.vector_final();
        Out::pack(stream).commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            m![1 # 8],
            Dense,
            (),
        >,
        Unit,
        Stages<As, i32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, i32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, i32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, m![1 # 8], i32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.words().0 });
        let stream = g(Lanes(folded)).0.vector_final();
        stream
            .transpose::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
            .commit_trim::<m![{ Rows } % 2]>()
            .commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, Slice, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            (),
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::Stage,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, Slice, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded)).0.vector_final();
        stream.commit_trim::<RowKept>().commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Everywhere,
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final();
        Out::trim::<_, _, _, _, _, _, _, RowKept>(stream).commit_view(place);
    }
}

/// The first `Row`s of the rows, a number known at run time. The others keep their values.
impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
    Unit,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Stashed,
    Row,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        Prefix<Row>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Everywhere,
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Row: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place, count): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
            Prefix<Row>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final();
        Out::trim::<_, _, _, _, _, _, _, RowKept>(stream)
            .commit_prefix::<Row, _, _>(place, count.0);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            RowPacket,
            RowKept,
            Everywhere,
        >,
        Unit,
        Stages<As, i32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    RowPacket: M,
    RowKept: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, i32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, i32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, RowPacket, i32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.words().0 });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.words().1 })
            .vector_final();
        stream.commit_trim::<RowKept>().commit_view(place);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            m![1 # 8],
            Dense,
            Everywhere,
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, m![1 # 8], f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final();
        Out::pack(stream).commit_view(place);
    }
}

/// The first `Row`s of the packed rows, a number known at run time. The others keep their values.
impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
    Unit,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Stashed,
    Row,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        Prefix<Row>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            m![1 # 8],
            Dense,
            Everywhere,
        >,
        Unit,
        Stages<As, f32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    Row: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, f32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, f32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, m![1 # 8], f32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place, count): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
            Prefix<Row>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.within() });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.across() })
            .vector_final();
        Out::pack(stream).commit_prefix::<Row, _, _>(place, count.0);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    As,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    RowTime,
    RowLane,
    Rows,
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
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Folded<
            Axis,
            Packets<Time, Packet, Kept, FetchTime, Fetch>,
            RowTime,
            RowLane,
            Rows,
            m![1 # 8],
            Dense,
            Everywhere,
        >,
        Unit,
        Stages<As, i32, F, G>,
    >
where
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Axis: AxisName,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    RowTime: M,
    RowLane: M,
    Rows: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Mapped<'l, T, First, Chip, Cluster, Slice, FourTime, Four, i32, Stashed>,
    G: for<'l> Fn(
        Mapped<'l, T, IntraSliceReduce, Chip, Cluster, Slice, RowTime, RowLane, i32, Stashed>,
    ) -> Written<'l, T, Last, Chip, Cluster, Slice, Rows, m![1 # 8], i32, Stashed>,
    First: stage::Stage + CanTransitionTo<IntraSliceReduce>,
    Last: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
    FourTime: M,
    Four: M,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
        ),
    ) {
        let Stages { tags, f, g, .. } = &self.1;
        let input = read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(
            Unit::context(device),
            input,
            *tags,
        );
        let folded = f(input)
            .0
            .vector_intra_slice_reduce::<Axis, RowTime, RowLane>(const { BY.words().0 });
        let stream = g(Lanes(folded))
            .0
            .vector_inter_slice_reduce::<To, Rows>(const { BY.words().1 })
            .vector_final();
        stream
            .transpose::<m![{ Rows } / 2], m![{ Rows } % 2 # 8]>()
            .commit_trim::<m![{ Rows } % 2]>()
            .commit_view(place);
    }
}

impl<
    const BY: Monoid,
    Out: Float,
    Chip: M,
    Cluster: M,
    To: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
>
    Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
    >
{
    /// Folds `f` of the FP32 stream.
    pub const fn on<const T: Tu, Slice: M, Unit, F, Stage, Stashed>(
        unit: Unit,
        f: F,
    ) -> Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        Unit,
        Before<F>,
    >
    where
        Unit: TensorUnit<Context = TuContext<T>>,
        F: for<'l> Fn(
            Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
        )
            -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(unit, Before(f), PhantomData)
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Time,
    Packet,
    Kept,
    FetchTime,
    Fetch,
    Unit,
    F,
    Stage,
    Stashed,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        Unit,
        Before<F>,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit: TensorUnit<Context = TuContext<T>>,
    F: for<'l> Fn(
        Read<'l, T, Chip, Cluster, Slice, Time, Packet, f32>,
    ) -> Written<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, f32, Stashed>,
    Stage: stage::IntraSliceStage + CanTransitionTo<stage::InterSliceReduce>,
    Stashed: StashState,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        ),
    ) {
        let input =
            read::<_, _, _, _, _, _, _, _, _, FetchTime, Fetch>(Unit::context(device), input, None);
        let stream = (self.1.0)(input)
            .0
            .vector_inter_slice_reduce::<To, Time>(const { BY.across() })
            .vector_final();
        Out::trim::<_, _, _, _, _, _, _, Kept>(stream).commit_view(place);
    }
}

impl<const BY: Monoid, Dst, Order> Fold<BY, Dst, Slices<Order>> {
    pub const fn new<Unit: TensorUnit>(unit: Unit) -> Fold<BY, Dst, Slices<Order>, Unit> {
        Fold(unit, (), PhantomData)
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    Out,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        Unit,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        ),
    ) {
        let stream = Unit::context(device)
            .begin(input)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_inter_slice_reduce::<To, Time>(const { BY.across() })
            .vector_final();
        Out::trim::<_, _, _, _, _, _, _, Kept>(stream).commit_view(place);
    }
}

/// The first `Row`s of the order, a number known at run time. The others keep their values.
impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    Out,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
    Row: M,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
        Prefix<Row>,
    )>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        Unit,
    >
where
    In: MaterializableScalar + FetchCast<f32>,
    Out: Float,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place, rows): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
            Prefix<Row>,
        ),
    ) {
        let stream = Unit::context(device)
            .begin(input)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<f32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_inter_slice_reduce::<To, Time>(const { BY.across() })
            .vector_final();
        Out::trim::<_, _, _, _, _, _, _, Kept>(stream).commit_prefix::<Row, _, _>(place, rows.0);
    }
}

impl<
    'a,
    'b,
    const BY: Monoid,
    const T: Tu,
    In,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    Time: M,
    Packet: M,
    Kept: M,
    FetchTime: M,
    Fetch: M,
    Unit,
>
    Module<(
        DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
        DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
    )>
    for Fold<
        BY,
        DmTensor<i32, Chip, Cluster, To, Elem>,
        Slices<Packets<Time, Packet, Kept, FetchTime, Fetch>>,
        Unit,
    >
where
    In: MaterializableScalar + FetchCast<i32>,
    Unit: TensorUnit<Context = TuContext<T>>,
{
    type Output = ();

    fn forward(
        &self,
        device: &mut Device,
        (input, place): (
            DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
            DmTensorViewMut<'b, i32, Chip, Cluster, To, Elem>,
        ),
    ) {
        let stream = Unit::context(device)
            .begin(input)
            .fetch::<FetchTime, Fetch>()
            .fetch_cast::<i32>()
            .collect::<Time, Packet>()
            .vector_init()
            .vector_inter_slice_reduce::<To, Time>(const { BY.words().1 })
            .vector_final();
        stream.commit_trim::<Kept>().commit_view(place);
    }
}

/// Into a tensor of its own.
impl<
    'a,
    const BY: Monoid,
    In,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Elem,
    Axis,
    Order,
    RowTime,
    RowLane,
    Rows,
    RowPacket,
    RowKept,
    Reach,
    Unit,
    F,
> Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Fold<
        BY,
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Folded<Axis, Order, RowTime, RowLane, Rows, RowPacket, RowKept, Reach>,
        Unit,
        F,
    >
where
    In: MaterializableScalar,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    for<'b> Self: Module<
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
            ),
            Output = (),
        >,
{
    type Output = DmTensor<Out, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (input, output.view_mut()));
        output
    }
}

/// Into a tensor of its own.
impl<'a, const BY: Monoid, In, Out, Chip, Cluster, Slice, To, Source, Elem, Order, Unit, F>
    Module<DmTensorView<'a, In, Chip, Cluster, Slice, Source>>
    for Fold<BY, DmTensor<Out, Chip, Cluster, To, Elem>, Slices<Order>, Unit, F>
where
    In: MaterializableScalar,
    Out: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Elem: M,
    for<'b> Self: Module<
            (
                DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
                DmTensorViewMut<'b, Out, Chip, Cluster, To, Elem>,
            ),
            Output = (),
        >,
{
    type Output = DmTensor<Out, Chip, Cluster, To, Elem>;

    fn forward(
        &self,
        device: &mut Device,
        input: DmTensorView<'a, In, Chip, Cluster, Slice, Source>,
    ) -> Self::Output {
        let mut output = DmTensor::new();
        self.forward(device, (input, output.view_mut()));
        output
    }
}
