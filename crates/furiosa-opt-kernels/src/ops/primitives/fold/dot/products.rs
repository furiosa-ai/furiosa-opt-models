//! A contraction in an order that the caller names, over one tensor that streams and one that lies
//! in the contraction's registers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{self, Standalone, Tag, VeOrder, Way};
use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::primitives::float::Float;
use crate::ops::primitives::fold::{Fold, Monoid, Reduced};
use crate::ops::primitives::method::Main;
use crate::ops::primitives::pass::{Eight, Looked, Order, Packets, Sink};
use crate::ops::primitives::stream::Lanes;

/// How the products of a [`Fold`] are ordered, each a [`Packets`] of its packets in time and of one
/// packet's values:
///
/// - `Fetches`, as the tensor is read, and `Stream`, as the contraction takes it;
/// - `Steps`, a packet of products for every lane;
/// - `Added`, what a step's packet and then the steps leave of `Steps`;
/// - `Sums`, as the lanes leave.
///
/// `Fold::<{ Monoid::Sum }, Dst, Products<..>>::products(Stay, LaneMode::Interleaved, |x| x.abs())`
pub struct Products<Fetches, Stream, Steps, Added, Sums>(
    PhantomData<fn() -> (Fetches, Stream, Steps, Added, Sums)>,
);

/// The streamed tensor meets the registers of its own slice.
pub struct Stay;

/// The streamed tensor passes the switch, in `Time` packets of the fetch behind it.
pub struct Through<Time>(pub(crate) SwitchConfig, PhantomData<Time>);

impl<Time> Through<Time> {
    pub const fn new(config: SwitchConfig) -> Self {
        Self(config, PhantomData)
    }
}

/// The sums as they leave the contraction.
pub struct Plain;

/// The sums of the slices that the destination does not tell apart, together, in `Rows` packets.
pub struct Between<Rows>(PhantomData<Rows>);

impl<Rows> Between<Rows> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// The path of a stream from the slices `From` to the contraction of the slices `To`.
pub trait Path<From, To> {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, From, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, To, S::Time, S::Packet>
    where
        From: M,
        To: M;
}

impl<Slice: M> Path<Slice, Slice> for Stay {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, S::Time, S::Packet> {
        fetched.collect::<S::Time, S::Packet>()
    }
}

impl<From: M, To: M, Time: M> Path<From, To> for Through<Time> {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, From, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, To, S::Time, S::Packet> {
        fetched
            .switch::<To, Time>(self.0)
            .collect::<S::Time, S::Packet>()
    }
}

/// What a contraction does to its sums before it stores them in the slices `To`.
pub trait Finish<Chip, Cluster, Slice, To, Sums, Out> {
    type Time: M;
    type Packet: M;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Self::Time, Self::Packet>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Sums: Order,
        Out: Float;
}

/// The sums of a contraction.
pub(crate) type Summed<'l, Chip, Cluster, Slice, Sums> = ContractTensor<
    'l,
    { Tu::Main },
    f32,
    Chip,
    Cluster,
    Slice,
    <Sums as Order>::Time,
    <Sums as Order>::Packet,
>;

impl<Chip, Cluster, Slice, Sums: Order, Out> Finish<Chip, Cluster, Slice, Slice, Sums, Out>
    for Plain
{
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        Out: Float,
    {
        Out::trim(sums)
    }
}

impl<Chip, Cluster, Slice, To, Sums: Order, Out, Rows: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out> for Between<Rows>
{
    type Time = Rows;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Rows, Sums::Kept>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Out: Float,
    {
        Out::trim(
            sums.vector_init()
                .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}

/// The stage function of a contraction's sums, eight lanes wide.
pub struct Mapped<F>(F);

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out, F, Stage, Stashed>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Mapped<F>
where
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> Eight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        Sums::Time,
        Sums::Packet,
        f32,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Out: Float,
    {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        Out::trim((self.0)(stream).0.vector_final())
    }
}

/// The sums that `End` leaves, `Kept` of the rows of each lane beside each other: `Time` packets of
/// them.
pub struct Turned<End, Time, Kept>(End, PhantomData<(Time, Kept)>);

impl<End, Time, Kept> Turned<End, Time, Kept> {
    pub const fn new(end: End) -> Self {
        Self(end, PhantomData)
    }
}

impl<Chip, Cluster, Slice, To, Sums: Order, Out, Rows: M, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out> for Turned<Between<Rows>, Time, Kept>
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Out: Float,
    {
        Out::turn(
            sums.vector_init()
                .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out, F, Stage, Stashed, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Turned<Mapped<F>, Time, Kept>
where
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> Eight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        Sums::Time,
        Sums::Packet,
        f32,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Time, Kept>
    where
        Out: Float,
    {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        Out::turn((self.0.0)(stream).0.vector_final())
    }
}

/// The sums times one number, on the unit before the vector engine's lanes.
pub struct Scaled(pub f32);

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Turned<Scaled, Time, Kept>
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Time, Kept>
    where
        Out: Float,
    {
        Out::turn(sums.vector_init().vector_scale(self.0.0).vector_final())
    }
}

/// The sums [`Between`] slices in `Rows` packets, and then a stage function of them, eight lanes
/// wide.
pub struct Then<Rows, F>(F, PhantomData<Rows>);

impl<
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Sums: Order,
    Out,
    Rows: M,
    F,
    Stage,
    Stashed,
    Time: M,
    Kept: M,
> Finish<Chip, Cluster, Slice, To, Sums, Out> for Turned<Then<Rows, F>, Time, Kept>
where
    F: for<'l> Fn(
        Lanes<
            'l,
            { Tu::Main },
            Tag,
            Chip,
            Cluster,
            To,
            Rows,
            Sums::Packet,
            f32,
            Fresh,
            Standalone,
            { VeOrder::InterFirst },
            { Way::Way8 },
        >,
    ) -> Lanes<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        To,
        Rows,
        Sums::Packet,
        f32,
        Stashed,
        Standalone,
        { VeOrder::InterFirst },
        { Way::Way8 },
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Out: Float,
    {
        let stream = sums
            .vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        Out::turn((self.0.0)(Lanes(stream)).0.vector_final())
    }
}

/// The sums of each slice folded over `Axis` to `RowTime` packets of `RowLane`: `f` of them before
/// the fold and `g` after it.
pub struct Folding<Axis, RowTime, RowLane, F, G>(F, G, PhantomData<(Axis, RowTime, RowLane)>);

impl<
    Chip: M,
    Cluster: M,
    Slice: M,
    Sums: Order,
    Out,
    Axis: AxisName,
    RowTime: M,
    RowLane: M,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Rows,
    RowPacket,
    Stashed,
> Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Folding<Axis, RowTime, RowLane, F, G>
where
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> Lanes<
        'l,
        { Tu::Main },
        First,
        Chip,
        Cluster,
        Slice,
        FourTime,
        Four,
        f32,
        Stashed,
    >,
    G: for<'l> Fn(
        Lanes<
            'l,
            { Tu::Main },
            stage::IntraSliceReduce,
            Chip,
            Cluster,
            Slice,
            RowTime,
            RowLane,
            f32,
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
        f32,
        Stashed,
    >,
    First: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    Last: stage::Stage,
    FourTime: M,
    Four: M,
    Rows: M,
    RowPacket: M,
    Stashed: StashState,
{
    type Time = Rows;
    type Packet = RowPacket;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Rows, RowPacket>
    where
        Out: Float,
    {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        let folded =
            f32::within::<{ Monoid::Sum }, _, _, _, _, _, _, _, _, Axis, RowTime, RowLane>((self
                .0)(
                stream,
            ));
        Out::trim((self.1)(folded).0.vector_final())
    }
}

/// Those folds of the slices that the destination does not tell apart, together, and turned.
impl<
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Time: M,
    Kept: M,
    Sums: Order,
    Out,
    Axis: AxisName,
    RowTime: M,
    RowLane: M,
    F,
    G,
    First,
    Last,
    FourTime,
    Four,
    Rows,
    RowPacket,
    Stashed,
> Finish<Chip, Cluster, Slice, To, Sums, Out>
    for Turned<Folding<Axis, RowTime, RowLane, F, G>, Time, Kept>
where
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> Lanes<
        'l,
        { Tu::Main },
        First,
        Chip,
        Cluster,
        Slice,
        FourTime,
        Four,
        f32,
        Stashed,
    >,
    G: for<'l> Fn(
        Lanes<
            'l,
            { Tu::Main },
            stage::IntraSliceReduce,
            Chip,
            Cluster,
            Slice,
            RowTime,
            RowLane,
            f32,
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
        f32,
        Stashed,
    >,
    First: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
    Last: stage::IntraSliceStage + stage::CanTransitionTo<stage::InterSliceReduce>,
    FourTime: M,
    Four: M,
    Rows: M,
    RowPacket: M,
    Stashed: StashState,
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Out: Float,
    {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        let Folding(f, g, _) = &self.0;
        let folded = f32::within::<{ Monoid::Sum }, _, _, _, _, _, _, _, _, Axis, RowTime, RowLane>(
            f(stream),
        );
        Out::turn(f32::across::<{ Monoid::Sum }, _, _, _, _, _, To, _, _, _>(
            g(folded),
        ))
    }
}

/// Registers added to each slice's sums, and then the sums of the slices that the destination does
/// not tell apart, together, in `Rows` packets.
pub struct Before<'a, Rows, Held>(&'a Held, PhantomData<Rows>);

impl<'a, Rows, Held> Before<'a, Rows, Held> {
    pub const fn new(held: &'a Held) -> Self {
        Self(held, PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out, Held: M, Rows: M, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out>
    for Turned<Before<'_, Rows, VrfTensor<f32, Chip, Cluster, Slice, Held>>, Time, Kept>
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Out: Float,
    {
        let sums = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero)).plus(self.0.0);
        Out::turn(
            sums.0
                .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
                .vector_final(),
        )
    }
}

/// The sums [`Between`] slices in `Rows` packets, and then registers added to them.
pub struct After<'a, Rows, Held>(&'a Held, PhantomData<Rows>);

impl<'a, Rows, Held> After<'a, Rows, Held> {
    pub const fn new(held: &'a Held) -> Self {
        Self(held, PhantomData)
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out, Held: M, Rows: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out>
    for After<'_, Rows, VrfTensor<f32, Chip, Cluster, To, Held>>
{
    type Time = Rows;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Rows, Sums::Kept>
    where
        Out: Float,
    {
        let sums = sums
            .vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        Out::trim(Lanes(sums).narrow().add(self.0).widen().0.vector_final())
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out, Held: M, Rows: M, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out>
    for Turned<After<'_, Rows, VrfTensor<f32, Chip, Cluster, To, Held>>, Time, Kept>
{
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Out: Float,
    {
        let sums = sums
            .vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        Out::turn(Lanes(sums).narrow().add(self.0.0).widen().0.vector_final())
    }
}

/// How a contraction reads, sums its lanes and finishes.
pub struct Contracted<Route, End> {
    route: Route,
    lanes: LaneMode,
    end: End,
}

impl<Out: Float, Chip: M, Cluster: M, To: M, Elem: M, Fetches, Stream, Steps, Added, Sums: Order>
    Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
    >
{
    /// The products read by `route`, and `end`, [`Plain`] or [`Between`] slices.
    pub const fn products<Route, End>(
        route: Route,
        lanes: LaneMode,
        end: End,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, End>,
    > {
        Fold(Main, Contracted { route, lanes, end }, PhantomData)
    }

    /// As [`products`](Self::products), [`Turned`] after `f` of the sums between slices.
    pub const fn rescaled<Rows, Time, Kept, Route, F, Stage, Stashed>(
        route: Route,
        lanes: LaneMode,
        f: F,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, Turned<Then<Rows, F>, Time, Kept>>,
    >
    where
        Rows: M,
        F: for<'l> Fn(
            Lanes<
                'l,
                { Tu::Main },
                Tag,
                Chip,
                Cluster,
                To,
                Rows,
                Sums::Packet,
                f32,
                Fresh,
                Standalone,
                { VeOrder::InterFirst },
                { Way::Way8 },
            >,
        ) -> Lanes<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            Rows,
            Sums::Packet,
            f32,
            Stashed,
            Standalone,
            { VeOrder::InterFirst },
            { Way::Way8 },
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self::products(route, lanes, Turned::new(Then(f, PhantomData)))
    }

    /// As [`products`](Self::products), the sums of each slice then folded over `Axis`: `f` of
    /// them before the fold and `g` after it.
    pub const fn folded<
        Axis,
        RowTime,
        RowLane,
        Route,
        F,
        G,
        First,
        Last,
        FourTime,
        Four,
        Rows,
        RowPacket,
        Stashed,
    >(
        route: Route,
        lanes: LaneMode,
        f: F,
        g: G,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, Folding<Axis, RowTime, RowLane, F, G>>,
    >
    where
        Axis: AxisName,
        RowTime: M,
        RowLane: M,
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Sums::Time, Sums::Packet>,
        ) -> Lanes<
            'l,
            { Tu::Main },
            First,
            Chip,
            Cluster,
            To,
            FourTime,
            Four,
            f32,
            Stashed,
        >,
        G: for<'l> Fn(
            Lanes<
                'l,
                { Tu::Main },
                stage::IntraSliceReduce,
                Chip,
                Cluster,
                To,
                RowTime,
                RowLane,
                f32,
                Stashed,
            >,
        ) -> Eight<
            'l,
            { Tu::Main },
            Last,
            Chip,
            Cluster,
            To,
            Rows,
            RowPacket,
            f32,
            Stashed,
        >,
        First: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Rows: M,
        RowPacket: M,
        Stashed: StashState,
    {
        Self::products(route, lanes, Folding(f, g, PhantomData))
    }

    /// As [`products`](Self::products), the sums of each slice then folded over `Axis`: `f` of
    /// them before the fold and `g` after it. The slices then combine theirs, [`Turned`].
    pub const fn gathered<
        Time,
        Kept,
        Slice,
        Axis,
        RowTime,
        RowLane,
        Route,
        F,
        G,
        First,
        Last,
        FourTime,
        Four,
        Rows,
        RowPacket,
        Stashed,
    >(
        route: Route,
        lanes: LaneMode,
        f: F,
        g: G,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, Turned<Folding<Axis, RowTime, RowLane, F, G>, Time, Kept>>,
    >
    where
        Slice: M,
        Axis: AxisName,
        RowTime: M,
        RowLane: M,
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
        ) -> Lanes<
            'l,
            { Tu::Main },
            First,
            Chip,
            Cluster,
            Slice,
            FourTime,
            Four,
            f32,
            Stashed,
        >,
        G: for<'l> Fn(
            Lanes<
                'l,
                { Tu::Main },
                stage::IntraSliceReduce,
                Chip,
                Cluster,
                Slice,
                RowTime,
                RowLane,
                f32,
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
            f32,
            Stashed,
        >,
        First: stage::Stage + stage::CanTransitionTo<stage::IntraSliceReduce>,
        Last: stage::Stage,
        FourTime: M,
        Four: M,
        Rows: M,
        RowPacket: M,
        Stashed: StashState,
    {
        Self::products(route, lanes, Turned::new(Folding(f, g, PhantomData)))
    }

    /// As [`products`](Self::products), with `f` of the sums of each slice.
    pub const fn mapped<Route, F, Stage, Stashed>(
        route: Route,
        lanes: LaneMode,
        f: F,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, Mapped<F>>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Sums::Time, Sums::Packet>,
        ) -> Eight<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            Sums::Time,
            Sums::Packet,
            f32,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self::products(route, lanes, Mapped(f))
    }
}

/// The streamed tensor, the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    D,
    Held,
    Out,
    Chip,
    Cluster,
    From,
    Slice,
    To,
    Source,
    Lane,
    Register,
    Elem,
    Fetches,
    Stream,
    Steps,
    AddedTime,
    AddedPacket,
    Sums,
    Route,
    End,
    S,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, From, Source>,
        &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
        S,
    )>
    for Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Packets<AddedTime, AddedPacket>, Sums>,
        Main,
        Contracted<Route, End>,
    >
where
    D: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
    Held: Scalar + ContractionWeight<D> + Cast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    From: M,
    Slice: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    Fetches: Order,
    Stream: Order,
    Steps: Order,
    AddedTime: M,
    AddedPacket: M,
    Sums: Order,
    Route: Path<From, Slice>,
    End: Finish<Chip, Cluster, Slice, To, Sums, Out>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, To, Elem>,
{
    type Output = S::Output;

    fn forward(
        &self,
        device: &mut Device,
        (input, held, sink): (
            DmTensorView<'a, D, Chip, Cluster, From, Source>,
            &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
            S,
        ),
    ) -> Self::Output {
        let Contracted { route, lanes, end } = &self.1;
        let fetched = device
            .main
            .begin(input)
            .fetch::<Fetches::Time, Fetches::Packet>();
        let sums = route
            .collect::<_, _, _, Fetches, Stream>(fetched)
            .contract_outer::<Steps::Time, Steps::Packet, _, _, _>(held)
            .contract_packet::<AddedPacket>()
            .contract_time::<AddedTime>()
            .contract_lane::<Sums::Time, Sums::Packet>(*lanes);
        sink.store(end.finish(sums))
    }
}

/// The streamed codes, which the fetch decodes, the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    D,
    Code,
    Held,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
    Source,
    Lane,
    Register,
    Elem,
    Fetches,
    Stream,
    Steps,
    AddedTime,
    AddedPacket,
    Sums,
    End,
    S,
>
    Module<(
        DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
        &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
        S,
    )>
    for Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Looked<Code, Fetches>, Stream, Steps, Packets<AddedTime, AddedPacket>, Sums>,
        Main,
        Contracted<Stay, End>,
    >
where
    D: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
    Held: Scalar + ContractionWeight<Code> + Cast<f32>,
    Out: Float,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Source: M,
    Lane: M,
    Register: M,
    Elem: M,
    Fetches: Order,
    Stream: Order,
    Steps: Order,
    AddedTime: M,
    AddedPacket: M,
    Sums: Order,
    End: Finish<Chip, Cluster, Slice, To, Sums, Out>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, To, Elem>,
{
    type Output = S::Output;

    fn forward(
        &self,
        device: &mut Device,
        (input, held, sink): (
            DmTensorView<'a, D, Chip, Cluster, Slice, Source>,
            &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
            S,
        ),
    ) -> Self::Output {
        let Contracted { lanes, end, .. } = &self.1;
        let sums = device
            .main
            .begin(input)
            .fetch::<Fetches::Time, Fetches::Packet>()
            .fetch_table_lookup::<Code>()
            .collect::<Stream::Time, Stream::Packet>()
            .contract_outer::<Steps::Time, Steps::Packet, _, _, _>(held)
            .contract_packet::<AddedPacket>()
            .contract_time::<AddedTime>()
            .contract_lane::<Sums::Time, Sums::Packet>(*lanes);
        sink.store(end.finish(sums))
    }
}
