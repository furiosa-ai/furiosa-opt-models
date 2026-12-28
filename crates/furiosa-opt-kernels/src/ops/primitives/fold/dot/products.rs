//! A contraction in an order that the caller names, over one tensor that streams and one that lies
//! in the contraction's registers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::{self, Tag};
use furiosa_opt_std::prelude::*;

use super::super::along::{Everywhere, Mapped as FoldMapped, Reaches};
use crate::Module;
use crate::ops::primitives::float::{Float, Stored};
use crate::ops::primitives::fold::{Fold, Monoid, Reduced};
use crate::ops::primitives::method::Main;
use crate::ops::primitives::pass::{
    Eight, InterEight, Interleaved, Looked, Order, Packets, ReadAs, Sink,
};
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

/// The sums trimmed and rounded in the commit adapter, leaving the Vector Engine free.
pub struct Narrowed;

/// The sums of the slices that the destination does not tell apart, together, in `Rows` packets.
pub struct Between<Rows>(PhantomData<Rows>);

impl<Rows> Between<Rows> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// The sums passed through the Vector Engine untagged, then turned.
pub struct Tagged;

/// The stage function of a contraction's sums, eight lanes wide.
pub struct Mapped<F>(F);

/// The sums that `End` leaves, `Kept` of the rows of each lane beside each other: `Time` packets of
/// them.
pub struct Turned<End, Time, Kept>(End, PhantomData<(Time, Kept)>);

impl<End, Time, Kept> Turned<End, Time, Kept> {
    pub const fn new(end: End) -> Self {
        Self(end, PhantomData)
    }
}

/// The sums times one number, on the unit before the vector engine's lanes.
pub struct Scaled(pub f32);

/// The sums times one number, plus registers added on the eight-lane clip unit.
pub struct ScaledPlus<'a, Held>(pub f32, pub &'a Held);

/// The sums [`Between`] slices in `Rows` packets, and then a stage function of them, eight lanes
/// wide.
pub struct Then<Rows, F>(F, PhantomData<Rows>);

/// The sums of each slice folded over `Axis` to `RowTime` packets of `RowLane`: `f` of them before
/// the fold and `g` after it.
pub struct Folding<Axis, RowTime, RowLane, F, G, Reach = ()>(
    F,
    G,
    PhantomData<(Axis, RowTime, RowLane, Reach)>,
);

/// Registers added to each slice's sums, and then the sums of the slices that the destination does
/// not tell apart, together, in `Rows` packets.
pub struct Before<'a, Rows, Held>(&'a Held, PhantomData<Rows>);

impl<'a, Rows, Held> Before<'a, Rows, Held> {
    pub const fn new(held: &'a Held) -> Self {
        Self(held, PhantomData)
    }
}

/// The sums [`Between`] slices in `Rows` packets, and then registers added to them.
pub struct After<'a, Rows, Held>(&'a Held, PhantomData<Rows>);

impl<'a, Rows, Held> After<'a, Rows, Held> {
    pub const fn new(held: &'a Held) -> Self {
        Self(held, PhantomData)
    }
}

/// The sums combined across a runtime span of consecutive slices.
pub struct Span(pub usize);

/// The sums combined across a runtime span of consecutive slices, then mapped by `F`.
pub struct SpanThen<F>(pub usize, F);

/// `Fixed` time axes with a runtime prefix along `Pref`.
pub struct Split<Fixed, Pref>(PhantomData<fn() -> (Fixed, Pref)>);

/// How a contraction reads, sums its lanes and finishes.
pub struct Contracted<Route, End, Time = ()> {
    route: Route,
    lanes: LaneMode,
    end: End,
    time: Time,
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

/// The path of a stream from the slices `From` to the contraction of the slices `To`.
pub trait Path<From, To, P: Position> {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: TuTensor<'l, { Tu::Main }, P, D, Chip, Cluster, From, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, To, S::Time, S::Packet>
    where
        From: M,
        To: M;
}

impl<Slice: M, P: Position + CanApplyCollect> Path<Slice, Slice, P> for Stay {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: TuTensor<'l, { Tu::Main }, P, D, Chip, Cluster, Slice, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, S::Time, S::Packet> {
        fetched.collect::<S::Time, S::Packet>()
    }
}

impl<From: M, To: M, Time: M, P: Position + CanApplySwitch> Path<From, To, P> for Through<Time> {
    fn collect<'l, D: Scalar, Chip: M, Cluster: M, F: Order, S: Order>(
        &self,
        fetched: TuTensor<'l, { Tu::Main }, P, D, Chip, Cluster, From, F::Time, F::Packet>,
    ) -> CollectTensor<'l, { Tu::Main }, D, Chip, Cluster, To, S::Time, S::Packet> {
        fetched
            .switch::<To, Time>(self.0)
            .collect::<S::Time, S::Packet>()
    }
}

/// What a contraction does to its sums before it stores them in the slices `To`.
pub trait Finish<Chip, Cluster, Slice, To, Sums, Out> {
    type Pos: Position + CanApplyCommit;
    type Time: M;
    type Packet: M;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> TuTensor<'l, { Tu::Main }, Self::Pos, Out, Chip, Cluster, To, Self::Time, Self::Packet>
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        To: M,
        Sums: Order,
        Out: Stored;
}

trait VectorEnd<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, D: VeScalar = f32> {
    type Time: M;
    type Packet: M;
    type Kept: M;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, D, Chip, Cluster, To, Self::Time, Self::Packet>;
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out: Float, End, Time: M, Kept: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out> for Turned<End, Time, Kept>
where
    End: VectorEnd<Chip, Cluster, Slice, To, Sums, f32>,
{
    type Pos = PositionCommitTrim;
    type Time = Time;
    type Packet = Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Time, Kept>
    where
        Out: Stored,
    {
        Out::turn(self.0.end(sums))
    }
}

impl<Chip, Cluster, Slice, Sums: Order, Out: Float> Finish<Chip, Cluster, Slice, Slice, Sums, Out>
    for Plain
{
    type Pos = PositionCommitTrim;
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
        Out: Stored,
    {
        <Out as Float>::trim(sums)
    }
}

impl<Chip, Cluster, Slice, Sums: Order, Out: MaterializableScalar>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Narrowed
where
    f32: CommitCast<Out>,
{
    type Pos = PositionCommitCast;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        PositionCommitCast,
        Out,
        Chip,
        Cluster,
        Slice,
        Sums::Time,
        Sums::Kept,
    >
    where
        Chip: M,
        Cluster: M,
        Slice: M,
        Out: Stored,
    {
        sums.commit_trim::<Sums::Kept>().commit_cast::<Out>()
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Rows: M>
    VectorEnd<Chip, Cluster, Slice, To, Sums> for Between<Rows>
{
    type Time = Rows;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, To, Rows, Sums::Packet> {
        sums.vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_final()
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out: Float, Rows: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out> for Between<Rows>
{
    type Pos = PositionCommitTrim;
    type Time = Rows;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Rows, Sums::Kept>
    where
        Out: Stored,
    {
        <Out as Float>::trim(<Self as VectorEnd<Chip, Cluster, Slice, To, Sums>>::end(
            self, sums,
        ))
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order> VectorEnd<Chip, Cluster, Slice, Slice, Sums>
    for Tagged
{
    type Time = Sums::Time;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, Slice, Sums::Time, Sums::Packet>
    {
        sums.vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_final()
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out: Stored, F, Stage, Stashed>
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
        Out::Lane,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Pos = PositionCommitTrim;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept> {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        Out::trim((self.0)(stream).0.vector_final())
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order> VectorEnd<Chip, Cluster, Slice, Slice, Sums>
    for Scaled
{
    type Time = Sums::Time;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, Slice, Sums::Time, Sums::Packet>
    {
        sums.vector_init().vector_scale(self.0).vector_final()
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out: Float>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Scaled
{
    type Pos = PositionCommitTrim;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Out: Stored,
    {
        <Out as Float>::trim(<Self as VectorEnd<Chip, Cluster, Slice, Slice, Sums>>::end(
            self, sums,
        ))
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out: Float, Held: M>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out>
    for ScaledPlus<'_, VrfTensor<f32, Chip, Cluster, Slice, Held>>
{
    type Pos = PositionCommitTrim;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Out: Stored,
    {
        <Out as Float>::trim(
            sums.vector_init()
                .vector_scale(self.0)
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Add, self.1)
                .vector_final(),
        )
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Rows: M, F, Stage, Stashed>
    VectorEnd<Chip, Cluster, Slice, To, Sums> for Then<Rows, F>
where
    F: for<'l> Fn(
        InterEight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Rows, Sums::Packet>,
    ) -> InterEight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        To,
        Rows,
        Sums::Packet,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Time = Rows;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, To, Rows, Sums::Packet> {
        let stream = sums
            .vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        (self.0)(Lanes(stream)).0.vector_final()
    }
}

impl<
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Sums: Order,
    Axis: AxisName,
    RowTime: M,
    RowLane: M,
    F,
    G,
    Reach,
    First,
    Last,
    FourTime: M,
    Four: M,
    Rows: M,
    RowPacket: M,
    Stashed: StashState,
> VectorEnd<Chip, Cluster, Slice, To, Sums> for Folding<Axis, RowTime, RowLane, F, G, Reach>
where
    Reach: Reaches<{ Monoid::Sum }, f32, Slice, To, Last>,
    F: for<'l> Fn(
        Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> FoldMapped<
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
        FoldMapped<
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
{
    type Time = Rows;
    type Packet = RowPacket;
    type Kept = RowPacket;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, To, Rows, RowPacket> {
        let stream = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero));
        let folded =
            f32::within::<{ Monoid::Sum }, _, _, _, _, _, _, _, _, Axis, RowTime, RowLane>((self
                .0)(
                stream,
            ));
        Reach::reach((self.1)(folded))
    }
}

impl<
    Chip: M,
    Cluster: M,
    Slice: M,
    Sums: Order,
    Out: Float,
    Axis,
    RowTime,
    RowLane,
    F,
    G,
    Rows: M,
    RowPacket: M,
> Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Folding<Axis, RowTime, RowLane, F, G>
where
    Self: VectorEnd<
            Chip,
            Cluster,
            Slice,
            Slice,
            Sums,
            Time = Rows,
            Packet = RowPacket,
            Kept = RowPacket,
        >,
{
    type Pos = PositionCommitTrim;
    type Time = Rows;
    type Packet = RowPacket;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Rows, RowPacket>
    where
        Out: Stored,
    {
        <Out as Float>::trim(<Self as VectorEnd<Chip, Cluster, Slice, Slice, Sums>>::end(
            self, sums,
        ))
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Held: M, Rows: M>
    VectorEnd<Chip, Cluster, Slice, To, Sums>
    for Before<'_, Rows, VrfTensor<f32, Chip, Cluster, Slice, Held>>
{
    type Time = Rows;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, To, Rows, Sums::Packet> {
        let sums = Lanes(sums.vector_init().vector_intra_slice_tag(TagMode::Zero)).plus(self.0);
        sums.0
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_final()
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Held: M, Rows: M>
    VectorEnd<Chip, Cluster, Slice, To, Sums>
    for After<'_, Rows, VrfTensor<f32, Chip, Cluster, To, Held>>
{
    type Time = Rows;
    type Packet = Sums::Packet;
    type Kept = Sums::Kept;

    fn end<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> VectorFinalTensor<'l, { Tu::Main }, f32, Chip, Cluster, To, Rows, Sums::Packet> {
        let sums = sums
            .vector_init()
            .vector_inter_slice_reduce::<To, Rows>(InterSliceReduceOpF32::Add)
            .vector_intra_slice_tag(TagMode::Zero);
        Lanes(sums).narrow().add(self.0).widen().0.vector_final()
    }
}

impl<Chip: M, Cluster: M, Slice: M, To: M, Sums: Order, Out: Float, Held: M, Rows: M>
    Finish<Chip, Cluster, Slice, To, Sums, Out>
    for After<'_, Rows, VrfTensor<f32, Chip, Cluster, To, Held>>
{
    type Pos = PositionCommitTrim;
    type Time = Rows;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, To, Rows, Sums::Kept>
    where
        Out: Stored,
    {
        <Out as Float>::trim(<Self as VectorEnd<Chip, Cluster, Slice, To, Sums>>::end(
            self, sums,
        ))
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out: Float>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for Span
{
    type Pos = PositionCommitTrim;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Out: Stored,
    {
        <Out as Float>::trim(
            sums.vector_init()
                .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, self.0)
                .vector_final(),
        )
    }
}

impl<Chip: M, Cluster: M, Slice: M, Sums: Order, Out: Float, F, Stage, Stashed>
    Finish<Chip, Cluster, Slice, Slice, Sums, Out> for SpanThen<F>
where
    F: for<'l> Fn(
        InterEight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
    ) -> InterEight<
        'l,
        { Tu::Main },
        Stage,
        Chip,
        Cluster,
        Slice,
        Sums::Time,
        Sums::Packet,
        Stashed,
    >,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type Pos = PositionCommitTrim;
    type Time = Sums::Time;
    type Packet = Sums::Kept;

    fn finish<'l>(
        &self,
        sums: Summed<'l, Chip, Cluster, Slice, Sums>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, Out, Chip, Cluster, Slice, Sums::Time, Sums::Kept>
    where
        Out: Stored,
    {
        let stream = sums
            .vector_init()
            .vector_inter_slice_reduce_span(InterSliceReduceOpF32::Add, self.0)
            .vector_intra_slice_tag(TagMode::Zero);
        <Out as Float>::trim((self.1)(Lanes(stream)).0.vector_final())
    }
}

/// How a contraction's time axis is summed: statically or over a runtime prefix.
pub trait Step<AddedTime> {
    fn fold<'l, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Lane: M, Sums: Order>(
        &self,
        tensor: ContractPacketTensor<
            'l,
            { Tu::Main },
            f32,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            Lane,
        >,
        lanes: LaneMode,
    ) -> Summed<'l, Chip, Cluster, Slice, Sums>;
}

impl<AddedTime: M> Step<AddedTime> for () {
    fn fold<'l, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Lane: M, Sums: Order>(
        &self,
        tensor: ContractPacketTensor<
            'l,
            { Tu::Main },
            f32,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            Lane,
        >,
        lanes: LaneMode,
    ) -> Summed<'l, Chip, Cluster, Slice, Sums> {
        tensor
            .contract_time::<AddedTime>()
            .contract_lane::<Sums::Time, Sums::Packet>(lanes)
    }
}

impl<Fixed: M, Pref: M> Step<Split<Fixed, Pref>> for usize {
    fn fold<'l, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, Lane: M, Sums: Order>(
        &self,
        tensor: ContractPacketTensor<
            'l,
            { Tu::Main },
            f32,
            Chip,
            Cluster,
            Slice,
            Time,
            Packet,
            Lane,
        >,
        lanes: LaneMode,
    ) -> Summed<'l, Chip, Cluster, Slice, Sums> {
        tensor
            .contract_time_prefix::<Fixed, Pref>(*self)
            .contract_lane::<Sums::Time, Sums::Packet>(lanes)
    }
}

pub(crate) trait FetchSpec<D: MaterializableScalar> {
    type Pos: Position;
    type Element: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>;
    type Order: Order;

    fn fetch<'l, Chip: M, Cluster: M, From: M, BeginTime: M, BeginPacket: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, From, BeginTime, BeginPacket>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        Self::Pos,
        Self::Element,
        Chip,
        Cluster,
        From,
        <Self::Order as Order>::Time,
        <Self::Order as Order>::Packet,
    >;
}

impl<D, Time: M, Packet: M, Kept: M, FT: M, FP: M> FetchSpec<D>
    for Packets<Time, Packet, Kept, FT, FP>
where
    D: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
{
    type Pos = PositionFetch;
    type Element = D;
    type Order = Self;

    fn fetch<'l, Chip: M, Cluster: M, From: M, BeginTime: M, BeginPacket: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, From, BeginTime, BeginPacket>,
    ) -> FetchTensor<'l, { Tu::Main }, D, Chip, Cluster, From, Time, Packet> {
        begun.fetch::<Time, Packet>()
    }
}

impl<D, Code, O: Order> FetchSpec<D> for Looked<Code, O>
where
    D: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
{
    type Pos = PositionFetchTableLookup;
    type Element = Code;
    type Order = O;

    fn fetch<'l, Chip: M, Cluster: M, From: M, BeginTime: M, BeginPacket: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, From, BeginTime, BeginPacket>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        PositionFetchTableLookup,
        Code,
        Chip,
        Cluster,
        From,
        O::Time,
        O::Packet,
    > {
        begun
            .fetch::<O::Time, O::Packet>()
            .fetch_table_lookup::<Code>()
    }
}

impl<D, As, O: Order> FetchSpec<D> for ReadAs<As, O>
where
    D: MaterializableScalar + FetchCast<As>,
    As: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>,
{
    type Pos = PositionFetchCast;
    type Element = As;
    type Order = O;

    fn fetch<'l, Chip: M, Cluster: M, From: M, BeginTime: M, BeginPacket: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, From, BeginTime, BeginPacket>,
    ) -> TuTensor<'l, { Tu::Main }, PositionFetchCast, As, Chip, Cluster, From, O::Time, O::Packet>
    {
        begun.fetch::<O::Time, O::Packet>().fetch_cast::<As>()
    }
}

/// A streamed contraction source: one view or two interleaved views, optionally cast or decoded.
pub(crate) trait FetchInput<'a, Spec, Chip: M, Cluster: M> {
    type From: M;
    type Pos: Position;
    type Element: MaterializableScalar + ContractionCast<Output = f32> + Cast<f32>;
    type Order: Order;

    fn fetch<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        Self::Pos,
        Self::Element,
        Chip,
        Cluster,
        Self::From,
        <Self::Order as Order>::Time,
        <Self::Order as Order>::Packet,
    >
    where
        'a: 'l;
}

impl<'a, D: MaterializableScalar, Chip: M, Cluster: M, From: M, Source: M, Spec: FetchSpec<D>>
    FetchInput<'a, Spec, Chip, Cluster> for DmTensorView<'a, D, Chip, Cluster, From, Source>
{
    type From = From;
    type Pos = Spec::Pos;
    type Element = Spec::Element;
    type Order = Spec::Order;

    fn fetch<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        Spec::Pos,
        Spec::Element,
        Chip,
        Cluster,
        From,
        <Spec::Order as Order>::Time,
        <Spec::Order as Order>::Packet,
    >
    where
        'a: 'l,
    {
        Spec::fetch(main.begin(self))
    }
}

impl<
    'a,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    From: M,
    Source: M,
    Axis: AxisName,
    Spec: FetchSpec<D>,
> FetchInput<'a, Interleaved<Axis, Spec>, Chip, Cluster>
    for (
        DmTensorView<'a, D, Chip, Cluster, From, Source>,
        DmTensorView<'a, D, Chip, Cluster, From, Source>,
    )
{
    type From = From;
    type Pos = Spec::Pos;
    type Element = Spec::Element;
    type Order = Spec::Order;

    fn fetch<'l>(
        self,
        main: &'l mut TuContext<{ Tu::Main }>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        Spec::Pos,
        Spec::Element,
        Chip,
        Cluster,
        From,
        <Spec::Order as Order>::Time,
        <Spec::Order as Order>::Packet,
    >
    where
        'a: 'l,
    {
        Spec::fetch(main.begin_interleaved::<Axis, _, _, _, _, _>(self.0, self.1))
    }
}

impl<Out: Stored, Chip: M, Cluster: M, To: M, Elem: M, Fetches, Stream, Steps, Added, Sums: Order>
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
        Fold(
            Main,
            Contracted {
                route,
                lanes,
                end,
                time: (),
            },
            PhantomData,
        )
    }

    /// As [`products`](Self::products), over a runtime prefix of `units` steps, across a runtime
    /// slice span then mapped by `f`.
    pub const fn span_prefix<Route, F, Stage, Stashed>(
        route: Route,
        lanes: LaneMode,
        units: usize,
        depth: usize,
        f: F,
    ) -> Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Added, Sums>,
        Main,
        Contracted<Route, SpanThen<F>, usize>,
    >
    where
        F: for<'l> Fn(
            InterEight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Sums::Time, Sums::Packet>,
        ) -> InterEight<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            Sums::Time,
            Sums::Packet,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Fold(
            Main,
            Contracted {
                route,
                lanes,
                end: SpanThen(depth, f),
                time: units,
            },
            PhantomData,
        )
    }

    /// As [`products`](Self::products), [`Turned`] after `f` of the sums between slices.
    pub const fn rescaled<Rows: M, Time, Kept, Route, F, Stage, Stashed>(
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
        F: for<'l> Fn(
            InterEight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Rows, Sums::Packet>,
        ) -> InterEight<
            'l,
            { Tu::Main },
            Stage,
            Chip,
            Cluster,
            To,
            Rows,
            Sums::Packet,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self::products(route, lanes, Turned::new(Then(f, PhantomData)))
    }

    /// As [`products`](Self::products), the sums of each slice then folded over `Axis`: `f` of
    /// them before the fold and `g` after it.
    pub const fn folded<
        Axis: AxisName,
        RowTime: M,
        RowLane: M,
        Route,
        F,
        G,
        First,
        Last,
        FourTime: M,
        Four: M,
        Rows: M,
        RowPacket: M,
        Stashed: StashState,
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
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, To, Sums::Time, Sums::Packet>,
        ) -> FoldMapped<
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
            FoldMapped<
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
    {
        Self::products(route, lanes, Folding(f, g, PhantomData))
    }

    /// As [`products`](Self::products), the sums of each slice then folded over `Axis`: `f` of
    /// them before the fold and `g` after it. The slices then combine theirs, [`Turned`].
    pub const fn gathered<
        Time,
        Kept,
        Slice: M,
        Axis: AxisName,
        RowTime: M,
        RowLane: M,
        Route,
        F,
        G,
        First,
        Last,
        FourTime: M,
        Four: M,
        Rows: M,
        RowPacket: M,
        Stashed: StashState,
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
        Contracted<Route, Turned<Folding<Axis, RowTime, RowLane, F, G, Everywhere>, Time, Kept>>,
    >
    where
        F: for<'l> Fn(
            Eight<'l, { Tu::Main }, Tag, Chip, Cluster, Slice, Sums::Time, Sums::Packet>,
        ) -> FoldMapped<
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
            FoldMapped<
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
            Out::Lane,
            Stashed,
        >,
        Stage: stage::Stage,
        Stashed: StashState,
    {
        Self::products(route, lanes, Mapped(f))
    }
}

/// The streamed tensor(s), the registers, and where the sums go: `()` for a tensor of their own.
impl<
    'a,
    'b,
    Input,
    Held,
    Out,
    Chip,
    Cluster,
    Slice,
    To,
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
    Time,
    S,
>
    Module<(
        Input,
        &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
        S,
    )>
    for Fold<
        { Monoid::Sum },
        DmTensor<Out, Chip, Cluster, To, Elem>,
        Products<Fetches, Stream, Steps, Packets<AddedTime, AddedPacket>, Sums>,
        Main,
        Contracted<Route, End, Time>,
    >
where
    Input: FetchInput<'a, Fetches, Chip, Cluster>,
    Held: Scalar + ContractionWeight<Input::Element> + Cast<f32>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Lane: M,
    Register: M,
    Elem: M,
    Stream: Order,
    Steps: Order,
    AddedPacket: M,
    Sums: Order,
    Route: Path<Input::From, Slice, Input::Pos>,
    Time: Step<AddedTime>,
    End: Finish<Chip, Cluster, Slice, To, Sums, Out>,
    S: Sink<{ Tu::Main }, Out, Chip, Cluster, To, Elem>,
{
    type Output = S::Output;

    fn forward(
        &self,
        device: &mut Device,
        (input, held, sink): (
            Input,
            &'b TrfTensor<Held, Chip, Cluster, Slice, Lane, Register>,
            S,
        ),
    ) -> Self::Output {
        let Contracted {
            route,
            lanes,
            end,
            time,
        } = &self.1;
        let fetched = input.fetch(&mut device.main);
        let sums = time.fold::<_, _, _, _, _, _, Sums>(
            route
                .collect::<_, _, _, Input::Order, Stream>(fetched)
                .contract_outer::<Steps::Time, Steps::Packet, _, _, _>(held)
                .contract_packet::<AddedPacket>(),
            *lanes,
        );
        sink.store(end.finish(sums))
    }
}
