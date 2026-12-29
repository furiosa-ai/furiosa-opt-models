//! What every pass of the vector engine shares: the packets it reads, the stage functions it takes
//! and the places it ends in.
//!
//! A primitive is one [`Module`](crate::Module) for all of them. A [`Call`] takes its arguments
//! apart, and a [`Sink`] stores what the stage function returns.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::stage::Way::Way8;
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Narrow, Standalone, Tag, VeOrder::IntraFirst, Widen,
};
use furiosa_opt_std::prelude::*;

use super::float::Stored;
use super::fold::dot::products::Through;
use super::method::{Main, TensorUnit, TransferMethod, sealed};
use super::stream::Bare;
use super::{Fetched, Lanes, Prefix};
use crate::tensor::map::ConstMapping;

/// The order in which a pass reads a tensor, where it is not that of its destination's elements:
/// `Time` packets of eight values `Packet`.
///
/// - The destination stores `Kept` of a packet. The rest is padding.
/// - A fetch of another width than a packet has its own `FetchTime` packets of `Fetch`.
///
/// Operands that a slice holds for several rows are faster read once for all of them, and rows
/// that a packet of eight does not fill are padded. A stage function sees the eight lanes, so
/// arithmetic in FP32 takes [`narrow`](Lanes::narrow) and [`widen`](Lanes::widen):
///
/// `Map::<Dst, Packets<m![Width / 8, Row], m![Width % 8]>>::on(Main, |x| x.narrow().mul(&gain).widen())`
pub struct Packets<Time, Packet, Kept = Packet, FetchTime = Time, Fetch = Packet>(
    PhantomData<fn() -> (Time, Packet, Kept, FetchTime, Fetch)>,
);

/// The elements `Elem` in their own order, eight a packet.
pub(crate) type Plain<Elem> = Packets<m![{ Elem } / 8], m![{ Elem } % 8]>;

/// The elements `Elem` in their own order, fetched as wide as values of `D` allow.
pub type InOrder<D, Elem> = Packets<
    m![{ Elem } / 8],
    m![{ Elem } % 8],
    m![{ Elem } % 8],
    m![{ Elem } / ({ Symbol<Fetched<D, Elem>> })],
    m![{ Elem } % ({ Symbol<Fetched<D, Elem>> })],
>;

/// The elements `Elem` in their own order, fetched as wide as their scalar allows: the order of a
/// pass that names none.
pub struct Own<Elem>(PhantomData<fn() -> Elem>);

/// `Order`, each value read through the fetch's decode table to a `Code`. Only `Main` has the table.
pub struct Looked<Code, Order>(PhantomData<fn() -> (Code, Order)>);

/// `Order`, each value cast on fetch to `As`.
pub struct ReadAs<As, Order>(PhantomData<fn() -> (As, Order)>);

/// `Order`, two tensors read interleaved along `Axis`.
pub struct Interleaved<Axis, Order>(PhantomData<fn() -> (Axis, Order)>);

/// The packets a pass reads, and what its destination keeps of each.
pub trait Order {
    type Time: M;
    type Packet: M;
    type Kept: M;
}

/// The packets a fetch of `In` takes for an [`Order`].
pub(crate) trait Fetching<In>: Order {
    type FetchTime: M;
    type Fetch: M;
}

impl<Time: M, Packet: M, Kept: M, FetchTime: M, Fetch: M> Order
    for Packets<Time, Packet, Kept, FetchTime, Fetch>
{
    type Time = Time;
    type Packet = Packet;
    type Kept = Kept;
}

impl<In, Time: M, Packet: M, Kept: M, FetchTime: M, Fetch: M> Fetching<In>
    for Packets<Time, Packet, Kept, FetchTime, Fetch>
{
    type FetchTime = FetchTime;
    type Fetch = Fetch;
}

impl<Elem: M> Order for Own<Elem> {
    type Time = m![{ Elem } / 8];
    type Packet = m![{ Elem } % 8];
    type Kept = m![{ Elem } % 8];
}

impl<In: Scalar, Elem: ConstMapping> Fetching<In> for Own<Elem> {
    type FetchTime = m![{ Elem } / ({ Symbol<Fetched<In, Elem>> })];
    type Fetch = m![{ Elem } % ({ Symbol<Fetched<In, Elem>> })];
}

/// A [`Contramap`](super::Contramap)'s method: through `Unit`, in the packets of `Order`.
pub struct Ordered<Order, Unit: TensorUnit = Main>(PhantomData<fn() -> (Order, Unit)>);

impl<Order, Unit: TensorUnit> Clone for Ordered<Order, Unit> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Order, Unit: TensorUnit> Copy for Ordered<Order, Unit> {}

impl<Order, Unit: TensorUnit> Default for Ordered<Order, Unit> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<Order, Unit: TensorUnit> sealed::Sealed for Ordered<Order, Unit> {}
impl<Order, Unit: TensorUnit> TransferMethod for Ordered<Order, Unit> {}

/// [`Ordered`], through the switch on a route that the caller names, where the mappings do not decide
/// it. The packets of a fetch leave the switch as those of `Order`.
pub struct Routed<Order, Unit: TensorUnit = Main>(PhantomData<fn() -> (Order, Unit)>);

impl<Order, Unit: TensorUnit> Clone for Routed<Order, Unit> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<Order, Unit: TensorUnit> Copy for Routed<Order, Unit> {}

impl<Order, Unit: TensorUnit> Default for Routed<Order, Unit> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

/// A route of [`Routed`]: a configuration whose packets leave the switch as those of `O`, or
/// [`Through`], which names them where a packet of the switch is wider.
pub trait Switched<O> {
    type Time: M;

    fn config(&self) -> SwitchConfig;
}

impl<O: Order> Switched<O> for SwitchConfig {
    type Time = O::Time;

    fn config(&self) -> SwitchConfig {
        *self
    }
}

impl<O, Time: M> Switched<O> for Through<Time> {
    type Time = Time;

    fn config(&self) -> SwitchConfig {
        self.0
    }
}

impl<Order, Unit: TensorUnit> sealed::Sealed for Routed<Order, Unit> {}
impl<Order, Unit: TensorUnit> TransferMethod for Routed<Order, Unit> {}

/// The comparisons that tag every value of a stream of `D`, if it takes any.
pub(crate) type Tags<D> = Option<[Cmp<D>; 4]>;

/// [`Lanes`] eight wide.
pub(crate) type Eight<
    'l,
    const T: Tu,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    D = f32,
    Stashed = Fresh,
    Context = Standalone,
> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    D,
    Stashed,
    Context,
    { IntraFirst },
    { Way8 },
>;

pub(crate) type InterEight<
    'l,
    const T: Tu,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    Stashed = Fresh,
> = Lanes<
    'l,
    T,
    Stage,
    Chip,
    Cluster,
    Slice,
    Time,
    Packet,
    f32,
    Stashed,
    Standalone,
    { stage::VeOrder::InterFirst },
    { Way8 },
>;

/// A call on one tensor, whose stage function takes its stream alone.
pub struct Alone;

/// A call on a tensor and the operands its stage function takes beside the stream.
pub struct Beside;

/// A call on two tensors that stream in turn, and the operands beside them.
pub struct Twice;

/// A tensor that a pass ends in.
pub trait Destination {
    type Chip: M;
    type Cluster: M;
    type Slice: M;
    /// What the lanes of the pass hold.
    type Lane: VeScalar;
}

impl<D: Stored, Chip: M, Cluster: M, Slice: M, Elem: M> Destination
    for DmTensor<D, Chip, Cluster, Slice, Elem>
{
    type Chip = Chip;
    type Cluster = Cluster;
    type Slice = Slice;
    type Lane = D::Lane;
}

impl<D: VeScalar, Chip: M, Cluster: M, Slice: M, Elem: M> Destination
    for VrfTensor<D, Chip, Cluster, Slice, Elem>
{
    type Chip = Chip;
    type Cluster = Cluster;
    type Slice = Slice;
    type Lane = D;
}

/// The stages of a pass that take four lanes, between the engine's own split and join.
pub struct Fours<F, Operands>(pub(super) F, pub(super) PhantomData<Operands>);

/// The stages of a pass that take eight lanes of `As`, under tags.
pub struct Eights<F, Operands, As: VeScalar> {
    pub(super) f: F,
    pub(super) tags: Tags<As>,
    pub(super) operands: PhantomData<Operands>,
}

/// The stages of a pass that take eight lanes and tag them themselves.
pub struct Untagged<F>(pub(super) F);

impl<F, Operands, As: VeScalar> Eights<F, Operands, As> {
    pub(super) const fn new(tags: Tags<As>, f: F) -> Self {
        Self {
            f,
            tags,
            operands: PhantomData,
        }
    }
}

/// What a pass does between its fetch and its commit: from a stream of `As` to one of `D`, with the
/// operands `Held` of the call.
pub(crate) trait Stages<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order, D: VeScalar, Held> {
    type As: VeScalar;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, Self::As, Chip, Cluster, Slice, O::Time, O::Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, O::Time, O::Packet>;
}

/// The four lanes of [`Own`], split from its packets.
pub(super) type Quarter<'l, const T: Tu, Stage, Chip, Cluster, Slice, Elem, Stashed = Fresh> =
    Lanes<'l, T, Stage, Chip, Cluster, Slice, m![{ Elem } / 4], m![{ Elem } % 4], f32, Stashed>;

/// A function over the four lanes of [`Own`] packets.
pub trait OfFours<const T: Tu, Chip: M, Cluster: M, Slice: M, Elem: M, Stage, Stashed>:
    for<'l> Fn(
    Quarter<'l, T, Narrow, Chip, Cluster, Slice, Elem>,
) -> Quarter<'l, T, Stage, Chip, Cluster, Slice, Elem, Stashed>
where
    Stage: stage::Stage,
    Stashed: StashState,
{
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, Elem: M, Stage, Stashed, F>
    OfFours<T, Chip, Cluster, Slice, Elem, Stage, Stashed> for F
where
    Stage: stage::Stage,
    Stashed: StashState,
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, Chip, Cluster, Slice, Elem>,
    ) -> Quarter<'l, T, Stage, Chip, Cluster, Slice, Elem, Stashed>,
{
}

/// A function over eight lanes, from the values `As` a pass reads to the values `D` it ends with.
pub trait OfEights<
    const T: Tu,
    Chip: M,
    Cluster: M,
    Slice: M,
    Time: M,
    Packet: M,
    As,
    D,
    Stage,
    Stashed,
>:
    for<'l> Fn(
    Eight<'l, T, Tag, Chip, Cluster, Slice, Time, Packet, As>,
) -> Eight<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, D, Stashed> where
    As: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
{
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, Time: M, Packet: M, As, D, Stage, Stashed, F>
    OfEights<T, Chip, Cluster, Slice, Time, Packet, As, D, Stage, Stashed> for F
where
    As: VeScalar,
    D: VeScalar,
    Stage: stage::Stage,
    Stashed: StashState,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, Time, Packet, As>,
    ) -> Eight<'l, T, Stage, Chip, Cluster, Slice, Time, Packet, D, Stashed>,
{
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, Elem: M, F, Stage, Stashed>
    Stages<T, Chip, Cluster, Slice, Own<Elem>, f32, ()> for Fours<F, Alone>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, Chip, Cluster, Slice, Elem>,
    ) -> Quarter<'l, T, Stage, Chip, Cluster, Slice, Elem, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<
            'l,
            T,
            f32,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
        >,
        (): (),
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>
    {
        (self.0)(Lanes(
            stream
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split(),
        ))
        .0
        .vector_widen_concat()
        .vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, Elem: M, Held, F, Stage, Stashed>
    Stages<T, Chip, Cluster, Slice, Own<Elem>, f32, Held> for Fours<F, Beside>
where
    F: for<'l> Fn(
        Quarter<'l, T, Narrow, Chip, Cluster, Slice, Elem>,
        Held,
    ) -> Quarter<'l, T, Stage, Chip, Cluster, Slice, Elem, Stashed>,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<
            'l,
            T,
            f32,
            Chip,
            Cluster,
            Slice,
            m![{ Elem } / 8],
            m![{ Elem } % 8],
        >,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, m![{ Elem } / 8], m![{ Elem } % 8]>
    {
        let stream = stream
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split();
        (self.0)(Lanes(stream), held)
            .0
            .vector_widen_concat()
            .vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order, D, As, F, Stage, Stashed>
    Stages<T, Chip, Cluster, Slice, O, D, ()> for Eights<F, Alone, As>
where
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
    ) -> Eight<'l, T, Stage, Chip, Cluster, Slice, O::Time, O::Packet, D, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = As;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, Chip, Cluster, Slice, O::Time, O::Packet>,
        (): (),
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, O::Time, O::Packet> {
        (self.f)(Lanes(stream.vector_intra_slice_tag(tagging(self.tags))))
            .0
            .vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order, D, As, Held, F, Stage, Stashed>
    Stages<T, Chip, Cluster, Slice, O, D, Held> for Eights<F, Beside, As>
where
    D: VeScalar,
    As: VeScalar,
    F: for<'l> Fn(
        Eight<'l, T, Tag, Chip, Cluster, Slice, O::Time, O::Packet, As>,
        Held,
    ) -> Eight<'l, T, Stage, Chip, Cluster, Slice, O::Time, O::Packet, D, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = As;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, As, Chip, Cluster, Slice, O::Time, O::Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, D, Chip, Cluster, Slice, O::Time, O::Packet> {
        let stream = Lanes(stream.vector_intra_slice_tag(tagging(self.tags)));
        (self.f)(stream, held).0.vector_final()
    }
}

impl<const T: Tu, Chip: M, Cluster: M, Slice: M, O: Order, Held, F, Stage, Stashed>
    Stages<T, Chip, Cluster, Slice, O, f32, Held> for Untagged<F>
where
    F: for<'l> Fn(
        Bare<'l, T, Chip, Cluster, Slice, O::Time, O::Packet>,
        Held,
    )
        -> Eight<'l, T, Stage, Chip, Cluster, Slice, O::Time, O::Packet, f32, Stashed>,
    Stage: stage::Stage,
    Stashed: StashState,
{
    type As = f32;

    fn run<'l>(
        &self,
        stream: VectorInitTensor<'l, T, f32, Chip, Cluster, Slice, O::Time, O::Packet>,
        held: Held,
    ) -> VectorFinalTensor<'l, T, f32, Chip, Cluster, Slice, O::Time, O::Packet> {
        (self.0)(Bare(stream), held).0.vector_final()
    }
}

/// The arguments of a primitive, in the shape of what it reads. They come alone, with the part of a
/// tensor that takes the result, or with the number of rows of that part to write too.
pub(crate) trait Call<Shape> {
    type Inputs;
    type Sink;

    fn split(self) -> (Self::Inputs, Self::Sink);
}

impl<'a, D: Scalar, Chip: M, Cluster: M, Slice: M, Elem: M> Call<Alone>
    for DmTensorView<'a, D, Chip, Cluster, Slice, Elem>
{
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self, ()) {
        (self, ())
    }
}

impl<A, Place> Call<Alone> for (A, Place) {
    type Inputs = A;
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        self
    }
}

impl<A, Place, Row> Call<Alone> for (A, Place, Prefix<Row>) {
    type Inputs = A;
    type Sink = (Place, Prefix<Row>);

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self.0, (self.1, self.2))
    }
}

impl<A, Held> Call<Beside> for (A, Held) {
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self, ())
    }
}

impl<A, Held, Place> Call<Beside> for (A, Held, Place) {
    type Inputs = (A, Held);
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1), self.2)
    }
}

impl<A, B, Held> Call<Twice> for (A, B, Held) {
    type Inputs = Self;
    type Sink = ();

    fn split(self) -> (Self::Inputs, Self::Sink) {
        (self, ())
    }
}

impl<A, B, Held, Place> Call<Twice> for (A, B, Held, Place) {
    type Inputs = (A, B, Held);
    type Sink = Place;

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1, self.2), self.3)
    }
}

impl<A, B, Held, Place, Row> Call<Twice> for (A, B, Held, Place, Prefix<Row>) {
    type Inputs = (A, B, Held);
    type Sink = (Place, Prefix<Row>);

    fn split(self) -> (Self::Inputs, Self::Sink) {
        ((self.0, self.1, self.2), (self.3, self.4))
    }
}

/// Where a pass ends: `()` for a tensor `Elem` of its own, a part of a tensor, or the first rows of
/// one, a number known at run time, past which the others keep their values.
pub trait Sink<const T: Tu, D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M> {
    type Output;

    fn store<P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) -> Self::Output;
}

impl<const T: Tu, D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, Elem: M>
    Sink<T, D, Chip, Cluster, Slice, Elem> for ()
{
    type Output = DmTensor<D, Chip, Cluster, Slice, Elem>;

    fn store<P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) -> Self::Output {
        stream.commit()
    }
}

impl<const T: Tu, D: MaterializableScalar, Chip: M, Cluster: M, Slice: M, To: M, Elem: M, Place: M>
    Sink<T, D, Chip, Cluster, Slice, Elem> for DmTensorViewMut<'_, D, Chip, Cluster, To, Place>
{
    type Output = ();

    fn store<P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) {
        stream.commit_view(self);
    }
}

impl<
    const T: Tu,
    D: MaterializableScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    To: M,
    Elem: M,
    Place: M,
    Row: M,
> Sink<T, D, Chip, Cluster, Slice, Elem>
    for (
        DmTensorViewMut<'_, D, Chip, Cluster, To, Place>,
        Prefix<Row>,
    )
{
    type Output = ();

    fn store<P: Position + CanApplyCommit, Time: M, Packet: M>(
        self,
        stream: TuTensor<'_, { T }, P, D, Chip, Cluster, Slice, Time, Packet>,
    ) {
        stream.commit_prefix::<Row, _, _>(self.0, self.1.0);
    }
}

/// The stream of `input` in the packets of `O`, before any stage.
pub(super) fn read<'l, const T: Tu, O, In, As, Chip, Cluster, Slice, Source>(
    unit: &'l mut TuContext<T>,
    input: DmTensorView<'l, In, Chip, Cluster, Slice, Source>,
) -> VectorInitTensor<'l, T, As, Chip, Cluster, Slice, O::Time, O::Packet>
where
    O: Fetching<In>,
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
{
    unit.begin(input)
        .fetch::<O::FetchTime, O::Fetch>()
        .fetch_cast::<As>()
        .collect::<O::Time, O::Packet>()
        .vector_init()
}

/// How a slice's stream is tagged before its first stage.
pub(super) const fn tagging<D: VeScalar>(tags: Tags<D>) -> TagMode<D> {
    match tags {
        Some(comparisons) => TagMode::Comparison(comparisons),
        None => TagMode::Zero,
    }
}

/// The pass of `stages` over `input`: the one body of every primitive that reads one tensor of data
/// memory a packet at a time.
pub(super) fn run<const T: Tu, O, B, S, In, Out, Chip, Cluster, Slice, Source, Elem, Held>(
    unit: &mut TuContext<T>,
    stages: &B,
    input: DmTensorView<'_, In, Chip, Cluster, Slice, Source>,
    held: Held,
    sink: S,
) -> S::Output
where
    O: Fetching<In>,
    B: Stages<T, Chip, Cluster, Slice, O, Out::Lane, Held>,
    S: Sink<T, Out, Chip, Cluster, Slice, Elem>,
    In: MaterializableScalar + FetchCast<B::As>,
    Out: Stored,
    Chip: M,
    Cluster: M,
    Slice: M,
    Source: M,
    Elem: M,
{
    let stream = stages.run(read::<T, O, _, _, _, _, _, _>(unit, input), held);
    sink.store(Out::trim::<_, _, _, _, _, _, O::Kept>(stream))
}
