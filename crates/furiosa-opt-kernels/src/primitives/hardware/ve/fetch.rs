//! What a pass reads: the order of its packets, and the arguments that hold its tensors.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::tensor::layout::{FetchWidth, Packet as Flit};

/// The order in which a pass reads a tensor, where it is not that of its destination's elements:
/// `Time` packets of eight values `Packet`.
///
/// - The destination stores `Kept` of a packet: a part of it, the rest being padding, or the
///   packets laid as [`Dense`](super::Dense) or [`Turned`](super::Turned).
/// - A fetch of another width than a packet has its own `FetchTime` packets of `Fetch`.
///
/// Operands that a slice holds for several rows are faster read once for all of them, and rows
/// that a packet of eight does not fill are padded. A stage function sees the eight lanes, so
/// arithmetic in FP32 takes [`narrow`](VectorTensor::narrow) and [`widen`](VectorTensor::widen):
///
/// `Map::<Dst, Packets<m![Width / 8, Row], m![Width % 8]>>::on(|x| x.narrow().mul(&gain).widen())`
pub struct Packets<Time, Packet, Kept = Packet, FetchTime = Time, Fetch = Packet>(
    PhantomData<fn() -> (Time, Packet, Kept, FetchTime, Fetch)>,
);

/// The elements `Elem` in their own order, eight a packet, fetched as wide as the scalar allows: the
/// order of a pass that names none.
pub struct Own<Elem>(PhantomData<fn() -> Elem>);

/// `Order`, each value read through the fetch's decode table to a `Code`. Only `Main` has the
/// table.
pub(crate) struct Looked<Code, Order>(PhantomData<fn() -> (Code, Order)>);

/// `Order`, each value cast on fetch to `As`.
pub(crate) struct ReadAs<As, Order>(PhantomData<fn() -> (As, Order)>);

/// `Order`, two tensors read interleaved along `Axis`. Twice the same one, under an axis that the
/// order names, reads its halves once for each of two outputs, as a rotation does.
pub struct Interleaved<Axis, Order = ()>(PhantomData<fn() -> (Axis, Order)>);

/// `Order`, whose packets leave the switch as `Time`, where a packet of the switch is wider than
/// those it is collected in.
pub(crate) struct Routed<Time, Order>(PhantomData<fn() -> (Time, Order)>);

/// The packets a pass from `In` into `Dst` takes, and how its destination lays each. `()` is the
/// elements of `Dst` in their own order, as many a packet as it holds. An order is one of the unit `T`:
/// the fetch of `Main` alone looks values up in a table.
pub(crate) trait Order<In: MaterializableScalar, Dst = (), const T: Tu = { Tu::Main }> {
    type Time: M;
    type Packet: M;
    type Kept;
    type FetchTime: M;
    type Fetch: M;
    /// The packets as they leave the switch.
    type Switched: M;
    /// What the fetch unit makes of a value on its way.
    type Element: MaterializableScalar;
    type Position: CanApplyCollect + CanApplySwitch;

    fn fetch<'l, X: M, C: M, S: M, Time: M, Packet: M>(
        begun: BeginTensor<'l, T, In, X, C, S, Time, Packet>,
    ) -> TuTensor<'l, T, Self::Position, Self::Element, X, C, S, Self::FetchTime, Self::Fetch>;

    /// The stream of what a pass has begun, in these packets before any stage.
    fn read<'l, As: VeScalar, X: M, C: M, S: M, Time: M, Packet: M>(
        begun: BeginTensor<'l, T, In, X, C, S, Time, Packet>,
    ) -> VectorInitTensor<'l, T, As, X, C, S, Self::Time, Self::Packet>
    where
        Self::Element: FetchCast<As>,
        Self::Position: CanApplyFetchCast,
    {
        Self::fetch(begun)
            .fetch_cast::<As>()
            .collect::<Self::Time, Self::Packet>()
            .vector_init()
    }
}

impl<const T: Tu, In: MaterializableScalar, Dst, Time: M, Packet: M, Kept, FetchTime: M, Fetch: M>
    Order<In, Dst, T> for Packets<Time, Packet, Kept, FetchTime, Fetch>
{
    type Time = Time;
    type Packet = Packet;
    type Kept = Kept;
    type FetchTime = FetchTime;
    type Fetch = Fetch;
    type Switched = Time;
    type Element = In;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch()
    }
}

impl<const T: Tu, In: MaterializableScalar, Dst, Elem: M + 'static> Order<In, Dst, T>
    for Own<Elem>
{
    type Time = m![{ Elem } / 8];
    type Packet = m![{ Elem } % 8];
    type Kept = m![{ Elem } % 8];
    type FetchTime = m![{ Elem } / ({ Symbol<FetchWidth<In, Elem>> })];
    type Fetch = m![{ Elem } % ({ Symbol<FetchWidth<In, Elem>> })];
    type Switched = Self::Time;
    type Element = In;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch()
    }
}

/// The table lookup of the fetch, which only `Main` has.
impl<In, Dst, Code, O> Order<In, Dst> for Looked<Code, O>
where
    In: MaterializableScalar + TableLookupCast<Code>,
    Code: MaterializableScalar,
    O: Order<In, Dst>,
{
    type Time = <O as Order<In, Dst>>::Time;
    type Packet = <O as Order<In, Dst>>::Packet;
    type Kept = <O as Order<In, Dst>>::Kept;
    type FetchTime = <O as Order<In, Dst>>::FetchTime;
    type Fetch = <O as Order<In, Dst>>::Fetch;
    type Switched = <O as Order<In, Dst>>::Switched;
    type Element = Code;
    type Position = PositionFetchTableLookup;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        { Tu::Main },
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch().fetch_table_lookup::<Code>()
    }
}

impl<const T: Tu, In, Dst, As, O> Order<In, Dst, T> for ReadAs<As, O>
where
    In: MaterializableScalar + FetchCast<As>,
    As: MaterializableScalar,
    O: Order<In, Dst, T>,
{
    type Time = <O as Order<In, Dst, T>>::Time;
    type Packet = <O as Order<In, Dst, T>>::Packet;
    type Kept = <O as Order<In, Dst, T>>::Kept;
    type FetchTime = <O as Order<In, Dst, T>>::FetchTime;
    type Fetch = <O as Order<In, Dst, T>>::Fetch;
    type Switched = <O as Order<In, Dst, T>>::Switched;
    type Element = As;
    type Position = PositionFetchCast;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch().fetch_cast::<As>()
    }
}

impl<const T: Tu, In: MaterializableScalar, Dst, Time: M, O: Order<In, Dst, T>> Order<In, Dst, T>
    for Routed<Time, O>
{
    type Time = <O as Order<In, Dst, T>>::Time;
    type Packet = <O as Order<In, Dst, T>>::Packet;
    type Kept = <O as Order<In, Dst, T>>::Kept;
    type FetchTime = <O as Order<In, Dst, T>>::FetchTime;
    type Fetch = <O as Order<In, Dst, T>>::Fetch;
    type Switched = Time;
    type Element = <O as Order<In, Dst, T>>::Element;
    type Position = <O as Order<In, Dst, T>>::Position;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        <O as Order<In, Dst, T>>::fetch(begun)
    }
}

impl<const T: Tu, D: MaterializableScalar, X: M, C: M, S: M, E: M>
    Order<D, DmTensor<D, X, C, S, E>, T> for ()
{
    type Time = m![{ E } / ({ Symbol<Flit<D>> })];
    type Packet = m![{ E } % ({ Symbol<Flit<D>> })];
    type Kept = m![{ E } % ({ Symbol<Flit<D>> })];
    type FetchTime = m![{ E } / ({ Symbol<Flit<D>> })];
    type Fetch = m![{ E } % ({ Symbol<Flit<D>> })];
    type Switched = Self::Time;
    type Element = D;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, D, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch()
    }
}

impl<const T: Tu, In: MaterializableScalar, D: VeScalar, X: M, C: M, S: M, E: M>
    Order<In, VrfTensor<D, X, C, S, E>, T> for ()
{
    type Time = m![{ E } / ({ Symbol<Flit<D>> })];
    type Packet = m![{ E } % ({ Symbol<Flit<D>> })];
    type Kept = m![{ E } % ({ Symbol<Flit<D>> })];
    type FetchTime = m![{ E } / ({ Symbol<Flit<D>> })];
    type Fetch = m![{ E } % ({ Symbol<Flit<D>> })];
    type Switched = Self::Time;
    type Element = In;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, In, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch()
    }
}

/// `Lane` by `Lane`.
impl<const T: Tu, D: MaterializableScalar, X: M, C: M, S: M, Lane: M, E: M>
    Order<D, TrfTensor<D, X, C, S, Lane, E>, T> for ()
{
    type Time = m![{ Lane }, { E } / ({ Symbol<Flit<D>> })];
    type Packet = m![{ E } % ({ Symbol<Flit<D>> })];
    type Kept = m![{ E } % ({ Symbol<Flit<D>> })];
    type FetchTime = m![{ Lane }, { E } / ({ Symbol<Flit<D>> })];
    type Fetch = m![{ E } % ({ Symbol<Flit<D>> })];
    type Switched = Self::Time;
    type Element = D;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, Begun: M, Source: M>(
        begun: BeginTensor<'l, T, D, Chip, Cluster, Slice, Begun, Source>,
    ) -> TuTensor<
        'l,
        T,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        begun.fetch()
    }
}
