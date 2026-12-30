//! What a pass reads: the order of its packets, and the arguments that hold its tensors.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::primitives::hardware::layout::{ConstMap, ConstMapping, Packet as Flit};

/// The order in which a pass reads a tensor, where it is not that of its destination's elements:
/// `Time` packets of eight values `Packet`.
///
/// - The destination stores `Kept` of a packet: a part of it, the rest being padding, or the
///   packets laid as [`Dense`](super::Dense) or [`Turned`](super::Turned).
/// - A fetch of another width than a packet has its own `FetchTime` packets of `Fetch`.
///
/// Operands that a slice holds for several rows are faster read once for all of them, and rows
/// that a packet of eight does not fill are padded. A stage function sees the eight lanes, so
/// arithmetic in FP32 takes [`narrow`](super::Value::narrow) and [`widen`](super::Value::widen):
///
/// `Map::<Dst, Packets<m![Width / 8, Row], m![Width % 8]>>::on(|x| x.narrow().mul(&gain).widen())`
pub struct Packets<Time, Packet, Kept = Packet, FetchTime = Time, Fetch = Packet>(
    PhantomData<fn() -> (Time, Packet, Kept, FetchTime, Fetch)>,
);

/// The elements `Elem` in their own order, eight a packet.
pub(crate) type Plain<Elem> = Packets<m![{ Elem } / 8], m![{ Elem } % 8]>;

/// [`Plain`], fetched as wide as the scalar allows: the order of a pass that names none.
pub(crate) type Own<Elem> =
    Packets<m![{ Elem } / 8], m![{ Elem } % 8], m![{ Elem } % 8], Widest<Elem>>;

/// In place of the packets of a fetch: those of `Elem`, sixteen values each where they can be.
pub struct Widest<Elem>(PhantomData<fn() -> Elem>);

/// `Order`, each value read through the fetch's decode table to a `Code`. Only `Main` has the table.
pub(crate) struct Looked<Code, Order>(PhantomData<fn() -> (Code, Order)>);

/// `Order`, each value cast on fetch to `As`.
pub(crate) struct ReadAs<As, Order>(PhantomData<fn() -> (As, Order)>);

/// `Order`, two tensors read interleaved along `Axis`.
pub(crate) struct Interleaved<Axis, Order>(PhantomData<fn() -> (Axis, Order)>);

/// `Order`, whose packets leave the switch as `Time`, where a packet of the switch is wider than
/// those it is collected in.
pub(crate) struct Routed<Time, Order>(PhantomData<fn() -> (Time, Order)>);

/// The packets a pass from `In` into `Dst` takes, and how its destination lays each. `()` is the
/// elements of `Dst` in their own order, as many a packet as it holds.
pub(crate) trait Order<In: MaterializableScalar, Dst = ()> {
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
        begun: BeginTensor<'l, { Tu::Main }, In, X, C, S, Time, Packet>,
    ) -> Fetching<'l, Self::Position, Self::Element, X, C, S, Self::FetchTime, Self::Fetch>;
}

type Fetching<'l, Position, D, X, C, S, Time, Packet> =
    TuTensor<'l, { Tu::Main }, Position, D, X, C, S, Time, Packet>;

/// The packets of `D` that hold `Elem`.
type Flits<D, Elem> =
    Packets<m![{ Elem } / ({ Symbol<Flit<D>> })], m![{ Elem } % ({ Symbol<Flit<D>> })]>;

impl<In: MaterializableScalar, Dst, Time: M, Packet: M, Kept, FetchTime: M, Fetch: M> Order<In, Dst>
    for Packets<Time, Packet, Kept, FetchTime, Fetch>
{
    type Time = Time;
    type Packet = Packet;
    type Kept = Kept;
    type FetchTime = FetchTime;
    type Fetch = Fetch;
    type Switched = Time;
    type Element = In;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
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

impl<In: MaterializableScalar, Dst, Time: M, Packet: M, Kept, Elem: ConstMapping> Order<In, Dst>
    for Packets<Time, Packet, Kept, Widest<Elem>>
{
    type Time = Time;
    type Packet = Packet;
    type Kept = Kept;
    type FetchTime = m![{ Elem } / ({ Symbol<FetchWidth<In, Elem>> })];
    type Fetch = m![{ Elem } % ({ Symbol<FetchWidth<In, Elem>> })];
    type Switched = Time;
    type Element = In;
    type Position = PositionFetch;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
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

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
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

impl<In, Dst, As, O> Order<In, Dst> for ReadAs<As, O>
where
    In: MaterializableScalar + FetchCast<As>,
    As: MaterializableScalar,
    O: Order<In, Dst>,
{
    type Time = <O as Order<In, Dst>>::Time;
    type Packet = <O as Order<In, Dst>>::Packet;
    type Kept = <O as Order<In, Dst>>::Kept;
    type FetchTime = <O as Order<In, Dst>>::FetchTime;
    type Fetch = <O as Order<In, Dst>>::Fetch;
    type Switched = <O as Order<In, Dst>>::Switched;
    type Element = As;
    type Position = PositionFetchCast;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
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

impl<In: MaterializableScalar, Dst, Time: M, O: Order<In, Dst>> Order<In, Dst> for Routed<Time, O> {
    type Time = <O as Order<In, Dst>>::Time;
    type Packet = <O as Order<In, Dst>>::Packet;
    type Kept = <O as Order<In, Dst>>::Kept;
    type FetchTime = <O as Order<In, Dst>>::FetchTime;
    type Fetch = <O as Order<In, Dst>>::Fetch;
    type Switched = Time;
    type Element = <O as Order<In, Dst>>::Element;
    type Position = <O as Order<In, Dst>>::Position;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        <O as Order<In, Dst>>::fetch(begun)
    }
}

impl<D: MaterializableScalar, X: M, C: M, S: M, E: M> Order<D, DmTensor<D, X, C, S, E>> for () {
    type Time = <Flits<D, E> as Order<D, ()>>::Time;
    type Packet = <Flits<D, E> as Order<D, ()>>::Packet;
    type Kept = <Flits<D, E> as Order<D, ()>>::Kept;
    type FetchTime = <Flits<D, E> as Order<D, ()>>::FetchTime;
    type Fetch = <Flits<D, E> as Order<D, ()>>::Fetch;
    type Switched = <Flits<D, E> as Order<D, ()>>::Switched;
    type Element = <Flits<D, E> as Order<D, ()>>::Element;
    type Position = <Flits<D, E> as Order<D, ()>>::Position;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        <Flits<D, E> as Order<D, ()>>::fetch(begun)
    }
}

impl<In: MaterializableScalar, D: VeScalar, X: M, C: M, S: M, E: M>
    Order<In, VrfTensor<D, X, C, S, E>> for ()
{
    type Time = <Flits<D, E> as Order<In, ()>>::Time;
    type Packet = <Flits<D, E> as Order<In, ()>>::Packet;
    type Kept = <Flits<D, E> as Order<In, ()>>::Kept;
    type FetchTime = <Flits<D, E> as Order<In, ()>>::FetchTime;
    type Fetch = <Flits<D, E> as Order<In, ()>>::Fetch;
    type Switched = <Flits<D, E> as Order<In, ()>>::Switched;
    type Element = <Flits<D, E> as Order<In, ()>>::Element;
    type Position = <Flits<D, E> as Order<In, ()>>::Position;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, In, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        <Flits<D, E> as Order<In, ()>>::fetch(begun)
    }
}

/// `Lane` by `Lane`.
impl<D: MaterializableScalar, X: M, C: M, S: M, Lane: M, E: M>
    Order<D, TrfTensor<D, X, C, S, Lane, E>> for ()
{
    type Time = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Time;
    type Packet = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Packet;
    type Kept = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Kept;
    type FetchTime = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::FetchTime;
    type Fetch = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Fetch;
    type Switched = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Switched;
    type Element = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Element;
    type Position = <Packets<
        m![{ Lane }, { E } / ({ Symbol<Flit<D>> })],
        m![{ E } % ({ Symbol<Flit<D>> })],
    > as Order<D, ()>>::Position;

    fn fetch<'l, Chip: M, Cluster: M, Slice: M, T: M, P: M>(
        begun: BeginTensor<'l, { Tu::Main }, D, Chip, Cluster, Slice, T, P>,
    ) -> Fetching<
        'l,
        Self::Position,
        Self::Element,
        Chip,
        Cluster,
        Slice,
        Self::FetchTime,
        Self::Fetch,
    > {
        <Packets<m![{ Lane }, { E } / ({ Symbol<Flit<D>> })], m![{ E } % ({ Symbol<Flit<D>> })]> as Order<D, ()>>::fetch(begun)
    }
}

/// Values of `D` a fetch of `E` takes a packet: 16 where they are two bytes each and lie together.
#[derive(Clone, Debug)]
pub(crate) struct FetchWidth<D, E>(PhantomData<(D, E)>);

impl<D: Scalar, E: ConstMapping> AxisName for FetchWidth<D, E> {
    const NAME: Ident = Ident::new("Fetched");
    const SIZE: usize = if D::BITS == 16 && innermost_divisible(E::MAP, 16) {
        16
    } else {
        8
    };
}

/// Whether the innermost `factor` elements split at every power of two without sharing an axis.
pub(crate) const fn innermost_divisible(map: ConstMap, factor: usize) -> bool {
    let Some((_, tail)) = map.try_split_tail(factor) else {
        return false;
    };
    let mut divisor = 2;
    while divisor < factor {
        if let Some((hi, lo)) = tail.try_split_tail(divisor)
            && !hi.shares_axis(lo)
        {
            return false;
        }
        divisor *= 2;
    }
    true
}

/// The stream of what a pass has begun, in the packets of `O` before any stage.
pub(crate) fn read<'l, const T: Tu, O, In, As, X, C, S, Begun, Source>(
    begun: BeginTensor<'l, T, In, X, C, S, Begun, Source>,
) -> VectorInitTensor<'l, T, As, X, C, S, O::Time, O::Packet>
where
    O: Order<In>,
    In: MaterializableScalar + FetchCast<As>,
    As: VeScalar,
    X: M,
    C: M,
    S: M,
    Begun: M,
    Source: M,
{
    begun
        .fetch::<O::FetchTime, O::Fetch>()
        .fetch_cast::<As>()
        .collect::<O::Time, O::Packet>()
        .vector_init()
}
