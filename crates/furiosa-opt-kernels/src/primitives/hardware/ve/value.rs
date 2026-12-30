//! The stream a stage function maps, and how many of its lanes it takes at a time.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{CanTransitionTo, Narrow, Standalone, Widen};
use furiosa_opt_std::prelude::*;

/// A stream of values in a pass, as a stage function takes and returns it: `S` is the engine's own
/// stream, whose type says how far it has come.
pub struct Value<S>(pub(crate) S);

/// `Time` packets of `Packet` values of `D`, past stage `Stage` of the vector engine: FP32 four
/// lanes wide, or I32 eight wide.
pub(crate) type Stream<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Packet,
    D = f32,
    Stashed = Fresh,
    Context = Standalone,
    const ORDER: VeOrder = { IntraFirst },
    const WAY: Way = { Way4 },
> = Value<VectorTensor<'l, T, Stage, D, X, C, S, Time, Packet, Stashed, ORDER, Context, WAY>>;

/// Eight lanes of FP32 before every stage of the engine: a stage function tags them itself.
pub(crate) type Fetched<'l, const T: Tu, X, C, S, Time, Packet> =
    Value<VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>>;

/// [`Stream`] eight lanes wide.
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
> = Stream<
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

/// [`Stream`] past an operator, four and eight lanes wide.
pub(super) type Past4<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Packet,
    Stashed,
    const ORDER: VeOrder,
> = Stream<'l, T, Stage, X, C, S, Time, Packet, f32, Stashed, Standalone, ORDER, { Way4 }>;
pub(crate) type Past8<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Packet,
    D,
    Stashed,
    const ORDER: VeOrder,
> = Stream<'l, T, Stage, X, C, S, Time, Packet, D, Stashed, Standalone, ORDER, { Way8 }>;

/// The shape of a packet, which its operands have too.
pub(super) type Shape<X, C, S, Time, Packet> = VeTensorShape<X, C, S, Time, Packet>;

/// The packets of `Time` in halves, one after the other.
pub(super) type Halved<Time, Packet> = m![{ Time }, { Packet } / 4];

/// The lanes arithmetic in FP32 takes.
impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Narrow>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
    const ORDER: VeOrder,
> Stream<'l, T, Stage, X, C, S, Time, Packet, D, Stashed, Standalone, ORDER, { Way8 }>
{
    /// Every packet in two halves, one after the other.
    pub fn narrow(
        self,
    ) -> Stream<
        'l,
        T,
        Narrow,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        D,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    > {
        Value(self.0.vector_narrow_split())
    }

    /// The first four lanes of every packet, whose others are padding.
    pub fn first(
        self,
    ) -> Stream<
        'l,
        T,
        Narrow,
        X,
        C,
        S,
        Time,
        m![{ Packet } % 4],
        D,
        Stashed,
        Standalone,
        ORDER,
        { Way4 },
    > {
        Value(self.0.vector_narrow_trim())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
>
    Stream<
        'l,
        T,
        Stage,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        D,
        Stashed,
        Context,
        ORDER,
        { Way4 },
    >
{
    /// Undoes [`narrow`](Self::narrow).
    pub fn widen(
        self,
    ) -> Stream<'l, T, Widen, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }> {
        Value(self.0.vector_widen_concat())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stage + CanTransitionTo<Widen>,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    Stashed: StashState,
    Context: stage::VeTensorContext,
    const ORDER: VeOrder,
> Stream<'l, T, Stage, X, C, S, Time, m![{ Packet } % 4], D, Stashed, Context, ORDER, { Way4 }>
{
    /// Undoes [`first`](Self::first).
    pub fn pad(
        self,
    ) -> Stream<'l, T, Widen, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }> {
        Value(self.0.vector_widen_pad())
    }
}

impl<
    'l,
    const T: Tu,
    Stage: stage::Stashable,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    D: VeScalar,
    const ORDER: VeOrder,
    const WAY: Way,
> Stream<'l, T, Stage, X, C, S, Time, Packet, D, Fresh, Standalone, ORDER, WAY>
{
    /// Keeps the stream as the operand [`Stash`] of one later operator.
    pub fn stash(
        self,
    ) -> Stream<
        'l,
        T,
        Stage,
        X,
        C,
        S,
        Time,
        Packet,
        D,
        Occupied<D, VeTensorShape<X, C, S, Time, Packet>, WAY>,
        Standalone,
        ORDER,
        WAY,
    > {
        Value(self.0.vector_stash())
    }
}
