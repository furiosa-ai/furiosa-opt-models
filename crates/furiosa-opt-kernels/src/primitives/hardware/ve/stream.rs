//! Names for the engine's streams at the widths and orders that stage functions take.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{
    CanTransitionTo, Fp, Narrow, Standalone, VeTensorContext, Widen,
};
use furiosa_opt_std::prelude::*;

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
> = VectorTensor<'l, T, Stage, D, X, C, S, Time, Packet, Stashed, ORDER, Context, WAY>;

/// [`Stream`] eight lanes wide, in an order of the reductions that `ORDER` says.
pub(crate) type Eight<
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
> = Stream<'l, T, Stage, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }>;

/// [`Eight`] of the elements `Elem` in their own order.
pub(crate) type OwnEight<'l, const T: Tu, Stage, X, C, S, Elem, D = f32, Stashed = Fresh> =
    Eight<'l, T, Stage, X, C, S, m![{ Elem } / 8], m![{ Elem } % 8], D, Stashed>;

/// A stream four lanes wide.
pub(crate) type Four<
    'l,
    const T: Tu,
    Stage,
    X,
    C,
    S,
    Time,
    Lane,
    D,
    Stashed,
    const ORDER: VeOrder = { IntraFirst },
> = Stream<'l, T, Stage, X, C, S, Time, Lane, D, Stashed, Standalone, ORDER, { Way4 }>;

/// Packets of eight lanes, of one stream or two, or their halves one after the other: FP32 arithmetic
/// and a reduction take four lanes at a time.
///
/// `|x| x.abs().fp(|x| x.div(LARGEST)).max(FLOOR)`
pub(crate) trait Lanes: Sized {
    type Fours;
    type Eights;

    /// Each packet's halves, one after the other, as a reduction combines them.
    fn fours(self) -> Self::Fours;

    /// Each packet's halves joined: undoes [`Lanes::fours`].
    fn eights(self) -> Self::Eights;

    /// `f` of each packet's halves, joined again.
    #[inline(always)]
    fn fp<F: FnOnce(Self::Fours) -> R, R: Lanes>(self, f: F) -> R::Eights {
        f(self.fours()).eights()
    }
}

impl<'l, const T: Tu, From, D, X, C, S, Time, Packet, Stashed, Context, const ORDER: VeOrder> Lanes
    for Stream<'l, T, From, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }>
where
    From: stage::Stage + CanTransitionTo<Narrow>,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: VeTensorContext,
{
    type Fours = Stream<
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
        Context,
        ORDER,
    >;
    type Eights = Self;

    #[inline(always)]
    fn fours(self) -> Self::Fours {
        self.vector_narrow_split()
    }

    #[inline(always)]
    fn eights(self) -> Self {
        self
    }
}

impl<'l, const T: Tu, D, From, X, C, S, Time, Packet> Lanes
    for VectorTensorPair<'l, T, D, From, X, C, S, Time, Packet, { Way8 }>
where
    From: stage::Stage + CanTransitionTo<Narrow>,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
{
    type Fours = VectorTensorPair<
        'l,
        T,
        D,
        Narrow,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        { Way4 },
    >;
    type Eights = Self;

    #[inline(always)]
    fn fours(self) -> Self::Fours {
        self.vector_narrow_split()
    }

    #[inline(always)]
    fn eights(self) -> Self {
        self
    }
}

impl<'l, const T: Tu, From, D, X, C, S, Time, Packet, Stashed, Context, const ORDER: VeOrder> Lanes
    for Stream<
        'l,
        T,
        From,
        X,
        C,
        S,
        m![{ Time }, { Packet } / 4],
        m![{ Packet } % 4],
        D,
        Stashed,
        Context,
        ORDER,
    >
where
    From: stage::Stage + CanTransitionTo<Widen>,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: VeTensorContext,
{
    type Fours = Self;
    type Eights = Stream<'l, T, Widen, X, C, S, Time, Packet, D, Stashed, Context, ORDER, { Way8 }>;

    #[inline(always)]
    fn fours(self) -> Self {
        self
    }

    #[inline(always)]
    fn eights(self) -> Self::Eights {
        self.vector_widen_concat()
    }
}

/// What FP32 arithmetic on a stream of `Shape` takes beside it: a constant, or registers.
pub(crate) trait Argument<Shape: M>:
    IntoBranchedOperand<f32, Shape> + StashTransition<Fresh, f32, { Way4 }, Next = Fresh> + Copy
{
}

impl<Shape: M, T> Argument<Shape> for T where
    T: IntoBranchedOperand<f32, Shape> + StashTransition<Fresh, f32, { Way4 }, Next = Fresh> + Copy
{
}

/// The cosine of the first stream of `pair`, with the second as it is.
pub(crate) fn cos_first<'l, const T: Tu, Stage, X: M, C: M, S: M, Time: M, Packet: M>(
    pair: VectorTensorPair<'l, T, f32, Stage, X, C, S, Time, Packet, { Way4 }>,
) -> VectorTensorPair<'l, T, f32, Fp, X, C, S, Time, Packet, { Way4 }>
where
    Stage: stage::Stage + CanTransitionTo<Fp>,
{
    pair.vector_fp_unary(FpUnaryOp::Cos, true, false)
}
