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

/// Eight lanes of FP32 before every stage of the engine: a stage function tags them itself.
pub(crate) type Fetched<'l, const T: Tu, X, C, S, Time, Packet> =
    VectorInitTensor<'l, T, f32, X, C, S, Time, Packet>;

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

/// [`Eight`] in an order of the reductions that `ORDER` says.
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

/// Eight lanes in the middle of a stage function whose FP32 arithmetic takes them four at a time.
///
/// `|x| x.abs().fp(|x| x.div(LARGEST)).max(FLOOR)`
pub(crate) trait Lanes<
    'l,
    const T: Tu,
    D: VeScalar,
    X: M,
    C: M,
    S: M,
    Time: M,
    Packet: M,
    Stashed: StashState,
    Context: VeTensorContext,
    const ORDER: VeOrder,
>: Sized
{
    /// `f` of each packet's halves, one after the other, joined again.
    fn fp<F, Stage, After>(
        self,
        f: F,
    ) -> Stream<'l, T, Widen, X, C, S, Time, Packet, D, After, Context, ORDER, { Way8 }>
    where
        F: FnOnce(
            Stream<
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
            >,
        ) -> Stream<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Time }, { Packet } / 4],
            m![{ Packet } % 4],
            D,
            After,
            Context,
            ORDER,
        >,
        Stage: stage::Stage + CanTransitionTo<Widen>,
        After: StashState;
}

impl<'l, const T: Tu, From, D, X, C, S, Time, Packet, Stashed, Context, const ORDER: VeOrder>
    Lanes<'l, T, D, X, C, S, Time, Packet, Stashed, Context, ORDER>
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
    #[inline(always)]
    fn fp<F, Stage, After>(
        self,
        f: F,
    ) -> Stream<'l, T, Widen, X, C, S, Time, Packet, D, After, Context, ORDER, { Way8 }>
    where
        F: FnOnce(
            Stream<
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
            >,
        ) -> Stream<
            'l,
            T,
            Stage,
            X,
            C,
            S,
            m![{ Time }, { Packet } / 4],
            m![{ Packet } % 4],
            D,
            After,
            Context,
            ORDER,
        >,
        Stage: stage::Stage + CanTransitionTo<Widen>,
        After: StashState,
    {
        f(self.vector_narrow_split()).vector_widen_concat()
    }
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
