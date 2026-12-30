//! Names for the engine's streams at the widths and orders that stage functions take.

use furiosa_opt_std::prelude::stage::VeOrder::{self, IntraFirst};
use furiosa_opt_std::prelude::stage::Way::{self, Way4, Way8};
use furiosa_opt_std::prelude::stage::{CanTransitionTo, Fp, Standalone};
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

/// The cosine of the first stream of `pair`, with the second as it is.
pub(crate) fn cos_first<'l, const T: Tu, Stage, X: M, C: M, S: M, Time: M, Packet: M>(
    pair: VectorTensorPair<'l, T, f32, Stage, X, C, S, Time, Packet, { Way4 }>,
) -> VectorTensorPair<'l, T, f32, Fp, X, C, S, Time, Packet, { Way4 }>
where
    Stage: stage::Stage + CanTransitionTo<Fp>,
{
    pair.vector_fp_unary(FpUnaryOp::Cos, true, false)
}
