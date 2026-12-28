//! The rounding that ends a contraction.

use furiosa_opt_std::prelude::*;

use crate::tensor::mapping;

type Word<D> = Symbol<mapping::Packet<D>>;

/// The sums rounded once to BF16.
pub(crate) struct Rounded;

impl Rounded {
    /// Final FP32 sums rounded once to BF16 into `into`, `Packet` outputs a packet in `Grouped`
    /// order; `L` is the row lanes a packet held before rounding.
    pub(crate) fn tail<C: M, S: M, Time: M, P: M, L: M, Grouped: M, Packet: M, E: M, X: M>(
        sums: VectorFinalTensor<'_, { Tu::Main }, f32, X, C, S, Time, P>,
        into: DmTensorViewMut<'_, bf16, X, C, S, E>,
    ) {
        Self::rounded::<bf16, _, _, _, _, L, Grouped, Packet, _>(sums).commit_view(into);
    }

    /// Final FP32 sums rounded once to `T`, `Packet` outputs a packet in `Grouped` order, as the
    /// stream a caller commits; `L` is the row lanes a packet held before rounding.
    pub(crate) fn rounded<
        'l,
        T: MaterializableScalar,
        C: M,
        S: M,
        Time: M,
        P: M,
        L: M,
        Grouped: M,
        Packet: M,
        X: M,
    >(
        sums: VectorFinalTensor<'l, { Tu::Main }, f32, X, C, S, Time, P>,
    ) -> CommitTrimTensor<'l, { Tu::Main }, T, X, C, S, Grouped, Packet>
    where
        f32: CastEngineCast<T>,
    {
        sums.cast::<T, m![{ L } # ({ Word<T> })]>()
            .transpose::<Grouped, m![{ Packet } # ({ Word<T> })]>()
            .commit_trim::<Packet>()
    }
}
