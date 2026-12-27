//! The rounding that ends a contraction.

use furiosa_opt_std::prelude::*;

use crate::tensor::mapping;

type Word<D> = Symbol<mapping::Packet<D>>;

/// The sums rounded once to BF16.
pub(crate) struct Rounded;

impl Rounded {
    /// Reduced sums rounded once to BF16 into `into`, `Packet` outputs a packet in `Grouped` order.
    pub(crate) fn finish<
        C: M,
        Reduced: M,
        Rows: M,
        Time: M,
        Lane: M,
        Grouped: M,
        Packet: M,
        E: M,
        X: M,
        const O: stage::VeOrder,
    >(
        reduced: VectorInterSliceReduceTensor<
            '_,
            { Tu::Main },
            f32,
            X,
            C,
            Reduced,
            m![{ Rows }, { Time }],
            m![{ Lane } # 8],
            O,
        >,
        into: DmTensorViewMut<'_, bf16, X, C, Reduced, E>,
    ) {
        Self::tail::<_, _, _, _, Lane, Grouped, Packet, _, _>(reduced.vector_final(), into);
    }

    /// A contraction's sums added over the slices of each `Reduced`, and rounded once to BF16 into
    /// `into`, `Packet` outputs a packet in `Grouped` order.
    pub(crate) fn join<
        C: M,
        S: M,
        Reduced: M,
        Time: M,
        Lane: M,
        Grouped: M,
        Packet: M,
        E: M,
        X: M,
    >(
        sums: ContractTensor<'_, { Tu::Main }, f32, X, C, S, Time, m![{ Lane } # 8]>,
        into: DmTensorViewMut<'_, bf16, X, C, Reduced, E>,
    ) {
        let reduced = sums
            .vector_init()
            .vector_inter_slice_reduce::<Reduced, Time>(InterSliceReduceOpF32::Add);
        Self::tail::<_, _, _, _, Lane, Grouped, Packet, _, _>(reduced.vector_final(), into);
    }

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
