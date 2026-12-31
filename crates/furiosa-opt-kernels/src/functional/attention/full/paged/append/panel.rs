use furiosa_opt_std::prelude;

use super::*;
use crate::primitives::contract::Nest;
use crate::primitives::order::{Packets, Turned};
use crate::primitives::reduce::Along;
use crate::primitives::{
    Contract, Map, Reduce, Transport, ZipWith, contract, map, reduce, zip_with,
};

const ADMITTED: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    /// Softmax over one row of `K` F32 scores: the probabilities and the row's log-sum-exp.
    #[inline(always)]
    pub(crate) fn softmax<K: AxisName>(
        context: &mut Device,
        scores: DmTensorView<
            '_,
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, { Symbol<K> }],
        >,
    ) -> (
        DmTensor<bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, { Symbol<K> }]>,
        Local<KvHeads, Groups>,
    ) {
        let mut probabilities = DmTensor::new();
        let mut lse = Local::<KvHeads, Groups>::new();
        let maximum = Queried::maximum::<K, _>(context, scores.clone());
        let exponent: DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, { Symbol<K> }],
        > = zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, maximum| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .narrow()
                    .sub(Branched::rf(state::PRESENT, maximum))
                    .exp()
                    .widen()
            }),
            (scores.clone(), &maximum),
        );
        let total: Local<KvHeads, Groups> = reduce(
            context,
            Reduce::<
                { ReduceOp::Sum },
                Local<KvHeads, Groups>,
                Along<
                    K,
                    Packets<m![Row % 8, { Symbol<K> } / 8], m![{ Symbol<K> } % 8]>,
                    m![Row % 8],
                >,
            >::on(|x| x.narrow(), |s| s.pad().max(1e-30f32)),
            exponent.view(),
        );
        Queried::log_sum_exp(context, (total.view(), &maximum), lse.view_mut());
        let divisor = Queried::operand(context, total.view());
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, { Symbol<K> }]>>::on(|x, divisor| {
                x.div(divisor)
            }),
            (exponent.view(), &divisor, probabilities.view_mut()),
        );
        (probabilities, lse)
    }

    /// Tile `t` of a group's `K`-key F32 score rows with every key its mask marks nonzero set to −∞.
    #[inline(always)]
    pub(crate) fn mask<K: AxisName, T: AxisName>(
        context: &mut Device,
        input: (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            DmTensorView<
                '_,
                i8,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
        ),
        output: &mut DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
        >,
        t: usize,
    ) {
        let (scores, mask) = input;
        let visible: VrfTensor<
            i4,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, { Symbol<K> }],
        > = map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            mask.tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<K> }]>(t),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, { Symbol<K> }]>>::eights(|x, visible| {
                x.tagged(visible)
                    .and(Branched::imm(state::PRESENT, 0.0f32))
                    .plus(Branched::imm(state::PRESENT, f32::NEG_INFINITY))
            }),
            (
                scores.tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<K> }]>(t),
                &visible,
                output
                    .view_mut()
                    .tile::<m![{ Symbol<T> }], 1, m![{ TileSlot<T> }, Row % 8, { Symbol<K> }]>(t),
            ),
        );
    }

    /// The maximum of each row of `K` F32 scores.
    #[inline(always)]
    pub(crate) fn maximum<K: AxisName, Q: M>(
        context: &mut Device,
        scores: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
    ) -> Scalar<KvHeads, Groups> {
        reduce(
            context,
            Reduce::<
                { ReduceOp::Max },
                Scalar<KvHeads, Groups>,
                Along<
                    K,
                    Packets<m![Row % 8, { Symbol<K> } / 8], m![{ Symbol<K> } % 8]>,
                    m![Row % 8],
                >,
            >::on(|x| x.narrow(), |m| m.pad()),
            scores,
        )
    }

    /// The total of each row of `K` exponents into tile `t` of `total`.
    #[inline(always)]
    fn add_total<K: AxisName, T: AxisName, Q: M>(
        context: &mut Device,
        exponent: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
        total: &mut state::Running<KvHeads, Groups, T>,
        t: usize,
    ) {
        reduce(
            context,
            Reduce::<
                { ReduceOp::Sum },
                Local<KvHeads, Groups>,
                Along<
                    K,
                    Packets<
                        m![Row % 8, { Symbol<K> } / 8],
                        m![{ Symbol<K> } % 8],
                        m![{ Symbol<K> } % 8],
                        m![Row % 8, { Symbol<K> } / 16],
                        m![{ Symbol<K> } % 16],
                    >,
                    m![Row % 8],
                >,
            >::on(|x| x.narrow(), |s| s.pad().max(1e-30f32)),
            (
                exponent,
                total
                    .view_mut()
                    .tile::<m![{ Symbol<T> }], 1, TileStatisticSlot<T>>(t),
            ),
        );
    }

    /// Unnormalized causal softmax of tile `t` over its first `K` (`KEYS`) unmasked F32 scores:
    /// `exp(score − max)` into `exponent`, the total into `total`, the lse into `lse`, later keys
    /// unwritten.
    #[inline(always)]
    pub(crate) fn causal_softmax<K: AxisName, const KEYS: usize, W: AxisName, T: AxisName, L: M>(
        context: &mut Device,
        (scores, mask): (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
            >,
            DmTensorView<
                '_,
                i8,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
            >,
        ),
        (exponent, total, lse): (
            &mut DmTensor<
                bf16,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
            >,
            &mut state::Running<KvHeads, Groups, T>,
            DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, L>,
        ),
        t: usize,
    ) {
        let visible: VrfTensor<
            i4,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, { Symbol<K> }],
        > = map(
            context,
            Map::<VrfTensor<i4, _, _, _, _>>::tags([
                Cmp::Equal(0i32),
                Cmp::False,
                Cmp::False,
                Cmp::False,
            ]),
            Queried::prefix::<K, KEYS, _, _, _>(mask, t),
        );
        // Both passes mask the scores as they read them: a masked key's zero less infinity is −∞.
        let top: Scalar<KvHeads, Groups> = reduce(
            context,
            Reduce::<
                { ReduceOp::Max },
                Scalar<KvHeads, Groups>,
                Along<
                    K,
                    Packets<m![Row % 8, { Symbol<K> } / 8], m![{ Symbol<K> } % 8]>,
                    m![Row % 8],
                >,
            >::untagged(
                |x| {
                    x.tagged(&visible)
                        .and(Branched::imm(state::PRESENT, 0.0f32))
                        .narrow()
                        .add(Branched::imm(state::PRESENT, f32::NEG_INFINITY))
                },
                |m| m.pad(),
            ),
            Queried::prefix::<K, KEYS, _, _, _>(scores.clone(), t),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, { Symbol<K> }]>>::eights(
                |x, (visible, top)| {
                    x.tagged(visible)
                        .and(Branched::imm(state::PRESENT, 0.0f32))
                        .narrow()
                        .sub(Branched::imm(state::PRESENT, f32::INFINITY).rf(ADMITTED, top))
                        .exp()
                        .widen()
                },
            ),
            (
                Queried::prefix::<K, KEYS, _, _, _>(scores, t),
                (&visible, &top),
                // SAFETY: the first `K` keys of the row, within its `W`-key footprint.
                unsafe {
                    exponent
                        .view_mut()
                        .tile::<m![{ Symbol<T> }], 1, m![{ TileSlot<T> }, Row % 8, { Symbol<W> }]>(t)
                        .tile::<m![{ Symbol<W> }], KEYS, m![{ TileSlot<T> }, Row % 8, { Symbol<W> } = { KEYS } #{!} ({ Symbol<W> })]>(0).reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ TileSlot<T> }, Row % 8, { Symbol<K> } #{!} ({ Symbol<W> })]>()
                },
            ),
        );
        Queried::add_total::<K, _, _>(
            context,
            Queried::prefix::<K, KEYS, _, _, _>(exponent.view(), t),
            &mut *total,
            t,
        );
        Queried::log_sum_exp(
            context,
            (
                total
                    .view()
                    .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(t),
                &top,
            ),
            lse,
        );
    }

    /// The first `K` keys of tile `t`'s row of a `W`-key owner.
    #[inline(always)]
    fn prefix<'a, K: AxisName, const KEYS: usize, D: prelude::Scalar, T: AxisName, W: AxisName>(
        row: DmTensorView<
            'a,
            D,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, Row % 8, { Symbol<W> }],
        >,
        t: usize,
    ) -> DmTensorView<
        'a,
        D,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![{ TileOf<T> }, Row % 8, { Symbol<K> } # ({ Symbol<W> })],
    > {
        type Cells<T, W> = m![{ TileOf<T> }, Row % 8, { Symbol<W> }];
        // SAFETY: the first K keys of the row keep their positions in its W-key footprint.
        unsafe {
            row.tile::<m![{ Symbol<T> }], 1, Cells<T, W>>(t)
            .tile::<m![{ Symbol<W> }], KEYS,
                m![{ TileOf<T> }, Row % 8, { Symbol<W> } = { KEYS } # ({ Symbol<W> })]>(0).reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>,
                m![{ TileOf<T> }, Row % 8, { Symbol<K> } # ({ Symbol<W> })]>()
        }
    }

    /// Unnormalized softmax of tile `t`'s F32 scores against `top`, the row maximum or the running lse:
    /// `exp(score − top)` into `exponent` and the row's total, which divides the weighted values
    /// instead of the row.
    #[inline(always)]
    pub(crate) fn exponentiate<K: AxisName, T: AxisName>(
        context: &mut Device,
        input: (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            &Scalar<KvHeads, Groups>,
        ),
        output: (
            &mut DmTensor<
                bf16,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            &mut state::Running<KvHeads, Groups, T>,
        ),
        t: usize,
    ) {
        let (exponent, total) = output;
        let slot = exponent
            .view_mut()
            .tile::<m![{ Symbol<T> }], 1, m![{ TileSlot<T> }, Row % 8, { Symbol<K> }]>(t);
        Queried::exponents(context, input, slot, t);
        Queried::add_total::<K, _, _>(
            context,
            exponent
                .view()
                .tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, Row % 8, { Symbol<K> }]>(t),
            total,
            t,
        );
    }

    /// Tile `t`'s `exp(score − top)` of a group's `K`-key F32 score rows into `exponent`, the tile's
    /// row slot of a BF16 owner.
    #[inline(always)]
    pub(crate) fn exponents<K: AxisName, T: AxisName, O: M>(
        context: &mut Device,
        (scores, top): (
            DmTensorView<
                '_,
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, Row % 8, { Symbol<K> }],
            >,
            &Scalar<KvHeads, Groups>,
        ),
        exponent: DmTensorViewMut<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, O>,
        t: usize,
    ) {
        type Cells<T, K> = m![{ TileOf<T> }, Row % 8, { Symbol<K> }];
        zip_with(
            context,
            ZipWith::<DmTensor<bf16, _, _, _, m![Row % 8, { Symbol<K> }]>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .narrow()
                    .sub(Branched::rf(state::PRESENT, top))
                    .exp()
                    .widen()
            }),
            (
                scores.tile::<m![{ Symbol<T> }], 1, Cells<T, K>>(t),
                top,
                exponent,
            ),
        );
    }

    /// Each row's lse, `log total + top`, into `lse`.
    #[inline(always)]
    pub(crate) fn log_sum_exp<Q: M, L: M>(
        context: &mut Device,
        (total, top): (
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Q>,
            &Scalar<KvHeads, Groups>,
        ),
        lse: DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, L>,
    ) {
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, 1 # 8]>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (total, top, lse),
        );
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// One 128-key panel's probabilities times its values.
    #[inline(always)]
    pub(crate) fn weight<P: M>(
        context: &mut Device,
        probabilities: DmTensorView<'_, bf16, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, P>,
        value: &fresh::Values<KvHeads, Groups, Head>,
    ) -> Partial<KvHeads, Groups, Head> {
        let mut output = Partial::<KvHeads, Groups, Head>::new();
        contract(
            context,
            Contract::<
                Partial<KvHeads, Groups, Head>,
                { Transport::Direct(Tu::Main) },
                Nest<
                    Packets<
                        m![Row % 2, Head / 32, Cache / 8, Row % 8 / 4],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 4 / 2, Cache % 8],
                        m![Row % 2, Head / 32, Cache / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<
                        m![Row % 2, Head / 32, Cache / 8, Head % 32 / 8],
                        m![Row % 8 / 2, Cache % 8],
                    >,
                    Packets<m![Row % 2, Head / 32, Head % 32 / 8], m![Row % 8 / 2]>,
                    Packets<
                        m![Row % 2, Head / 32, Head % 32 / 8, Head % 8],
                        m![Row % 8 / 2 # 8],
                        Turned<m![Row % 2, Head / 2, Row % 8 / 2], m![Head % 2]>,
                    >,
                >,
            >::then(LaneMode::Sequential, |x| x.plain()),
            (probabilities, value, output.view_mut()),
        );
        output
    }
}
