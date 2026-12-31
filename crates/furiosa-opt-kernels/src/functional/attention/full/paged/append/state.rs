use super::*;
use crate::primitives::order::{Lanes as _, Packets};
use crate::primitives::reduce::Down;
use crate::primitives::tag::{self, Guard};
use crate::primitives::{Map, Reduce, Transport, ZipWith, contramap, map, reduce, zip_with};
use crate::tensor::view;

pub(crate) const PRESENT: Guard = Guard::clear(0);

/// The attended values and the log-sum-exp of `T` query tiles, one tile per step of `T`.
pub(crate) type Carry<KvHeads, Groups, Head, T> =
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![{ Symbol<T> }, Row % 8, Head]>;
pub(crate) type Running<KvHeads, Groups, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<T> }, Row % 8, 1 # 8],
>;

/// The weighted values of `S` panels of a tile, summed in every lane.
type PanelSum<KvHeads, Groups, Head, S> = Reduce<
    { ReduceOp::Sum },
    DmTensor<f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, m![Row % 8, Head]>,
    Down<
        S,
        Packets<m![Row % 8, Head / 8, { Symbol<S> }], m![Head % 8]>,
        m![Row % 8, Head / 8],
        m![Head % 8],
    >,
>;

impl<KvHeads: AxisName, Groups: AxisName> Queried<KvHeads, Groups> {
    #[inline(always)]
    pub(crate) fn operand<E: M>(
        context: &mut Device,
        value: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
    ) -> Scalar<KvHeads, Groups> {
        contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(context, value)
    }

    #[inline(always)]
    fn shift<E: M>(
        context: &mut Device,
        value: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
        top: &Scalar<KvHeads, Groups>,
    ) -> Local<KvHeads, Groups> {
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, top| {
                x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                    .first()
                    .sub(tag::reg(PRESENT, top))
                    .exp()
                    .pad()
            }),
            (value, top),
        )
    }
}

impl<Head: AxisName, KvHeads: AxisName, Groups: AxisName> Scoring<KvHeads, Groups, Head> {
    #[inline(always)]
    fn rescale<E: M>(
        context: &mut Device,
        value: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
        share: &Scalar<KvHeads, Groups>,
    ) -> Partial<KvHeads, Groups, Head> {
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::on(|x, share| x.mul(share)),
            (value, share),
        )
    }
}

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName> Scoring<KvHeads, Groups, Head> {
    /// Folds a partial and its lse into tile `at` of the state, in place.
    #[inline(always)]
    pub(crate) fn fold<T: AxisName, P: M, L: M>(
        context: &mut Device,
        state: (
            &mut Carry<KvHeads, Groups, Head, T>,
            &mut Running<KvHeads, Groups, T>,
            usize,
        ),
        new: (
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, P>,
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, L>,
        ),
    ) {
        let (carry, running, at) = state;
        let (partial, lse) = new;
        let held = Queried::operand(
            context,
            view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(running.view(), at),
        );
        let top: Scalar<KvHeads, Groups> = map(
            context,
            Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8], m![1 # 8]>>::on(|x| {
                x.max(&held)
            }),
            lse.clone(),
        );
        let old_mass = Queried::shift(
            context,
            view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(running.view(), at),
            &top,
        );
        let new_mass = Queried::shift(context, lse, &top);
        let mass = Queried::operand(context, new_mass.view());
        let sum: Local<KvHeads, Groups> = zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, mass| {
                x.plain().plus(mass).max(1e-30f32)
            }),
            (old_mass.view(), &mass),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, 1 # 8]>>::eights(|x, top| {
                x.plain().first().ln().add(top).pad()
            }),
            (
                sum.view(),
                &top,
                view::tile::<m![{ Symbol<T> }], 1, TileStatisticSlot<T>, _>(running.view_mut(), at),
            ),
        );
        let divisor = Queried::operand(context, sum.view());
        let share =
            |context: &mut Device, mass: &Local<KvHeads, Groups>| -> Scalar<KvHeads, Groups> {
                map(
                    context,
                    Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8], m![1 # 8]>>::on(|x| {
                        x.first().div(&divisor).pad()
                    }),
                    mass.view(),
                )
            };
        let old_share = share(context, &old_mass);
        let old_value = Scoring::<_, _, Head>::rescale(
            context,
            view::tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>, _>(carry.view(), at),
            &old_share,
        );
        let new_share = share(context, &new_mass);
        let new_value = Scoring::<_, _, Head>::rescale(context, partial, &new_share);
        let value: VrfTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Row % 8, Head],
        > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            new_value.view(),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![Row % 8, Head]>>::eights(|x, value| {
                x.plain().plus(value)
            }),
            (
                old_value.view(),
                &value,
                view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<Head, T>, _>(carry.view_mut(), at),
            ),
        );
    }

    /// Starts every tile of the group from its first block: the summed per-panel weighted values over
    /// the row total. The block's lse is already the tiles' running lse.
    #[inline(always)]
    pub(crate) fn seed<S: AxisName, T: AxisName>(
        context: &mut Device,
        carry: &mut Carry<KvHeads, Groups, Head, T>,
        partials: &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<S> }, Row % 8, Head],
        >,
        total: &Running<KvHeads, Groups, T>,
    ) {
        type Panels<Head, T, S> = m![{ TileOf<T> }, { Symbol<S> }, Row % 8, Head];
        #[unroll]
        for t in 0..T::SIZE {
            let total = Queried::operand(
                context,
                view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(total.view(), t),
            );
            reduce(
                context,
                PanelSum::<KvHeads, Groups, Head, S>::on(
                    |x| x.fours(),
                    |sum| sum.div(&total).eights(),
                ),
                (
                    view::tile::<m![{ Symbol<T> }], 1, Panels<Head, T, S>, _>(partials.view(), t),
                    view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<Head, T>, _>(
                        carry.view_mut(),
                        t,
                    ),
                ),
            );
        }
    }

    /// Starts tile `t` of the group from the first `S` of its `W` panels of a causal block: their
    /// summed weighted values over the row total; `PANELS` is `S`'s size.
    #[inline(always)]
    pub(crate) fn seed_lead<S: AxisName, const PANELS: usize, W: AxisName, T: AxisName>(
        context: &mut Device,
        carry: &mut Carry<KvHeads, Groups, Head, T>,
        partials: &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<W> }, Row % 8, Head],
        >,
        total: &Running<KvHeads, Groups, T>,
        t: usize,
    ) {
        let total = Queried::operand(
            context,
            view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(total.view(), t),
        );
        let panels = view::relabel::<
            DmTensorView<
                _,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ TileOf<T> }, { Symbol<S> } # ({ Symbol<W> }), Row % 8, Head],
            >,
            _,
        >(view::tile::<
            m![{ Symbol<W> }],
            PANELS,
            m![{ TileOf<T> }, { Symbol<W> } = { PANELS } # ({ Symbol<W> }), Row % 8, Head],
            _,
        >(
            view::tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, { Symbol<W> }, Row % 8, Head], _>(
                partials.view(),
                t,
            ),
            0,
        ));
        reduce(
            context,
            PanelSum::<KvHeads, Groups, Head, S>::on(|x| x.fours(), |sum| sum.div(&total).eights()),
            (
                panels,
                view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<Head, T>, _>(carry.view_mut(), t),
            ),
        );
    }

    /// Folds a block shifted by the running lse into every tile: as the old mass is 1 in that shift,
    /// the state becomes `(carry + Σ partials) / (1 + total)` and the lse grows by `log(1 + total)`.
    #[inline(always)]
    pub(crate) fn absorb<S: AxisName, T: AxisName>(
        context: &mut Device,
        (carry, running): (
            &mut Carry<KvHeads, Groups, Head, T>,
            &mut Running<KvHeads, Groups, T>,
        ),
        partials: &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<S> }, Row % 8, Head],
        >,
        total: &Running<KvHeads, Groups, T>,
    ) {
        type Panels<Head, T, S> = m![{ TileOf<T> }, { Symbol<S> }, Row % 8, Head];
        let held: VrfTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, Row % 8, 1 # 8],
        > = contramap::<VrfTensor<_, _, _, _, _>, { Transport::Direct(Tu::Sub) }, (), _>(
            context,
            running.view(),
        );
        let mass: Running<KvHeads, Groups, T> = zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, ()| x.plain().plus(1.0f32)),
            (total.view(), ()),
        );
        zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<T> }, Row % 8, 1 # 8]>>::eights(
                |x, held| x.plain().first().ln().add(held).pad(),
            ),
            (mass.view(), &held, running.view_mut()),
        );
        let kept: Running<KvHeads, Groups, T> = zip_with(
            context,
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(|x, ()| {
                x.plain().first().ln().neg_exp().pad()
            }),
            (mass.view(), ()),
        );
        #[unroll]
        for t in 0..T::SIZE {
            let kept = Queried::operand(
                context,
                view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(kept.view(), t),
            );
            let old: VrfTensor<
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![Row % 8, Head],
            > = map(
                context,
                Map::<VrfTensor<f32, _, _, _, _>, Packets<m![Row % 8, Head / 8], m![Head % 8]>>::fours(
                    |x| x.mul(&kept),
                ),
                view::tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>, _>(carry
                    .view(), t),
            );
            let divisor = Queried::operand(
                context,
                view::tile::<m![{ Symbol<T> }], 1, TileStatistic<T>, _>(mass.view(), t),
            );
            reduce(
                context,
                PanelSum::<KvHeads, Groups, Head, S>::on(
                    |x| x.fours(),
                    |sum| sum.div(&divisor).eights().plus(&old),
                ),
                (
                    view::tile::<m![{ Symbol<T> }], 1, Panels<Head, T, S>, _>(partials.view(), t),
                    view::tile::<m![{ Symbol<T> }], 1, TileRowSlot<Head, T>, _>(
                        carry.view_mut(),
                        t,
                    ),
                ),
            );
        }
    }
}
