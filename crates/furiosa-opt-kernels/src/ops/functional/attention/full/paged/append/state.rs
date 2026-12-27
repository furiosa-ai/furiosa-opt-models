use super::*;
use crate::Module;
use crate::ops::primitives::method::{Direct, Main, Sub};
use crate::ops::primitives::{Contramap, ZipWith};

pub(crate) const PRESENT: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// The attended values and the log-sum-exp of `T` query tiles, one tile per step of `T`.
pub(crate) type Carry<KvHeads, Groups, Head, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<T> }, Rows % 8, Head],
>;
pub(crate) type Running<KvHeads, Groups, T> = DmTensor<
    f32,
    Chip,
    Cluster<KvHeads>,
    Slice<KvHeads, Groups>,
    m![{ Symbol<T> }, Rows % 8, 1 # 8],
>;

/// A group's tiles of a state owner: an owner of its own, or its group's half of a pair's.
pub(crate) trait Tiles<KvHeads: AxisName, Groups: AxisName, Head: AxisName> {
    type Group: M;
    type GroupSlot: M;
    type Tile: M;
    type TileSlot: M;
    fn group(
        &self,
    ) -> DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Group>;
    fn group_mut(
        &mut self,
    ) -> DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::GroupSlot>;
    fn tile(
        &self,
        t: usize,
    ) -> DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Tile>;
    fn tile_mut(
        &mut self,
        t: usize,
    ) -> DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::TileSlot>;
}

/// Either owner of a group of its own: its tiles' attended values or their running lse.
impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, T: AxisName, E: M>
    Tiles<KvHeads, Groups, Head>
    for DmTensor<
        f32,
        Chip,
        Cluster<KvHeads>,
        Slice<KvHeads, Groups>,
        m![{ Symbol<T> }, Rows % 8, { E }],
    >
{
    type Group = m![{ Symbol<T> }, Rows % 8, { E }];
    type GroupSlot = m![{ Symbol<T> }, Rows % 8, { E }];
    type Tile = m![{ TileOf<T> }, Rows % 8, { E }];
    type TileSlot = m![{ TileSlot<T> }, Rows % 8, { E }];
    fn group(
        &self,
    ) -> DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Group> {
        self.view()
    }
    fn group_mut(
        &mut self,
    ) -> DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::GroupSlot>
    {
        self.view_mut()
    }
    fn tile(
        &self,
        t: usize,
    ) -> DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::Tile> {
        self.view().tile::<m![{ Symbol<T> }], 1, Self::Tile>(t)
    }
    fn tile_mut(
        &mut self,
        t: usize,
    ) -> DmTensorViewMut<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, Self::TileSlot>
    {
        self.view_mut()
            .tile::<m![{ Symbol<T> }], 1, Self::TileSlot>(t)
    }
}

pub(crate) struct Operand;

impl<KvHeads: AxisName, Groups: AxisName, E: M>
    Module<DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>> for Operand
{
    type Output = Scalar<KvHeads, Groups>;

    fn forward(
        &self,
        context: &mut Device,
        value: DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
    ) -> Self::Output {
        Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new().forward(context, value)
    }
}

struct Shift;

impl<KvHeads: AxisName, Groups: AxisName, E: M>
    Module<(
        DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
        &Scalar<KvHeads, Groups>,
    )> for Shift
{
    type Output = Local<KvHeads, Groups>;

    fn forward(
        &self,
        context: &mut Device,
        (value, top): (
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
            &Scalar<KvHeads, Groups>,
        ),
    ) -> Self::Output {
        ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, top| {
            x.compared([Cmp::Equal(f32::NEG_INFINITY); 4])
                .first()
                .sub(Branched::rf(PRESENT, top))
                .exp()
                .pad()
        })
        .forward(context, (value, top))
    }
}

struct Rescale<Head>(PhantomData<Head>);

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, E: M>
    Module<(
        DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
        &Scalar<KvHeads, Groups>,
    )> for Rescale<Head>
{
    type Output = Partial<KvHeads, Groups, Head>;

    fn forward(
        &self,
        context: &mut Device,
        (value, share): (
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, E>,
            &Scalar<KvHeads, Groups>,
        ),
    ) -> Self::Output {
        ZipWith::<DmTensor<f32, _, _, _, _>>::on(Main, |x, share| x.mul(share))
            .forward(context, (value, share))
    }
}

/// Folds a partial and its lse into tile `at` of the state, in place.
pub(crate) struct Merge;

impl<KvHeads: AxisName, Groups: AxisName, Head: AxisName, T: AxisName, P: M, L: M>
    Module<(
        (
            &mut Carry<KvHeads, Groups, Head, T>,
            &mut Running<KvHeads, Groups, T>,
            usize,
        ),
        (
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, P>,
            DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, L>,
        ),
    )> for Merge
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (state, new): (
            (
                &mut Carry<KvHeads, Groups, Head, T>,
                &mut Running<KvHeads, Groups, T>,
                usize,
            ),
            (
                DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, P>,
                DmTensorView<'_, f32, Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>, L>,
            ),
        ),
    ) {
        let (carry, running, at) = state;
        let (partial, lse) = new;
        let held = Module::forward(
            &Operand,
            &mut *context,
            running
                .view()
                .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(at),
        );
        let top: Scalar<KvHeads, Groups> = context
            .main
            .begin(lse.clone())
            .fetch::<m![Rows % 8], m![1 # 8]>()
            .collect::<m![Rows % 8], m![1 # 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Max, &held)
            .vector_final()
            .to_vrf(&mut context.sub);
        let old_mass = Module::forward(
            &Shift,
            &mut *context,
            (
                running
                    .view()
                    .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(at),
                &top,
            ),
        );
        let new_mass = Module::forward(&Shift, &mut *context, (lse, &top));
        let mass = Module::forward(&Operand, &mut *context, new_mass.view());
        let sum: Local<KvHeads, Groups> =
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, mass| {
                x.plain().plus(mass).max(1e-30f32)
            })
            .forward(context, (old_mass.view(), &mass));
        ZipWith::<DmTensor<f32, _, _, _, m![Rows % 8, 1 # 8]>>::eights(Main, |x, top| {
            x.plain().first().ln().add(top).pad()
        })
        .forward(
            context,
            (
                sum.view(),
                &top,
                running
                    .view_mut()
                    .tile::<m![{ Symbol<T> }], 1, TileStatisticSlot<T>>(at),
            ),
        );
        let divisor = Module::forward(&Operand, &mut *context, sum.view());
        let share =
            |context: &mut Device, mass: &Local<KvHeads, Groups>| -> Scalar<KvHeads, Groups> {
                context
                    .main
                    .begin(mass.view())
                    .fetch::<m![Rows % 8], m![1 # 8]>()
                    .collect::<m![Rows % 8], m![1 # 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_narrow_trim::<m![1 # 4]>()
                    .vector_fp_div(&divisor)
                    .vector_widen_pad::<m![1 # 8]>()
                    .vector_final()
                    .to_vrf(&mut context.sub)
            };
        let old_share = share(context, &old_mass);
        let old_value = Module::forward(
            &Rescale::<Head>(PhantomData),
            &mut *context,
            (
                carry
                    .view()
                    .tile::<m![{ Symbol<T> }], 1, TileRows<Head, T>>(at),
                &old_share,
            ),
        );
        let new_share = share(context, &new_mass);
        let new_value = Module::forward(
            &Rescale::<Head>(PhantomData),
            &mut *context,
            (partial, &new_share),
        );
        let value: VrfTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![Rows % 8, Head],
        > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
            .forward(context, new_value.view());
        ZipWith::<DmTensor<f32, _, _, _, m![Rows % 8, Head]>>::eights(Main, |x, value| {
            x.plain().plus(value)
        })
        .forward(
            context,
            (
                old_value.view(),
                &value,
                carry
                    .view_mut()
                    .tile::<m![{ Symbol<T> }], 1, TileRowSlot<Head, T>>(at),
            ),
        );
    }
}

/// Starts every tile of the group from its first block: the summed per-panel weighted values over
/// the row total. The block's lse is already the tiles' running lse.
pub(crate) struct Seed;

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    S: AxisName,
    T: AxisName,
    C: Tiles<KvHeads, Groups, Head>,
>
    Module<(
        &mut C,
        &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<S> }, Rows % 8, Head],
        >,
        &Running<KvHeads, Groups, T>,
    )> for Seed
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (carry, partials, total): (
            &mut C,
            &DmTensor<
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, { Symbol<S> }, Rows % 8, Head],
            >,
            &Running<KvHeads, Groups, T>,
        ),
    ) {
        type Panels<Head, T, S> = m![{ TileOf<T> }, { Symbol<S> }, Rows % 8, Head];
        #[unroll]
        for t in 0..T::SIZE {
            let total = Module::forward(
                &Operand,
                &mut *context,
                total
                    .view()
                    .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(t),
            );
            context.main.begin(partials.view().tile::<m![{ Symbol<T> }], 1, Panels<Head, T, S>>(t))
                .fetch::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
                .collect::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rows % 8, Head / 8, { Symbol<S> }, Head % 8 / 4],
                    m![Head % 4]>()
                .vector_intra_slice_reduce::<S, m![Rows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(&total)
                .vector_widen_concat::<m![Rows % 8, Head / 8], m![Head % 8]>()
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit_view(carry.tile_mut(t));
        }
    }
}

/// Starts tile `t` of the group from the first `S` of its `W` panels of a causal block: their
/// summed weighted values over the row total; `PANELS` is `S`'s size.
pub(crate) struct SeedPrefix<S, const PANELS: usize>(pub(crate) PhantomData<S>);

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    S: AxisName,
    W: AxisName,
    T: AxisName,
    C: Tiles<KvHeads, Groups, Head>,
    const PANELS: usize,
>
    Module<(
        &mut C,
        &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<W> }, Rows % 8, Head],
        >,
        &Running<KvHeads, Groups, T>,
        usize,
    )> for SeedPrefix<S, PANELS>
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        (carry, partials, total, t): (
            &mut C,
            &DmTensor<
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, { Symbol<W> }, Rows % 8, Head],
            >,
            &Running<KvHeads, Groups, T>,
            usize,
        ),
    ) {
        let total = Module::forward(
            &Operand,
            &mut *context,
            total
                .view()
                .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(t),
        );
        // SAFETY: the first S panels keep their positions in the tile's W-panel footprint.
        let panels = unsafe {
            partials.view()
            .tile::<m![{ Symbol<T> }], 1, m![{ TileOf<T> }, { Symbol<W> }, Rows % 8, Head]>(t)
            .tile::<m![{ Symbol<W> }], PANELS,
                m![{ TileOf<T> }, { Symbol<W> } = { PANELS } # ({ Symbol<W> }), Rows % 8, Head]>(0)
            .reshape::<Chip, Cluster<KvHeads>, Slice<KvHeads, Groups>,
                m![{ TileOf<T> }, { Symbol<S> } # ({ Symbol<W> }), Rows % 8, Head]>()
        };
        context
            .main
            .begin(panels)
            .fetch::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
            .collect::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<
                m![Rows % 8, Head / 8, { Symbol<S> }, Head % 8 / 4],
                m![Head % 4],
            >()
            .vector_intra_slice_reduce::<S, m![Rows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>(
                IntraSliceReduceOpF32::Add,
            )
            .vector_fp_div(&total)
            .vector_widen_concat::<m![Rows % 8, Head / 8], m![Head % 8]>()
            .vector_final()
            .commit_trim::<m![Head % 8]>()
            .commit_view(carry.tile_mut(t));
    }
}

/// Folds a block shifted by the running lse into every tile: as the old mass is 1 in that shift,
/// the state becomes `(carry + Σ partials) / (1 + total)` and the lse grows by `log(1 + total)`.
pub(crate) struct Absorb;

impl<
    KvHeads: AxisName,
    Groups: AxisName,
    Head: AxisName,
    S: AxisName,
    T: AxisName,
    C: Tiles<KvHeads, Groups, Head>,
    R: Tiles<KvHeads, Groups, Head>,
>
    Module<(
        (&mut C, &mut R),
        &DmTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, { Symbol<S> }, Rows % 8, Head],
        >,
        &Running<KvHeads, Groups, T>,
    )> for Absorb
{
    type Output = ();

    fn forward(
        &self,
        context: &mut Device,
        ((carry, running), partials, total): (
            (&mut C, &mut R),
            &DmTensor<
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![{ Symbol<T> }, { Symbol<S> }, Rows % 8, Head],
            >,
            &Running<KvHeads, Groups, T>,
        ),
    ) {
        type Panels<Head, T, S> = m![{ TileOf<T> }, { Symbol<S> }, Rows % 8, Head];
        let held: VrfTensor<
            f32,
            Chip,
            Cluster<KvHeads>,
            Slice<KvHeads, Groups>,
            m![{ Symbol<T> }, Rows % 8, 1 # 8],
        > = Contramap::<VrfTensor<_, _, _, _, _>, Direct<Sub>>::new()
            .forward(context, running.group());
        let mass: Running<KvHeads, Groups, T> =
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, ()| x.plain().plus(1.0f32))
                .forward(context, (total.view(), ()));
        ZipWith::<DmTensor<f32, _, _, _, m![{ Symbol<T> }, Rows % 8, 1 # 8]>>::eights(
            Main,
            |x, held| x.plain().first().ln().add(held).pad(),
        )
        .forward(context, (mass.view(), &held, running.group_mut()));
        let kept: Running<KvHeads, Groups, T> =
            ZipWith::<DmTensor<f32, _, _, _, _>>::eights(Main, |x, ()| {
                x.plain().first().ln().neg_exp().pad()
            })
            .forward(context, (mass.view(), ()));
        #[unroll]
        for t in 0..T::SIZE {
            let kept = Module::forward(
                &Operand,
                &mut *context,
                kept.view()
                    .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(t),
            );
            let old: VrfTensor<
                f32,
                Chip,
                Cluster<KvHeads>,
                Slice<KvHeads, Groups>,
                m![Rows % 8, Head],
            > = context
                .main
                .begin(carry.tile(t))
                .fetch::<m![Rows % 8, Head / 8], m![Head % 8]>()
                .collect::<m![Rows % 8, Head / 8], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rows % 8, Head / 4], m![Head % 4]>()
                .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &kept)
                .vector_widen_concat::<m![Rows % 8, Head / 8], m![Head % 8]>()
                .vector_final()
                .to_vrf(&mut context.sub);
            let divisor = Module::forward(
                &Operand,
                &mut *context,
                mass.view()
                    .tile::<m![{ Symbol<T> }], 1, TileStatistic<T>>(t),
            );
            context.main.begin(partials.view().tile::<m![{ Symbol<T> }], 1, Panels<Head, T, S>>(t))
                .fetch::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
                .collect::<m![Rows % 8, Head / 8, { Symbol<S> }], m![Head % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_narrow_split::<m![Rows % 8, Head / 8, { Symbol<S> }, Head % 8 / 4],
                    m![Head % 4]>()
                .vector_intra_slice_reduce::<S, m![Rows % 8, Head / 8, Head % 8 / 4], m![Head % 4]>(
                    IntraSliceReduceOpF32::Add,
                )
                .vector_fp_div(&divisor)
                .vector_widen_concat::<m![Rows % 8, Head / 8], m![Head % 8]>()
                .vector_clip(ClipBinaryOpF32::Add, &old)
                .vector_final()
                .commit_trim::<m![Head % 8]>()
                .commit_view(carry.tile_mut(t));
        }
    }
}
