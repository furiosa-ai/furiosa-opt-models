//! Block-width offset leaves (`BlockCount`, `Slots`, `Owners`) for routed MoE dispatch.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::{Flat, add::Term};

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `ceil(count / B)` per expert for power-of-two block width `B`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct BlockCount<const B: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<const B: usize, Dst, Exec> BlockCount<B, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(
                B > 0 && B.is_power_of_two(),
                "BlockCount requires power-of-two B"
            )
        };
        Self(PhantomData)
    }
}

/// Expands exclusive block bases and raw counts into `(block -> expert, live rows / block)`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Owners<const B: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<const B: usize, Dst, Exec> Owners<B, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(
                B > 0 && B.is_power_of_two(),
                "Owners requires power-of-two B"
            )
        };
        Self(PhantomData)
    }
}

/// Maps each live choice `(id, rank)` to its unique block slot `B * base[id] + rank`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Slots<const B: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<const B: usize, Dst, Exec> Slots<B, Dst, Exec> {
    pub const fn new() -> Self {
        const { assert!(B > 0, "Slots requires positive B") };
        Self(PhantomData)
    }
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

fn ceil_div_b<const B: usize, X: M, C: M, S: M, Elem: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    counts: DmTensorView<'_, i32, X, C, S, Elem>,
) -> Dm<i32, X, C, S, Elem> {
    const {
        assert!(B > 0 && B.is_power_of_two() && Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8));
    }
    type FlatE<Elem> = m![{ Symbol<Flat<Elem>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { counts.reshape::<X, C, S, FlatE<Elem>>() };
    let clamped: Dm<i32, X, C, S, FlatE<Elem>> = main
        .begin(flat)
        .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
        .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_final()
        .commit_trim::<m![{ FlatE<Elem> } % 8]>()
        .commit();
    let out: Dm<i32, X, C, S, FlatE<Elem>> = main
        .begin(clamped.view())
        .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
        .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::AddFxp, (B - 1) as i32)
        .vector_fxp(
            FxpBinaryOp::LogicRightShift,
            const { B.trailing_zeros() as i32 },
        )
        .vector_final()
        .commit_trim::<m![{ FlatE<Elem> } % 8]>()
        .commit();
    // SAFETY: inverse of flattening above.
    unsafe { out.reshape() }
}

fn const_cell<E: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    seed: DmTensorView<'_, i32, X, C, S, m![E]>,
    val: i32,
) -> Dm<i32, X, C, S, m![1 # 8]> {
    main.begin(seed.tile::<m![E], 1, m![E = 1 # E]>(0))
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, val)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn fxp_zip<X: M, C: M, S: M, T: M, P: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
    op: FxpBinaryOp,
) -> Dm<i32, X, C, S, E> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ T }, Term], P>()
        .collect::<m![{ T }, Term], P>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, T>()
        .vector_fxp_zip(op)
        .vector_final()
        .commit_trim::<P>()
        .commit()
}

fn logic_zip<X: M, C: M, S: M, T: M, P: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, E>,
    b: DmTensorView<'_, i32, X, C, S, E>,
    op: LogicBinaryOpI32,
) -> Dm<i32, X, C, S, E> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ T }, Term], P>()
        .collect::<m![{ T }, Term], P>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, T>()
        .vector_logic_zip(op)
        .vector_final()
        .commit_trim::<P>()
        .commit()
}

fn pack_pair<A: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    even: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
    odd: DmTensorView<'_, i32, X, C, S, m![1 # 8]>,
    dst: DmTensorViewMut<'_, i32, X, C, S, m![A = 2 #{!} A]>,
) {
    main.begin_interleaved::<Term, _, _, _, _, _>(even, odd)
        .fetch::<m![Term], m![1 # 8]>()
        .collect::<m![Term], m![1 # 8]>()
        .transpose::<m![1], m![Term # 8]>()
        .commit_trim::<m![Term]>()
        .commit_view(dst);
}

fn reduce_sum_e<E: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![E]>,
) -> Dm<i32, X, C, S, m![1 # 8]> {
    main.begin(src)
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![E / 4], m![E % 4]>()
        .vector_intra_slice_reduce::<E, m![1], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn tag_gt_e<E: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![E]>,
    block: i32,
    guard: TagGuard,
) -> Dm<i32, X, C, S, m![E]> {
    main.begin(src)
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(block); 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(guard, -1i32))
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit()
}

fn owner_live_for<const B: usize, E: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    bases: DmTensorView<'_, i32, X, C, S, m![E]>,
    ends: DmTensorView<'_, i32, X, C, S, m![E]>,
    counts: DmTensorView<'_, i32, X, C, S, m![E]>,
    exp_ids: DmTensorView<'_, i32, X, C, S, m![E]>,
    block: i32,
) -> (Dm<i32, X, C, S, m![1 # 8]>, Dm<i32, X, C, S, m![1 # 8]>) {
    let lo_ok = tag_gt_e(main, bases.clone(), block, BIT0_ZERO);
    let hi_ok = tag_gt_e(main, ends, block, BIT0_ONE);
    let hit = logic_zip::<_, _, _, m![E / 8], m![E % 8], _>(
        main,
        lo_ok.view(),
        hi_ok.view(),
        LogicBinaryOpI32::BitAnd,
    );
    let own_m = logic_zip::<_, _, _, m![E / 8], m![E % 8], _>(
        main,
        exp_ids,
        hit.view(),
        LogicBinaryOpI32::BitAnd,
    );
    let owner = reduce_sum_e(main, own_m.view());
    let local_off: Dm<i32, X, C, S, m![E]> = main
        .begin(bases)
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_fxp(FxpBinaryOp::MulInt, -(B as i32))
        .vector_fxp(FxpBinaryOp::AddFxp, block * (B as i32))
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit();
    let rem = fxp_zip::<_, _, _, m![E / 8], m![E % 8], _>(
        main,
        counts,
        local_off.view(),
        FxpBinaryOp::SubFxp,
    );
    let clamped: Dm<i32, X, C, S, m![E]> = main
        .begin(rem.view())
        .fetch::<m![E / 8], m![E % 8]>()
        .collect::<m![E / 8], m![E % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_clip(ClipBinaryOpI32::Max, 0i32)
        .vector_clip(ClipBinaryOpI32::Min, B as i32)
        .vector_final()
        .commit_trim::<m![E % 8]>()
        .commit();
    let live_m = logic_zip::<_, _, _, m![E / 8], m![E % 8], _>(
        main,
        clamped.view(),
        hit.view(),
        LogicBinaryOpI32::BitAnd,
    );
    (owner, reduce_sum_e(main, live_m.view()))
}

impl<'a, const B: usize, X: M, C: M, S: M, Elem: M + 'static> Op<&'a Dm<i32, X, C, S, Elem>>
    for BlockCount<B, Dm<i32, X, C, S, Elem>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, Elem>;
    fn forward(&self, d: &mut Device, counts: &'a Dm<i32, X, C, S, Elem>) -> Self::Output {
        ceil_div_b::<B, _, _, _, _>(&mut d.main, counts.view())
    }
}

impl<'a, 'b, 'c, const B: usize, R: AxisName, K: AxisName, E: AxisName, X: M, C: M, S: M>
    Op<(
        &'a Dm<i32, X, C, S, m![R, K]>,
        &'b Dm<i32, X, C, S, m![R, K]>,
        &'c Dm<i32, X, C, S, m![E]>,
        usize,
    )> for Slots<B, Dm<i32, X, C, S, m![R, K]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![R, K]>;
    fn forward(
        &self,
        d: &mut Device,
        (ids, rank, bases, n): (
            &'a Dm<i32, X, C, S, m![R, K]>,
            &'b Dm<i32, X, C, S, m![R, K]>,
            &'c Dm<i32, X, C, S, m![E]>,
            usize,
        ),
    ) -> Self::Output {
        const { assert!(B > 0 && K::SIZE > 0 && K::SIZE.is_multiple_of(8)) };
        let mut acc: Dm<i32, X, C, S, m![R, K]> = d
            .main
            .begin(ids.view())
            .fetch::<m![R, K / 8], m![K % 8]>()
            .collect::<m![R, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();
        for e in 0..E::SIZE {
            let base_bc: Dm<i32, X, C, S, m![R, K]> = d
                .main
                .begin(bases.view().tile::<m![E], 1, m![E = 1 # E]>(e))
                .fetch::<m![R, K / 8], m![K % 8]>()
                .collect::<m![R, K / 8], m![K % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_final()
                .commit_trim::<m![K % 8]>()
                .commit();
            let mask: Dm<i32, X, C, S, m![R, K]> = d
                .main
                .begin(ids.view())
                .fetch::<m![R, K / 8], m![K % 8]>()
                .collect::<m![R, K / 8], m![K % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(e as i32); 4]))
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ONE, -1i32))
                .vector_final()
                .commit_trim::<m![K % 8]>()
                .commit();
            let sel = logic_zip::<_, _, _, m![R, K / 8], m![K % 8], _>(
                &mut d.main,
                base_bc.view(),
                mask.view(),
                LogicBinaryOpI32::BitAnd,
            );
            acc = fxp_zip::<_, _, _, m![R, K / 8], m![K % 8], _>(
                &mut d.main,
                acc.view(),
                sel.view(),
                FxpBinaryOp::AddFxp,
            );
        }
        let scaled: Dm<i32, X, C, S, m![R, K]> = d
            .main
            .begin(acc.view())
            .fetch::<m![R, K / 8], m![K % 8]>()
            .collect::<m![R, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::MulInt, B as i32)
            .vector_final()
            .commit_trim::<m![K % 8]>()
            .commit();
        let all = fxp_zip::<_, _, _, m![R, K / 8], m![K % 8], _>(
            &mut d.main,
            scaled.view(),
            rank.view(),
            FxpBinaryOp::AddFxp,
        );
        let mut out: Dm<i32, X, C, S, m![R, K]> = DmTensor::new();
        for r in 0..n.min(R::SIZE) {
            let src = all.view().tile::<m![R], 1, m![R = 1 # R, K]>(r);
            let dst = out.view_mut().tile::<m![R], 1, m![R = 1 #{!} R, K]>(r);
            d.main
                .begin(src)
                .fetch::<m![1, K / 8], m![K % 8]>()
                .collect::<m![1, K / 8], m![K % 8]>()
                .commit_trim::<m![K % 8]>()
                .commit_view(dst);
        }
        out
    }
}

impl<'a, 'b, const B: usize, E: AxisName, G: AxisName, X: M, C: M, S: M>
    Op<(&'a Dm<i32, X, C, S, m![E]>, &'b Dm<i32, X, C, S, m![E]>)>
    for Owners<B, Dm<i32, X, C, S, m![G]>, Direct<Main>>
{
    type Output = (Dm<i32, X, C, S, m![G]>, Dm<i32, X, C, S, m![G]>);
    fn forward(
        &self,
        d: &mut Device,
        (bases, counts): (&'a Dm<i32, X, C, S, m![E]>, &'b Dm<i32, X, C, S, m![E]>),
    ) -> Self::Output {
        const { assert!(G::SIZE >= 2 && G::SIZE.is_multiple_of(2)) };
        let blks = ceil_div_b::<B, _, _, _, _>(&mut d.main, counts.view());
        let ends = fxp_zip::<_, _, _, m![E / 8], m![E % 8], _>(
            &mut d.main,
            bases.view(),
            blks.view(),
            FxpBinaryOp::AddFxp,
        );
        let mut exp_ids: Dm<i32, X, C, S, m![E]> = DmTensor::new();
        for pair in 0..const { E::SIZE / 2 } {
            let e0 = const_cell(&mut d.main, bases.view(), (2 * pair) as i32);
            let e1 = const_cell(&mut d.main, bases.view(), (2 * pair + 1) as i32);
            let dst = exp_ids
                .view_mut()
                .tile::<m![E], 2, m![E = 2 #{!} E]>(2 * pair);
            pack_pair::<E, _, _, _>(&mut d.main, e0.view(), e1.view(), dst);
        }
        let mut owners: Dm<i32, X, C, S, m![G]> = DmTensor::new();
        let mut live: Dm<i32, X, C, S, m![G]> = DmTensor::new();
        for pair in 0..const { G::SIZE / 2 } {
            let (o0, l0) = owner_live_for::<B, E, _, _, _>(
                &mut d.main,
                bases.view(),
                ends.view(),
                counts.view(),
                exp_ids.view(),
                (2 * pair) as i32,
            );
            let (o1, l1) = owner_live_for::<B, E, _, _, _>(
                &mut d.main,
                bases.view(),
                ends.view(),
                counts.view(),
                exp_ids.view(),
                (2 * pair + 1) as i32,
            );
            let o_dst = owners
                .view_mut()
                .tile::<m![G], 2, m![G = 2 #{!} G]>(2 * pair);
            let l_dst = live.view_mut().tile::<m![G], 2, m![G = 2 #{!} G]>(2 * pair);
            pack_pair::<G, _, _, _>(&mut d.main, o0.view(), o1.view(), o_dst);
            pack_pair::<G, _, _, _>(&mut d.main, l0.view(), l1.view(), l_dst);
        }
        (owners, live)
    }
}

fn cmp_mask<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, E>,
    cmp: Cmp<i32>,
    guard: TagGuard,
    fill: i32,
) -> Dm<i32, X, C, S, E> {
    main.begin(src)
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([cmp; 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(guard, fill))
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

impl<'a, 'b, 'c, 'd, const B: usize, X: M, C: M, SrcS: M, DstS: M, R: AxisName, K: AxisName, V: M>
    Op<(
        &'a Dm<i32, X, C, SrcS, m![R, K]>,
        &'b VrfTensor<i32, X, C, SrcS, V>,
        &'c Dm<i32, X, C, SrcS, m![R]>,
        &'d VrfTensor<i32, X, C, SrcS, V>,
    )> for Slots<B, Dm<i32, X, C, DstS, m![R, K]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, DstS, m![R, K]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target, excl_rank, base): (
            &'a Dm<i32, X, C, SrcS, m![R, K]>,
            &'b VrfTensor<i32, X, C, SrcS, V>,
            &'c Dm<i32, X, C, SrcS, m![R]>,
            &'d VrfTensor<i32, X, C, SrcS, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                B > 0
                    && SrcS::SIZE == DstS::SIZE
                    && R::SIZE > 0
                    && R::SIZE.is_multiple_of(8)
                    && K::SIZE > 0
                    && K::SIZE.is_multiple_of(8)
            );
        }
        type FlatRK<R, K> = m![{ Symbol<Flat<m![R, K]>> }];
        let slot_col: Dm<i32, X, C, SrcS, m![R, 1 # 8]> = if const { B == 1 } {
            d.main
                .begin(excl_rank.view())
                .fetch::<m![R / 8], m![R % 8]>()
                .collect::<m![R / 8], m![R % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_fxp(FxpBinaryOp::AddFxp, base)
                .vector_final()
                .transpose::<m![R], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit()
        } else {
            let scaled_base: Dm<i32, X, C, SrcS, m![R]> = d
                .main
                .begin(excl_rank.view())
                .fetch::<m![R / 8], m![R % 8]>()
                .collect::<m![R / 8], m![R % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
                .vector_fxp(FxpBinaryOp::AddFxp, base)
                .vector_fxp(FxpBinaryOp::MulInt, B as i32)
                .vector_final()
                .commit_trim::<m![R % 8]>()
                .commit();
            let slots_r = fxp_zip::<_, _, _, m![R / 8], m![R % 8], _>(
                &mut d.main,
                scaled_base.view(),
                excl_rank.view(),
                FxpBinaryOp::AddFxp,
            );
            d.main
                .begin(slots_r.view())
                .fetch::<m![R / 8], m![R % 8]>()
                .collect::<m![R / 8], m![R % 8]>()
                .transpose::<m![R], m![1 # 8]>()
                .commit_trim::<m![1 # 8]>()
                .commit()
        };
        let slot_bc_p: Dm<i32, X, C, SrcS, m![R, K / 2, K % 2]> = d
            .main
            .begin(slot_col.view())
            .fetch::<m![R, K / 2, K % 2], m![1 # 8]>()
            .collect::<m![R, K / 2, K % 2], m![1 # 8]>()
            .transpose::<m![R, K / 2], m![K % 2 # 8]>()
            .commit_trim::<m![K % 2]>()
            .commit();
        // SAFETY: flattening `[R, K]` preserves slice ownership and contiguous element order.
        let ch_f = unsafe { choices.view().reshape::<X, C, SrcS, FlatRK<R, K>>() };
        let diff_f: Dm<i32, X, C, SrcS, FlatRK<R, K>> = d
            .main
            .begin(ch_f)
            .fetch::<m![{ FlatRK<R, K> } / 8], m![{ FlatRK<R, K> } % 8]>()
            .collect::<m![{ FlatRK<R, K> } / 8], m![{ FlatRK<R, K> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, target)
            .vector_final()
            .commit_trim::<m![{ FlatRK<R, K> } % 8]>()
            .commit();
        let miss_m = cmp_mask(
            &mut d.main,
            diff_f.view(),
            Cmp::Equal(0i32),
            BIT0_ZERO,
            -1i32,
        );
        // SAFETY: flattening `[R, K / 2, K % 2]` preserves slice ownership and element order.
        let slot_bc_f = unsafe { slot_bc_p.view().reshape::<X, C, SrcS, FlatRK<R, K>>() };
        let cand = logic_zip::<_, _, _, m![{ FlatRK<R, K> } / 8], m![{ FlatRK<R, K> } % 8], _>(
            &mut d.main,
            slot_bc_f,
            miss_m.view(),
            LogicBinaryOpI32::BitOr,
        );
        let reduced: Dm<i32, X, C, DstS, FlatRK<R, K>> = d
            .main
            .begin(cand.view())
            .fetch::<m![{ FlatRK<R, K> } / 8], m![{ FlatRK<R, K> } % 8]>()
            .collect::<m![{ FlatRK<R, K> } / 8], m![{ FlatRK<R, K> } % 8]>()
            .vector_init()
            .vector_inter_slice_reduce::<DstS, m![{ FlatRK<R, K> } / 8]>(InterSliceReduceOpI32::Max)
            .vector_final()
            .commit_trim::<m![{ FlatRK<R, K> } % 8]>()
            .commit();
        // SAFETY: inverse of `[R, K]` flattening above.
        unsafe { reduced.reshape() }
    }
}

impl<'a, 'b, 'c, 'd, const B: usize, E: AxisName, X: M, C: M, S: M, V: M>
    Op<(
        &'a Dm<i32, X, C, S, Symbol<E>>,
        &'b Dm<i32, X, C, S, Symbol<E>>,
        &'c Dm<i32, X, C, S, Symbol<E>>,
        &'d VrfTensor<i32, X, C, S, V>,
    )> for Owners<B, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        d: &mut Device,
        (bases, ends, exp_ids, blk_id): (
            &'a Dm<i32, X, C, S, Symbol<E>>,
            &'b Dm<i32, X, C, S, Symbol<E>>,
            &'c Dm<i32, X, C, S, Symbol<E>>,
            &'d VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const { assert!(B > 0 && B.is_power_of_two() && E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        let lo_diff: Dm<i32, X, C, S, Symbol<E>> = d
            .main
            .begin(bases.view())
            .fetch::<m![E / 8], m![E % 8]>()
            .collect::<m![E / 8], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, blk_id)
            .vector_final()
            .commit_trim::<m![E % 8]>()
            .commit();
        let lo_ok = cmp_mask(
            &mut d.main,
            lo_diff.view(),
            Cmp::Greater(0i32),
            BIT0_ZERO,
            -1i32,
        );
        let hi_diff: Dm<i32, X, C, S, Symbol<E>> = d
            .main
            .begin(ends.view())
            .fetch::<m![E / 8], m![E % 8]>()
            .collect::<m![E / 8], m![E % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, blk_id)
            .vector_final()
            .commit_trim::<m![E % 8]>()
            .commit();
        let hi_ok = cmp_mask(
            &mut d.main,
            hi_diff.view(),
            Cmp::Greater(0i32),
            BIT0_ONE,
            -1i32,
        );
        let hit = logic_zip::<_, _, _, m![E / 8], m![E % 8], _>(
            &mut d.main,
            lo_ok.view(),
            hi_ok.view(),
            LogicBinaryOpI32::BitAnd,
        );
        let own = logic_zip::<_, _, _, m![E / 8], m![E % 8], _>(
            &mut d.main,
            exp_ids.view(),
            hit.view(),
            LogicBinaryOpI32::BitAnd,
        );
        reduce_sum_e(&mut d.main, own.view())
    }
}
