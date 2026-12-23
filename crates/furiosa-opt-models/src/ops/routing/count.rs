//! Expert assignment counting (`Histogram`) and stable `(choice, row)` within-expert `Rank`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::{Flat, add::Term};
use crate::ops::reduction::prefix_scan_i32;

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Counts live `[0..n)` assignments per expert `0..E` into `I[E]`.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Histogram<E, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (E, Dst, Exec)>);
impl<E, Dst, Exec> Histogram<E, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Computes each live assignment's stable rank within its expert in `(choice, row)` order.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Rank<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> Rank<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Masks entries whose global row index is `>= live` to sentinel `-1` on `Main` VE.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct MaskActive<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> MaskActive<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;
type FlatRk<R, K> = Symbol<Flat<m![R, K]>>;

fn copy_cell<X: M, C: M, S: M, SrcE: M, DstE: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, SrcE>,
    dst: DmTensorViewMut<'_, i32, X, C, S, DstE>,
) {
    main.begin(src)
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .commit_trim::<m![1 # 8]>()
        .commit_view(dst);
}

fn count_equal<R: AxisName, K: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    flat: DmTensorView<'_, i32, X, C, S, FlatRk<R, K>>,
    target: i32,
) -> Dm<i32, X, C, S, m![1 # 8]> {
    main.begin(flat)
        .fetch::<m![{ FlatRk<R, K> } / 8], m![{ FlatRk<R, K> } % 8]>()
        .collect::<m![{ FlatRk<R, K> } / 8], m![{ FlatRk<R, K> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(target); 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ONE, 1i32))
        .vector_narrow_split::<m![{ FlatRk<R, K> } / 4], m![{ FlatRk<R, K> } % 4]>()
        .vector_intra_slice_reduce::<Flat<m![R, K]>, m![1], m![1 # 4]>(
            IntraSliceReduceOpI32::AddSat,
        )
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit()
}

fn fill_const_rk<R: AxisName, K: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    template: DmTensorView<'_, i32, X, C, S, m![R, K]>,
    value: i32,
) -> Dm<i32, X, C, S, m![R, K]> {
    main.begin(template)
        .fetch::<m![R, K / 8], m![K % 8]>()
        .collect::<m![R, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, value)
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit()
}

fn mask_inactive_rows<R: AxisName, K: AxisName, X: M, C: M, S: M>(
    main: &mut TuContext<{ Tu::Main }>,
    choices: &Dm<i32, X, C, S, m![R, K]>,
    n: usize,
) -> Dm<i32, X, C, S, m![R, K]> {
    let mut live = fill_const_rk(main, choices.view(), -1i32);
    let rows = if n < R::SIZE { n } else { R::SIZE };
    for r in 0..rows {
        let src = choices.view().tile::<m![R], 1, m![R = 1 # R, K]>(r);
        let dst = live.view_mut().tile::<m![R], 1, m![R = 1 #{!} R, K]>(r);
        main.begin(src)
            .fetch::<m![1, K / 8], m![K % 8]>()
            .collect::<m![1, K / 8], m![K % 8]>()
            .commit_trim::<m![K % 8]>()
            .commit_view(dst);
    }
    live
}

fn pack_pair<X: M, C: M, S: M, E: M, DstE: M>(
    main: &mut TuContext<{ Tu::Main }>,
    even: DmTensorView<'_, i32, X, C, S, E>,
    odd: DmTensorView<'_, i32, X, C, S, E>,
    dst: DmTensorViewMut<'_, i32, X, C, S, DstE>,
) {
    main.begin_interleaved::<Term, _, _, _, _, _>(even, odd)
        .fetch::<m![Term], m![1 # 8]>()
        .collect::<m![Term], m![1 # 8]>()
        .transpose::<m![1], m![Term # 8]>()
        .commit_trim::<m![Term]>()
        .commit_view(dst);
}

impl<'a, E: AxisName, R: AxisName, K: AxisName, X: M, C: M, S: M>
    Op<(&'a Dm<i32, X, C, S, m![R, K]>, usize)>
    for Histogram<E, Dm<i32, X, C, S, m![E]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![E]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, n): (&'a Dm<i32, X, C, S, m![R, K]>, usize),
    ) -> Self::Output {
        const {
            assert!(E::SIZE >= 2 && E::SIZE.is_multiple_of(2));
            assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
        }
        let live = mask_inactive_rows(&mut d.main, choices, n);
        // SAFETY: flattening `[R, K]` preserves slice ownership and contiguous element order.
        let flat: DmTensorView<'_, i32, X, C, S, FlatRk<R, K>> = unsafe { live.view().reshape() };
        let mut out: Dm<i32, X, C, S, m![E]> = DmTensor::new();
        for pair in 0..const { E::SIZE / 2 } {
            let c0 = count_equal::<R, K, _, _, _>(&mut d.main, flat.clone(), (2 * pair) as i32);
            let c1 = count_equal::<R, K, _, _, _>(&mut d.main, flat.clone(), (2 * pair + 1) as i32);
            let dst = out.view_mut().tile::<m![E], 2, m![E = 2 #{!} E]>(2 * pair);
            pack_pair(&mut d.main, c0.view(), c1.view(), dst);
        }
        out
    }
}

impl<'a, R: AxisName, K: AxisName, X: M, C: M, S: M> Op<(&'a Dm<i32, X, C, S, m![R, K]>, usize)>
    for Rank<Dm<i32, X, C, S, m![R, K]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![R, K]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, n): (&'a Dm<i32, X, C, S, m![R, K]>, usize),
    ) -> Self::Output {
        const { assert!(K::SIZE >= 8 && K::SIZE.is_multiple_of(8)) };
        let mut prior = fill_const_rk(&mut d.main, choices.view(), -1i32);
        let mut padded: Dm<i32, X, C, S, m![R, K, 1 # 8]> = DmTensor::new();
        let rows = if n < R::SIZE { n } else { R::SIZE };
        for k in 0..K::SIZE {
            for r in 0..rows {
                let cell = choices
                    .view()
                    .tile::<m![R], 1, m![R = 1 # R, K]>(r)
                    .tile::<m![K], 1, m![R = 1 # R, K = 1 # K]>(k);
                let cur_bc: Dm<i32, X, C, S, m![R, K]> = d
                    .main
                    .begin(cell)
                    .fetch::<m![R, K / 8], m![K % 8]>()
                    .collect::<m![R, K / 8], m![K % 8]>()
                    .vector_init()
                    .vector_intra_slice_tag(TagMode::Zero)
                    .vector_final()
                    .commit_trim::<m![K % 8]>()
                    .commit();
                let diff: Dm<i32, X, C, S, m![R, K]> = d
                    .main
                    .begin_interleaved::<Term, _, _, _, _, _>(cur_bc.view(), prior.view())
                    .fetch::<m![R, K / 8, Term], m![K % 8]>()
                    .collect::<m![R, K / 8, Term], m![K % 8]>()
                    .vector_init()
                    .vector_intra_slice_unzip::<Term, m![R, K / 8]>()
                    .vector_fxp_zip(FxpBinaryOp::SubFxp)
                    .vector_final()
                    .commit_trim::<m![K % 8]>()
                    .commit();
                // SAFETY: flattening `[R, K]` preserves slice ownership and element order.
                let flat: DmTensorView<'_, i32, X, C, S, FlatRk<R, K>> =
                    unsafe { diff.view().reshape() };
                let rank_cell = count_equal::<R, K, _, _, _>(&mut d.main, flat, 0i32);
                let slot = padded
                    .view_mut()
                    .tile::<m![R], 1, m![R = 1 #{!} R, K, 1 # 8]>(r)
                    .tile::<m![K], 1, m![R = 1 #{!} R, K = 1 #{!} K, 1 # 8]>(k);
                copy_cell(&mut d.main, rank_cell.view(), slot);
                let mut row_cells: Dm<i32, X, C, S, m![K, 1 # 8]> = DmTensor::new();
                for j in 0..K::SIZE {
                    let dst_j = row_cells
                        .view_mut()
                        .tile::<m![K], 1, m![K = 1 #{!} K, 1 # 8]>(j);
                    if j <= k {
                        let s = choices
                            .view()
                            .tile::<m![R], 1, m![R = 1 # R, K]>(r)
                            .tile::<m![K], 1, m![R = 1 # R, K = 1 # K]>(j);
                        copy_cell(&mut d.main, s, dst_j);
                    } else {
                        let s = prior
                            .view()
                            .tile::<m![R], 1, m![R = 1 # R, K]>(r)
                            .tile::<m![K], 1, m![R = 1 # R, K = 1 # K]>(j);
                        copy_cell(&mut d.main, s, dst_j);
                    }
                }
                for p in 0..const { K::SIZE / 2 } {
                    let e0 = row_cells
                        .view()
                        .tile::<m![K], 1, m![K = 1 # K, 1 # 8]>(2 * p);
                    let e1 = row_cells
                        .view()
                        .tile::<m![K], 1, m![K = 1 # K, 1 # 8]>(2 * p + 1);
                    let dst = prior
                        .view_mut()
                        .tile::<m![R], 1, m![R = 1 #{!} R, K]>(r)
                        .tile::<m![K], 2, m![R = 1 #{!} R, K = 2 #{!} K]>(2 * p);
                    pack_pair(&mut d.main, e0, e1, dst);
                }
            }
        }
        let mut out = fill_const_rk(&mut d.main, choices.view(), 0i32);
        for r in 0..rows {
            for p in 0..const { K::SIZE / 2 } {
                let e0 = padded
                    .view()
                    .tile::<m![R], 1, m![R = 1 # R, K, 1 # 8]>(r)
                    .tile::<m![K], 1, m![R = 1 # R, K = 1 # K, 1 # 8]>(2 * p);
                let e1 = padded
                    .view()
                    .tile::<m![R], 1, m![R = 1 # R, K, 1 # 8]>(r)
                    .tile::<m![K], 1, m![R = 1 # R, K = 1 # K, 1 # 8]>(2 * p + 1);
                let dst = out
                    .view_mut()
                    .tile::<m![R], 1, m![R = 1 #{!} R, K]>(r)
                    .tile::<m![K], 2, m![R = 1 #{!} R, K = 2 #{!} K]>(2 * p);
                pack_pair(&mut d.main, e0, e1, dst);
            }
        }
        out
    }
}

impl<'a, 'b, E: AxisName, X: M, C: M, S: M, Elem: M + 'static, V: M>
    Op<(&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>)>
    for Histogram<E, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target): (&'a Dm<i32, X, C, S, Elem>, &'b VrfTensor<i32, X, C, S, V>),
    ) -> Self::Output {
        const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
        type FlatE<Elem> = Symbol<Flat<Elem>>;
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat: DmTensorView<'_, i32, X, C, S, FlatE<Elem>> = unsafe { choices.view().reshape() };
        let diff: Dm<i32, X, C, S, FlatE<Elem>> = d
            .main
            .begin(flat)
            .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, target)
            .vector_final()
            .commit_trim::<m![{ FlatE<Elem> } % 8]>()
            .commit();
        d.main
            .begin(diff.view())
            .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ONE, 1i32))
            .vector_narrow_split::<m![{ FlatE<Elem> } / 4], m![{ FlatE<Elem> } % 4]>()
            .vector_intra_slice_reduce::<Flat<Elem>, m![1], m![1 # 4]>(
                IntraSliceReduceOpI32::AddSat,
            )
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit()
    }
}

impl<'a, 'b, 'c, X: M, C: M, S: M, R: AxisName, K: AxisName, V: M>
    Op<(
        &'a Dm<i32, X, C, S, m![R, K]>,
        &'b VrfTensor<i32, X, C, S, V>,
        &'c VrfTensor<i32, X, C, S, V>,
    )> for Rank<Dm<i32, X, C, S, m![R]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![R]>;

    fn forward(
        &self,
        d: &mut Device,
        (choices, target, prev_cnt): (
            &'a Dm<i32, X, C, S, m![R, K]>,
            &'b VrfTensor<i32, X, C, S, V>,
            &'c VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const {
            assert!(
                K::SIZE > 0
                    && K::SIZE.is_multiple_of(8)
                    && R::SIZE > 0
                    && R::SIZE.is_multiple_of(8)
            );
        }
        // SAFETY: flattening `[R, K]` preserves slice ownership and contiguous element order.
        let flat: DmTensorView<'_, i32, X, C, S, FlatRk<R, K>> =
            unsafe { choices.view().reshape() };
        let diff: Dm<i32, X, C, S, FlatRk<R, K>> = d
            .main
            .begin(flat)
            .fetch::<m![{ FlatRk<R, K> } / 8], m![{ FlatRk<R, K> } % 8]>()
            .collect::<m![{ FlatRk<R, K> } / 8], m![{ FlatRk<R, K> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, target)
            .vector_final()
            .commit_trim::<m![{ FlatRk<R, K> } % 8]>()
            .commit();
        // SAFETY: inverse of `[R, K]` flattening above.
        let diff_2d = unsafe { diff.view().reshape::<X, C, S, m![R, K]>() };
        let hit_col: Dm<i32, X, C, S, m![R, 1 # 8]> = d
            .main
            .begin(diff_2d)
            .fetch::<m![R, K / 8], m![K % 8]>()
            .collect::<m![R, K / 8], m![K % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ONE, 1i32))
            .vector_narrow_split::<m![R, K / 4], m![K % 4]>()
            .vector_intra_slice_reduce::<K, m![R], m![1 # 4]>(IntraSliceReduceOpI32::AddSat)
            .vector_widen_pad::<m![1 # 8]>()
            .vector_final()
            .commit_trim::<m![1 # 8]>()
            .commit();
        // SAFETY: factoring even `R` into `[R / 2, R % 2]` preserves element order.
        let hit_pairs = unsafe { hit_col.view().reshape::<X, C, S, m![R / 2, R % 2, 1 # 8]>() };
        let hit_pack: Dm<i32, X, C, S, m![R / 2, R % 2]> = d
            .main
            .begin(hit_pairs)
            .fetch::<m![R / 2, R % 2], m![1 # 8]>()
            .collect::<m![R / 2, R % 2], m![1 # 8]>()
            .transpose::<m![R / 2], m![R % 2 # 8]>()
            .commit_trim::<m![R % 2]>()
            .commit();
        // SAFETY: inverse of `[R / 2, R % 2]` factoring above.
        let hit_r: Dm<i32, X, C, S, m![R]> = unsafe { hit_pack.reshape() };
        let incl_r = prefix_scan_i32::<R, _, _, _>(&mut d.main, hit_r.view());
        let excl: Dm<i32, X, C, S, m![R]> = d
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(incl_r.view(), hit_r.view())
            .fetch::<m![R / 8, Term], m![R % 8]>()
            .collect::<m![R / 8, Term], m![R % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![R / 8]>()
            .vector_fxp_zip(FxpBinaryOp::SubFxp)
            .vector_final()
            .commit_trim::<m![R % 8]>()
            .commit();
        d.main
            .begin(excl.view())
            .fetch::<m![R / 8], m![R % 8]>()
            .collect::<m![R / 8], m![R % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::AddFxp, prev_cnt)
            .vector_final()
            .commit_trim::<m![R % 8]>()
            .commit()
    }
}

impl<'a, 'b, 'c, X: M, C: M, S: M, Elem: M + 'static, V: M>
    Op<(
        &'a Dm<i32, X, C, S, Elem>,
        &'b Dm<i32, X, C, S, Elem>,
        &'c VrfTensor<i32, X, C, S, V>,
    )> for MaskActive<Dm<i32, X, C, S, Elem>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, Elem>;

    fn forward(
        &self,
        d: &mut Device,
        (ids, global_r, live_vrf): (
            &'a Dm<i32, X, C, S, Elem>,
            &'b Dm<i32, X, C, S, Elem>,
            &'c VrfTensor<i32, X, C, S, V>,
        ),
    ) -> Self::Output {
        const { assert!(Elem::SIZE > 0 && Elem::SIZE.is_multiple_of(8)) };
        type FlatE<Elem> = m![{ Symbol<Flat<Elem>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let ids_f = unsafe { ids.view().reshape::<X, C, S, FlatE<Elem>>() };
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let r_f = unsafe { global_r.view().reshape::<X, C, S, FlatE<Elem>>() };
        let r_shift: Dm<i32, X, C, S, FlatE<Elem>> = d
            .main
            .begin(r_f)
            .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxpSat, live_vrf)
            .vector_final()
            .commit_trim::<m![{ FlatE<Elem> } % 8]>()
            .commit();
        let drop_m: Dm<i32, X, C, S, FlatE<Elem>> = d
            .main
            .begin(r_shift.view())
            .fetch::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .collect::<m![{ FlatE<Elem> } / 8], m![{ FlatE<Elem> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Comparison([Cmp::Less(0i32); 4]))
            .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
            .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(BIT0_ZERO, -1i32))
            .vector_final()
            .commit_trim::<m![{ FlatE<Elem> } % 8]>()
            .commit();
        let out: Dm<i32, X, C, S, FlatE<Elem>> = d
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(ids_f, drop_m.view())
            .fetch::<m![{ FlatE<Elem> } / 8, Term], m![{ FlatE<Elem> } % 8]>()
            .collect::<m![{ FlatE<Elem> } / 8, Term], m![{ FlatE<Elem> } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ FlatE<Elem> } / 8]>()
            .vector_logic_zip(LogicBinaryOpI32::BitOr)
            .vector_final()
            .commit_trim::<m![{ FlatE<Elem> } % 8]>()
            .commit();
        // SAFETY: inverse of flattening above.
        unsafe { out.reshape() }
    }
}
