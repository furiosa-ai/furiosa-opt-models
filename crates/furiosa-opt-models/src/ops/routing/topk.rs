//! Atomic top-K choice leaves (`Winner`, `Exclude`) without fused softmax, bias, or transfers.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::add::Term;
use crate::ops::transfer::SizeOf;

const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Masks entries whose global ID equals `winner` to `-inf`, preserving all other entries bitwise.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Exclude<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);
impl<A, Dst, Exec> Exclude<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

/// Selects the lowest global ID whose score equals the supplied row maximum (`-0.0 == +0.0` tie).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Winner<A, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (A, Dst, Exec)>);
impl<A, Dst, Exec> Winner<A, Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

type Dm<D, X, C, S, E> = DmTensor<D, X, C, S, E>;

fn bit_zip_f32<X: M, C: M, S: M, R: M, A: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, f32, X, C, S, m![{ R }, A]>,
    b: DmTensorView<'_, f32, X, C, S, m![{ R }, A]>,
    op: LogicBinaryOpF32,
) -> Dm<f32, X, C, S, m![{ R }, A]> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ R }, A / 8, Term], m![A % 8]>()
        .collect::<m![{ R }, A / 8, Term], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ R }, A / 8]>()
        .vector_logic_zip(op)
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit()
}

fn bit_zip_i32<X: M, C: M, S: M, R: M, A: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, m![{ R }, A]>,
    b: DmTensorView<'_, i32, X, C, S, m![{ R }, A]>,
    op: LogicBinaryOpI32,
) -> Dm<i32, X, C, S, m![{ R }, A]> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ R }, A / 8, Term], m![A % 8]>()
        .collect::<m![{ R }, A / 8, Term], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ R }, A / 8]>()
        .vector_logic_zip(op)
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit()
}

fn broadcast_ids<X: M, C: M, S: M, R: M, A: AxisName, IdE: M>(
    main: &mut TuContext<{ Tu::Main }>,
    ids: DmTensorView<'_, i32, X, C, S, IdE>,
) -> Dm<i32, X, C, S, m![{ R }, A]> {
    main.begin(ids)
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit()
}

fn tag_i32<X: M, C: M, S: M, R: M, A: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![{ R }, A]>,
    guard: TagGuard,
    fill: i32,
) -> Dm<i32, X, C, S, m![{ R }, A]> {
    main.begin(src)
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0i32); 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(guard, fill))
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit()
}

fn exclude_nd<A: AxisName, X: M, C: M, S: M, R: M, IdE: M, WinE: M>(
    main: &mut TuContext<{ Tu::Main }>,
    scores: DmTensorView<'_, f32, X, C, S, m![{ R }, A]>,
    ids: DmTensorView<'_, i32, X, C, S, IdE>,
    winner: &VrfTensor<i32, X, C, S, WinE>,
) -> Dm<f32, X, C, S, m![{ R }, A]> {
    const { assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8)) };
    let id_bc = broadcast_ids::<X, C, S, R, A, IdE>(main, ids);
    let xor: Dm<i32, X, C, S, m![{ R }, A]> = main
        .begin(id_bc.view())
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitXor, winner)
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit();
    let keep = tag_i32(main, xor.view(), BIT0_ZERO, -1i32);
    let drop_val = tag_i32(
        main,
        xor.view(),
        BIT0_ONE,
        f32::NEG_INFINITY.to_bits() as i32,
    );
    // SAFETY: `i32` and `f32` share identical 4-byte cells for bitwise selection.
    let keep_f32: DmTensorView<'_, f32, X, C, S, m![{ R }, A]> =
        unsafe { keep.view().reinterpret() };
    // SAFETY: `i32` and `f32` share identical 4-byte cells for bitwise selection.
    let drop_f32: DmTensorView<'_, f32, X, C, S, m![{ R }, A]> =
        unsafe { drop_val.view().reinterpret() };
    let kept = bit_zip_f32(main, scores, keep_f32, LogicBinaryOpF32::BitAnd);
    bit_zip_f32(main, kept.view(), drop_f32, LogicBinaryOpF32::BitOr)
}

fn winner_nd<A: AxisName, X: M, C: M, S: M, R: M + 'static, V: M, IdE: M>(
    main: &mut TuContext<{ Tu::Main }>,
    scores: DmTensorView<'_, f32, X, C, S, m![{ R }, A]>,
    row_max: &VrfTensor<f32, X, C, S, V>,
    ids: DmTensorView<'_, i32, X, C, S, IdE>,
    n: usize,
) -> Dm<i32, X, C, S, m![{ R }, 1 # 8]> {
    const { assert!(A::SIZE > 0 && A::SIZE.is_multiple_of(8)) };
    assert!(
        n <= R::SIZE,
        "Winner live prefix {n} exceeds row extent {}",
        R::SIZE
    );
    let diff: Dm<f32, X, C, S, m![{ R }, A]> = main
        .begin(scores)
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ R }, A / 4], m![A % 4]>()
        .vector_fp_binary(FpBinaryOp::SubF, row_max)
        .vector_widen_concat::<m![{ R }, A / 8], m![A % 8]>()
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit();
    let eq_f32: Dm<f32, X, C, S, m![{ R }, A]> = main
        .begin(diff.view())
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Equal(0.0f32); 4]))
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0))
        .vector_logic(
            LogicBinaryOpF32::BitOr,
            Branched::imm(BIT0_ONE, f32::from_bits(0xffff_ffff)),
        )
        .vector_final()
        .commit_trim::<m![A % 8]>()
        .commit();
    // SAFETY: `f32` bitmask `0`/`0xffff_ffff` reinterprets directly as `i32` `0`/`-1`.
    let eq_i32: DmTensorView<'_, i32, X, C, S, m![{ R }, A]> =
        unsafe { eq_f32.view().reinterpret() };
    let miss = tag_i32(main, eq_i32.clone(), BIT0_ONE, i32::MAX);
    let id_bc = broadcast_ids::<X, C, S, R, A, IdE>(main, ids);
    let kept = bit_zip_i32(main, id_bc.view(), eq_i32, LogicBinaryOpI32::BitAnd);
    let cand = bit_zip_i32(main, kept.view(), miss.view(), LogicBinaryOpI32::BitOr);
    let all: Dm<i32, X, C, S, m![{ R }, 1 # 8]> = main
        .begin(cand.view())
        .fetch::<m![{ R }, A / 8], m![A % 8]>()
        .collect::<m![{ R }, A / 8], m![A % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ R }, A / 4], m![A % 4]>()
        .vector_intra_slice_reduce::<A, R, m![1 # 4]>(IntraSliceReduceOpI32::Min)
        .vector_widen_pad::<m![1 # 8]>()
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    if n == R::SIZE {
        return all;
    }
    let mut out: Dm<i32, X, C, S, m![{ R }, 1 # 8]> = main
        .begin(all.view())
        .fetch::<R, m![1 # 8]>()
        .collect::<R, m![1 # 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_logic(LogicBinaryOpI32::BitOr, -1i32)
        .vector_final()
        .commit_trim::<m![1 # 8]>()
        .commit();
    for r in 0..n {
        let src = all
            .view()
            .tile::<R, 1, m![{ R } = 1 # ({ Symbol<SizeOf<R>> }), 1 # 8]>(r);
        let dst = out
            .view_mut()
            .tile::<R, 1, m![{ R } = 1 #{!} ({ Symbol<SizeOf<R>> }), 1 # 8]>(r);
        main.begin(src)
            .fetch::<m![1], m![1 # 8]>()
            .collect::<m![1], m![1 # 8]>()
            .commit_trim::<m![1 # 8]>()
            .commit_view(dst);
    }
    out
}

impl<'a, 'b, 'c, A: AxisName, X: M, C: M, S: M, V: M>
    Op<(
        &'a Dm<f32, X, C, S, Symbol<A>>,
        &'b VrfTensor<f32, X, C, S, V>,
        &'c Dm<i32, X, C, S, Symbol<A>>,
        usize,
    )> for Winner<A, Dm<i32, X, C, S, m![1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![1 # 8]>;
    fn forward(
        &self,
        d: &mut Device,
        (scores, row_max, ids, n): (
            &'a Dm<f32, X, C, S, Symbol<A>>,
            &'b VrfTensor<f32, X, C, S, V>,
            &'c Dm<i32, X, C, S, Symbol<A>>,
            usize,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let sv = unsafe { scores.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            winner_nd::<A, X, C, S, m![1], V, Symbol<A>>(&mut d.main, sv, row_max, ids.view(), n)
                .reshape()
        }
    }
}

impl<'a, 'b, 'c, A: AxisName, X: M, C: M, S: M, R: M + 'static, V: M, IdE: M>
    Op<(
        &'a Dm<f32, X, C, S, Pair<R, Symbol<A>>>,
        &'b VrfTensor<f32, X, C, S, V>,
        &'c Dm<i32, X, C, S, IdE>,
        usize,
    )> for Winner<A, Dm<i32, X, C, S, m![{ R }, 1 # 8]>, Direct<Main>>
{
    type Output = Dm<i32, X, C, S, m![{ R }, 1 # 8]>;
    fn forward(
        &self,
        d: &mut Device,
        (scores, row_max, ids, n): (
            &'a Dm<f32, X, C, S, Pair<R, Symbol<A>>>,
            &'b VrfTensor<f32, X, C, S, V>,
            &'c Dm<i32, X, C, S, IdE>,
            usize,
        ),
    ) -> Self::Output {
        winner_nd::<A, X, C, S, R, V, IdE>(&mut d.main, scores.view(), row_max, ids.view(), n)
    }
}

impl<'a, 'b, 'c, A: AxisName, X: M, C: M, S: M, WinE: M>
    Op<(
        &'a Dm<f32, X, C, S, Symbol<A>>,
        &'b Dm<i32, X, C, S, Symbol<A>>,
        &'c VrfTensor<i32, X, C, S, WinE>,
    )> for Exclude<A, Dm<f32, X, C, S, Symbol<A>>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, Symbol<A>>;
    fn forward(
        &self,
        d: &mut Device,
        (scores, ids, winner): (
            &'a Dm<f32, X, C, S, Symbol<A>>,
            &'b Dm<i32, X, C, S, Symbol<A>>,
            &'c VrfTensor<i32, X, C, S, WinE>,
        ),
    ) -> Self::Output {
        // SAFETY: unit leading axis preserves slice ownership and element order.
        let sv = unsafe { scores.view().reshape::<X, C, S, m![1, A]>() };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            exclude_nd::<A, X, C, S, m![1], Symbol<A>, WinE>(&mut d.main, sv, ids.view(), winner)
                .reshape()
        }
    }
}

impl<'a, 'b, 'c, A: AxisName, X: M, C: M, S: M, R: M, IdE: M, WinE: M>
    Op<(
        &'a Dm<f32, X, C, S, Pair<R, Symbol<A>>>,
        &'b Dm<i32, X, C, S, IdE>,
        &'c VrfTensor<i32, X, C, S, WinE>,
    )> for Exclude<A, Dm<f32, X, C, S, Pair<R, Symbol<A>>>, Direct<Main>>
{
    type Output = Dm<f32, X, C, S, Pair<R, Symbol<A>>>;
    fn forward(
        &self,
        d: &mut Device,
        (scores, ids, winner): (
            &'a Dm<f32, X, C, S, Pair<R, Symbol<A>>>,
            &'b Dm<i32, X, C, S, IdE>,
            &'c VrfTensor<i32, X, C, S, WinE>,
        ),
    ) -> Self::Output {
        exclude_nd::<A, X, C, S, R, IdE, WinE>(&mut d.main, scores.view(), ids.view(), winner)
    }
}
