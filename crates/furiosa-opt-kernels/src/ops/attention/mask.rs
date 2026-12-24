//! Causal and visibility score masking (`Causal`), emitting `-inf` or `b(dot / sqrt(D))`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

use crate::Module;
use crate::ops::describe::{Describe, OpDesc, Param, UnitTag};
use crate::ops::method::{Direct, Main};
use crate::ops::pointwise::add::Term;
use crate::tensor::describe::TensorDesc;

const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// Rejects invalid/future cells with `-inf`, otherwise scales by `DIVISOR` (FP32 bits of `sqrt(D)`).
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Causal<const DIVISOR: usize, Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);

impl<const DIVISOR: usize, Dst, Exec> Causal<DIVISOR, Dst, Exec> {
    pub const fn new() -> Self {
        const {
            assert!(
                DIVISOR != 0,
                "Causal requires a non-zero FP32 divisor bit pattern"
            );
        }
        Self(PhantomData)
    }
}

impl<'a, 'b, 'c, 'd, const DIVISOR: usize, X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>
    Module<(
        &'a DmTensor<f32, X, C, S, m![{ Lead }, Q, K]>,
        &'b DmTensor<i32, X, C, S, m![{ Lead }, Q]>,
        &'c DmTensor<i32, X, C, S, m![{ Lead }, K]>,
        &'d DmTensor<i32, X, C, S, m![{ Lead }, K]>,
    )> for Causal<DIVISOR, DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]>;

    fn forward(
        &self,
        device: &mut Device,
        (dots, q_pos, k_pos, visible): (
            &'a DmTensor<f32, X, C, S, m![{ Lead }, Q, K]>,
            &'b DmTensor<i32, X, C, S, m![{ Lead }, Q]>,
            &'c DmTensor<i32, X, C, S, m![{ Lead }, K]>,
            &'d DmTensor<i32, X, C, S, m![{ Lead }, K]>,
        ),
    ) -> Self::Output {
        causal_nd::<DIVISOR, _, _, _, _, _, _>(
            &mut device.main,
            dots.view(),
            q_pos.view(),
            k_pos.view(),
            visible.view(),
        )
    }
}

impl<'a, 'b, 'c, 'd, const DIVISOR: usize, X: M, C: M, S: M, Q: AxisName, K: AxisName>
    Module<(
        &'a DmTensor<f32, X, C, S, m![Q, K]>,
        &'b DmTensor<i32, X, C, S, Symbol<Q>>,
        &'c DmTensor<i32, X, C, S, Symbol<K>>,
        &'d DmTensor<i32, X, C, S, Symbol<K>>,
    )> for Causal<DIVISOR, DmTensor<bf16, X, C, S, m![Q, K]>, Direct<Main>>
{
    type Output = DmTensor<bf16, X, C, S, m![Q, K]>;

    fn forward(
        &self,
        device: &mut Device,
        (dots, q_pos, k_pos, visible): (
            &'a DmTensor<f32, X, C, S, m![Q, K]>,
            &'b DmTensor<i32, X, C, S, Symbol<Q>>,
            &'c DmTensor<i32, X, C, S, Symbol<K>>,
            &'d DmTensor<i32, X, C, S, Symbol<K>>,
        ),
    ) -> Self::Output {
        // SAFETY: prepending a unit leading axis preserves slice ownership and element order.
        let (d, q, k, v) = unsafe {
            (
                dots.view().reshape::<X, C, S, m![1, Q, K]>(),
                q_pos.view().reshape::<X, C, S, m![1, Q]>(),
                k_pos.view().reshape::<X, C, S, m![1, K]>(),
                visible.view().reshape::<X, C, S, m![1, K]>(),
            )
        };
        // SAFETY: inverse of the unit leading axis above.
        unsafe {
            causal_nd::<DIVISOR, X, C, S, m![1], Q, K>(&mut device.main, d, q, k, v).reshape()
        }
    }
}

impl<const DIVISOR: usize, Dst: TensorDesc, U: UnitTag, A> Describe<A>
    for Causal<DIVISOR, Dst, Direct<U>>
{
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("Causal", vec![Param::Int { value: DIVISOR }])
    }
}

fn broadcast_q<X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q]>,
) -> DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> {
    type Lq<L, Q> = m![{ L }, Q];
    const {
        assert!(Lq::<Lead, Q>::SIZE > 0 && Lq::<Lead, Q>::SIZE.is_multiple_of(8));
    }
    main.begin(src)
        .fetch::<m![({ Lq<Lead, Q> }) / 8, K], m![({ Lq<Lead, Q> }) % 8]>()
        .collect::<m![({ Lq<Lead, Q> }) / 8, K], m![({ Lq<Lead, Q> }) % 8]>()
        .transpose::<m![({ Lq<Lead, Q> }) / 8, K / 2, ({ Lq<Lead, Q> }) % 8], m![K % 2 # 8]>()
        .commit_trim::<m![K % 2]>()
        .commit()
}

fn broadcast_k<X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![{ Lead }, K]>,
) -> DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> {
    main.begin(src)
        .fetch::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit()
}

fn mask_where<X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q, K]>,
    cmp: Cmp<i32>,
    guard: TagGuard,
    fill: i32,
) -> DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> {
    main.begin(src)
        .fetch::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison([cmp; 4]))
        .vector_logic(LogicBinaryOpI32::BitAnd, 0i32)
        .vector_logic(LogicBinaryOpI32::BitOr, Branched::imm(guard, fill))
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit()
}

fn bit_and<X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q, K]>,
    b: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q, K]>,
) -> DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, Q, K / 8]>()
        .vector_logic_zip(LogicBinaryOpI32::BitAnd)
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit()
}

fn causal_nd<const DIVISOR: usize, X: M, C: M, S: M, Lead: M, Q: AxisName, K: AxisName>(
    main: &mut TuContext<{ Tu::Main }>,
    dots: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]>,
    q_pos: DmTensorView<'_, i32, X, C, S, m![{ Lead }, Q]>,
    k_pos: DmTensorView<'_, i32, X, C, S, m![{ Lead }, K]>,
    visible: DmTensorView<'_, i32, X, C, S, m![{ Lead }, K]>,
) -> DmTensor<bf16, X, C, S, m![{ Lead }, Q, K]> {
    const {
        assert!(DIVISOR != 0);
        assert!(K::SIZE > 0 && K::SIZE.is_multiple_of(8));
    }
    let q_bc = broadcast_q::<X, C, S, Lead, Q, K>(main, q_pos);
    let k_bc = broadcast_k::<X, C, S, Lead, Q, K>(main, k_pos);
    let v_bc = broadcast_k::<X, C, S, Lead, Q, K>(main, visible);
    let diff: DmTensor<i32, X, C, S, m![{ Lead }, Q, K]> = main
        .begin_interleaved::<Term, _, _, _, _, _>(q_bc.view(), k_bc.view())
        .fetch::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, Q, K / 8]>()
        .vector_fxp_zip(FxpBinaryOp::SubFxp)
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit();
    let q_ok = mask_where(main, q_bc.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let k_ok = mask_where(main, k_bc.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let c_ok = mask_where(main, diff.view(), Cmp::Less(0i32), BIT0_ZERO, -1i32);
    let v_ok = mask_where(main, v_bc.view(), Cmp::Equal(0i32), BIT0_ZERO, -1i32);
    let qk_ok = bit_and(main, q_ok.view(), k_ok.view());
    let cv_ok = bit_and(main, c_ok.view(), v_ok.view());
    let keep = bit_and(main, qk_ok.view(), cv_ok.view());
    let neg_inf = mask_where(
        main,
        keep.view(),
        Cmp::Equal(0i32),
        BIT0_ONE,
        f32::NEG_INFINITY.to_bits() as i32,
    );
    let scaled: DmTensor<f32, X, C, S, m![{ Lead }, Q, K]> = main
        .begin(dots)
        .fetch::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ Lead }, Q, K / 4], m![K % 4]>()
        .vector_fp_div(const { f32::from_bits(DIVISOR as u32) })
        .vector_widen_concat::<m![{ Lead }, Q, K / 8], m![K % 8]>()
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit();
    // SAFETY: `i32` and `f32` share identical 4-byte layout for bitwise selection.
    let keep_f32: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]> =
        unsafe { keep.view().reinterpret() };
    let neg_inf_f32: DmTensorView<'_, f32, X, C, S, m![{ Lead }, Q, K]> =
        unsafe { neg_inf.view().reinterpret() };
    let masked: DmTensor<f32, X, C, S, m![{ Lead }, Q, K]> = main
        .begin_interleaved::<Term, _, _, _, _, _>(scaled.view(), keep_f32)
        .fetch::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, Q, K / 8]>()
        .vector_logic_zip(LogicBinaryOpF32::BitAnd)
        .vector_final()
        .commit_trim::<m![K % 8]>()
        .commit();
    main.begin_interleaved::<Term, _, _, _, _, _>(masked.view(), neg_inf_f32)
        .fetch::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .collect::<m![{ Lead }, Q, K / 8, Term], m![K % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ Lead }, Q, K / 8]>()
        .vector_logic_zip(LogicBinaryOpF32::BitOr)
        .vector_final()
        .cast::<bf16, m![K % 8 # 16]>()
        .commit_trim::<m![K % 8]>()
        .commit()
}
