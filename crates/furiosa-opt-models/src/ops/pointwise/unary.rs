//! Atomic elementwise unary ops (`Silu`, `Sigmoid`, `Exp`, `Softplus`) and borrowed `Convert`.

use core::marker::PhantomData;

use furiosa_opt_std::prelude::*;

pub use super::cast::Convert;
use super::{Flat, Float, add::Term};
use crate::Op;
use crate::ops::method::{Direct, Main};
use crate::ops::vector::{Silu as _, Zip};

const SOFTPLUS_LINEAR_THRESHOLD: f32 = 20.0;
const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Silu<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> Silu<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Sigmoid<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> Sigmoid<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Exp<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> Exp<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Softplus<Dst, Exec = Direct<Main>>(PhantomData<fn() -> (Dst, Exec)>);
impl<Dst, Exec> Softplus<Dst, Exec> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

fn unary_fp<D: Float, X: M, C: M, S: M, E: M + 'static>(
    main: &mut TuContext<{ Tu::Main }>,
    input: &DmTensor<D, X, C, S, E>,
    op: FpUnaryOp,
) -> DmTensor<f32, X, C, S, E> {
    const {
        assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
    }
    type FlatE<E> = m![{ Symbol<Flat<E>> }];
    // SAFETY: flattening preserves slice ownership and contiguous element order.
    let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
    let out: DmTensor<f32, X, C, S, FlatE<E>> = main
        .begin(flat)
        .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>()
        .vector_fp_unary(op)
        .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
        .vector_final()
        .commit_trim::<m![{ FlatE<E> } % 8]>()
        .commit();
    // SAFETY: inverse of the local flattening above.
    unsafe { out.reshape() }
}

impl<'a, D: Float, X: M, C: M, S: M, E: M + 'static> Op<&'a DmTensor<D, X, C, S, E>>
    for Silu<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, E>) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let flat = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let out: DmTensor<f32, X, C, S, FlatE<E>> = device
            .main
            .begin(flat)
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>()
            .vector_silu()
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}

impl<'a, D: Float, X: M, C: M, S: M, E: M + 'static> Op<&'a DmTensor<D, X, C, S, E>>
    for Sigmoid<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<D, X, C, S, E>) -> Self::Output {
        unary_fp(&mut device.main, input, FpUnaryOp::Sigmoid)
    }
}

impl<'a, X: M, C: M, S: M, E: M + 'static> Op<&'a DmTensor<f32, X, C, S, E>>
    for Exp<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<f32, X, C, S, E>) -> Self::Output {
        unary_fp(&mut device.main, input, FpUnaryOp::Exp)
    }
}

fn fp_scalar<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, f32, X, C, S, E>,
    op: FpBinaryOp,
    imm: f32,
) -> DmTensor<f32, X, C, S, E> {
    main.begin(src)
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
        .vector_fp_binary(op, imm)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn fp_zip<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, f32, X, C, S, E>,
    b: DmTensorView<'_, f32, X, C, S, E>,
    op: FpBinaryOp,
) -> DmTensor<f32, X, C, S, E> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_zip::<Term, m![{ E } / 8], m![{ E } / 4], m![{ E } % 4]>(op)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn bit_zip<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    a: DmTensorView<'_, f32, X, C, S, E>,
    b: DmTensorView<'_, f32, X, C, S, E>,
    op: LogicBinaryOpF32,
) -> DmTensor<f32, X, C, S, E> {
    main.begin_interleaved::<Term, _, _, _, _, _>(a, b)
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
        .vector_logic_zip(op)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

fn gt_mask<X: M, C: M, S: M, E: M>(
    main: &mut TuContext<{ Tu::Main }>,
    src: DmTensorView<'_, f32, X, C, S, E>,
    guard: TagGuard,
) -> DmTensor<f32, X, C, S, E> {
    let ones = f32::from_bits(0xffff_ffff);
    main.begin(src)
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Comparison(
            [Cmp::Greater(SOFTPLUS_LINEAR_THRESHOLD); 4],
        ))
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0))
        .vector_logic(LogicBinaryOpF32::BitOr, Branched::imm(guard, ones))
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

impl<'a, X: M, C: M, S: M, E: M + 'static> Op<&'a DmTensor<f32, X, C, S, E>>
    for Softplus<DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<f32, X, C, S, E>) -> Self::Output {
        const {
            assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8));
        }
        type FlatE<E> = m![{ Symbol<Flat<E>> }];
        // SAFETY: flattening preserves slice ownership and contiguous element order.
        let x = unsafe { input.view().reshape::<X, C, S, FlatE<E>>() };
        let main = &mut device.main;
        let bounded: DmTensor<f32, X, C, S, FlatE<E>> = main
            .begin(x.clone())
            .fetch::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_clip(ClipBinaryOpF32::Min, SOFTPLUS_LINEAR_THRESHOLD)
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        let exp_b = unary_fp(main, &bounded, FpUnaryOp::Exp);
        let sum = fp_scalar(main, exp_b.view(), FpBinaryOp::AddF, 1.0f32);
        let sum_m1 = fp_scalar(main, sum.view(), FpBinaryOp::SubF, 1.0f32);
        let err = fp_zip(main, sum_m1.view(), exp_b.view(), FpBinaryOp::SubF);
        let corr = fp_zip(main, err.view(), sum.view(), FpBinaryOp::DivF);
        let sp_b: DmTensor<f32, X, C, S, FlatE<E>> = main
            .begin_interleaved::<Term, _, _, _, _, _>(sum.view(), corr.view())
            .fetch::<m![{ FlatE<E> } / 8, Term], m![{ FlatE<E> } % 8]>()
            .collect::<m![{ FlatE<E> } / 8, Term], m![{ FlatE<E> } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ FlatE<E> } / 8]>()
            .vector_narrow_split::<m![{ FlatE<E> } / 4], m![{ FlatE<E> } % 4]>()
            .vector_fp_unary(FpUnaryOp::Log, true, false)
            .vector_fp_zip(FpBinaryOp::SubF)
            .vector_widen_concat::<m![{ FlatE<E> } / 8], m![{ FlatE<E> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ FlatE<E> } % 8]>()
            .commit();
        let above = gt_mask(main, x.clone(), BIT0_ONE);
        let below = gt_mask(main, x.clone(), BIT0_ZERO);
        let hi = bit_zip(main, x, above.view(), LogicBinaryOpF32::BitAnd);
        let lo = bit_zip(main, sp_b.view(), below.view(), LogicBinaryOpF32::BitAnd);
        let out = bit_zip(main, hi.view(), lo.view(), LogicBinaryOpF32::BitOr);
        // SAFETY: inverse of the local flattening above.
        unsafe { out.reshape() }
    }
}
