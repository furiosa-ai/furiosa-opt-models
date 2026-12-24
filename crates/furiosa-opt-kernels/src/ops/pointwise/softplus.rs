//! torch's `softplus` with its default beta and threshold: `log(1 + exp(x))`, and `x` above 20.

use super::activation::unary_fp;
use super::add::Term;
use super::{Flat, Float, Registers, Rows, Segment, Width, Window};
use crate::Module;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, UnitTag};
use crate::ops::method::{Direct, Main, Target};
use crate::ops::vector::Zip;
use crate::tensor::describe::TensorDesc;
use furiosa_opt_std::prelude::*;

/// Above it torch's `softplus` returns its argument.
const THRESHOLD: f32 = 20.0;
const BIT0_ONE: TagGuard =
    TagGuard::matches([BitReq::One, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);
const BIT0_ZERO: TagGuard =
    TagGuard::matches([BitReq::Zero, BitReq::Ignore, BitReq::Ignore, BitReq::Ignore]);

/// `log(1 + exp(x))` for `x <= 20` and `x` above, preserving any input chip mapping.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Softplus;

impl<D: Float, S: M + 'static, Chips: M> Module<&HbmTensor<D, Chips, S>> for Softplus {
    type Output = HbmTensor<D, Chips, S>;

    /// Each window's `max(log(1 + exp(min(x, 20))), x)` in FP32, in three DM round trips; the log
    /// exceeds `x` exactly where `x` is at most the threshold.
    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            let source: Registers<S, Chips> = device
                .sub
                .begin(input.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .to_vrf();
            let held: Rows<f32, S, Chips> = device
                .main
                .begin(input.view())
                .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .fetch_cast::<f32>()
                .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
                .vector_init()
                .vector_intra_slice_tag(TagMode::Zero)
                .vector_clip(ClipBinaryOpF32::Min, THRESHOLD)
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            let grown: Rows<f32, S, Chips> = Window::<S>::stream(&mut device.main, &held)
                .vector_fp_unary(FpUnaryOp::Exp)
                .vector_fp_binary(FpBinaryOp::AddF, 1_f32)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit();
            Window::<S>::stream(&mut device.main, &grown)
                .vector_fp_unary(FpUnaryOp::Log)
                .vector_widen_concat::<
                    m![{ Width<S> } % ({ Segment<S> }) / 8],
                    m![{ Width<S> } % 8],
                >()
                .vector_clip(ClipBinaryOpF32::Max, &source)
                .vector_final()
                .commit_trim::<m![{ Width<S> } % 8]>()
                .commit()
        })
    }
}

impl<'a, X: M, C: M, S: M, E: M + 'static> Module<&'a DmTensor<f32, X, C, S, E>>
    for Target<Softplus, DmTensor<f32, X, C, S, E>, Direct<Main>>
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
            .vector_clip(ClipBinaryOpF32::Min, THRESHOLD)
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

impl<A> Describe<A> for Softplus {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Softplus",
            params: Vec::new(),
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> Describe<A> for Target<Softplus, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("Softplus", Vec::new())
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
        .vector_intra_slice_tag(TagMode::Comparison([Cmp::Greater(THRESHOLD); 4]))
        .vector_logic(LogicBinaryOpF32::BitAnd, f32::from_bits(0))
        .vector_logic(LogicBinaryOpF32::BitOr, Branched::imm(guard, ones))
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

#[cfg(test)]
mod tests {
    use super::Softplus;
    use crate::Module;
    use crate::tests::DEVICE;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Steps = 4096];

    #[device(chip = 1)]
    fn softplus(
        device: &mut Device,
        input: &HbmTensor<f32, m![1], m![Steps]>,
    ) -> HbmTensor<f32, m![1], m![Steps]> {
        Softplus.forward(device, input)
    }

    /// Every element is torch's `softplus(x)` to FP32 precision, `x` itself above the threshold.
    #[tokio::test(flavor = "current_thread")]
    async fn matches_definition() {
        let _lease = DEVICE.lock().await;
        let mut device = crate::tests::open(softplus.topology());
        let values: Vec<f32> = (0..Steps::SIZE)
            .map(|at| (at as f32 - 2048.0) / 64.0)
            .collect();
        let input = HostTensor::<f32, m![Steps]>::from_vec(values.iter().copied())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let output = launch(softplus, (&mut device, &input))
            .await
            .unwrap()
            .to_host::<m![Steps]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (&x, &y) in values.iter().zip(&output) {
            let expected = if x > 20.0 {
                x
            } else {
                f64::from(x).exp().ln_1p() as f32
            };
            assert!(
                (y - expected).abs() <= 1e-5 * expected.max(1.0),
                "softplus({x}) = {y}, expected {expected}"
            );
        }
    }
}
