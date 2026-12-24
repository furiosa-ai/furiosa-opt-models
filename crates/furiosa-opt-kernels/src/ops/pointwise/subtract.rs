//! Elementwise differences, computed in FP32 and rounded once to the source element type.

use super::add::Term;
use super::arithmetic::{fp_dm, fp_vrf, widen};
use super::sum::Windowed;
use super::{Float, Registers, Rows, Segment, Width};
use crate::Module;
use crate::ops::describe::{ComputeUnit, Describe, MethodSpec, OpDesc, UnitTag};
use crate::ops::method::{Direct, Main, Target};
use crate::tensor::describe::TensorDesc;
use furiosa_opt_std::prelude::*;

/// `left - right` in the operands' common layout and precision.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Subtract;

/// Each difference is narrowed before it reaches HBM or another pointwise operation.
impl<D: Float, S: M + 'static, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Subtract
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        operands: (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Windowed::<S>::map(operands, device, self)
    }
}

/// One window of each operand. The BF16 output is materialized before a following operation
/// reads it; a reduction of magnitudes must not sum unrounded FP32 differences.
impl<D: Float, S: M + 'static, Chips: M> Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)>
    for Subtract
{
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        let right: Registers<S, Chips> = device
            .sub
            .begin(right.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .to_vrf();
        let difference: Rows<f32, S, Chips> = device
            .main
            .begin(left.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(FpBinaryOp::SubF, &right)
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit();
        D::narrow(device, difference)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm(&mut device.main, lhs, rhs, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(
        &'a DmTensor<bf16, X, C, S, E>,
        &'b DmTensor<f32, X, C, S, E>,
    )> for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<bf16, X, C, S, E>,
            &'b DmTensor<f32, X, C, S, E>,
        ),
    ) -> Self::Output {
        let wide = widen(&mut device.main, lhs);
        fp_dm(&mut device.main, &wide, rhs, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(
        &'a DmTensor<f32, X, C, S, E>,
        &'b DmTensor<bf16, X, C, S, E>,
    )> for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<f32, X, C, S, E>,
            &'b DmTensor<bf16, X, C, S, E>,
        ),
    ) -> Self::Output {
        let wide = widen(&mut device.main, rhs);
        fp_dm(&mut device.main, lhs, &wide, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Subtract, DmTensor<f32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<f32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        fp_vrf(&mut device.main, lhs, rhs, FpBinaryOp::SubF)
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>)>
    for Target<Subtract, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<i32, X, C, S, E>, &'b DmTensor<i32, X, C, S, E>),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        device
            .main
            .begin_interleaved::<Term, _, _, _, _, _>(lhs.view(), rhs.view())
            .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
            .vector_fxp_zip(FxpBinaryOp::SubFxp)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}

impl<'a, 'b, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(
        &'a DmTensor<i32, X, C, S, E>,
        &'b VrfTensor<i32, X, C, S, Y>,
    )> for Target<Subtract, DmTensor<i32, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<i32, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'a DmTensor<i32, X, C, S, E>,
            &'b VrfTensor<i32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
        device
            .main
            .begin(lhs.view())
            .fetch::<m![{ E } / 8], m![{ E } % 8]>()
            .collect::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_fxp(FxpBinaryOp::SubFxp, rhs)
            .vector_final()
            .commit_trim::<m![{ E } % 8]>()
            .commit()
    }
}

impl<A> Describe<A> for Subtract {
    fn describe(&self) -> OpDesc {
        OpDesc {
            op: "Subtract",
            params: Vec::new(),
            method: MethodSpec::Direct {
                tu: ComputeUnit::Main,
            },
        }
    }
}

impl<Dst: TensorDesc, U: UnitTag, A> Describe<A> for Target<Subtract, Dst, Direct<U>> {
    fn describe(&self) -> OpDesc {
        OpDesc::direct::<Dst, U>("Subtract", Vec::new())
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::Subtract;
    use crate::Module;
    use crate::tensor::axis::{Eight, Single};
    use crate::tensor::parallel::Shard;
    use furiosa_opt_std::{prelude::*, runtime::launch};

    // Preserve the original numerical test geometry: three windows of 224 slices x 512 elements.
    axes![Rows = 64, Features = 5_376, Tail = 520];
    pub(crate) type ReferenceRows = Rows;
    pub(crate) type ReferenceFeatures = Features;
    pub(crate) type Chips = m![{ Symbol<Shard<4>> }];
    pub(crate) type Part<R = Rows, F = Features> = HbmTensor<bf16, Chips, m![R, F]>;
    pub(crate) type Host<R = Rows, F = Features> = HostTensor<bf16, m![{ Symbol<Shard<4>> }, R, F]>;

    /// Seeded BF16 operands include controlled equal and opposite values.
    pub(crate) fn terms(elements: usize) -> (Vec<bf16>, Vec<bf16>) {
        let count = 4 * elements;
        let left = crate::ops::normalization::tests::random(count, 7);
        let step = crate::ops::normalization::tests::random(count, 11);
        let right = left
            .iter()
            .zip(&step)
            .enumerate()
            .map(|(index, (left, step))| match index % 5 {
                0 => *left,
                1 => bf16::from_f32(-left.to_f32()),
                _ => bf16::from_f32(left.to_f32() * 4.0 + step.to_f32() / 8.0),
            })
            .collect();
        let left = left.iter().map(|left| bf16::from_f32(left.to_f32() * 4.0));
        (left.collect(), right)
    }

    /// Extra short cases cover rounding ties and distinct per-chip totals independently of
    /// the original seeded workload.
    pub(crate) fn rounding_terms(elements: usize) -> (Vec<bf16>, Vec<bf16>) {
        (0..4 * elements)
            .map(|index| {
                // Powers of two keep the BF16 ties while making every chip's totals distinct.
                let scale = (1 << (index / elements)) as f32;
                let at = index % elements;
                let left = bf16::from_f32(((at * 37 % 8192) as f32 - 4096.0) / 512.0 * scale);
                let right = match index % 5 {
                    0 => left,
                    1 => bf16::from_f32(-left.to_f32()),
                    // Both signs of 1 + 1/256 round to unit magnitude before abs/sum.
                    2 => {
                        let sign = if index % 10 == 2 { 1.0 } else { -1.0 };
                        return (
                            bf16::from_f32(sign * scale),
                            bf16::from_f32(-sign * scale / 256.0),
                        );
                    }
                    3 => bf16::from_f32(left.to_f32() + scale / 512.0),
                    _ => bf16::from_f32(left.to_f32() * 0.875 - scale / 16.0),
                };
                (left, right)
            })
            .unzip()
    }

    #[device(chip = 4)]
    fn difference<R: AxisName, F: AxisName>(
        device: &mut Device,
        left: &Part<R, F>,
        right: &Part<R, F>,
    ) -> Part<R, F> {
        Subtract.forward(device, (left, right))
    }

    async fn matches<R: AxisName, F: AxisName>((left, right): (Vec<bf16>, Vec<bf16>)) {
        let mut device = crate::tests::open(difference.topology());
        let expected: Vec<u16> = left
            .iter()
            .zip(&right)
            .map(|(left, right)| bf16::from_f32(left.to_f32() - right.to_f32()).to_bits())
            .collect();
        let left: Part<R, F> = Host::<R, F>::from_vec(left)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let right: Part<R, F> = Host::<R, F>::from_vec(right)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let got = launch(difference, (&mut device, &left, &right))
            .await
            .unwrap()
            .to_host::<m![{ Symbol<Shard<4>> }, R, F]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for (index, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(
                got.to_bits(),
                *expected,
                "{} x {} difference at element {index}",
                R::SIZE,
                F::SIZE
            );
        }
    }

    /// Every element on every chip is its FP32 difference rounded to BF16 once, including a
    /// single vector, a short window ending eight elements past 512, and three full windows.
    #[tokio::test(flavor = "current_thread")]
    async fn rounds_each_difference_once() {
        let _lease = crate::tests::DEVICE.lock().await;
        matches::<Rows, Features>(terms(Rows::SIZE * Features::SIZE)).await;
        matches::<Single, Eight>(rounding_terms(Eight::SIZE)).await;
        matches::<Single, Tail>(rounding_terms(Tail::SIZE)).await;
    }
}
