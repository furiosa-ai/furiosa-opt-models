//! Elementwise arithmetic over a checked, initialized prefix of a row allocation, plus generic
//! DM/VRF `Divide` and shared binary FP32 kernels.

use super::Float;
use super::add::{Add, Term};
use super::prefix::windows;
use super::subtract::Subtract;
use super::sum::Windowed;
use crate::Module;
use crate::ops::method::{Direct, Main, Sub, Target};
use crate::ops::vector::Zip;
use crate::tensor::live::{BlockPrefix, Live};
use crate::tensor::map::{ConstMap, ConstMapping};
use furiosa_opt_std::prelude::*;

/// Elementwise quotient of two tensors in a common DM layout or DM by VRF.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct Divide;

impl<'a, 'b, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm_as(&mut device.main, lhs, rhs, FpBinaryOp::DivF)
    }
}

impl<'a, 'b, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Sub>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b DmTensor<D, X, C, S, E>),
    ) -> Self::Output {
        fp_dm_as(&mut device.sub, lhs, rhs, FpBinaryOp::DivF)
    }
}

impl<'a, 'b, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        div_vrf(&mut device.main, lhs.view(), rhs)
    }
}

impl<'a, 'b, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M>
    Module<(&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>)>
    for Target<Divide, DmTensor<DstD, X, C, S, E>, Direct<Sub>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'a DmTensor<D, X, C, S, E>, &'b VrfTensor<f32, X, C, S, Y>),
    ) -> Self::Output {
        div_vrf(&mut device.sub, lhs.view(), rhs)
    }
}

impl<
    'a,
    'b,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    RowE: M + 'static,
    ColE: M + 'static,
    Pad: Count + 'static,
    const KIND: PaddingKind,
    Y: M,
>
    Module<(
        DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
        &'b VrfTensor<f32, X, C, S, Y>,
    )> for Target<Divide, DmTensor<DstD, X, C, S, Pair<RowE, ColE>>, Direct<Main>>
{
    type Output = DmTensor<DstD, X, C, S, Pair<RowE, ColE>>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
            &'b VrfTensor<f32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        div_padded_vrf(&mut device.main, lhs, rhs)
    }
}

impl<
    'a,
    'b,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    RowE: M + 'static,
    ColE: M + 'static,
    Pad: Count + 'static,
    const KIND: PaddingKind,
    Y: M,
>
    Module<(
        DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
        &'b VrfTensor<f32, X, C, S, Y>,
    )> for Target<Divide, DmTensor<DstD, X, C, S, Pair<RowE, ColE>>, Direct<Sub>>
{
    type Output = DmTensor<DstD, X, C, S, Pair<RowE, ColE>>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            DmTensorView<'a, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
            &'b VrfTensor<f32, X, C, S, Y>,
        ),
    ) -> Self::Output {
        div_padded_vrf(&mut device.sub, lhs, rhs)
    }
}

/// Fused elementwise `a * scale + b` with a VRF scale operand, widened to FP32 and rounded once.
#[derive(Clone, Copy, Debug, Default, DeviceSend)]
pub struct ScaleAdd;

impl<'a, 'b, 'c, D: Float, X: M, C: M, S: M, E: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<D, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<D, X, C, S, E>,
    )> for ScaleAdd
{
    type Output = DmTensor<D, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<D, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<D, X, C, S, E>,
        ),
    ) -> Self::Output {
        scale_add(&mut device.main, a, scale, b)
    }
}

impl<'a, 'b, 'c, InD: Float, DstD: Float, X: M, C: M, S: M, E: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<InD, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<InD, X, C, S, E>,
    )> for Target<ScaleAdd, DmTensor<DstD, X, C, S, E>, Direct<Main>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<InD, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<InD, X, C, S, E>,
        ),
    ) -> Self::Output {
        scale_add(&mut device.main, a, scale, b)
    }
}

impl<'a, 'b, 'c, InD: Float, DstD: Float, X: M, C: M, S: M, E: ConstMapping + 'static, Y: M>
    Module<(
        &'a DmTensor<InD, X, C, S, E>,
        &'b VrfTensor<f32, X, C, S, Y>,
        &'c DmTensor<InD, X, C, S, E>,
    )> for Target<ScaleAdd, DmTensor<DstD, X, C, S, E>, Direct<Sub>>
{
    type Output = DmTensor<DstD, X, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (a, scale, b): (
            &'a DmTensor<InD, X, C, S, E>,
            &'b VrfTensor<f32, X, C, S, Y>,
            &'c DmTensor<InD, X, C, S, E>,
        ),
    ) -> Self::Output {
        scale_add(&mut device.sub, a, scale, b)
    }
}

type Shape<R, W> = m![R, W];
type Operands<'a, D, R, W, C, B> = BlockPrefix<
    (
        &'a HbmTensor<D, C, Shape<R, W>>,
        &'a HbmTensor<D, C, Shape<R, W>>,
    ),
    R,
    B,
>;

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Subtract
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

impl<D: super::Float, R: AxisName, W: AxisName, C: M, B: AxisName>
    Module<&Operands<'_, D, R, W, C, B>> for Add
{
    type Output = Live<HbmTensor<D, C, Shape<R, W>>, R>;

    fn forward(&self, device: &mut Device, input: &Operands<'_, D, R, W, C, B>) -> Self::Output {
        let result = Windowed::<Shape<R, W>, Shape<B, W>>::map_windows(
            *input.value(),
            device,
            windows::<R, W, B, _>(input),
            self,
        );
        input.interval().with(result)
    }
}

pub(super) fn fp_dm<const T: Tu, D: Float, X: M, C: M, S: M, E: M + 'static>(
    tu: &mut TuContext<T>,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &DmTensor<D, X, C, S, E>,
    op: FpBinaryOp,
) -> DmTensor<f32, X, C, S, E> {
    fp_dm_as(tu, lhs, rhs, op)
}

fn fp_dm_as<const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static>(
    tu: &mut TuContext<T>,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &DmTensor<D, X, C, S, E>,
    op: FpBinaryOp,
) -> DmTensor<DstD, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    let stream = tu
        .begin_interleaved::<Term, _, _, _, _, _>(lhs.view(), rhs.view())
        .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
        .vector_init()
        .vector_zip::<Term, m![{ E } / 8], m![{ E } / 4], m![{ E } % 4]>(op)
        .vector_final();
    DstD::commit(stream)
}

fn div_vrf<const T: Tu, D: Float, DstD: Float, X: M, C: M, S: M, E: M + 'static, Y: M>(
    tu: &mut TuContext<T>,
    lhs: DmTensorView<'_, D, X, C, S, E>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
) -> DmTensor<DstD, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    let stream = tu
        .begin(lhs)
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
        .vector_fp_div(rhs)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final();
    DstD::commit(stream)
}

fn div_padded_vrf<
    const T: Tu,
    D: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    RowE: M + 'static,
    ColE: M + 'static,
    Pad: Count + 'static,
    const KIND: PaddingKind,
    Y: M,
>(
    tu: &mut TuContext<T>,
    lhs: DmTensorView<'_, D, X, C, S, Pair<RowE, Padding<ColE, Pad, KIND>>>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
) -> DmTensor<DstD, X, C, S, Pair<RowE, ColE>> {
    const { assert!(ColE::SIZE > 0 && ColE::SIZE.is_multiple_of(8)) };
    let stream = tu
        .begin(lhs)
        .fetch::<m![{ RowE }, { ColE } / 8], m![{ ColE } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ RowE }, { ColE } / 8], m![{ ColE } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ RowE }, { ColE } / 4], m![{ ColE } % 4]>()
        .vector_fp_div(rhs)
        .vector_widen_concat::<m![{ RowE }, { ColE } / 8], m![{ ColE } % 8]>()
        .vector_final();
    DstD::commit(stream)
}

pub(super) fn widen<const T: Tu, X: M, C: M, S: M, E: M + 'static>(
    tu: &mut TuContext<T>,
    src: &DmTensor<bf16, X, C, S, E>,
) -> DmTensor<f32, X, C, S, E> {
    tu.begin(src.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

pub(super) fn fp_vrf<const T: Tu, D: Float, X: M, C: M, S: M, E: M + 'static, Y: M>(
    tu: &mut TuContext<T>,
    lhs: &DmTensor<D, X, C, S, E>,
    rhs: &VrfTensor<f32, X, C, S, Y>,
    op: FpBinaryOp,
) -> DmTensor<f32, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    tu.begin(lhs.view())
        .fetch::<m![{ E } / 8], m![{ E } % 8]>()
        .fetch_cast::<f32>()
        .collect::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_init()
        .vector_intra_slice_tag(TagMode::Zero)
        .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
        .vector_fp_binary(op, rhs)
        .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
        .vector_final()
        .commit_trim::<m![{ E } % 8]>()
        .commit()
}

const fn innermost_divisible(map: ConstMap, factor: usize) -> bool {
    let Some((_, tail)) = map.try_split_tail(factor) else {
        return false;
    };
    let mut divisor = 2;
    while divisor < factor {
        if let Some((hi, lo)) = tail.try_split_tail(divisor)
            && !hi.shares_axis(lo)
        {
            return false;
        }
        divisor *= 2;
    }
    true
}

fn scale_add<
    const T: Tu,
    InD: Float,
    DstD: Float,
    X: M,
    C: M,
    S: M,
    E: ConstMapping + 'static,
    Y: M,
>(
    tu: &mut TuContext<T>,
    a: &DmTensor<InD, X, C, S, E>,
    scale: &VrfTensor<f32, X, C, S, Y>,
    b: &DmTensor<InD, X, C, S, E>,
) -> DmTensor<DstD, X, C, S, E> {
    const { assert!(E::SIZE > 0 && E::SIZE.is_multiple_of(8)) };
    if const { InD::BITS == 16 && innermost_divisible(E::MAP, 64) } {
        let stream = tu
            .begin_interleaved::<Term, _, _, _, _, _>(a.view(), b.view())
            .fetch::<m![{ E } / 64, Term, { E } % 64 / 16], m![{ E } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 64, Term, { E } % 64 / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 64, { E } % 64 / 8]>()
            .vector_narrow_split::<m![{ E } / 64, { E } % 64 / 4], m![{ E } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale, ())
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ E } / 64, { E } % 64 / 8], m![{ E } % 8]>()
            .vector_final();
        DstD::commit(stream)
    } else if const { InD::BITS == 16 && innermost_divisible(E::MAP, 16) } {
        let stream = tu
            .begin_interleaved::<Term, _, _, _, _, _>(a.view(), b.view())
            .fetch::<m![{ E } / 16, Term], m![{ E } % 16]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 16, Term, { E } % 16 / 8], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 16, { E } % 16 / 8]>()
            .vector_narrow_split::<m![{ E } / 16, { E } % 16 / 4], m![{ E } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale, ())
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ E } / 16, { E } % 16 / 8], m![{ E } % 8]>()
            .vector_final();
        DstD::commit(stream)
    } else {
        let stream = tu
            .begin_interleaved::<Term, _, _, _, _, _>(a.view(), b.view())
            .fetch::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ E } / 8, Term], m![{ E } % 8]>()
            .vector_init()
            .vector_intra_slice_unzip::<Term, m![{ E } / 8]>()
            .vector_narrow_split::<m![{ E } / 4], m![{ E } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), scale, ())
            .vector_fp_zip(FpBinaryOp::AddF)
            .vector_widen_concat::<m![{ E } / 8], m![{ E } % 8]>()
            .vector_final();
        DstD::commit(stream)
    }
}

#[cfg(test)]
mod tests {
    use super::{Add, Subtract};
    use crate::Module;
    use crate::ops::index::scatter::Store;
    use crate::ops::pointwise::subtract::tests::{
        Chips, Host, Part, ReferenceFeatures, rounding_terms,
    };
    use crate::tensor::{live::BlockPrefix, scalar::Value};
    use furiosa_opt_std::{prelude::*, runtime::launch};

    axes![Capacity = 256, Block = 64];
    type Input = Part<Capacity, ReferenceFeatures>;

    #[device(chip = 4)]
    fn arithmetic(
        device: &mut Device,
        (left, right): (&Input, &Input),
        blocks: &Value<Chips>,
        (sum, difference): (&mut Input, &mut Input),
    ) {
        let prefix = BlockPrefix::<(), Capacity, Block>::read(blocks);
        let operands = prefix.with((left, right));
        let added = Add.forward(&mut *device, &operands);
        let subtracted = Subtract.forward(&mut *device, &operands);
        Store.forward(&mut *device, (&prefix.with(added.value()), sum));
        Store.forward(device, (&prefix.with(subtracted.value()), difference));
    }

    /// Every initialized result bit has the ordinary BF16 rounding. NaN source suffixes are
    /// unread, and initialized destination suffixes are unchanged, including an empty prefix.
    #[tokio::test(flavor = "current_thread")]
    async fn computes_and_stores_only_initialized_rows() {
        let _lease = crate::tests::DEVICE.lock().await;
        let mut device = crate::tests::open(arithmetic.topology());
        let elements = Capacity::SIZE * ReferenceFeatures::SIZE;
        let (left, right) = rounding_terms(elements);
        let sentinel = bf16::from_f32(-9.0);
        for rows in [0, 64, 128, 192, Capacity::SIZE] {
            let active = rows * ReferenceFeatures::SIZE;
            let prefix = BlockPrefix::<(), Capacity, Block>::try_over(rows).unwrap();
            let mut source_left = left.clone();
            let mut source_right = right.clone();
            for chip in 0..4 {
                source_left[chip * elements + active..(chip + 1) * elements]
                    .fill(bf16::from_f32(f32::NAN));
                source_right[chip * elements + active..(chip + 1) * elements]
                    .fill(bf16::from_f32(f32::NAN));
            }
            let source_left: Input = Host::<Capacity, ReferenceFeatures>::from_vec(source_left)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let source_right: Input = Host::<Capacity, ReferenceFeatures>::from_vec(source_right)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
            let mut added: Input =
                Host::<Capacity, ReferenceFeatures>::from_vec(vec![sentinel; 4 * elements])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let mut subtracted: Input =
                Host::<Capacity, ReferenceFeatures>::from_vec(vec![sentinel; 4 * elements])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let blocks: Value<Chips> =
                HostTensor::<i32, m![1]>::from_vec([i32::try_from(prefix.blocks()).unwrap()])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            launch(
                arithmetic,
                (
                    &mut device,
                    (&source_left, &source_right),
                    &blocks,
                    (&mut added, &mut subtracted),
                ),
            )
            .await
            .unwrap();
            let added = added
                .to_host::<m![{ Chips }, Capacity, ReferenceFeatures]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            let subtracted = subtracted
                .to_host::<m![{ Chips }, Capacity, ReferenceFeatures]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec();
            for index in 0..4 * elements {
                let initialized = index % elements < active;
                let want_sum = if initialized {
                    bf16::from_f32(left[index].to_f32() + right[index].to_f32())
                } else {
                    sentinel
                };
                let want_difference = if initialized {
                    bf16::from_f32(left[index].to_f32() - right[index].to_f32())
                } else {
                    sentinel
                };
                assert_eq!(
                    added[index].to_bits(),
                    want_sum.to_bits(),
                    "sum at {rows} rows, element {index}"
                );
                assert_eq!(
                    subtracted[index].to_bits(),
                    want_difference.to_bits(),
                    "difference at {rows} rows, element {index}"
                );
            }
        }
    }
}
