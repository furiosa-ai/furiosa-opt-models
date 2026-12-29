//! Elementwise products: of two tensors, of a tensor and a scalar, and of rows and per-row scalars.

use super::{
    Batch, BatchMut, Extent, Float, Rows, Segment, Slices, SpreadPacket, SpreadTime, Width, Window,
};
use crate::Module;
use crate::ops::normalization::{Chunk, Spread};
use crate::ops::vector;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar;
use furiosa_opt_std::prelude::*;

/// Multiply a single-chip tensor by an FP32 scalar; the kernel requires eight padded cells.
#[derive(DeviceSend, Transfer)]
pub struct Scale<Factor = HbmTensor<f32, m![1], m![1]>>(pub Factor);

impl<D: Float, S: M + 'static, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>> for Scale {
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Default, DeviceSend, Transfer)]
pub struct Multiply;

impl<D: Float, S: M + 'static, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        Window::<S>::combine::<_, true, Chips>(device, left, right)
    }
}

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Default, DeviceSend)]
pub struct RowScale;

impl<D: Scalar, Rows: AxisName, Width: AxisName, Chips: M + 'static>
    Module<(
        &HbmTensor<D, Chips, m![Rows, Width]>,
        &HbmTensor<D, Chips, m![Rows]>,
    )> for RowScale
{
    type Output = HbmTensor<D, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, Chips, m![Rows, Width]>,
            &HbmTensor<D, Chips, m![Rows]>,
        ),
    ) -> Self::Output {
        todo!("NPU multiplication by one scalar per row")
    }
}

impl<D: Float, S: M + 'static, Chips: M + 'static> Module<&HbmTensor<D, Chips, S>>
    for Scale<HbmTensor<f32, Chips, m![1 # 8]>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        Self::rows(device, input, &self.0)
    }
}

/// `input` times the FP32 scalar in the first cell of `factor`, rounded to `D` once.
impl<F: M, Chips: M + 'static> Scale<HbmTensor<f32, Chips, F>> {
    pub(in crate::ops) fn rows<D: Float, S: M + 'static>(
        device: &mut Device,
        input: &HbmTensor<D, Chips, S>,
        factor: &HbmTensor<f32, Chips, F>,
    ) -> HbmTensor<D, Chips, S> {
        let mut result = HbmTensor::<D, Chips, m![{ Width<S> }]>::new();
        for index in 0..S::SIZE / Window::<S>::SIZE {
            let input: Rows<D, S, Chips> =
                unsafe { input.view().reshape::<Chips, m![{ Width<S> }]>() }
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, Batch<S>>(index)
                    .to_dm(&mut device.tdma);
            let scale: DmTensor<f32, Chips, m![1 # 2], Slices<S>, m![1 # 8]> =
                factor.to_dm(&mut device.tdma);
            let scale = scalar::register(device, &scale);
            let output: Rows<f32, S, Chips> = device
            .main
            .begin(input.view())
            .fetch::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .fetch_cast::<f32>()
            .collect::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_init()
            .vector_intra_slice_tag(TagMode::Zero)
            .vector_narrow_split::<m![{ Width<S> } % ({ Segment<S> }) / 4], m![{ Width<S> } % 4]>()
            .vector_fp_binary(FpBinaryOp::MulF(FpMulAlu::Mul0), &scale)
            .vector_widen_concat::<m![{ Width<S> } % ({ Segment<S> }) / 8], m![{ Width<S> } % 8]>()
            .vector_final()
            .commit_trim::<m![{ Width<S> } % 8]>()
            .commit();
            D::narrow(device, output).view().to_hbm_view(
                &mut device.tdma,
                result
                    .view_mut()
                    .tile::<m![{ Width<S> } / ({ Extent<S> })], 1, BatchMut<S>>(index),
            );
        }
        // SAFETY: flattening preserves the contiguous element order.
        unsafe { result.reshape() }
    }
}

// The two factors of a product, read interleaved.
axes![Factors = 2];

/// The FP32 elementwise product of one launch's rows in feature slices, rounded once to BF16, both
/// factors streamed interleaved so no row count fills the registers; it keeps their live rows.
impl<'x, 'y, W: AxisName, R: AxisName, Chips: M + 'static>
    Module<(
        &'x Live<Spread<W, R, Chips>, R>,
        &'y Live<Spread<W, R, Chips>, R>,
    )> for Multiply
{
    type Output = Live<Spread<W, R, Chips>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            &'x Live<Spread<W, R, Chips>, R>,
            &'y Live<Spread<W, R, Chips>, R>,
        ),
    ) -> Self::Output {
        type Time<W, R> = m![R, Factors, W % ({ Symbol<Chunk<W>> }) / 8];
        let stream = device
            .main
            .begin_interleaved::<Factors, _, _, _, _, _>(left.value().view(), right.value().view())
            .fetch::<Time<W, R>, SpreadPacket<W>>()
            .fetch_cast::<f32>()
            .collect::<Time<W, R>, SpreadPacket<W>>()
            .vector_init();
        let value = vector::zip::<
            Factors,
            SpreadTime<W, R>,
            m![R, W % ({ Symbol<Chunk<W>> }) / 4],
            m![W % 4],
            _,
            _,
            _,
            _,
            _,
            _,
        >(stream, FpBinaryOp::MulF(FpMulAlu::Mul0))
        .vector_final()
        .cast::<bf16, m![W % 8 # 16]>()
        .commit_trim::<m![W % 8]>()
        .commit();
        left.with(value)
    }
}
