//! Elementwise layers: sums, products, scales, casts and ranges.

use crate::Module;
use crate::functional::convolution::image::Vector;
use crate::functional::elementwise::cast::CastTo;
use crate::functional::elementwise::{Rows, add, addcmul, cast, mul};
use crate::functional::normalization::Spread;
use crate::tensor::layout::Single;
use crate::tensor::live::Live;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::{F32, Repeated};
use furiosa_opt_std::prelude::*;
use std::marker::PhantomData;

/// Elementwise sum of two tensors in the same layout.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Add;

impl<'a, 'b, Chips: M, Cluster: M, Slice: M, E: M + 'static>
    Module<(
        DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
        DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
    )> for Add
{
    type Output = DmTensor<f32, Chips, Cluster, Slice, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, Chips, Cluster, Slice, E>,
            DmTensorView<'b, f32, Chips, Cluster, Slice, E>,
        ),
    ) -> Self::Output {
        add(device, (left, right))
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add
{
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        add(device, input)
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Add
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        add(device, (left, right))
    }
}

impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Spread<Hidden, Rows, Chips>,
        &'y Spread<Hidden, Rows, Chips>,
    )> for Add
{
    type Output = Spread<Hidden, Rows, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Spread<Hidden, Rows, Chips>,
            &'y Spread<Hidden, Rows, Chips>,
        ),
    ) -> Self::Output {
        add(device, (lhs, rhs))
    }
}

/// Both terms are the same rows of one launch, all of them or one span; the sum keeps their live
/// rows.
impl<'x, 'y, Hidden: AxisName, Rows: AxisName, Chips: M + 'static>
    Module<(
        &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
        &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
    )> for Add
{
    type Output = Live<Spread<Hidden, Rows, Chips>, Rows>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Live<Spread<Hidden, Rows, Chips>, Rows>,
            &'y Live<Spread<Hidden, Rows, Chips>, Rows>,
        ),
    ) -> Self::Output {
        lhs.with(self.forward(device, (lhs.value(), rhs.value())))
    }
}

/// Add the second term multiplied by a broadcast gate per channel.
impl<W: AxisName, R: AxisName>
    Module<(
        &HbmTensor<f32, m![1], m![R, W]>,
        &HbmTensor<f32, m![1], m![R, W]>,
        &Vector<W>,
    )> for Add
{
    type Output = HbmTensor<f32, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<f32, m![1], m![R, W]>,
            &HbmTensor<f32, m![1], m![R, W]>,
            &Vector<W>,
        ),
    ) -> Self::Output {
        todo!("NPU residual addition with a broadcast per-channel gate")
    }
}

impl<D: Scalar, W: AxisName, R: AxisName>
    Module<(
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<f32, m![1], m![1]>,
    )> for Add
{
    type Output = HbmTensor<D, m![1], m![R, W]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<D, m![1], m![R, W]>,
            &HbmTensor<f32, m![1], m![1]>,
        ),
    ) -> Self::Output {
        todo!("NPU residual addition with a broadcast scalar gate")
    }
}

/// `x + gate * branch` per row of an FP32 residual and a BF16 branch, FP32 inside and out.
impl<W: AxisName, R: AxisName, Chips: M>
    Module<(
        &HbmTensor<f32, Chips, m![R, W]>,
        &HbmTensor<bf16, Chips, m![R, W]>,
        &HbmTensor<f32, Chips, m![Single, W]>,
    )> for Add
{
    type Output = HbmTensor<f32, Chips, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &HbmTensor<f32, Chips, m![R, W]>,
            &HbmTensor<bf16, Chips, m![R, W]>,
            &HbmTensor<f32, Chips, m![Single, W]>,
        ),
    ) -> Self::Output {
        addcmul(device, (input, branch, gate))
    }
}

/// Convert elements to `D` while retaining every logical and physical axis.
#[derive(Clone, Copy, Debug, DeviceSend, Transfer)]
pub struct Convert<D>(pub PhantomData<D>);

impl<D> Convert<D> {
    pub const fn new() -> Self {
        Self(PhantomData)
    }
}

impl<D> Default for Convert<D> {
    fn default() -> Self {
        Self::new()
    }
}

impl<In: Scalar, Out: Scalar, Width: AxisName, Rows: AxisName>
    Module<&HbmTensor<In, m![1], m![Rows, Width]>> for Convert<Out>
{
    type Output = HbmTensor<Out, m![1], m![Rows, Width]>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<In, m![1], m![Rows, Width]>) -> Self::Output {
        todo!("NPU element conversion, with identity conversion elided")
    }
}

impl<In: CastTo<Out>, Out: Scalar, Chips: M, K: M, S: M, E: M + 'static>
    Module<DmTensor<In, Chips, K, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, Chips, K, S, E>;

    fn forward(&self, device: &mut Device, input: DmTensor<In, Chips, K, S, E>) -> Self::Output {
        cast(device, input)
    }
}

impl<
    'a,
    In: CommitScalar<Lane = f32> + FetchCast<f32>,
    Out: CommitScalar<Lane = f32> + FetchCast<f32>,
    X: M,
    C: M,
    S: M,
    E: M + 'static,
> Module<&'a DmTensor<In, X, C, S, E>> for Convert<Out>
{
    type Output = DmTensor<Out, X, C, S, E>;

    fn forward(&self, device: &mut Device, input: &'a DmTensor<In, X, C, S, E>) -> Self::Output {
        cast(device, input)
    }
}

/// Convert decoded image values from [-1, 1] into bounded [0, 1] samples.
#[derive(Clone, Copy, DeviceSend, Transfer)]
pub struct Denormalize;

impl<S: M + 'static> Module<&HbmTensor<f32, m![1], S>> for Denormalize {
    type Output = HbmTensor<f32, m![1], S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<f32, m![1], S>) -> Self::Output {
        const HALF: usize = 0.5_f32.to_bits() as usize;
        const ONE: usize = 1.0_f32.to_bits() as usize;
        addcmul(
            device,
            (F32::<HALF>, input, F32::<HALF>, (F32::<0>, F32::<ONE>)),
        )
    }
}

/// Elementwise product of tensors with identical chip and element mappings.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Multiply;

/// Multiply each contiguous row by its corresponding scalar.
#[derive(Clone, Copy, Default, DeviceSend)]
pub struct RowScale;

/// Multiply a single-chip tensor by an FP32 scalar; the kernel requires eight padded cells.
#[derive(DeviceSend, Transfer)]
pub struct Scale<Factor = HbmTensor<f32, m![1], m![1]>>(pub Factor);

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Scale
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<D, Chips, S>) -> Self::Output {
        todo!("NPU scaling by an unpadded scalar")
    }
}

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M>
    Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)> for Multiply
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>),
    ) -> Self::Output {
        mul(device, (left, right))
    }
}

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

impl<D: CommitScalar<Lane = f32> + FetchCast<f32>, S: M + 'static, Chips: M + 'static>
    Module<&HbmTensor<D, Chips, S>> for Scale<HbmTensor<f32, Chips, m![1 # 8]>>
{
    type Output = HbmTensor<D, Chips, S>;

    fn forward(&self, device: &mut Device, input: &HbmTensor<D, Chips, S>) -> Self::Output {
        mul(device, (input, Repeated(&self.0)))
    }
}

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
        mul(device, (left, right))
    }
}
