//! Elementwise layers: sums and products.

use crate::Module;
use crate::functional::collective::packed::{Hidden, Partial};
use crate::functional::convolution::image::Vector;
use crate::functional::elementwise::{Rows, add, addcmul, mul};
use crate::functional::normalization::Spread;
use crate::tensor::scalar::Float;
use crate::tensor::{layout::Single, live::Live, memory::Transfer, prelude::*};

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

impl<D: Float, S: M + 'static, Chips: M> Module<&(Rows<D, S, Chips>, Rows<D, S, Chips>)> for Add {
    type Output = Rows<D, S, Chips>;

    fn forward(
        &self,
        device: &mut Device,
        input: &(Rows<D, S, Chips>, Rows<D, S, Chips>),
    ) -> Self::Output {
        add(device, input)
    }
}

impl<D: Float, S: Cells, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Add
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

impl<'x, 'z, R: AxisName, W: AxisName, B: AxisName, const N: usize>
    Module<(&'x Live<Hidden<R, W, N>, R, B>, &'z Partial<R, W, B, N>)> for Add
{
    type Output = Live<Hidden<R, W, N>, R, B>;

    fn forward(
        &self,
        device: &mut Device,
        (residual, partial): (&'x Live<Hidden<R, W, N>, R, B>, &'z Partial<R, W, B, N>),
    ) -> Self::Output {
        add(device, (residual, partial))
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

/// Elementwise product of tensors with identical chip and element mappings, or rows by per-row
/// scalars.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Multiply;

impl<D: Float, S: Cells, Chips: M> Module<(&HbmTensor<D, Chips, S>, &HbmTensor<D, Chips, S>)>
    for Multiply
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
    )> for Multiply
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
