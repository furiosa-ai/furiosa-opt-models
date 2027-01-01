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

impl<'a, 'b, P: M, C: M, S: M, E: M + 'static>
    Module<(
        DmTensorView<'a, f32, P, C, S, E>,
        DmTensorView<'b, f32, P, C, S, E>,
    )> for Add
{
    type Output = DmTensor<f32, P, C, S, E>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (
            DmTensorView<'a, f32, P, C, S, E>,
            DmTensorView<'b, f32, P, C, S, E>,
        ),
    ) -> Self::Output {
        add(device, (left, right))
    }
}

impl<D: Float, S: M + 'static, P: M> Module<&(Rows<D, S, P>, Rows<D, S, P>)> for Add {
    type Output = Rows<D, S, P>;

    fn forward(&self, device: &mut Device, input: &(Rows<D, S, P>, Rows<D, S, P>)) -> Self::Output {
        add(device, input)
    }
}

impl<D: Float, S: Cells, P: M> Module<(&HbmTensor<D, P, S>, &HbmTensor<D, P, S>)> for Add {
    type Output = HbmTensor<D, P, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, P, S>, &HbmTensor<D, P, S>),
    ) -> Self::Output {
        add(device, (left, right))
    }
}

impl<'x, 'y, Hidden: AxisName, R: AxisName, P: M + 'static>
    Module<(&'x Spread<Hidden, R, P>, &'y Spread<Hidden, R, P>)> for Add
{
    type Output = Spread<Hidden, R, P>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (&'x Spread<Hidden, R, P>, &'y Spread<Hidden, R, P>),
    ) -> Self::Output {
        add(device, (lhs, rhs))
    }
}

/// Both terms are the same rows of one launch, all of them or one span; the sum keeps their live
/// rows.
impl<'x, 'y, Hidden: AxisName, R: AxisName, P: M + 'static>
    Module<(
        &'x Live<Spread<Hidden, R, P>, R>,
        &'y Live<Spread<Hidden, R, P>, R>,
    )> for Add
{
    type Output = Live<Spread<Hidden, R, P>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (lhs, rhs): (
            &'x Live<Spread<Hidden, R, P>, R>,
            &'y Live<Spread<Hidden, R, P>, R>,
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
impl<W: AxisName, R: AxisName, P: M>
    Module<(
        &HbmTensor<f32, P, m![R, W]>,
        &HbmTensor<bf16, P, m![R, W]>,
        &HbmTensor<f32, P, m![Single, W]>,
    )> for Add
{
    type Output = HbmTensor<f32, P, m![R, W]>;

    fn forward(
        &self,
        device: &mut Device,
        (input, branch, gate): (
            &HbmTensor<f32, P, m![R, W]>,
            &HbmTensor<bf16, P, m![R, W]>,
            &HbmTensor<f32, P, m![Single, W]>,
        ),
    ) -> Self::Output {
        addcmul(device, (input, branch, gate))
    }
}

/// Elementwise product of tensors with identical chip and element mappings, or rows by per-row
/// scalars.
#[derive(Clone, Copy, Debug, Default, DeviceSend, Transfer)]
pub struct Multiply;

impl<D: Float, S: Cells, P: M> Module<(&HbmTensor<D, P, S>, &HbmTensor<D, P, S>)> for Multiply {
    type Output = HbmTensor<D, P, S>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&HbmTensor<D, P, S>, &HbmTensor<D, P, S>),
    ) -> Self::Output {
        mul(device, (left, right))
    }
}

impl<D: Scalar, R: AxisName, Width: AxisName, P: M + 'static>
    Module<(&HbmTensor<D, P, m![R, Width]>, &HbmTensor<D, P, m![R]>)> for Multiply
{
    type Output = HbmTensor<D, P, m![R, Width]>;

    fn forward(
        &self,
        _: &mut Device,
        _: (&HbmTensor<D, P, m![R, Width]>, &HbmTensor<D, P, m![R]>),
    ) -> Self::Output {
        todo!("NPU multiplication by one scalar per row")
    }
}

impl<'x, 'y, W: AxisName, R: AxisName, P: M + 'static>
    Module<(&'x Live<Spread<W, R, P>, R>, &'y Live<Spread<W, R, P>, R>)> for Multiply
{
    type Output = Live<Spread<W, R, P>, R>;

    fn forward(
        &self,
        device: &mut Device,
        (left, right): (&'x Live<Spread<W, R, P>, R>, &'y Live<Spread<W, R, P>, R>),
    ) -> Self::Output {
        mul(device, (left, right))
    }
}
