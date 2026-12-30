//! A sum whose second term a gate scales.

use crate::Module;
use crate::functional::convolution::image::Vector;
use crate::functional::elementwise::add::add_gated;
use crate::primitives::hardware::layout::Single;
use crate::tensor::memory::{Rows, Transfer};
use furiosa_opt_std::prelude::*;

/// Add a residual multiplied by a broadcast scalar or per-channel gate.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct GatedAdd;

impl<W: AxisName, R: AxisName> Module<(&Rows<f32, R, W>, &Rows<f32, R, W>, &Vector<W>)>
    for GatedAdd
{
    type Output = Rows<f32, R, W>;

    fn forward(
        &self,
        _: &mut Device,
        _: (&Rows<f32, R, W>, &Rows<f32, R, W>, &Vector<W>),
    ) -> Self::Output {
        todo!("NPU residual addition with a broadcast per-channel gate")
    }
}

impl<D: Scalar, W: AxisName, R: AxisName>
    Module<(
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<D, m![1], m![R, W]>,
        &HbmTensor<f32, m![1], m![1]>,
    )> for GatedAdd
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
    )> for GatedAdd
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
        add_gated(device, input, branch, gate)
    }
}
