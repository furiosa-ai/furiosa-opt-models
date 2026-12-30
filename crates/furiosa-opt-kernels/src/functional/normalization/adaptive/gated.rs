//! The gated residual: a branch, times a gate, added to the residual stream.

use crate::Module;
use crate::functional::convolution::image::Vector;
use crate::tensor::memory::{Rows, Transfer};
use furiosa_opt_std::prelude::*;

/// Add a residual multiplied by a broadcast scalar or per-channel gate.
#[derive(Clone, Copy, Default, DeviceSend, Transfer)]
pub struct Add;

impl<W: AxisName, R: AxisName> Module<(&Rows<f32, R, W>, &Rows<f32, R, W>, &Vector<W>)> for Add {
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
