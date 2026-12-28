//! The gated residual: a branch, times a gate, added to the residual stream.

use crate::Module;
use crate::ops::functional::convolution::image::{Rows, Vector};
use furiosa_opt_std::prelude::*;

/// Add a residual multiplied by a broadcast scalar or per-channel gate.
#[derive(Default, DeviceSend)]
pub struct Add;

impl<W: AxisName, R: AxisName> Module<(&Rows<W, R>, &Rows<W, R>, &Vector<W>)> for Add {
    type Output = Rows<W, R>;

    fn forward(&self, _: &mut Device, _: (&Rows<W, R>, &Rows<W, R>, &Vector<W>)) -> Self::Output {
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
