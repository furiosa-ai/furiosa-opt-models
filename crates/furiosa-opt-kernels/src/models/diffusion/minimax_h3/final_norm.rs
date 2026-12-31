//! The norm before a diffusion head, its shift and scale projected from the time.

use crate::Module;
use crate::functional::normalization::adaptive::Shift;
use crate::functional::normalization::rms_norm;
use crate::functional::shape::packed::Rows;
use crate::tensor::Parameter;
use crate::tensor::memory::Transfer;
use crate::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use std::borrow::Borrow;

/// One modality's final norm: RMS normalization rounded to BF16, then `bf16(n * (1 + scale) +
/// shift)` of its timestep row, `EPSILON` epsilon's FP32 bits and the gain `weight` held as `T`.
#[derive(DeviceSend, Transfer)]
pub struct FinalNorm<
    Width: AxisName,
    const EPSILON: usize,
    X: M = m![1],
    T = HbmTensor<bf16, X, m![Width]>,
> {
    pub weight: Parameter<m![Width], X, T>,
}

impl<'x, 's, R: AxisName, Width: AxisName, const EPSILON: usize, X: M, T>
    Module<(&'x Rows<R, Width, X>, &'s Shift<Width, X>)> for FinalNorm<Width, EPSILON, X, T>
where
    T: Borrow<HbmTensor<bf16, X, m![Width]>>,
{
    type Output = Rows<R, Width, X>;

    fn forward(
        &self,
        device: &mut Device,
        (input, shift): (&'x Rows<R, Width, X>, &'s Shift<Width, X>),
    ) -> Self::Output {
        rms_norm(device, (input, shift, self.weight.tensor(), F32::<EPSILON>))
    }
}
