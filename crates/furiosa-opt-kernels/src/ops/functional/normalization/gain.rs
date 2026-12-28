//! Unit gain for an RMS norm whose epsilon is data.

use super::{Rms, Spread, rms_norm};
use crate::{Module, tensor::axis::Single};
use furiosa_opt_std::prelude::*;

/// The FP32 epsilon of a norm whose type does not fix it, in every cell of a padded vector.
pub type Epsilon<Chips = m![1]> = HbmTensor<f32, Chips, m![1 # 8]>;

/// What multiplies each normalized feature, in FP32 before the one rounding to BF16.
pub(crate) trait Gain<Width: AxisName, Chips: M> {
    /// `input / sqrt(mean(input²) + epsilon)` times this gain, per row.
    fn normalize<Rows: AxisName>(
        &self,
        device: &mut Device,
        input: &Spread<Width, Rows, Chips>,
        epsilon: &Epsilon<Chips>,
    ) -> Spread<Width, Rows, Chips>;
}

/// Unit gain: the normalized features themselves.
impl<Width: AxisName, Chips: M> Gain<Width, Chips> for () {
    fn normalize<Rows: AxisName>(
        &self,
        device: &mut Device,
        input: &Spread<Width, Rows, Chips>,
        epsilon: &Epsilon<Chips>,
    ) -> Spread<Width, Rows, Chips> {
        rms_norm::normalize(device, input, epsilon, 1.0_f32)
    }
}

impl<Width: AxisName, Chips: M, Weight: Gain<Width, Chips>>
    Module<&HbmTensor<bf16, Chips, m![Width]>> for Rms<Weight, Epsilon<Chips>>
{
    type Output = HbmTensor<bf16, Chips, m![Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Width]>,
    ) -> Self::Output {
        let input: Spread<Width, Single, Chips> = input.to_dm(&mut device.tdma);
        self.weight
            .normalize(&mut *device, &input, &self.epsilon)
            .to_hbm(&mut device.tdma)
    }
}

impl<Width: AxisName, Rows: AxisName, Chips: M, Weight: Gain<Width, Chips>>
    Module<&HbmTensor<bf16, Chips, m![Rows, Width]>> for Rms<Weight, Epsilon<Chips>>
{
    type Output = HbmTensor<bf16, Chips, m![Rows, Width]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![Rows, Width]>,
    ) -> Self::Output {
        let input: Spread<Width, Rows, Chips> = input.to_dm(&mut device.tdma);
        self.weight
            .normalize(&mut *device, &input, &self.epsilon)
            .to_hbm(&mut device.tdma)
    }
}
