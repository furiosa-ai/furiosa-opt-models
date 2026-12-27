//! Affine maps of each element: a scale and a shift, and decoded image values into [0, 1].

use super::{Elements, Rows, Window};
use crate::Module;
use crate::ops::primitives::method::Main;
use crate::ops::primitives::{InOrder, Map};
use furiosa_opt_std::prelude::*;

/// Convert decoded image values from [-1, 1] into bounded [0, 1] samples.
#[derive(DeviceSend)]
pub struct Denormalize;

impl<S: M + 'static> Module<&HbmTensor<f32, m![1], S>> for Denormalize {
    type Output = HbmTensor<f32, m![1], S>;

    /// Each window's `x / 2 + 1 / 2`, then its bounds.
    fn forward(&self, device: &mut Device, input: &HbmTensor<f32, m![1], S>) -> Self::Output {
        Window::<S>::map(device, input, |device, input| {
            Map::<Rows<f32, S>, InOrder<f32, Elements<S>>>::on(Main, |x| {
                x.narrow()
                    .mul(0.5_f32)
                    .add(0.5_f32)
                    .widen()
                    .max(0.0_f32)
                    .min(1.0_f32)
            })
            .forward(device, input.view())
        })
    }
}

/// Apply elementwise `input * scale + shift` with scalar broadcast.
#[derive(DeviceSend)]
pub struct Rescale {
    /// Multiplicative scalar.
    pub scale: HbmTensor<f32, m![1], m![1]>,
    /// Additive scalar.
    pub shift: HbmTensor<f32, m![1], m![1]>,
}

impl<S: M> Module<&HbmTensor<f32, m![1], S>> for Rescale {
    type Output = HbmTensor<f32, m![1], S>;

    fn forward(&self, _: &mut Device, _: &HbmTensor<f32, m![1], S>) -> Self::Output {
        todo!("NPU elementwise input * scale + shift with scalar broadcast")
    }
}
