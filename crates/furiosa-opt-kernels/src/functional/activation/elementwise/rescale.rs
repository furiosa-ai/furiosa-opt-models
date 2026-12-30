//! Affine maps of each element: a scale and a shift, and decoded image values into [0, 1].

use super::{Elements, Rows, Window};
use crate::primitives::hardware::ve::Own;
use crate::primitives::{Map, map};
use furiosa_opt_std::prelude::*;

/// `x / 2 + 1/2` clamped to `[0, 1]`: an image from `[-1, 1]` to unit range.
pub fn denormalize<S: M + 'static>(
    device: &mut Device,
    input: &HbmTensor<f32, m![1], S>,
) -> HbmTensor<f32, m![1], S> {
    Window::<S>::map(device, input, |device, input| {
        map(
            device,
            Map::<Rows<f32, S>, Own<Elements<S>>>::on(|x| {
                x.narrow()
                    .mul(0.5_f32)
                    .add(0.5_f32)
                    .widen()
                    .max(0.0_f32)
                    .min(1.0_f32)
            }),
            input.view(),
        )
    })
}
