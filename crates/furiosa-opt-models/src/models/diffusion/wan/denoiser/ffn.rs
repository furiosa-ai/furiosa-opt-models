//! Wan's token-local feed-forward sublayer.

use super::{Chips, Expanded, Hidden};
use crate::Module;
use crate::load::Load;
use crate::ops::linear::{
    GroupedBiased,
    rows::grouped::{GeluChunks, Output},
};
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use furiosa_opt_std::prelude::*;

/// Each chip holds both matrices and processes its local rows. Both biases are
/// added to FP32 sums before rounding. The tanh GELU consumes the BF16 up tile
/// in DM and writes consecutive rows of each feature group for the down projection.
///
/// Source: https://github.com/huggingface/diffusers/blob/f27949dad9f88a34eb22ff80956bbbb940cdbd2b/src/diffusers/models/transformers/transformer_wan.py
#[derive(DeviceSend, Load, Residency)]
#[residency(memory(X))]
pub(super) struct FeedForward<C: M + 'static = Chips, X: Memory = Hbm> {
    #[load(rename = "net.0.proj")]
    up: <GroupedBiased<Hidden, Expanded, C> as Residency>::In<X>,
    #[load(rename = "net.2")]
    down: <GroupedBiased<Expanded, Hidden, C> as Residency>::In<X>,
}

impl<R: AxisName, C: M + 'static> Module<&HbmTensor<bf16, C, m![R, Hidden]>, (), &mut ()>
    for FeedForward<C>
{
    type Output = HbmTensor<bf16, C, m![R, Hidden]>;

    fn forward(
        &self,
        device: &mut Device,
        _: (),
        _: &mut (),
        input: &HbmTensor<bf16, C, m![R, Hidden]>,
    ) -> Self::Output {
        let mut activated = GeluChunks::new();
        self.up.project::<R>(device, input, &mut activated);
        let mut output = HbmTensor::new();
        self.down
            .project::<R>(device, &activated, &mut Output(&mut output));
        output
    }
}
