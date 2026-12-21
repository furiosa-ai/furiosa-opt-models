//! The Wan T2V block and the request operands lent to its device call.

use super::attention::{self, Prompt, PromptPack, Rows, Video};
use super::residual::{self, AdaptiveNorm, GatedNorm};
use super::stages::{BlockModulation, Timestep};
use crate::load::Load;
use crate::modules::diffusion::Modulated;
use crate::tensor::memory::{Hbm, Memory, residency::Residency};
use crate::{Module, Op};
use feed_forward::FeedForward;
use furiosa_opt_std::prelude::*;

/// Gated self-attention, normalized cross-attention and the gated feed-forward branch.
///
/// Source: https://github.com/huggingface/diffusers/blob/f27949dad9f88a34eb22ff80956bbbb940cdbd2b/src/diffusers/models/transformers/transformer_wan.py
#[derive(DeviceSend, Load, Residency)]
#[residency(memory(X))]
pub struct Block<X: Memory = Hbm> {
    scale_shift_table: BlockModulation<X>,
    #[load(rename = "attn1")]
    self_attention: attention::VideoWeights<X>,
    #[load(rename = "norm2")]
    cross_norm: GatedNorm<X>,
    #[load(rename = "attn2")]
    cross_attention: attention::CrossWeights<X>,
    #[load(rename = "ffn")]
    feed_forward: FeedForward<super::Chips, X>,
}

/// Local row order, prompt keys and values, and the two residuals' modulation.
#[derive(DeviceSend)]
pub struct Condition<'a, R: AxisName> {
    pub video: &'a Video<R>,
    pub prompt: &'a Prompt,
    pub timestep: &'a Timestep,
}

/// Prepare the prompt K/V once for all steps of a CFG branch.
impl Op<(&Rows<attention::PromptRows>, &PromptPack)> for Block {
    type Output = Prompt;

    fn forward(
        &self,
        device: &mut Device,
        (prompt, pack): (&Rows<attention::PromptRows>, &PromptPack),
    ) -> Prompt {
        Op::forward(&self.cross_attention, device, (prompt, pack))
    }
}

impl<R: AxisName> Module<&Rows<R>, Condition<'_, R>, &mut ()> for Block {
    type Output = Rows<R>;

    fn forward(
        &self,
        device: &mut Device,
        condition: Condition<'_, R>,
        _: &mut (),
        input: &Rows<R>,
    ) -> Self::Output {
        let Condition {
            video,
            prompt,
            timestep,
        } = condition;
        let shifts = Op::forward(&self.scale_shift_table, device, timestep);
        // Both residuals also produce the next branch's normalized input from
        // the same SRAM tile, before either result returns to HBM.
        let (hidden, normalized) = Modulated(AdaptiveNorm, &self.self_attention, &self.cross_norm)
            .forward(
                device,
                video,
                &mut (),
                (input, (&shifts.self_norm, &shifts.self_gate)),
            );
        let cross = Module::forward(&self.cross_attention, device, prompt, &mut (), &normalized);
        let (hidden, normalized) =
            residual::residual_and_norm(device, &hidden, &cross, &shifts.ffn_norm);
        let ffn = self.feed_forward.forward(device, (), &mut (), &normalized);
        residual::gated_residual(device, &hidden, &ffn, &shifts.ffn_gate)
    }
}

mod feed_forward {
    //! Wan's token-local feed-forward sublayer.

    use super::super::{Chips, Expanded, Hidden};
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
}
