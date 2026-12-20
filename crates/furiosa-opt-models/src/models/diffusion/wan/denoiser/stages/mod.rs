//! Learned denoiser boundaries for the shared Wan T2V 14B Diffusers transformer.
//!
//! The launch entries share the block's four-chip layout. Video and prompt rows
//! are contiguous across chips, and the boundary coefficients and timestep
//! operands are replicated. The sampler and the head use the same patch order.

use super::Chips;
use super::attention::Rows;
use crate::Op;
use crate::load::{Checkpoint, Context, Load, LoadError};
use crate::ops::linear::{self, Affine};
use furiosa_opt_std::prelude::*;

pub use super::readout::{HeadRows, OutputHead, PatchValues};
pub(super) use conditioning::BlockModulation;
pub(in crate::models::diffusion::wan) use conditioning::StepRows;
pub use conditioning::{
    Conditioning, PromptInput, Schedule, StepInput, TextWidth, Timestep, step_input,
};
pub use patch::{PatchGrid, PatchProjection, PatchRows};

mod conditioning;
mod patch;

/// The learned boundary weights at the transformer's checkpoint root.
/// Load this within the same checkpoint traversal as the blocks and their
/// modulation tables so the full transformer remains subject to name accounting.
#[derive(DeviceSend, Load)]
pub struct Stages {
    #[load(rename = "patch_embedding")]
    pub patch: PatchProjection,
    #[load(rename = "condition_embedder")]
    pub conditioning: Conditioning,
    #[load(rename = "")]
    pub head: OutputHead,
}

impl<R: AxisName> Op<(&Timestep, &Rows<R>)> for OutputHead {
    type Output = HeadRows<R>;

    fn forward(&self, device: &mut Device, (time, hidden): (&Timestep, &Rows<R>)) -> Self::Output {
        self.forward(device, (time.embedding.view(), hidden))
    }
}

/// The reference runs these projections with BF16 coefficients and bias. ViSA
/// adds an FP32 bias to the accumulated sum, so widen the BF16 bias at load time.
#[derive(DeviceSend, Load)]
#[load(tree)]
struct Bf16Projection<I: AxisName, O: AxisName>(linear::Biased<I, O, Chips>);

impl<I: AxisName, O: AxisName> Load<&Checkpoint> for Bf16Projection<I, O> {
    fn load(context: &mut Context<'_>, source: &Checkpoint) -> Result<Self, LoadError> {
        load_projection(context, source, O::SIZE, |cx| HbmTensor::load(cx, source)).map(Self)
    }
}

impl<R: AxisName, I: AxisName, O: AxisName> Op<&HbmTensor<bf16, Chips, m![R, I]>>
    for Bf16Projection<I, O>
{
    type Output = HbmTensor<bf16, Chips, m![R, O]>;

    fn forward(
        &self,
        device: &mut Device,
        input: &HbmTensor<bf16, Chips, m![R, I]>,
    ) -> Self::Output {
        self.0.forward(device, input)
    }
}

/// Load a projection whose bias uses the same BF16 rounding as its weights.
/// The velocity head pads both to the physical output pitch.
pub(super) fn load_projection<I: AxisName, O: AxisName>(
    context: &mut Context<'_>,
    source: &Checkpoint,
    outputs: usize,
    weight: impl FnOnce(&mut Context<'_>) -> Result<HbmTensor<bf16, Chips, m![O, I]>, LoadError>,
) -> Result<linear::Biased<I, O, Chips>, LoadError> {
    context.checkpoint(source, |cx| {
        let weight = cx.field("weight", "weight", weight)?;
        let bias = cx.field("bias", "bias", |cx| {
            let mut bias = cx.floats(source, &[outputs])?;
            for value in &mut bias {
                *value = bf16::from_f32(*value).to_f32();
            }
            bias.resize(O::SIZE, 0.0);
            HbmTensor::load(cx, HostTensor::<f32, m![O]>::from_vec(bias))
        })?;
        Ok(Affine::new(weight, bias))
    })
}
