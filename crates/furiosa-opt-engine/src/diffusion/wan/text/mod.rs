//! UMT5 stage submission on the denoiser's four-chip placement.

use crate::forward_four;
use furiosa_opt_models::models::diffusion::wan::{
    denoiser::stages::PromptInput,
    text::{HiddenRows, Prompt, TokenIds, UMT5EncoderModel},
};
use furiosa_opt_std::prelude::*;
use std::io;

/// Encode the tokenizer's live IDs, including EOS, on the device that loaded the weights.
/// The ready result contains the denoiser's contiguous prompt shards.
pub(super) async fn encode(
    device: &mut Device,
    weights: &UMT5EncoderModel,
    ids: TokenIds<'_>,
) -> io::Result<PromptInput> {
    let prompt = Prompt::upload(device, ids).await?;
    // The embedding gather can write across chips. A launch return gets shared HBM.
    let mut hidden = device
        .launch(
            forward_four,
            (weights.embedding(), (), &mut (), prompt.offsets()),
        )
        .await
        .map_err(io::Error::other)?;
    let mut next = HiddenRows::alloc(device).map_err(io::Error::other)?;
    let unit = weights.unit_norm();

    // Each launch completes before either slot is reused. The SDK retains bound
    // buffers through any accepted launch if this future is dropped while waiting.
    for block in weights.blocks() {
        let input = (&hidden, prompt.key_mask(), unit);
        device
            .launch(forward_four, (block, (), &mut (), input))
            .output(&mut next)
            .await
            .map_err(io::Error::other)?;
        std::mem::swap(&mut hidden, &mut next);
    }

    let input = (&hidden, prompt.output_mask(), unit);
    device
        .launch(forward_four, (weights.final_norm(), (), &mut (), input))
        .await
        .map_err(io::Error::other)
}
