//! Wan 2.1 T2V 14B, batch one at 832 × 480 on a single four-chip placement.
//!
//! Token IDs include EOS. Initial noise is FP32 in channel, frame, height,
//! width order. The pipeline keeps the prompt, sampler and decoded features
//! on the device until it downloads the completed RGB frames.

use denoiser::{Branch, Denoiser};
use furiosa_opt_models::models::diffusion::wan::{
    Weights,
    attention::Video,
    positions,
    sampling::{Latent, Steps},
    stages::PatchGrid,
    text::TokenIds,
    video as vae,
};
use furiosa_opt_std::prelude::*;
use std::io;

mod denoiser;
mod load;
mod sampling;
mod text;
mod video;

/// Retain the loaded text encoder, transformer and decoder across requests.
pub struct Pipeline {
    weights: Weights,
    placement: Placement,
}

/// A request borrows the original device exclusively through its last VAE launch.
pub struct Request<'a, const FRAMES: usize> {
    pipeline: &'a Pipeline,
    device: &'a mut Device,
    denoiser: Denoiser<vae::LocalPatches<FRAMES>>,
    steps: sampling::Schedule,
    history: Option<sampling::History<vae::LocalPatches<FRAMES>>>,
    latent: Latent<vae::LocalPatches<FRAMES>>,
}

impl Pipeline {
    /// Encode both prompts, cache the two sets of cross-attention K/V and
    /// project the complete scheduler timetable once, before any block runs.
    pub async fn prepare<'a, const F: usize>(
        &'a self,
        device: &'a mut Device,
        prompt: &[u32],
        negative: &[u32],
        noise: &[f32],
        steps: Steps,
    ) -> io::Result<Request<'a, F>> {
        if device.placement() != &self.placement {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Wan must run on the chip and PE placement that holds its weights",
            ));
        }
        let prompt = TokenIds::try_from(prompt)?;
        let negative = TokenIds::try_from(negative)?;
        let grid = PatchGrid::<vae::LocalPatches<F>>::new([
            vae::LocalPatches::<F>::DEPTH,
            vae::LATENT_HEIGHT,
            vae::LATENT_WIDTH,
        ])?;
        let latent = grid
            .pack(noise)?
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let video = Video::upload(device, &grid).await?;
        let pack = positions::prompt(device).await?;
        let weights = &self.weights.transformer;
        let steps = sampling::prepare(device, &weights.stages.conditioning, steps).await?;
        let positive = Branch::prepare(device, &self.weights.text, weights, &pack, prompt).await?;
        let negative =
            Branch::prepare(device, &self.weights.text, weights, &pack, negative).await?;
        let denoiser = Denoiser::new(device, video, positive, negative)?;
        Ok(Request {
            pipeline: self,
            device,
            denoiser,
            steps,
            history: None,
            latent,
        })
    }
}

impl<const F: usize> Request<'_, F> {
    /// Consume the completed request and return clamped RGB in frame, height,
    /// width, channel order. Release the transformer workspace before decoding.
    pub async fn decode(self) -> io::Result<Vec<bf16>> {
        if !self.steps.as_slice().is_empty() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Wan sampling is incomplete",
            ));
        }
        let Self {
            pipeline,
            device,
            latent,
            ..
        } = self;
        drop(self.denoiser);
        video::decode(device, &pipeline.weights.decoder, &latent).await
    }
}
