//! Private Wan compute and solver state; diffusion::runtime owns device and request control.
//!
//! Token IDs include EOS. Initial noise is FP32 in channel, frame, height,
//! width order. The pipeline keeps the prompt, sampler and decoded features
//! on the device until it downloads the completed RGB frames.

use super::{
    denoiser::{Denoiser, Prompts},
    experts, sampling, text, video,
};
use crate::diffusion::execution::{Progress, Request as RequestLifecycle};
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::models::diffusion::wan::{
    attention::Video,
    positions,
    sampling::{Latent, Profile, Steps},
    stages::PatchGrid,
    text::{TokenIds, UMT5EncoderModel},
    video as vae,
};
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

/// Retain the loaded text encoder, transformer and decoder across requests.
pub(crate) struct State {
    pub(super) experts: experts::Model,
    pub(super) text: UMT5EncoderModel,
    pub(super) decoder: vae::Decoder,
    pub(super) placement: Placement,
}

/// Completed RGB video in frame, height, width, channel order.
pub struct GenerationOutput {
    pub video: Vec<bf16>,
    pub shape: [usize; 4],
}

/// Only compiled video profiles can enter the shared execution interface.
#[derive(Clone, Copy, Debug)]
pub enum Frames {
    Short,
    Full,
}

/// A request borrows the original device exclusively through its last VAE launch.
pub struct Request<const FRAMES: usize> {
    pub(super) pipeline: Arc<State>,
    pub(super) device: SharedDevice,
    pub(super) denoiser: Denoiser<vae::LocalPatches<FRAMES>>,
    pub(super) steps: sampling::Schedule,
    pub(super) history: Option<sampling::History<vae::LocalPatches<FRAMES>>>,
    pub(super) latent: Latent<vae::LocalPatches<FRAMES>>,
    pub(super) total: usize,
    pub(super) timesteps: Vec<f32>,
}

impl State {
    pub const FRAMES: [usize; 2] = [9, 81];
    pub const OUTPUT_SIZE: [usize; 2] = [vae::WIDTH, vae::HEIGHT];

    /// The sampler and expert boundary selected by the checkpoint.
    pub fn profile(&self) -> Profile {
        self.experts.profile()
    }

    /// Encode both prompts once, project the timetable with each participating
    /// expert and cache the first expert's prompt keys and values.
    pub async fn prepare<const F: usize>(
        self: &Arc<Self>,
        shared: SharedDevice,
        device: &mut Device,
        prompt: &[u32],
        negative: &[u32],
        noise: &[f32],
        steps: Steps,
    ) -> io::Result<Request<F>> {
        if !Self::FRAMES.contains(&F) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "Wan accepts 9 or 81 frames",
            ));
        }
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
        let first = self.experts.start(device)?;
        let low = self.experts.low();
        let timetable = self.profile().schedule(steps);
        let timesteps = timetable
            .iter()
            .map(|step| step.timestep() as f32)
            .collect();
        let steps = sampling::prepare(
            device,
            timetable,
            &first.stages().conditioning,
            low.as_deref(),
        )
        .await?;
        let prompts = Prompts {
            positive: text::encode(device, &self.text, prompt).await?,
            negative: text::encode(device, &self.text, negative).await?,
            pack,
        };
        let denoiser = Denoiser::new(device, video, prompts, first, low).await?;
        let total = steps.as_slice().len();
        Ok(Request {
            pipeline: Arc::clone(self),
            device: shared,
            denoiser,
            steps,
            history: None,
            latent,
            total,
            timesteps,
        })
    }
}

impl<const F: usize> Request<F> {
    pub(crate) fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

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
        device.with_device(|device| block_on(video::decode(device, &pipeline.decoder, &latent)))
    }
}

impl<const F: usize> RequestLifecycle for Request<F> {
    type Output = GenerationOutput;

    fn progress(&self) -> Progress {
        Progress {
            completed: self.total - self.steps.as_slice().len(),
            total: self.total,
        }
    }

    async fn step(&mut self) -> io::Result<()> {
        let device = self.device.clone();
        device.with_device(|device| block_on(Request::step(self, device)))
    }

    async fn decode(self) -> io::Result<GenerationOutput> {
        Ok(GenerationOutput {
            video: Request::decode(self).await?,
            shape: [F, vae::HEIGHT, vae::WIDTH, vae::RGB_CHANNELS],
        })
    }
}
