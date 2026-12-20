//! Wan request preparation and decoding over the common diffusion lifecycle.

pub use types::{Frames, GenerationInput, GenerationOutput};

use super::{
    State,
    denoiser::{Denoiser, Prompts},
    text, video,
};
use crate::diffusion::execution::{Control, Progress, Request as RequestLifecycle};
use crate::residency::{SharedDevice, block_on};
use furiosa_opt_models::models::diffusion::wan::{
    denoiser::{attention::Video, positions, stages::PatchGrid},
    sampling::{Latent, Steps},
    text::TokenIds,
    video as vae,
};
use furiosa_opt_std::prelude::*;
use std::{io, sync::Arc};

mod sampling;
mod types;

/// One Wan execution; compiled frame specialization stays inside the model implementation.
pub(in crate::diffusion) struct Execution {
    request: FrameRequest,
}

enum FrameRequest {
    Short(Request<{ Frames::SHORT }>),
    Full(Request<{ Frames::FULL }>),
}

/// A request borrows the bound device exclusively through its last VAE launch.
struct Request<const FRAMES: usize> {
    pub(super) pipeline: Arc<State>,
    pub(super) device: SharedDevice,
    pub(super) denoiser: Denoiser<vae::LocalPatches<FRAMES>>,
    pub(super) steps: sampling::Schedule,
    pub(super) history: Option<sampling::History<vae::LocalPatches<FRAMES>>>,
    pub(super) latent: Latent<vae::LocalPatches<FRAMES>>,
    pub(super) total: usize,
    pub(super) timesteps: Vec<f32>,
}

impl Execution {
    pub(in crate::diffusion) fn prepare<C: Control>(
        model: &Arc<State>,
        shared: SharedDevice,
        input: GenerationInput,
        control: &mut C,
    ) -> io::Result<Self> {
        let steps = Steps::try_from(
            input
                .steps
                .unwrap_or_else(|| model.profile().default_steps()),
        )?;
        control.checkpoint(Progress {
            completed: 0,
            total: model.profile().schedule(steps).len(),
        })?;
        let request = shared.with_device(|device| {
            block_on(async {
                Ok(match input.frames {
                    Frames::Short => FrameRequest::Short(
                        model
                            .prepare::<{ Frames::SHORT }>(
                                shared.clone(),
                                device,
                                &input.prompt,
                                &input.negative_prompt,
                                &input.noise,
                                steps,
                            )
                            .await?,
                    ),
                    Frames::Full => FrameRequest::Full(
                        model
                            .prepare::<{ Frames::FULL }>(
                                shared.clone(),
                                device,
                                &input.prompt,
                                &input.negative_prompt,
                                &input.noise,
                                steps,
                            )
                            .await?,
                    ),
                })
            })
        })?;
        Ok(Self { request })
    }

    pub(in crate::diffusion) fn timesteps(&self) -> &[f32] {
        match &self.request {
            FrameRequest::Short(request) => request.timesteps(),
            FrameRequest::Full(request) => request.timesteps(),
        }
    }
}

impl RequestLifecycle for Execution {
    type Output = GenerationOutput;

    fn progress(&self) -> Progress {
        match &self.request {
            FrameRequest::Short(request) => request.progress(),
            FrameRequest::Full(request) => request.progress(),
        }
    }

    async fn step(&mut self) -> io::Result<()> {
        match &mut self.request {
            FrameRequest::Short(request) => RequestLifecycle::step(request).await,
            FrameRequest::Full(request) => RequestLifecycle::step(request).await,
        }
    }

    async fn decode(self) -> io::Result<GenerationOutput> {
        match self.request {
            FrameRequest::Short(request) => RequestLifecycle::decode(request).await,
            FrameRequest::Full(request) => RequestLifecycle::decode(request).await,
        }
    }
}

impl State {
    /// Encode both prompts once, project the timetable with each participating
    /// expert and cache the first expert's prompt keys and values.
    async fn prepare<const F: usize>(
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

pub(in crate::diffusion) fn canonical(
    output: GenerationOutput,
) -> crate::diffusion::GenerationOutput {
    let [frames, height, width, channels] = output.shape;
    let plane = frames * height * width;
    let mut video = vec![0.0; output.video.len()];
    for (pixel, row) in output.video.chunks_exact(channels).enumerate() {
        for (channel, &value) in row.iter().enumerate() {
            video[channel * plane + pixel] = (f32::from(value) + 1.0) / 2.0;
        }
    }
    crate::diffusion::GenerationOutput {
        video,
        video_shape: [1, channels, frames, height, width],
        audio: None,
        fps: None,
        trajectory: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shared_output_preserves_wan_pixel_order_and_normalizes_once() {
        let raw = [
            -1.0, 0.0, 1.0, 0.5, -0.5, 0.25, -0.25, 0.75, -0.75, 0.125, -0.125, 0.0,
        ];
        let output = canonical(GenerationOutput {
            video: raw.into_iter().map(bf16::from_f32).collect(),
            shape: [2, 1, 2, 3],
        });
        assert_eq!(output.video_shape, [1, 3, 2, 1, 2]);
        assert_eq!(
            output.video,
            [
                0.0, 0.75, 0.375, 0.5625, 0.5, 0.25, 0.875, 0.4375, 1.0, 0.625, 0.125, 0.5
            ]
        );
        assert!(output.audio.is_none() && output.fps.is_none());
    }
}
