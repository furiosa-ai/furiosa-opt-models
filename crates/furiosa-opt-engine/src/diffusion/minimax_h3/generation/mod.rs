//! Complete H3 execution with model-owned schedules, request state and media conversion.

use super::State;
use crate::diffusion::execution::{Control, Progress, Request as RequestLifecycle};
use computation::{Computation, patchify, unpatchify};
use furiosa_opt_models::models::diffusion::minimax_h3::{
    embeddings::Latent, packing::AUDIO_TOKENS, video::tiling::LATENT_SHAPE,
};
use furiosa_opt_std::prelude::AxisName;
pub use sampling::{Sampling, SchedulePolicy, Solver, TeaCache};
use sampling::{Schedule, renoise};
use std::{io, sync::Arc};
pub use types::{
    ExternalInput, GenerationInput, GenerationOutput, Latents, Prediction, StepInput, TextInput,
};

mod computation;
mod sampling;
mod types;

pub struct External {
    computation: Computation,
    completed: usize,
    total: usize,
    failed: bool,
}

/// One model owner, an exclusive state lease and the complete numerical request state.
pub struct GenerationRequest {
    computation: Computation,
    pending: Option<Prediction>,
    video: Vec<f32>,
    audio: Vec<f32>,
    video_schedule: Schedule,
    audio_schedule: Schedule,
    cache: Option<TeaCache>,
    accumulated: f64,
    completed: usize,
    failed: bool,
    refine_start: Option<usize>,
    first_pass_steps: usize,
    total: usize,
    video_noise: Vec<f32>,
    audio_noise: Vec<f32>,
    trajectory: Option<Vec<Vec<f32>>>,
    trajectory_timesteps: Vec<f32>,
}

impl State {
    pub const VIDEO_NOISE_SHAPE: [usize; 5] = LATENT_SHAPE;
    pub const AUDIO_NOISE_SHAPE: [usize; 3] = [2, 207, 32];
    pub const OUTPUT_SHAPE: [usize; 5] =
        furiosa_opt_models::models::diffusion::minimax_h3::video::tiling::OUTPUT_SHAPE;
    pub const FPS: usize = 24;
    pub const AUDIO_SAMPLE_RATE: usize = 32_000;

    async fn prepare_generation_with_control<C: Control>(
        self: &Arc<Self>,
        input: GenerationInput,
        control: &mut C,
    ) -> io::Result<GenerationRequest> {
        let GenerationInput {
            text,
            video_noise,
            audio_noise,
            sampling,
        } = input;
        let count = text.count()?;
        if count == 0
            || count > Self::MAX_TEXT_TOKENS
            || video_noise.len() != LATENT_SHAPE.into_iter().product::<usize>()
            || audio_noise.len() != AUDIO_TOKENS * Latent::SIZE
        {
            return Err(invalid(&format!(
                "H3 requires 1..={} tokens and the compiled video/audio noise shapes",
                Self::MAX_TEXT_TOKENS
            )));
        }
        if let Some(cache) = &sampling.cache {
            cache.validate()?;
        }
        let shifts = self.core.inputs().config().shifts();
        let video_schedule = Schedule::new(
            sampling.steps,
            sampling.video_shift.unwrap_or(shifts.video()),
            sampling.solver,
            sampling.schedule_policy,
        )?;
        let audio_schedule = Schedule::new(
            sampling.steps,
            sampling.audio_shift.unwrap_or(shifts.audio()),
            sampling.solver,
            sampling.schedule_policy,
        )?;
        if video_schedule.sigmas.len() != audio_schedule.sigmas.len() {
            return Err(invalid("H3 video/audio schedules must have equal length"));
        }
        let first_pass_steps = video_schedule.sigmas.len() - 1;
        let refine_start = sampling
            .refine
            .map(|strength| {
                if !strength.is_finite() || !(0.0 < strength && strength <= 1.0) {
                    return Err(invalid("H3 refinement strength must be in (0,1]"));
                }
                Ok(first_pass_steps
                    - ((strength * first_pass_steps as f64).round_ties_even() as usize).max(1))
            })
            .transpose()?;
        let total = first_pass_steps
            .checked_add(refine_start.map_or(0, |at| first_pass_steps - at))
            .ok_or_else(|| invalid("H3 refinement step count overflows"))?;
        let video = patchify(&video_noise);
        let trajectory = sampling.retain_trajectory.then(|| vec![unpatchify(&video)]);
        control.checkpoint(Progress {
            completed: 0,
            total,
        })?;
        let computation = Computation::prepare(Arc::clone(self), text).await?;
        Ok(GenerationRequest {
            computation,
            pending: None,
            video_noise: video.clone(),
            audio_noise: audio_noise.clone(),
            video,
            audio: audio_noise,
            video_schedule,
            audio_schedule,
            cache: sampling.cache,
            accumulated: 0.0,
            completed: 0,
            failed: false,
            refine_start,
            first_pass_steps,
            total,
            trajectory,
            trajectory_timesteps: vec![],
        })
    }

    pub(crate) async fn prepare<C: Control>(
        self: &Arc<Self>,
        input: GenerationInput,
        control: &mut C,
    ) -> io::Result<GenerationRequest> {
        self.prepare_generation_with_control(input, control).await
    }

    pub(crate) async fn prepare_external(
        self: &Arc<Self>,
        input: ExternalInput,
    ) -> io::Result<External> {
        if input.steps == 0 {
            return Err(invalid(
                "H3 external execution needs at least one prediction",
            ));
        }
        Ok(External {
            computation: Computation::prepare(Arc::clone(self), input.text).await?,
            completed: 0,
            total: input.steps,
            failed: false,
        })
    }
}

impl GenerationRequest {
    pub(crate) fn progress(&self) -> Progress {
        Progress {
            completed: self.completed,
            total: self.total,
        }
    }

    pub(crate) async fn predict(&mut self) -> io::Result<()> {
        if self.failed || self.pending.is_some() || self.completed == self.progress().total {
            return Err(invalid("H3 request is failed or its schedule is exhausted"));
        }
        self.failed = true;
        if self.completed == self.first_pass_steps {
            if let Some(at) = self.refine_start {
                self.video_schedule.restart(at);
                self.audio_schedule.restart(at);
                for (values, noise, sigma) in [
                    (
                        &mut self.video,
                        &self.video_noise,
                        self.video_schedule.sigmas[at],
                    ),
                    (
                        &mut self.audio,
                        &self.audio_noise,
                        self.audio_schedule.sigmas[at],
                    ),
                ] {
                    renoise(values, noise, sigma);
                }
                self.computation.reset_cache()?;
                self.accumulated = 0.0;
            }
        }
        let times = [
            self.video_schedule.timestep(),
            self.audio_schedule.timestep(),
        ];
        let cache = self.cache.as_ref();
        let accumulated = &mut self.accumulated;
        self.pending = Some(
            self.computation
                .predict(&self.video, &self.audio, times, cache.is_some(), |means| {
                    Ok(cache.is_some_and(|cache| cache.decide(accumulated, means)))
                })
                .await?,
        );
        Ok(())
    }

    pub(crate) fn timesteps(&self) -> Vec<f32> {
        let first = &self.video_schedule.sigmas[..self.first_pass_steps];
        first
            .iter()
            .chain(
                self.refine_start
                    .into_iter()
                    .flat_map(|at| first[at..].iter()),
            )
            .map(|sigma| 1.0 - sigma)
            .collect()
    }

    pub(crate) fn latents(&self) -> Latents {
        Latents {
            video_rows: self.video.clone(),
            audio_rows: self.audio.clone(),
        }
    }

    pub(crate) fn prediction(&self) -> io::Result<Prediction> {
        let prediction = self
            .pending
            .as_ref()
            .ok_or_else(|| invalid("H3 has no pending prediction"))?;
        Ok(Prediction {
            video_velocity: prediction.video_velocity.clone(),
            audio_velocity: prediction.audio_velocity.clone(),
        })
    }

    pub(crate) fn advance(&mut self, video_velocity: Option<Vec<f32>>) -> io::Result<()> {
        let mut velocities = self
            .pending
            .take()
            .ok_or_else(|| invalid("H3 advance requires a prediction"))?;
        if let Some(video) = video_velocity {
            if video.len() != self.video.len() {
                return Err(invalid("H3 video prediction has invalid row shape"));
            }
            velocities.video_velocity = video;
        }
        self.trajectory_timesteps
            .push(self.video_schedule.timestep());
        self.video_schedule
            .update(&mut self.video, &velocities.video_velocity)?;
        self.audio_schedule
            .update(&mut self.audio, &velocities.audio_velocity)?;
        if let Some(trajectory) = &mut self.trajectory {
            trajectory.push(unpatchify(&self.video));
        }
        self.completed += 1;
        self.failed = false;
        Ok(())
    }

    pub(crate) async fn decode(mut self) -> io::Result<GenerationOutput> {
        if self.failed || self.pending.is_some() || self.completed != self.progress().total {
            return Err(invalid("H3 sampling is incomplete"));
        }
        let mut output = self.computation.decode(&self.video, &self.audio).await?;
        output.trajectory = self.trajectory.take().unwrap_or_default();
        output.trajectory_timesteps = std::mem::take(&mut self.trajectory_timesteps);
        Ok(output)
    }
}

impl RequestLifecycle for GenerationRequest {
    type Output = GenerationOutput;
    fn progress(&self) -> Progress {
        GenerationRequest::progress(self)
    }
    async fn step(&mut self) -> io::Result<()> {
        self.predict().await?;
        self.advance(None)
    }
    async fn decode(self) -> io::Result<GenerationOutput> {
        GenerationRequest::decode(self).await
    }
}

impl External {
    pub(crate) fn progress(&self) -> Progress {
        Progress {
            completed: self.completed,
            total: self.total,
        }
    }
    pub(crate) async fn predict(
        &mut self,
        input: StepInput,
        mut decide: Option<&mut (dyn FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send)>,
    ) -> io::Result<Prediction> {
        if self.failed || self.completed == self.total {
            return Err(invalid("H3 external schedule is exhausted or failed"));
        }
        self.failed = true;
        let result = self
            .computation
            .predict(
                &input.video_rows,
                &input.audio_rows,
                input.times,
                decide.is_some(),
                |means| decide.as_mut().map_or(Ok(true), |decide| decide(means)),
            )
            .await?;
        self.completed += 1;
        self.failed = false;
        Ok(result)
    }
    pub(crate) async fn decode(mut self, input: Latents) -> io::Result<GenerationOutput> {
        if self.failed || self.completed != self.total {
            return Err(invalid("H3 external sampling is incomplete"));
        }
        self.computation
            .decode(&input.video_rows, &input.audio_rows)
            .await
    }
}

pub(in crate::diffusion) fn canonical(
    output: GenerationOutput,
) -> crate::diffusion::GenerationOutput {
    let shape = if output.trajectory.is_empty() {
        None
    } else {
        let [b, c, t, h, w] = State::VIDEO_NOISE_SHAPE;
        Some([output.trajectory.len(), b, c, t, h, w])
    };
    crate::diffusion::GenerationOutput {
        video: output.video,
        video_shape: output.video_shape,
        audio: Some(crate::diffusion::AudioOutput {
            samples: output.audio,
            shape: output.audio_shape,
            sample_rate: output.audio_sample_rate,
        }),
        fps: Some(output.fps),
        trajectory: shape.map(|shape| crate::diffusion::Trajectory {
            latents: output.trajectory,
            shape,
            timesteps: output.trajectory_timesteps,
        }),
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}
