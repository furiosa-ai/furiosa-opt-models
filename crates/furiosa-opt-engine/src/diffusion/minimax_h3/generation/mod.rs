//! Complete H3 execution with model-owned schedules, request state and media conversion.

use super::{State, audio, state, video};
use crate::diffusion::execution::{self, Control, Progress, Request as RequestLifecycle};
use furiosa_opt_models::models::diffusion::minimax_h3::{
    config::Statistics,
    embeddings::{Condition, Latent, Patch},
    packing::{AUDIO_TOKENS, VIDEO_TOKENS},
    video::tiling::{LATENT_SHAPE, OUTPUT_SHAPE},
};
use furiosa_opt_std::prelude::{AxisName, bf16};
use std::{io, sync::Arc};

use sampling::Schedule;
pub use sampling::{Sampling, SchedulePolicy, Solver, TeaCache};
mod sampling;

/// Text conditioning for the compiled text modulation stream (role tag 1 only).
#[derive(Clone)]
pub enum TextInput {
    Tokens(Vec<i32>),
    Encoded {
        hidden_states: Vec<bf16>,
        shape: [usize; 2],
        token_tags: Vec<i64>,
    },
}

impl TextInput {
    pub fn count(&self) -> io::Result<usize> {
        match self {
            Self::Tokens(tokens) => Ok(tokens.len()),
            Self::Encoded {
                hidden_states,
                shape,
                token_tags,
            } => {
                if *shape != [token_tags.len(), Condition::SIZE]
                    || token_tags.len().checked_mul(Condition::SIZE) != Some(hidden_states.len())
                    || token_tags.iter().any(|&tag| tag != 1)
                {
                    return Err(invalid(
                        "H3 encoded text requires BF16 [tokens,5120] rows with matching text-role token tags (all 1); video-role tag 0 is unsupported",
                    ));
                }
                Ok(token_tags.len())
            }
        }
    }
}

/// Native formatted or precomputed text and independently seeded FP32 video/audio noise.
#[derive(Clone)]
pub struct GenerationInput {
    pub text: TextInput,
    /// Channel-first noise with the compiled video latent shape.
    pub video_noise: Vec<f32>,
    /// Channel-major audio token noise, [2,207,32].
    pub audio_noise: Vec<f32>,
    pub sampling: Sampling,
}

/// Completed channel-first unit-range RGB and stereo 32 kHz waveform.
pub struct GenerationOutput {
    pub video: Vec<f32>,
    pub video_shape: [usize; 5],
    pub audio: Vec<f32>,
    pub audio_shape: [usize; 3],
    pub audio_sample_rate: usize,
    pub fps: usize,
    pub trajectory: Vec<Vec<f32>>,
    pub trajectory_timesteps: Vec<f32>,
}

/// Caller-owned numerical step on the fixed T2VA modality rows.
pub struct ExternalInput {
    pub text: TextInput,
    pub steps: usize,
}

pub struct StepInput {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
    /// Video time, then audio time; values use the native H3 FP32 convention.
    pub times: [f32; 2],
}

pub struct Prediction {
    pub video_velocity: Vec<f32>,
    pub audio_velocity: Vec<f32>,
}

/// Normalized final latent rows; the Engine applies checkpoint statistics and decoding.
pub struct Latents {
    pub video_rows: Vec<f32>,
    pub audio_rows: Vec<f32>,
}

struct Computation {
    owner: Arc<State>,
    state: Option<state::StateLease>,
    prompt: Vec<bf16>,
    tokens: usize,
    positions: Vec<[f64; 3]>,
}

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
                self.computation
                    .state
                    .as_mut()
                    .expect("admitted request")
                    .reset_cache();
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
        let (pixels, waveform) = self.computation.decode(&self.video, &self.audio).await?;
        Ok(GenerationOutput {
            video: pixels,
            video_shape: OUTPUT_SHAPE,
            audio: waveform,
            audio_shape: [1, 2, audio::OUTPUT_SHAPE[2]],
            audio_sample_rate: State::AUDIO_SAMPLE_RATE,
            fps: State::FPS,
            trajectory: self.trajectory.take().unwrap_or_default(),
            trajectory_timesteps: std::mem::take(&mut self.trajectory_timesteps),
        })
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

impl Computation {
    async fn prepare(owner: Arc<State>, text: TextInput) -> io::Result<Self> {
        let count = text.count()?;
        if count == 0 || count > State::MAX_TEXT_TOKENS {
            return Err(invalid(&format!(
                "H3 text must contain 1..={} tokens",
                State::MAX_TEXT_TOKENS
            )));
        }
        let mut state = owner.state().await?;
        state.reset_generation();
        let prompt = match text {
            TextInput::Tokens(tokens) => {
                let (prepared, lease) = owner.core.prepare_text(&tokens).await?;
                let encoded = owner.core.encode(prepared).await?;
                let prompt = owner.core.download_encoded(encoded.finish().await?)?;
                drop(lease);
                prompt
            }
            TextInput::Encoded { hidden_states, .. } => hidden_states,
        };
        Ok(Self {
            owner,
            state: Some(state::StateLease::generation(state)),
            prompt,
            tokens: count,
            positions: positions(count),
        })
    }

    async fn predict(
        &mut self,
        video_rows: &[f32],
        audio_rows: &[f32],
        times: [f32; 2],
        cached: bool,
        decide: impl FnMut(Option<(f32, f32)>) -> io::Result<bool> + Send,
    ) -> io::Result<Prediction> {
        validate_rows(video_rows, audio_rows)?;
        let audio_start = self.tokens;
        let video_start = audio_start + AUDIO_TOKENS;
        let sequence = video_start + VIDEO_TOKENS;
        let mut video = vec![0.0; sequence * Patch::SIZE];
        video[video_start * Patch::SIZE..].copy_from_slice(video_rows);
        let mut audio = vec![0.0; sequence * Latent::SIZE];
        audio[audio_start * Latent::SIZE..video_start * Latent::SIZE].copy_from_slice(audio_rows);
        let input = state::Input {
            text_rows: (0..audio_start).collect(),
            audio_rows: (audio_start..video_start).collect(),
            video_rows: (video_start..sequence).collect(),
            selected_video: (video_start..sequence).collect(),
            bounds: vec![0, sequence, sequence],
            sequence,
            prompt: self.prompt.clone(),
            prompt_shape: [self.tokens, Condition::SIZE],
            positions: self.positions.clone(),
            times,
            video,
            video_shape: [sequence, Patch::SIZE],
            audio,
            audio_shape: [sequence, Latent::SIZE],
            video_mask: vec![true; VIDEO_TOKENS],
            audio_mask: vec![true; AUDIO_TOKENS],
        };
        let state = self
            .state
            .take()
            .ok_or_else(|| invalid("H3 request no longer owns its state"))?;
        let prepared = self.owner.prepare_owned(input, state).await?;
        let output = if cached {
            prepared.forward_cached(decide).await?
        } else {
            prepared.forward().await?
        };
        let (velocities, state) = output.to_host_with_state().await?;
        self.state = Some(state);
        Ok(Prediction {
            video_velocity: velocities.video,
            audio_velocity: velocities.audio,
        })
    }

    async fn decode(
        &mut self,
        video_rows: &[f32],
        audio_rows: &[f32],
    ) -> io::Result<(Vec<f32>, Vec<f32>)> {
        validate_rows(video_rows, audio_rows)?;
        let inputs = self.owner.core.inputs();
        let video = denormalize_video(video_rows, inputs.video().statistics());
        let audio = denormalize_audio(audio_rows, inputs.audio().statistics());
        let (prepared, lease) = self
            .owner
            .core
            .prepare_audio(audio::Latents::new(&[2, 32, 207], &audio)?)
            .await?;
        let waveform = self
            .owner
            .core
            .decode_audio(prepared)
            .await?
            .to_host(self.owner.device())
            .await?;
        drop(lease);
        let (prepared, lease) = self
            .owner
            .core
            .prepare_video(video::Input::new(
                &LATENT_SHAPE,
                video,
                Some(OUTPUT_SHAPE[2]),
                false,
            )?)
            .await?;
        let stream = self.owner.core.decode_video(prepared).await?;
        let mut pixels = self.owner.core.finish_video(stream).await?;
        drop(lease);
        normalize_pixels(&mut pixels);
        self.state.as_mut().expect("admitted request").reset_cache();
        Ok((pixels, waveform))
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
        let (video, audio) = self
            .computation
            .decode(&input.video_rows, &input.audio_rows)
            .await?;
        Ok(GenerationOutput {
            video,
            video_shape: OUTPUT_SHAPE,
            audio,
            audio_shape: [1, 2, audio::OUTPUT_SHAPE[2]],
            audio_sample_rate: State::AUDIO_SAMPLE_RATE,
            fps: State::FPS,
            trajectory: vec![],
            trajectory_timesteps: vec![],
        })
    }
}

fn validate_rows(video: &[f32], audio: &[f32]) -> io::Result<()> {
    if video.len() != VIDEO_TOKENS * Patch::SIZE || audio.len() != AUDIO_TOKENS * Latent::SIZE {
        return Err(invalid("H3 step requires complete video/audio latent rows"));
    }
    Ok(())
}

fn renoise(values: &mut [f32], noise: &[f32], sigma: f32) {
    for (value, &noise) in values.iter_mut().zip(noise) {
        let model = (1.0_f32 - sigma) * *value;
        let random = sigma * noise;
        *value = model + random;
    }
}

fn patchify(values: &[f32]) -> Vec<f32> {
    let [_, channels, depth, height, width] = LATENT_SHAPE;
    let mut rows = Vec::with_capacity(values.len());
    for t in 0..depth {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                for c in 0..channels {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            rows.push(values[((c * depth + t) * height + y + dy) * width + x + dx]);
                        }
                    }
                }
            }
        }
    }
    rows
}

fn unpatchify(rows: &[f32]) -> Vec<f32> {
    unpack(rows, |value, _| value)
}

fn denormalize_video(rows: &[f32], statistics: &Statistics<24>) -> Vec<f32> {
    unpack(rows, |value, c| {
        let scaled = value * statistics.std()[c] as f32;
        scaled + statistics.mean()[c] as f32
    })
}

fn unpack(rows: &[f32], map: impl Fn(f32, usize) -> f32) -> Vec<f32> {
    let [_, channels, depth, height, width] = LATENT_SHAPE;
    let mut values = vec![0.0; rows.len()];
    let mut at = 0;
    for t in 0..depth {
        for y in (0..height).step_by(2) {
            for x in (0..width).step_by(2) {
                for c in 0..channels {
                    for dy in 0..2 {
                        for dx in 0..2 {
                            values[((c * depth + t) * height + y + dy) * width + x + dx] =
                                map(rows[at], c);
                            at += 1;
                        }
                    }
                }
            }
        }
    }
    values
}

fn denormalize_audio(rows: &[f32], statistics: &Statistics<32>) -> Vec<f32> {
    let mut values = vec![0.0; rows.len()];
    for channel in 0..2 {
        for t in 0..207 {
            for c in 0..32 {
                let scaled = rows[(channel * 207 + t) * 32 + c] * statistics.std()[c] as f32;
                values[(channel * 32 + c) * 207 + t] = scaled + statistics.mean()[c] as f32;
            }
        }
    }
    values
}

fn normalize_pixels(values: &mut [f32]) {
    let plane = OUTPUT_SHAPE[2..].iter().product::<usize>();
    for (channel, values) in values.chunks_exact_mut(plane).enumerate() {
        for value in values {
            *value = normalize_pixel(*value, channel);
        }
    }
}

fn normalize_pixel(value: f32, channel: usize) -> f32 {
    let mean = [0.485_f64, 0.456, 0.406][channel];
    let std = [0.229_f64, 0.224, 0.225][channel];
    let reverse_mean = (-mean / std) as f32;
    let reverse_std = (1.0 / std) as f32;
    let shifted = value - reverse_mean;
    (shifted / reverse_std).clamp(0.0, 1.0)
}

fn positions(text: usize) -> Vec<[f64; 3]> {
    let [_, _, depth, height, width] = LATENT_SHAPE;
    let area = ((height * width) as f64).sqrt();
    let axis = |dimension: usize, at: usize| {
        let ratio = dimension as f64 / area;
        let left = (1.0 - ratio) / 2.0;
        let right = left + ratio;
        let interval = (right - left) / (dimension / 2) as f64;
        (left + interval * at as f64) * 32.0
    };
    let mut positions = Vec::with_capacity(text + AUDIO_TOKENS + VIDEO_TOKENS);
    positions.extend((0..text).map(|at| [at as f64, 0.0, 0.0]));
    for channel in 0..2 {
        let edge = if channel == 0 { 0 } else { width / 2 - 1 };
        positions.extend((0..207).map(|at| [text as f64 + at as f64, 0.0, axis(width, edge)]));
    }
    let mut elapsed = 0.0;
    for t in 0..depth {
        for y in 0..height / 2 {
            for x in 0..width / 2 {
                positions.push([text as f64 + elapsed, axis(height, y), axis(width, x)]);
            }
        }
        elapsed += (5.0_f64 / 3.0) * [1.0, 4.0, 4.0, 4.0, 4.0][t % 5];
    }
    positions
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encoded_text_keeps_one_validated_hidden_row_and_tag_per_token() {
        let input = TextInput::Encoded {
            hidden_states: vec![bf16::from_bits(0x3f80); 2 * Condition::SIZE],
            shape: [2, Condition::SIZE],
            token_tags: vec![1, 1],
        };
        assert_eq!(input.count().unwrap(), 2);
        for (shape, tags) in [
            ([2, Condition::SIZE], vec![1]),
            ([2, Condition::SIZE], vec![1, 2]),
            ([2, Condition::SIZE], vec![1, 0]),
            ([2, 1], vec![1, 1]),
        ] {
            let input = TextInput::Encoded {
                hidden_states: vec![bf16::from_bits(0x3f80); 2 * Condition::SIZE],
                shape,
                token_tags: tags,
            };
            assert!(input.count().is_err());
        }
    }

    #[test]
    fn encoded_video_role_is_rejected_instead_of_using_text_modulation() {
        let input = TextInput::Encoded {
            hidden_states: vec![bf16::from_bits(0x3f80); Condition::SIZE],
            shape: [1, Condition::SIZE],
            token_tags: vec![0],
        };
        let error = input.count().unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::InvalidInput);
        assert!(
            error
                .to_string()
                .contains("video-role tag 0 is unsupported")
        );
    }

    #[test]
    fn refinement_restarts_both_modalities_at_their_own_sigmas() {
        let mut video = [1.0, -1.0];
        let mut audio = [4.0, 2.0];
        renoise(&mut video, &[3.0, 1.0], 0.5);
        renoise(&mut audio, &[2.0, 6.0], 0.25);
        assert_eq!(video, [2.0, 0.0]);
        assert_eq!(audio, [3.5, 3.0]);
    }

    #[test]
    fn pixel_reversal_matches_independent_imagenet_normalize_values() {
        let reference = [
            (0.0_f32, [0x3ef851ec, 0x3ee978d5, 0x3ecfdf3b]),
            (0.125_f32, [0x3f037cee, 0x3ef7ced9, 0x3ede45a1]),
            (-1.0_f32, [0x3e83126f, 0x3e6d916a, 0x3e395810]),
            (1.0_f32, [0x3f36c8b4, 0x3f2e147b, 0x3f218936]),
            (0.1_f32, [0x3f0205bc, 0x3ef4f0d8, 0x3edb645a]),
            (0.01_f32, [0x3ef97e13, 0x3eea9e6f, 0x3ed10624]),
        ];
        for (value, channels) in reference {
            for (channel, bits) in channels.into_iter().enumerate() {
                assert_eq!(normalize_pixel(value, channel).to_bits(), bits);
            }
        }
        assert_eq!(normalize_pixel(-100.0, 0), 0.0);
        assert_eq!(normalize_pixel(100.0, 2), 1.0);
    }

    #[test]
    fn patch_order_round_trips_every_channel_and_spatial_corner() {
        let values: Vec<f32> = (0..LATENT_SHAPE.into_iter().product::<usize>())
            .map(|v| v as f32)
            .collect();
        let packed = patchify(&values);
        assert_eq!(unpatchify(&packed), values);
        assert_eq!(packed[0], values[0]);
        assert_eq!(packed[1], values[1]);
        assert_eq!(packed[2], values[LATENT_SHAPE[4]]);
        assert_eq!(
            packed[4],
            values[LATENT_SHAPE[2..].iter().product::<usize>()]
        );
    }
}
