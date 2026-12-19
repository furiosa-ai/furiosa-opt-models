//! Fixed-profile H3 denoising state owned by the reference serving frontend.

use crate::execution::model::VideoPipelineInstance;
use crate::execution::model::h3::layout::H3LatentLayout as H3Input;
use crate::{ServeError, lifecycle::check_lifecycle, request::RequestContext};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

const INFERENCE_STEPS: usize = 50;

/// One video/audio sigma pair for the next H3 model call.
#[derive(Clone, Copy, Debug, PartialEq)]
struct H3DenoiseStep {
    video_sigma: f32,
    video_sigma_next: f32,
    audio_sigma: f32,
    audio_sigma_next: f32,
}

impl H3DenoiseStep {
    const fn video_timestep(self) -> f32 {
        1.0 - self.video_sigma
    }

    const fn audio_timestep(self) -> f32 {
        1.0 - self.audio_sigma
    }
}

/// Request-local H3 Euler state with checkpoint-derived modality shifts.
///
/// The state owns both modality latents and advances them atomically from one model velocity
/// pair. Video values use the model's patchified `[37_296, 96]` row order, and audio values use
/// its packed `[414, 32]` row order. A failed shape or finiteness check leaves sigma position and
/// both latent arrays intact.
pub(super) struct H3DenoiseSchedule {
    video_sigmas: Vec<f32>,
    audio_sigmas: Vec<f32>,
    video: Arc<[f32]>,
    audio: Arc<[f32]>,
    index: usize,
}

impl H3DenoiseSchedule {
    /// Build the pinned 50-step FL2VA state and seeded modality noise from the loaded checkpoint.
    pub(super) async fn new(
        pipeline: &VideoPipelineInstance,
        request_seed: Option<u64>,
    ) -> Result<Self, ServeError> {
        let seed = request_seed.unwrap_or_else(|| rand::rng().next_u64());
        let shifts = pipeline.shifts();
        let video_shift = checked_shift(shifts.video(), "video")?;
        let audio_shift = checked_shift(shifts.audio(), "audio")?;
        let audio_values = H3Input::T2VA_AUDIO_ROWS[0] * H3Input::T2VA_AUDIO_ROWS[1];
        let video_latent_values = H3Input::T2VA_VIDEO_LATENT_SHAPE.into_iter().product();
        let (video_noise, audio_noise) = tokio::task::spawn_blocking(move || {
            let raw_video_noise = standard_normal(seed, video_latent_values, "video")?;
            let video_noise =
                H3Input::pack_t2va_video_latent(&raw_video_noise).map_err(|error| {
                    ServeError::Capacity(format!("H3 video noise layout failed: {error}"))
                })?;
            let audio_noise = standard_normal(seed, audio_values, "audio")?;
            Ok::<_, ServeError>((video_noise, audio_noise))
        })
        .await
        .map_err(|error| ServeError::Internal(format!("H3 noise task failed: {error}")))??;
        Ok(Self {
            video_sigmas: shifted_sigmas(video_shift)?,
            audio_sigmas: shifted_sigmas(audio_shift)?,
            video: Arc::from(video_noise),
            audio: Arc::from(audio_noise),
            index: 0,
        })
    }

    /// Return current sigma/timestep values, or `None` after all 50 denoiser calls.
    fn current(&self) -> Option<H3DenoiseStep> {
        (self.index < INFERENCE_STEPS).then(|| H3DenoiseStep {
            video_sigma: self.video_sigmas[self.index],
            video_sigma_next: self.video_sigmas[self.index + 1],
            audio_sigma: self.audio_sigmas[self.index],
            audio_sigma_next: self.audio_sigmas[self.index + 1],
        })
    }

    /// Apply one paired model velocity and commit both modality states together.
    fn advance(
        &mut self,
        video_velocity: &[f32],
        audio_velocity: &[f32],
    ) -> Result<(), ServeError> {
        let step = self.current().ok_or_else(|| {
            ServeError::Internal("H3 denoise schedule advanced after its final step".into())
        })?;
        let next_video = euler_eta0(
            &self.video,
            video_velocity,
            step.video_sigma,
            step.video_sigma_next,
            "video",
        )?;
        let next_audio = euler_eta0(
            &self.audio,
            audio_velocity,
            step.audio_sigma,
            step.audio_sigma_next,
            "audio",
        )?;
        self.video = next_video.into();
        self.audio = next_audio.into();
        self.index += 1;
        Ok(())
    }

    /// Encode one raw prompt, run all remaining paired denoise steps, and decode both outputs.
    /// Cancellation and deadline are checked between accepted component calls.
    pub(super) async fn generate_latents(
        &mut self,
        pipeline: &VideoPipelineInstance,
        prompt_tokens: &[i32],
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<
        (
            furiosa_opt_engine::diffusion::minimax_h3::Decoded<5>,
            furiosa_opt_engine::diffusion::minimax_h3::Decoded<3>,
        ),
        ServeError,
    > {
        if prompt_tokens.is_empty() {
            return Err(ServeError::InvalidRequest(
                "H3 prompt must contain at least one token".into(),
            ));
        }
        check_lifecycle(cancel, context.deadline())?;
        let prompt_rows = Arc::<[_]>::from(pipeline.encode_text(prompt_tokens).await?);
        check_lifecycle(cancel, context.deadline())?;

        while let Some(step) = self.current() {
            check_lifecycle(cancel, context.deadline())?;
            let video = Arc::clone(&self.video);
            let audio = Arc::clone(&self.audio);
            let times = [step.video_timestep(), step.audio_timestep()];
            let output = pipeline
                .denoise_step(Arc::clone(&prompt_rows), video, audio, times)
                .await?;
            self.advance(&output.video, &output.audio)?;
        }

        check_lifecycle(cancel, context.deadline())?;
        let decoded = pipeline.decode_latents(&self.video, &self.audio).await?;
        check_lifecycle(cancel, context.deadline())?;
        Ok(decoded)
    }
}

fn standard_normal(seed: u64, count: usize, modality: &str) -> Result<Vec<f32>, ServeError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        ServeError::Capacity(format!("H3 {modality} noise allocation failed: {error}"))
    })?;
    let mut random = ChaCha20Rng::seed_from_u64(seed);
    while values.len() < count {
        let u1 = unit_interval(&mut random);
        let u2 = unit_interval(&mut random);
        let radius = (-2.0 * u1.ln()).sqrt();
        let angle = std::f32::consts::TAU * u2;
        values.push(radius * angle.cos());
        if values.len() < count {
            values.push(radius * angle.sin());
        }
    }
    Ok(values)
}

fn unit_interval(random: &mut ChaCha20Rng) -> f32 {
    ((f64::from(random.next_u32()) + 0.5) / 4_294_967_296.0) as f32
}

fn checked_shift(value: f64, modality: &str) -> Result<f32, ServeError> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(ServeError::Config(format!(
            "H3 {modality} sigma shift must be finite, positive, and representable as FP32"
        )));
    }
    Ok(value as f32)
}

fn shifted_sigmas(shift: f32) -> Result<Vec<f32>, ServeError> {
    let mut sigmas = Vec::new();
    sigmas
        .try_reserve_exact(INFERENCE_STEPS + 1)
        .map_err(|error| {
            ServeError::Capacity(format!("H3 sigma schedule allocation failed: {error}"))
        })?;
    let base_step = -1.0_f32 / INFERENCE_STEPS as f32;
    for point in 0..=INFERENCE_STEPS {
        // torch.linspace(1, 0, N + 1, dtype=float32) uses start + index * step.
        let base = 1.0_f32 + point as f32 * base_step;
        let sigma = shift * base / (1.0 + (shift - 1.0) * base);
        if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
            return Err(ServeError::Config(
                "H3 sigma schedule produced an invalid value".into(),
            ));
        }
        if sigmas.last().is_some_and(|previous| sigma >= *previous) {
            return Err(ServeError::Config(
                "H3 sigma schedule must decrease strictly at FP32 precision".into(),
            ));
        }
        sigmas.push(sigma);
    }
    if sigmas.first() != Some(&1.0) || sigmas.last() != Some(&0.0) {
        return Err(ServeError::Config(
            "H3 sigma schedule must span exactly 1.0 to 0.0".into(),
        ));
    }
    Ok(sigmas)
}

fn euler_eta0(
    state: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    modality: &str,
) -> Result<Vec<f32>, ServeError> {
    if state.len() != velocity.len() {
        return Err(ServeError::Device(format!(
            "H3 {modality} velocity has {} values; expected {}",
            velocity.len(),
            state.len()
        )));
    }
    if velocity.iter().any(|value| !value.is_finite()) {
        return Err(ServeError::Device(format!(
            "H3 {modality} velocity contains a non-finite value"
        )));
    }
    let ratio = sigma_next / sigma;
    let mut output = Vec::new();
    output.try_reserve_exact(state.len()).map_err(|error| {
        ServeError::Capacity(format!("H3 {modality} state allocation failed: {error}"))
    })?;
    for (&value, &velocity) in state.iter().zip(velocity) {
        let timestep = 1.0 - sigma;
        let effective_sigma = 1.0 - timestep;
        let denoised = value + effective_sigma * velocity;
        let next = ratio * value + (1.0 - ratio) * denoised;
        if !next.is_finite() {
            return Err(ServeError::Device(format!(
                "H3 {modality} Euler step produced a non-finite value"
            )));
        }
        output.push(next);
    }
    Ok(output)
}
