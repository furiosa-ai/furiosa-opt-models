//! Fixed-profile H3 denoising state owned by the reference serving engine.

use crate::execution::model::H3LatentLayout as H3Input;
use crate::execution::model::H3PipelineInstance;
use crate::{
    EngineError,
    lifecycle::check_lifecycle,
    request::{RequestContext, SigmaShifts},
};
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use tokio_util::sync::CancellationToken;

const AUDIO_NOISE_SEED_DOMAIN: u64 = 0x9E37_79B9_7F4A_7C15;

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
    video: Vec<f32>,
    audio: Vec<f32>,
    video_scratch: Vec<f32>,
    audio_scratch: Vec<f32>,
    video_bytes: Vec<u8>,
    audio_bytes: Vec<u8>,
    index: usize,
    tea_cache: Option<crate::profiles::TeaCacheConfig>,
    cache_state: crate::execution::model::TeaCacheState,
}

impl H3DenoiseSchedule {
    /// Build the requested FL2VA schedule and seeded modality noise.
    pub(super) async fn new(
        pipeline: &H3PipelineInstance,
        request_seed: Option<u64>,
        steps: usize,
        shifts: Option<SigmaShifts>,
        tea_cache: Option<crate::profiles::TeaCacheConfig>,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<Self, EngineError> {
        if !(1..=crate::request::MAX_VIDEO_INFERENCE_STEPS).contains(&steps) {
            return Err(EngineError::InvalidRequest(format!(
                "H3 requires 1..={} inference steps",
                crate::request::MAX_VIDEO_INFERENCE_STEPS
            )));
        }
        let seed = request_seed.unwrap_or_else(|| rand::rng().next_u64());
        let shifts = shifts.unwrap_or_else(|| pipeline.shifts());
        let video_shift = checked_shift(f64::from(shifts.video), "video")?;
        let audio_shift = checked_shift(f64::from(shifts.audio), "audio")?;
        let video_sigmas = sigma_steps(video_shift, steps)?;
        let audio_sigmas = sigma_steps(audio_shift, steps)?;
        let audio_values = H3Input::T2VA_AUDIO_LATENT_SHAPE.into_iter().product();
        let video_latent_values = H3Input::T2VA_VIDEO_LATENT_SHAPE.into_iter().product();
        let noise_cancel = cancel.clone();
        let deadline = context.deadline();
        let (video_noise, audio_noise, video_scratch, audio_scratch, video_bytes, audio_bytes) =
            crate::lifecycle::spawn_blocking(
                cancel,
                context.deadline(),
                "H3 noise initialization task",
                move || {
                    let (video_noise, audio_noise) =
                        initialize_t2va_noise(seed, video_latent_values, audio_values, || {
                            crate::lifecycle::check_lifecycle(&noise_cancel, deadline)
                        })?;
                    let mut video_scratch = Vec::new();
                    video_scratch
                        .try_reserve_exact(video_noise.len())
                        .map_err(|error| {
                            EngineError::Capacity(format!(
                                "H3 video scratch allocation failed: {error}"
                            ))
                        })?;
                    let mut audio_scratch = Vec::new();
                    audio_scratch
                        .try_reserve_exact(audio_noise.len())
                        .map_err(|error| {
                            EngineError::Capacity(format!(
                                "H3 audio scratch allocation failed: {error}"
                            ))
                        })?;
                    let video_bytes = f32_bytes_with_check(&video_noise, || {
                        crate::lifecycle::check_lifecycle(&noise_cancel, deadline)
                    })?;
                    let audio_bytes = f32_bytes_with_check(&audio_noise, || {
                        crate::lifecycle::check_lifecycle(&noise_cancel, deadline)
                    })?;
                    Ok::<_, EngineError>((
                        video_noise,
                        audio_noise,
                        video_scratch,
                        audio_scratch,
                        video_bytes,
                        audio_bytes,
                    ))
                },
            )
            .await?;
        Ok(Self {
            video_sigmas,
            audio_sigmas,
            video: video_noise,
            audio: audio_noise,
            video_scratch,
            audio_scratch,
            video_bytes,
            audio_bytes,
            index: 0,
            tea_cache,
            cache_state: Default::default(),
        })
    }

    /// Return the next sigma pair, or `None` when the configured schedule is exhausted.
    fn current(&self) -> Option<H3DenoiseStep> {
        (self.index + 1 < self.video_sigmas.len()).then(|| H3DenoiseStep {
            video_sigma: self.video_sigmas[self.index],
            video_sigma_next: self.video_sigmas[self.index + 1],
            audio_sigma: self.audio_sigmas[self.index],
            audio_sigma_next: self.audio_sigmas[self.index + 1],
        })
    }

    /// Apply one paired model velocity and commit both modality states together.
    async fn advance(
        &mut self,
        video_velocity: Vec<f32>,
        audio_velocity: Vec<f32>,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<(), EngineError> {
        let step = self.current().ok_or_else(|| {
            EngineError::Internal("H3 denoise schedule advanced after its final step".into())
        })?;
        let video = std::mem::take(&mut self.video);
        let audio = std::mem::take(&mut self.audio);
        let mut video_scratch = std::mem::take(&mut self.video_scratch);
        let mut audio_scratch = std::mem::take(&mut self.audio_scratch);
        let advance_cancel = cancel.clone();
        let deadline = context.deadline();
        let (video, audio, video_scratch, audio_scratch, result) =
            crate::lifecycle::spawn_blocking(
                cancel,
                context.deadline(),
                "H3 denoise step task",
                move || {
                    let video_result = euler_eta0_checked_into(
                        &video,
                        &video_velocity,
                        &mut video_scratch,
                        step.video_sigma,
                        step.video_sigma_next,
                        "video",
                        || crate::lifecycle::check_lifecycle(&advance_cancel, deadline),
                    );
                    let result = match video_result {
                        Err(error) => Err(error),
                        Ok(video_bytes) => {
                            let audio_result = euler_eta0_checked_into(
                                &audio,
                                &audio_velocity,
                                &mut audio_scratch,
                                step.audio_sigma,
                                step.audio_sigma_next,
                                "audio",
                                || crate::lifecycle::check_lifecycle(&advance_cancel, deadline),
                            );
                            match audio_result {
                                Err(error) => Err(error),
                                Ok(audio_bytes) => check_lifecycle(&advance_cancel, deadline)
                                    .map(|()| (video_bytes, audio_bytes)),
                            }
                        }
                    };
                    Ok::<_, EngineError>((video, audio, video_scratch, audio_scratch, result))
                },
            )
            .await?;
        match result {
            Ok((video_bytes, audio_bytes)) => {
                self.video = video_scratch;
                self.audio = audio_scratch;
                self.video_scratch = video;
                self.audio_scratch = audio;
                self.video_bytes = video_bytes;
                self.audio_bytes = audio_bytes;
            }
            Err(error) => {
                self.video = video;
                self.audio = audio;
                self.video_scratch = video_scratch;
                self.audio_scratch = audio_scratch;
                return Err(error);
            }
        }
        self.index += 1;
        Ok(())
    }

    /// Run one tokenized prompt, run all remaining paired denoise steps, and decode both outputs.
    /// Cancellation and deadline are checked between accepted component calls.
    pub(super) async fn generate_latents(
        &mut self,
        pipeline: &mut H3PipelineInstance,
        prompt_tokens: &[i32],
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<
        (
            furiosa_opt_models::Tensor<furiosa_opt_models::host::Dram>,
            furiosa_opt_models::Tensor<furiosa_opt_models::host::Dram>,
        ),
        EngineError,
    > {
        if prompt_tokens.is_empty() {
            return Err(EngineError::InvalidRequest(
                "H3 prompt must contain at least one token".into(),
            ));
        }
        check_lifecycle(cancel, context.deadline())?;
        let prompt_rows = pipeline.encode_text(prompt_tokens).await?;
        check_lifecycle(cancel, context.deadline())?;

        while let Some(step) = self.current() {
            check_lifecycle(cancel, context.deadline())?;
            let video_bytes = std::mem::take(&mut self.video_bytes);
            let audio_bytes = std::mem::take(&mut self.audio_bytes);
            let times = [step.video_timestep(), step.audio_timestep()];
            let output = pipeline
                .denoise_step(
                    &prompt_rows,
                    video_bytes,
                    audio_bytes,
                    times,
                    self.tea_cache.as_ref(),
                    &mut self.cache_state,
                    context,
                    cancel,
                )
                .await?;
            self.advance(output.0, output.1, context, cancel).await?;
        }

        check_lifecycle(cancel, context.deadline())?;
        drop(prompt_rows);
        let decoded = pipeline
            .decode_latents(
                std::mem::take(&mut self.video),
                std::mem::take(&mut self.audio),
                context,
                cancel,
            )
            .await?;
        check_lifecycle(cancel, context.deadline())?;
        Ok(decoded)
    }
}

fn standard_normal_checked(
    seed: u64,
    count: usize,
    modality: &str,
    mut check: impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<f32>, EngineError> {
    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|error| {
        EngineError::Capacity(format!("H3 {modality} noise allocation failed: {error}"))
    })?;
    let mut random = ChaCha20Rng::seed_from_u64(seed);
    while values.len() < count {
        if values.len() % 16_384 == 0 {
            check()?;
        }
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

fn initialize_t2va_noise(
    seed: u64,
    video_values: usize,
    audio_values: usize,
    mut check: impl FnMut() -> Result<(), EngineError>,
) -> Result<(Vec<f32>, Vec<f32>), EngineError> {
    let raw_video = standard_normal_checked(seed, video_values, "video", &mut check)?;
    check()?;
    let video = H3Input::pack_t2va_video_latent_with_check(&raw_video, &mut check)?;
    check()?;
    // Keep request seeds reproducible while domain-separating the modality streams.
    let audio_seed = seed ^ AUDIO_NOISE_SEED_DOMAIN;
    let raw_audio = standard_normal_checked(audio_seed, audio_values, "audio", &mut check)?;
    let audio = H3Input::pack_t2va_audio_latent(&raw_audio)
        .map_err(|error| EngineError::Capacity(format!("H3 audio noise layout failed: {error}")))?;
    check()?;
    Ok((video, audio))
}

fn unit_interval(random: &mut ChaCha20Rng) -> f32 {
    ((f64::from(random.next_u32()) + 0.5) / 4_294_967_296.0) as f32
}

fn checked_shift(value: f64, modality: &str) -> Result<f32, EngineError> {
    if !value.is_finite() || value <= 0.0 || value > f64::from(f32::MAX) {
        return Err(EngineError::Config(format!(
            "H3 {modality} sigma shift must be finite, positive, and representable as FP32"
        )));
    }
    Ok(value as f32)
}

fn sigma_steps(shift: f32, steps: usize) -> Result<Vec<f32>, EngineError> {
    let mut sigmas = Vec::new();
    let points = steps
        .checked_add(1)
        .ok_or_else(|| EngineError::Capacity("H3 step count overflows".into()))?;
    sigmas.try_reserve_exact(points).map_err(|error| {
        EngineError::Capacity(format!("H3 sigma schedule allocation failed: {error}"))
    })?;
    let base_step = -1.0_f32 / steps as f32;
    for point in 0..=steps {
        // torch.linspace(1, 0, N + 1, dtype=float32) uses start + index * step.
        let base = if point == steps {
            0.0
        } else {
            1.0_f32 + point as f32 * base_step
        };
        let sigma = shift * base / (1.0 + (shift - 1.0) * base);
        if !sigma.is_finite() || !(0.0..=1.0).contains(&sigma) {
            return Err(EngineError::Config(
                "H3 sigma schedule produced an invalid value".into(),
            ));
        }
        if sigmas.last().is_some_and(|previous| sigma >= *previous) {
            return Err(EngineError::Config(
                "H3 sigma schedule must decrease strictly at FP32 precision".into(),
            ));
        }
        sigmas.push(sigma);
    }
    if sigmas.first() != Some(&1.0) || sigmas.last() != Some(&0.0) {
        return Err(EngineError::Config(
            "H3 sigma schedule must span exactly 1.0 to 0.0".into(),
        ));
    }
    Ok(sigmas)
}

#[cfg(test)]
fn euler_eta0(
    state: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    modality: &str,
) -> Result<(Vec<f32>, Vec<u8>), EngineError> {
    euler_eta0_checked(state, velocity, sigma, sigma_next, modality, || Ok(()))
}

#[cfg(test)]
fn euler_eta0_checked(
    state: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    modality: &str,
    check: impl FnMut() -> Result<(), EngineError>,
) -> Result<(Vec<f32>, Vec<u8>), EngineError> {
    let mut output = Vec::new();
    let bytes = euler_eta0_checked_into(
        state,
        velocity,
        &mut output,
        sigma,
        sigma_next,
        modality,
        check,
    )?;
    Ok((output, bytes))
}

fn euler_eta0_checked_into(
    state: &[f32],
    velocity: &[f32],
    output: &mut Vec<f32>,
    sigma: f32,
    sigma_next: f32,
    modality: &str,
    mut check: impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<u8>, EngineError> {
    if state.len() != velocity.len() {
        return Err(EngineError::Device(format!(
            "H3 {modality} velocity has {} values; expected {}",
            velocity.len(),
            state.len()
        )));
    }
    let ratio = sigma_next / sigma;
    output.clear();
    output.try_reserve_exact(state.len()).map_err(|error| {
        EngineError::Capacity(format!("H3 {modality} state allocation failed: {error}"))
    })?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(state.len().saturating_mul(4))
        .map_err(|error| {
            EngineError::Capacity(format!("H3 {modality} upload allocation failed: {error}"))
        })?;
    for (index, (&value, &velocity)) in state.iter().zip(velocity).enumerate() {
        if index % 16_384 == 0 {
            check()?;
        }
        if !velocity.is_finite() {
            return Err(EngineError::Device(format!(
                "H3 {modality} velocity contains a non-finite value"
            )));
        }
        let timestep = 1.0 - sigma;
        let effective_sigma = 1.0 - timestep;
        let denoised = value + effective_sigma * velocity;
        let next = ratio * value + (1.0 - ratio) * denoised;
        if !next.is_finite() {
            return Err(EngineError::Device(format!(
                "H3 {modality} Euler step produced a non-finite value"
            )));
        }
        output.push(next);
        bytes.extend_from_slice(&next.to_le_bytes());
    }
    Ok(bytes)
}

#[cfg(test)]
fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn f32_bytes_with_check(
    values: &[f32],
    mut check: impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<u8>, EngineError> {
    let byte_count = values
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| EngineError::Capacity("H3 noise byte length overflows".into()))?;
    let mut bytes = Vec::new();
    bytes.try_reserve_exact(byte_count).map_err(|error| {
        EngineError::Capacity(format!("H3 noise byte allocation failed: {error}"))
    })?;
    for chunk in values.chunks(16_384) {
        check()?;
        for value in chunk {
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    check()?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pin independent modality streams and verify audio channel/time/feature row mapping.
    #[test]
    fn seeded_noise_matches_modality_fixtures_and_audio_layout() {
        let seed = 42;
        let video_values = H3Input::T2VA_VIDEO_LATENT_SHAPE.into_iter().product();
        let audio_values = H3Input::T2VA_AUDIO_LATENT_SHAPE.into_iter().product();
        let video = standard_normal_checked(seed, video_values, "video", || Ok(())).unwrap();
        let audio_seed = seed ^ AUDIO_NOISE_SEED_DOMAIN;
        let raw_audio =
            standard_normal_checked(audio_seed, audio_values, "audio", || Ok(())).unwrap();
        let expected_video = [
            -0.582_958_34,
            -0.051_594_34,
            -0.802_405_9,
            0.507_817_4,
            2.913_749,
            2.056_413_4,
            0.344_122_44,
            0.602_577_3,
        ];
        let expected_audio = [
            -0.096_783_6,
            -1.569_388_9,
            0.610_184_1,
            -1.463_040_5,
            0.032_027_22,
            -0.664_066_97,
            -1.750_019,
            -0.974_124_5,
        ];
        for (actual, expected) in video.iter().zip(expected_video) {
            assert!((*actual - expected).abs() < 1e-6);
        }
        for (actual, expected) in raw_audio.iter().zip(expected_audio) {
            assert!((*actual - expected).abs() < 1e-6);
        }
        assert_ne!(
            &video[..expected_audio.len()],
            &raw_audio[..expected_audio.len()]
        );
        let (packed_video, packed_audio) =
            initialize_t2va_noise(seed, video_values, audio_values, || Ok(())).unwrap();
        assert_eq!(packed_video[0], expected_video[0]);
        assert_eq!(packed_audio[0], expected_audio[0]);
        let audio = H3Input::pack_t2va_audio_latent(&raw_audio).unwrap();
        for &(channel, feature, time) in &[(0, 0, 0), (0, 31, 206), (1, 17, 103), (1, 31, 206)] {
            let source = (channel * 32 + feature) * 207 + time;
            let row = (channel * 207 + time) * 32 + feature;
            assert_eq!(audio[row], raw_audio[source]);
        }
    }

    #[test]
    fn non_power_of_two_step_counts_keep_exact_schedule_endpoints() {
        let sigmas = sigma_steps(3.0, 41).unwrap();
        assert_eq!(sigmas.len(), 42);
        assert_eq!(sigmas.first(), Some(&1.0));
        assert_eq!(sigmas.last(), Some(&0.0));
        assert!(sigmas.windows(2).all(|pair| pair[0] > pair[1]));
    }

    #[test]
    fn request_steps_preserve_shifted_endpoints_and_atomic_euler_updates() {
        let sigmas = sigma_steps(3.0, 4).unwrap();
        assert_eq!(sigmas.len(), 5);
        assert_eq!(sigmas[0], 1.0);
        assert_eq!(sigmas[4], 0.0);
        assert!(sigmas.windows(2).all(|pair| pair[0] > pair[1]));
        assert_eq!(sigmas, vec![1.0, 0.9, 0.75, 0.5, 0.0]);
        assert_eq!(
            euler_eta0(&[1.0], &[2.0], 1.0, 0.5, "video").unwrap().0,
            [2.0]
        );
        let mut scratch = Vec::with_capacity(2);
        let capacity = scratch.capacity();
        let bytes = euler_eta0_checked_into(
            &[1.0, 2.0],
            &[2.0, 4.0],
            &mut scratch,
            1.0,
            0.5,
            "video",
            || Ok(()),
        )
        .unwrap();
        assert_eq!(scratch, [2.0, 4.0]);
        assert_eq!(scratch.capacity(), capacity);
        assert_eq!(bytes, f32_bytes(&scratch));
        assert!(euler_eta0(&[1.0], &[f32::NAN], 1.0, 0.5, "video").is_err());
    }

    #[test]
    fn distinct_modality_shifts_and_nonterminal_euler_match_reference_values() {
        let video = sigma_steps(12.0, 4).unwrap();
        let audio = sigma_steps(3.0, 4).unwrap();
        let expected_video = [1.0, 0.972_973, 0.923_076_9, 0.8, 0.0];
        let expected_audio = [1.0, 0.9, 0.75, 0.5, 0.0];
        for (actual, expected) in video.iter().zip(expected_video) {
            assert!((actual - expected).abs() < 1e-6);
        }
        assert_eq!(audio, expected_audio);
        assert_eq!(
            euler_eta0(&[2.0], &[-0.5], 0.75, 0.5, "video").unwrap().0,
            [1.875]
        );
    }

    /// Hand-calculated two-step trajectory fixture for the paired H3 eta=0 update.
    #[test]
    fn paired_modalities_follow_independent_shifted_euler_reference() {
        let video_sigmas = sigma_steps(3.0, 2).unwrap();
        let audio_sigmas = sigma_steps(1.0, 2).unwrap();
        assert_eq!(video_sigmas, [1.0, 0.75, 0.0]);
        assert_eq!(audio_sigmas, [1.0, 0.5, 0.0]);

        // Reference update: x_next = r*x + (1-r)*(x + sigma*v), r=sigma_next/sigma.
        let video = euler_eta0(
            &[1.0, -2.0],
            &[2.0, 4.0],
            video_sigmas[0],
            video_sigmas[1],
            "video",
        )
        .unwrap()
        .0;
        assert_eq!(video, [1.5, -1.0]);
        let video = euler_eta0(
            &video,
            &[-1.0, 0.5],
            video_sigmas[1],
            video_sigmas[2],
            "video",
        )
        .unwrap()
        .0;
        assert_eq!(video, [0.75, -0.625]);

        let audio = euler_eta0(
            &[0.5, 2.0],
            &[-2.0, 4.0],
            audio_sigmas[0],
            audio_sigmas[1],
            "audio",
        )
        .unwrap()
        .0;
        assert_eq!(audio, [-0.5, 4.0]);
        let audio = euler_eta0(
            &audio,
            &[1.0, -1.0],
            audio_sigmas[1],
            audio_sigmas[2],
            "audio",
        )
        .unwrap()
        .0;
        assert_eq!(audio, [0.0, 3.5]);
    }

    #[test]
    fn step_count_overflow_is_a_capacity_error_before_allocating() {
        assert!(matches!(
            sigma_steps(3.0, usize::MAX),
            Err(EngineError::Capacity(_))
        ));
    }

    #[test]
    fn unrepresentable_sigma_schedule_is_rejected_before_noise_initialization() {
        let shift = checked_shift(f64::from(f32::MAX), "video").unwrap();
        assert!(matches!(
            sigma_steps(shift, 50),
            Err(EngineError::Config(message)) if message.contains("strictly")
        ));
        assert_eq!(sigma_steps(3.0, 50).unwrap().len(), 51);
    }
}
