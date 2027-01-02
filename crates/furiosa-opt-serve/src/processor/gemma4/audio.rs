//! Gemma4-specific downmixing, resampling, and audio-frame padding.

use super::Gemma4MediaProfile;
use furiosa_opt_engine::EngineError;

use crate::{MediaInput, ProcessingInputLimits};

const RESAMPLE_CHECK_INTERVAL: usize = 16_384;

pub(super) fn process_audio(
    input: MediaInput,
    profile: Gemma4MediaProfile,
    limits: &ProcessingInputLimits,
    decoded_audio_bytes_remaining: &mut usize,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<f32>, EngineError> {
    let decoded = crate::codec::audio::decode_audio(
        &input,
        limits.max_audio_seconds,
        *decoded_audio_bytes_remaining,
        check,
    )?;
    let decoded_bytes = decoded
        .interleaved_samples
        .len()
        .checked_mul(std::mem::size_of::<f32>())
        .ok_or_else(|| EngineError::RequestTooLarge("decoded audio size overflows".into()))?;
    *decoded_audio_bytes_remaining = (*decoded_audio_bytes_remaining)
        .checked_sub(decoded_bytes)
        .ok_or_else(|| {
            EngineError::RequestTooLarge("decoded audio size exceeds its limit".into())
        })?;
    let sample_rate = decoded.sample_rate;
    let channels = decoded.channels;
    let interleaved_samples = decoded.interleaved_samples;
    if channels == 0 || sample_rate == 0 || profile.audio_sampling_rate == 0 {
        return Err(EngineError::InvalidRequest(
            "audio source and target formats must have positive channel and sample rates".into(),
        ));
    }
    let mut mono = Vec::new();
    mono.try_reserve_exact(interleaved_samples.len() / channels)
        .map_err(|error| EngineError::Capacity(format!("mono audio allocation failed: {error}")))?;
    for (index, frame) in interleaved_samples.chunks_exact(channels).enumerate() {
        if index % RESAMPLE_CHECK_INTERVAL == 0 {
            check()?;
        }
        mono.push(frame.iter().copied().sum::<f32>() / channels as f32);
    }
    drop(interleaved_samples);
    if mono.is_empty() {
        return Err(EngineError::InvalidRequest(
            "audio contains no decoded samples".into(),
        ));
    }
    let mut resampled = resample_audio_sinc(mono, sample_rate, profile.audio_sampling_rate, check)?;
    let frame = profile.audio_samples_per_token;
    if frame == 0 {
        return Err(EngineError::Config(
            "audio samples per token must be positive".into(),
        ));
    }
    let padded = resampled
        .len()
        .div_ceil(frame)
        .checked_mul(frame)
        .ok_or_else(|| EngineError::InvalidRequest("audio frame padding overflows".into()))?;
    resampled
        .try_reserve_exact(padded - resampled.len())
        .map_err(|error| {
            EngineError::Capacity(format!("padded audio allocation failed: {error}"))
        })?;
    resampled.resize(padded, 0.0);
    check()?;
    Ok(resampled)
}

fn resample_audio_sinc(
    input: Vec<f32>,
    source_rate: u32,
    target_rate: u32,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<Vec<f32>, EngineError> {
    if source_rate == 0 || target_rate == 0 {
        return Err(EngineError::InvalidRequest(
            "audio source and target sample rates must be positive".into(),
        ));
    }
    if input.is_empty() || source_rate == target_rate {
        return Ok(input);
    }

    // Match Torchaudio's default `sinc_interp_hann` bandlimited resampler.
    const LOWPASS_FILTER_WIDTH: usize = 6;
    const MAX_FILTER_WIDTH: usize = 2_048;
    const MAX_KERNEL_COEFFICIENTS: usize = 1_000_000;
    const ROLLOFF: f64 = 0.99;

    let divisor = greatest_common_divisor(source_rate, target_rate);
    let source_reduced = source_rate / divisor;
    let target_reduced = target_rate / divisor;
    let cutoff = f64::from(source_reduced.min(target_reduced)) * ROLLOFF;
    let width = (LOWPASS_FILTER_WIDTH as f64 * f64::from(source_reduced) / cutoff).ceil();
    if width > MAX_FILTER_WIDTH as f64 {
        return Err(EngineError::Unsupported(
            "audio sample-rate ratio requires an excessively wide resampling filter".into(),
        ));
    }
    let width = width as i64;
    let cutoff = cutoff as f32;
    let output_len = (input.len() as u128)
        .checked_mul(u128::from(target_reduced))
        .and_then(|samples| samples.checked_add(u128::from(source_reduced) - 1))
        .map(|samples| samples / u128::from(source_reduced))
        .and_then(|samples| usize::try_from(samples).ok())
        .ok_or_else(|| EngineError::InvalidRequest("resampled audio length overflows".into()))?;
    let source_reduced_usize = source_reduced as usize;
    let target_reduced_usize = target_reduced as usize;
    let taps_per_phase = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(2))
        .and_then(|taps| taps.checked_add(2))
        .ok_or_else(|| EngineError::Unsupported("audio resampling filter is too wide".into()))?;
    let _kernel_coefficient_count = target_reduced_usize
        .checked_mul(taps_per_phase)
        .filter(|count| *count <= MAX_KERNEL_COEFFICIENTS)
        .ok_or_else(|| {
            EngineError::Unsupported(
                "audio sample-rate ratio exceeds the resampling kernel budget".into(),
            )
        })?;
    let filter_scale = cutoff / source_reduced as f32;
    let pi = std::f32::consts::PI;
    let mut phase_kernels = Vec::new();
    phase_kernels
        .try_reserve_exact(target_reduced_usize)
        .map_err(|error| {
            EngineError::Capacity(format!("audio kernel allocation failed: {error}"))
        })?;

    for phase in 0..target_reduced_usize {
        check()?;
        let center_offset =
            (phase as u64 * u64::from(source_reduced) / u64::from(target_reduced)) as i64;
        let phase_offset = phase as f32 / target_reduced as f32;
        let mut kernel = Vec::new();
        kernel.try_reserve_exact(taps_per_phase).map_err(|error| {
            EngineError::Capacity(format!("audio phase allocation failed: {error}"))
        })?;
        for offset in (center_offset - width)..=(center_offset + width + 1) {
            let mut t = (offset as f32 / source_reduced as f32 - phase_offset) * cutoff;
            t = t.clamp(-(LOWPASS_FILTER_WIDTH as f32), LOWPASS_FILTER_WIDTH as f32);
            let window_phase = t * pi / LOWPASS_FILTER_WIDTH as f32 / 2.0;
            let window = window_phase.cos();
            let window = window * window;
            t *= pi;
            let sinc = if t == 0.0 { 1.0 } else { t.sin() / t };
            kernel.push((offset, sinc * (window * filter_scale)));
        }
        phase_kernels.push(kernel);
    }

    let mut output = Vec::new();
    output.try_reserve_exact(output_len).map_err(|error| {
        EngineError::Capacity(format!("resampled audio allocation failed: {error}"))
    })?;
    for output_at in 0..output_len {
        if output_at % 16_384 == 0 {
            check()?;
        }
        let block = output_at / target_reduced_usize;
        let phase = output_at % target_reduced_usize;
        let source_block_start = block * source_reduced_usize;
        let mut sample = 0.0_f32;

        for &(offset, weight) in &phase_kernels[phase] {
            let source_at = source_block_start as i128 + i128::from(offset);
            if !(0..input.len() as i128).contains(&source_at) {
                continue;
            }
            sample = input[source_at as usize].mul_add(weight, sample);
        }
        output.push(sample);
    }

    Ok(output)
}

fn greatest_common_divisor(mut left: u32, mut right: u32) -> u32 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_matches_transformers_fixture(wav: &[u8], expected: &[u8]) {
        let values = process_audio(
            crate::MediaInput {
                bytes: wav.to_vec(),
                mime_type: "audio/wav".into(),
            },
            Gemma4MediaProfile {
                patch_size: 16,
                pooling_kernel: 3,
                image_tokens: 280,
                video_tokens: 280,
                audio_samples_per_token: 640,
                audio_sampling_rate: 16_000,
            },
            &ProcessingInputLimits::default(),
            &mut || Ok(()),
        )
        .unwrap();
        let expected = expected
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();

        assert_eq!(values.len(), expected.len());
        for (actual, expected) in values.iter().zip(expected) {
            assert!((actual - expected).abs() <= 2e-6, "{actual} != {expected}");
        }
    }

    #[test]
    fn mono_16khz_audio_matches_transformers_5_13_reference() {
        assert_matches_transformers_fixture(
            include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav"),
            include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-transformers-5.13.0.f32le"),
        );
    }

    #[test]
    fn stereo_44100hz_audio_matches_transformers_5_13_reference() {
        assert_matches_transformers_fixture(
            include_bytes!("../../../tests/fixtures/gemma4/stereo-44100hz-pcm16-1816-samples.wav"),
            include_bytes!(
                "../../../tests/fixtures/gemma4/stereo-44100hz-transformers-5.13.0.f32le"
            ),
        );
    }

    #[test]
    fn stereo_48khz_audio_matches_transformers_5_13_reference() {
        assert_matches_transformers_fixture(
            include_bytes!("../../../tests/fixtures/gemma4/stereo-48khz-pcm16-1973-samples.wav"),
            include_bytes!("../../../tests/fixtures/gemma4/stereo-48khz-transformers-5.13.0.f32le"),
        );
    }
}
