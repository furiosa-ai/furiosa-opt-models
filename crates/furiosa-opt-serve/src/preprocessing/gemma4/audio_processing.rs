//! Decode, downmix, and resample checkpoint-native audio inputs.

use std::io::Cursor;

use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as AudioError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

use super::{Gemma4MediaProfile, InputLimits, MediaInput, ServeError};

pub(super) fn process_audio(
    input: MediaInput,
    profile: Gemma4MediaProfile,
    limits: &InputLimits,
) -> Result<Vec<f32>, ServeError> {
    if !input.mime_type.starts_with("audio/") {
        return Err(ServeError::InvalidRequest(format!(
            "audio item has non-audio MIME type {:?}",
            input.mime_type
        )));
    }
    process_audio_bytes_owned(input.bytes, profile, limits)?
        .ok_or_else(|| ServeError::InvalidRequest("audio has no decodable audio track".into()))
}

pub(crate) fn process_audio_bytes(
    bytes: &[u8],
    profile: Gemma4MediaProfile,
    limits: &InputLimits,
) -> Result<Option<Vec<f32>>, ServeError> {
    process_audio_bytes_owned(bytes.to_vec(), profile, limits)
}

fn process_audio_bytes_owned(
    bytes: Vec<u8>,
    profile: Gemma4MediaProfile,
    limits: &InputLimits,
) -> Result<Option<Vec<f32>>, ServeError> {
    let source = MediaSourceStream::new(Box::new(Cursor::new(bytes)), Default::default());
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            source,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| ServeError::InvalidRequest(format!("cannot probe audio: {error}")))?;
    let mut format = probed.format;
    let Some(track) = format.tracks().iter().find(|track| {
        track.codec_params.sample_rate.is_some() && track.codec_params.channels.is_some()
    }) else {
        return Ok(None);
    };
    let track_id = track.id;
    let source_rate = track.codec_params.sample_rate.ok_or_else(|| {
        ServeError::InvalidRequest("audio track has no declared sample rate".into())
    })?;
    let codec_params = track.codec_params.clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|error| ServeError::Unsupported(format!("unsupported audio codec: {error}")))?;
    let mut mono = Vec::new();
    loop {
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(AudioError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(error) => {
                return Err(ServeError::InvalidRequest(format!(
                    "audio packet read failed: {error}"
                )));
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder
            .decode(&packet)
            .map_err(|error| ServeError::InvalidRequest(format!("audio decode failed: {error}")))?;
        if decoded.spec().rate != source_rate {
            return Err(ServeError::Unsupported(
                "audio track changes sample rate during decode".into(),
            ));
        }
        let channels = decoded.spec().channels.count();
        if channels == 0 {
            return Err(ServeError::InvalidRequest("audio has no channels".into()));
        }
        let mut samples = SampleBuffer::<f32>::new(decoded.capacity() as u64, *decoded.spec());
        samples.copy_interleaved_ref(decoded);
        for frame in samples.samples().chunks_exact(channels) {
            let mono_sample = frame.iter().copied().sum::<f32>() / channels as f32;
            mono.push(mono_sample);
        }
        let max_samples = u64::from(source_rate)
            .checked_mul(u64::from(limits.max_audio_seconds))
            .and_then(|samples| usize::try_from(samples).ok())
            .ok_or_else(|| ServeError::Config("audio sample limit overflows".into()))?;
        if mono.len() > max_samples {
            return Err(ServeError::InvalidRequest(format!(
                "audio duration exceeds configured limit {} seconds",
                limits.max_audio_seconds
            )));
        }
    }
    if mono.is_empty() {
        return Err(ServeError::InvalidRequest(
            "audio contains no decoded samples".into(),
        ));
    }
    if source_rate == 0 || profile.audio_sampling_rate == 0 {
        return Err(ServeError::InvalidRequest(
            "audio source and target sample rates must be positive".into(),
        ));
    }
    let mut resampled = resample_audio_sinc(mono, source_rate, profile.audio_sampling_rate)?;
    let frame = profile.audio_samples_per_token;
    let padded = resampled
        .len()
        .div_ceil(frame)
        .checked_mul(frame)
        .ok_or_else(|| ServeError::InvalidRequest("audio frame padding overflows".into()))?;
    resampled.resize(padded, 0.0);
    Ok(Some(resampled))
}

fn resample_audio_sinc(
    input: Vec<f32>,
    source_rate: u32,
    target_rate: u32,
) -> Result<Vec<f32>, ServeError> {
    if source_rate == 0 || target_rate == 0 {
        return Err(ServeError::InvalidRequest(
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
        return Err(ServeError::Unsupported(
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
        .ok_or_else(|| ServeError::InvalidRequest("resampled audio length overflows".into()))?;
    let source_reduced_usize = source_reduced as usize;
    let target_reduced_usize = target_reduced as usize;
    let taps_per_phase = usize::try_from(width)
        .ok()
        .and_then(|width| width.checked_mul(2))
        .and_then(|taps| taps.checked_add(2))
        .ok_or_else(|| ServeError::Unsupported("audio resampling filter is too wide".into()))?;
    let _kernel_coefficient_count = target_reduced_usize
        .checked_mul(taps_per_phase)
        .filter(|count| *count <= MAX_KERNEL_COEFFICIENTS)
        .ok_or_else(|| {
            ServeError::Unsupported(
                "audio sample-rate ratio exceeds the resampling kernel budget".into(),
            )
        })?;
    let filter_scale = cutoff / source_reduced as f32;
    let pi = std::f32::consts::PI;
    let mut phase_kernels = Vec::with_capacity(target_reduced_usize);

    for phase in 0..target_reduced_usize {
        let center_offset =
            (phase as u64 * u64::from(source_reduced) / u64::from(target_reduced)) as i64;
        let phase_offset = phase as f32 / target_reduced as f32;
        let mut kernel = Vec::with_capacity(taps_per_phase);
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

    let mut output = Vec::with_capacity(output_len);
    for output_at in 0..output_len {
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
