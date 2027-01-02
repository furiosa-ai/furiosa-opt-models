//! Decode compressed audio tracks into interleaved raw samples.

use std::io::Cursor;

use crate::{EngineError, MediaInput};
use symphonia::core::{
    audio::SampleBuffer, codecs::DecoderOptions, errors::Error as AudioError,
    formats::FormatOptions, io::MediaSourceStream, meta::MetadataOptions, probe::Hint,
};

pub(crate) struct DecodedAudio {
    pub sample_rate: u32,
    pub channels: usize,
    pub interleaved_samples: Vec<f32>,
}

pub(crate) fn decode_audio(
    input: &MediaInput,
    max_seconds: u32,
    max_decoded_bytes: usize,
    check: &mut impl FnMut() -> Result<(), EngineError>,
) -> Result<DecodedAudio, EngineError> {
    if !input.mime_type.starts_with("audio/") {
        return Err(EngineError::InvalidRequest(format!(
            "audio item has non-audio MIME type {:?}",
            input.mime_type
        )));
    }
    check()?;
    let source = MediaSourceStream::new(
        Box::new(Cursor::new(input.bytes.clone())),
        Default::default(),
    );
    let probed = symphonia::default::get_probe()
        .format(
            &Hint::new(),
            source,
            &FormatOptions::default(),
            &MetadataOptions::default(),
        )
        .map_err(|error| EngineError::InvalidRequest(format!("cannot probe audio: {error}")))?;
    let mut format = probed.format;
    let Some(track) = format.tracks().iter().find(|track| {
        track.codec_params.sample_rate.is_some() && track.codec_params.channels.is_some()
    }) else {
        return Err(EngineError::InvalidRequest(
            "audio has no decodable audio track".into(),
        ));
    };
    let track_id = track.id;
    let sample_rate = track.codec_params.sample_rate.ok_or_else(|| {
        EngineError::InvalidRequest("audio track has no declared sample rate".into())
    })?;
    let channels = track
        .codec_params
        .channels
        .ok_or_else(|| EngineError::InvalidRequest("audio track has no channels".into()))?
        .count();
    if sample_rate == 0 || channels == 0 {
        return Err(EngineError::InvalidRequest(
            "audio track sample rate and channel count must be positive".into(),
        ));
    }
    let codec_params = track.codec_params.clone();
    let mut decoder = symphonia::default::get_codecs()
        .make(&codec_params, &DecoderOptions::default())
        .map_err(|error| EngineError::Unsupported(format!("unsupported audio codec: {error}")))?;
    let max_frames = usize::try_from(u64::from(sample_rate) * u64::from(max_seconds))
        .map_err(|_| EngineError::Config("audio sample limit overflows".into()))?;
    let mut interleaved_samples = Vec::new();
    loop {
        check()?;
        let packet = match format.next_packet() {
            Ok(packet) => packet,
            Err(AudioError::IoError(error))
                if error.kind() == std::io::ErrorKind::UnexpectedEof =>
            {
                break;
            }
            Err(error) => {
                return Err(EngineError::InvalidRequest(format!(
                    "audio packet read failed: {error}"
                )));
            }
        };
        if packet.track_id() != track_id {
            continue;
        }
        let decoded = decoder.decode(&packet).map_err(|error| {
            EngineError::InvalidRequest(format!("audio decode failed: {error}"))
        })?;
        if decoded.spec().rate != sample_rate || decoded.spec().channels.count() != channels {
            return Err(EngineError::Unsupported(
                "audio track changes sample rate or channel count during decode".into(),
            ));
        }
        let frames = decoded.frames();
        let next_frames = (interleaved_samples.len() / channels)
            .checked_add(frames)
            .ok_or_else(|| EngineError::RequestTooLarge("decoded audio size overflows".into()))?;
        if next_frames > max_frames {
            return Err(EngineError::InvalidRequest(format!(
                "audio duration exceeds configured limit {max_seconds} seconds"
            )));
        }
        let next_samples = next_frames
            .checked_mul(channels)
            .ok_or_else(|| EngineError::RequestTooLarge("decoded audio size overflows".into()))?;
        let next_bytes = next_samples
            .checked_mul(std::mem::size_of::<f32>())
            .ok_or_else(|| EngineError::RequestTooLarge("decoded audio size overflows".into()))?;
        if next_bytes > max_decoded_bytes {
            return Err(EngineError::RequestTooLarge(format!(
                "decoded audio exceeds the remaining request byte limit {max_decoded_bytes}"
            )));
        }
        let frame_capacity = u64::try_from(frames)
            .map_err(|_| EngineError::RequestTooLarge("decoded audio size overflows".into()))?;
        let mut samples = SampleBuffer::<f32>::new(frame_capacity, *decoded.spec());
        samples.copy_interleaved_ref(decoded);
        let samples = samples.samples();
        interleaved_samples
            .try_reserve_exact(samples.len())
            .map_err(|error| {
                EngineError::Capacity(format!("audio sample allocation failed: {error}"))
            })?;
        interleaved_samples.extend_from_slice(samples);
    }
    if interleaved_samples.is_empty() {
        return Err(EngineError::InvalidRequest(
            "audio contains no decoded samples".into(),
        ));
    }
    Ok(DecodedAudio {
        sample_rate,
        channels,
        interleaved_samples,
    })
}
