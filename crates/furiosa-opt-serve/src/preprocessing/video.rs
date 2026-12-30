use std::{io::Cursor, time::Duration};

use mp4::{MediaType, Mp4Reader, Mp4Track, TrackType};
use openh264::{
    OpenH264API,
    decoder::{Decoder, DecoderConfig, Flush},
    formats::YUVSource,
};

use crate::ServeError;
use crate::config::InputLimits;
use crate::request::MediaInput;

/// Decode one bounded H.264 MP4 and stream presentation-ordered RGB frames to the processor.
pub(super) fn decode_h264_mp4(
    input: &MediaInput,
    limits: &InputLimits,
    max_video_frames: usize,
    mut on_frame: impl FnMut(Duration, image::RgbImage) -> Result<(), ServeError>,
) -> Result<bool, ServeError> {
    if input.mime_type != "video/mp4" {
        return Err(ServeError::Unsupported(format!(
            "video MIME type {:?} is unsupported; expected video/mp4",
            input.mime_type
        )));
    }
    if input.bytes.is_empty() || input.bytes.len() > limits.max_media_bytes {
        return Err(ServeError::RequestTooLarge(format!(
            "video byte count must be between 1 and {}",
            limits.max_media_bytes
        )));
    }
    let size = u64::try_from(input.bytes.len())
        .map_err(|_| ServeError::InvalidRequest("video byte count overflows".into()))?;
    let mut reader = Mp4Reader::read_header(Cursor::new(input.bytes.as_slice()), size)
        .map_err(|error| ServeError::InvalidRequest(format!("cannot read MP4 video: {error}")))?;

    let tracks = reader
        .tracks()
        .values()
        .map(|track| {
            track
                .track_type()
                .map(|kind| (track, kind))
                .map_err(|error| {
                    ServeError::InvalidRequest(format!("cannot read MP4 track type: {error}"))
                })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let video_tracks = tracks
        .into_iter()
        .filter_map(|(track, kind)| (kind == TrackType::Video).then_some(track))
        .collect::<Vec<_>>();
    if video_tracks.len() != 1 {
        return Err(ServeError::Unsupported(format!(
            "video MP4 must contain exactly one video track; found {}",
            video_tracks.len()
        )));
    }
    let track = video_tracks[0];
    let media_type = track.media_type().map_err(|error| {
        ServeError::InvalidRequest(format!("cannot read MP4 video codec: {error}"))
    })?;
    require_h264(media_type)?;
    let track_info = video_track_info(track, limits, max_video_frames)?;
    let has_audio = mp4_has_aac_audio(reader.tracks())?;

    let timestamps = (1..=track_info.frame_count)
        .map(|sample_id| {
            let sample = reader
                .read_sample(track_info.track_id, sample_id)
                .map_err(|error| {
                    ServeError::InvalidRequest(format!("cannot read MP4 video sample: {error}"))
                })?
                .ok_or_else(|| ServeError::InvalidRequest("MP4 video sample is missing".into()))?;
            presentation_time(
                sample.start_time,
                sample.rendering_offset,
                track_info.timescale,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut timestamps = timestamps;
    timestamps.sort_unstable();
    if timestamps.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(ServeError::InvalidRequest(
            "MP4 video presentation timestamps must be strictly increasing".into(),
        ));
    }
    if timestamps.last().is_some_and(|timestamp| {
        *timestamp > Duration::from_secs(u64::from(limits.max_video_seconds))
    }) {
        return Err(ServeError::InvalidRequest(format!(
            "video presentation timestamp exceeds configured limit {} seconds",
            limits.max_video_seconds
        )));
    }

    let mut decoder = Decoder::with_api_config(
        OpenH264API::from_source(),
        DecoderConfig::new().flush_after_decode(Flush::NoFlush),
    )
    .map_err(|error| ServeError::Unsupported(format!("initialize H.264 decoder: {error}")))?;
    let mut annex_b = Vec::new();
    let mut frame_index = 0usize;
    for sample_id in 1..=track_info.frame_count {
        let sample = reader
            .read_sample(track_info.track_id, sample_id)
            .map_err(|error| {
                ServeError::InvalidRequest(format!("cannot read MP4 video sample: {error}"))
            })?
            .ok_or_else(|| ServeError::InvalidRequest("MP4 video sample is missing".into()))?;
        mp4_sample_to_annex_b(
            &sample.bytes,
            track_info.length_size,
            sample.is_sync || sample_id == 1,
            &track_info.sps,
            &track_info.pps,
            &mut annex_b,
        )?;
        let decoded = decoder.decode(&annex_b).map_err(|error| {
            ServeError::InvalidRequest(format!("cannot decode H.264 video frame: {error}"))
        })?;
        if let Some(decoded) = decoded {
            emit_frame(
                decoded,
                track_info.width,
                track_info.height,
                timestamp_at(&timestamps, frame_index)?,
                &mut frame_index,
                &mut on_frame,
            )?;
        }
    }
    for decoded in decoder.flush_remaining().map_err(|error| {
        ServeError::InvalidRequest(format!("cannot flush H.264 decoder: {error}"))
    })? {
        emit_frame(
            decoded,
            track_info.width,
            track_info.height,
            timestamp_at(&timestamps, frame_index)?,
            &mut frame_index,
            &mut on_frame,
        )?;
    }
    if frame_index != track_info.frame_count as usize {
        return Err(ServeError::InvalidRequest(format!(
            "H.264 decoder produced {frame_index} frames for {} MP4 samples",
            track_info.frame_count
        )));
    }
    Ok(has_audio)
}

struct VideoTrackInfo {
    track_id: u32,
    width: u32,
    height: u32,
    timescale: u32,
    frame_count: u32,
    length_size: u8,
    sps: Vec<Vec<u8>>,
    pps: Vec<Vec<u8>>,
}

fn video_track_info(
    track: &Mp4Track,
    limits: &InputLimits,
    max_video_frames: usize,
) -> Result<VideoTrackInfo, ServeError> {
    let width = usize::from(track.width());
    let height = usize::from(track.height());
    let frame_count = track.sample_count();
    let timescale = track.timescale();
    let duration = track.duration();
    validate_video_track_metadata(
        width,
        height,
        frame_count,
        timescale,
        duration,
        limits,
        max_video_frames,
    )?;
    let avcc = &track
        .trak
        .mdia
        .minf
        .stbl
        .stsd
        .avc1
        .as_ref()
        .ok_or_else(|| ServeError::InvalidRequest("MP4 video has no AVC configuration".into()))?
        .avcc;
    let length_size = avcc.length_size_minus_one + 1;
    if !(1..=4).contains(&length_size) {
        return Err(ServeError::InvalidRequest(
            "MP4 video has an invalid AVC NAL length size".into(),
        ));
    }
    let sps = avcc
        .sequence_parameter_sets
        .iter()
        .map(|nal| nal.bytes.to_vec())
        .collect::<Vec<_>>();
    let pps = avcc
        .picture_parameter_sets
        .iter()
        .map(|nal| nal.bytes.to_vec())
        .collect::<Vec<_>>();
    if sps.is_empty() || pps.is_empty() {
        return Err(ServeError::InvalidRequest(
            "MP4 video must declare H.264 SPS and PPS parameters".into(),
        ));
    }
    Ok(VideoTrackInfo {
        track_id: track.track_id(),
        width: width as u32,
        height: height as u32,
        timescale,
        frame_count,
        length_size,
        sps,
        pps,
    })
}

fn validate_video_track_metadata(
    width: usize,
    height: usize,
    frame_count: u32,
    timescale: u32,
    duration: Duration,
    limits: &InputLimits,
    max_video_frames: usize,
) -> Result<(), ServeError> {
    let pixels = width
        .checked_mul(height)
        .ok_or_else(|| ServeError::InvalidRequest("video frame pixel count overflows".into()))?;
    if width == 0 || height == 0 || pixels > limits.max_media_pixels {
        return Err(ServeError::InvalidRequest(format!(
            "video frame has {pixels} pixels; configured limit is {}",
            limits.max_media_pixels
        )));
    }
    if frame_count == 0 || frame_count as usize > max_video_frames {
        return Err(ServeError::InvalidRequest(format!(
            "video has {frame_count} frames; request limit allows at most {max_video_frames} more",
        )));
    }
    if timescale == 0 {
        return Err(ServeError::InvalidRequest(
            "video track timescale must be positive".into(),
        ));
    }
    if duration.is_zero() || duration > Duration::from_secs(u64::from(limits.max_video_seconds)) {
        return Err(ServeError::InvalidRequest(format!(
            "video duration must not exceed {} seconds",
            limits.max_video_seconds
        )));
    }
    Ok(())
}

fn require_h264(media_type: MediaType) -> Result<(), ServeError> {
    if media_type == MediaType::H264 {
        Ok(())
    } else {
        Err(ServeError::Unsupported(
            "video MP4 must use the H.264 codec".into(),
        ))
    }
}

fn mp4_has_aac_audio(
    tracks: &std::collections::HashMap<u32, Mp4Track>,
) -> Result<bool, ServeError> {
    let audio_tracks = tracks
        .values()
        .map(|track| {
            track
                .track_type()
                .map(|kind| (track, kind))
                .map_err(|error| {
                    ServeError::InvalidRequest(format!("cannot read MP4 track type: {error}"))
                })
        })
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .filter_map(|(track, kind)| (kind == TrackType::Audio).then_some(track))
        .collect::<Vec<_>>();
    if audio_tracks.len() > 1 {
        return Err(ServeError::Unsupported(
            "video MP4 with multiple audio tracks is unsupported".into(),
        ));
    }
    let Some(track) = audio_tracks.first() else {
        return Ok(false);
    };
    let media_type = track.media_type().map_err(|error| {
        ServeError::InvalidRequest(format!("cannot read MP4 audio codec: {error}"))
    })?;
    if media_type != MediaType::AAC {
        return Err(ServeError::Unsupported(
            "video MP4 audio track must use AAC".into(),
        ));
    }
    Ok(true)
}

fn presentation_time(
    decode_time: u64,
    rendering_offset: i32,
    timescale: u32,
) -> Result<Duration, ServeError> {
    let presentation_time = i128::from(decode_time) + i128::from(rendering_offset);
    let ticks = u128::try_from(presentation_time).map_err(|_| {
        ServeError::InvalidRequest("MP4 video has a negative presentation timestamp".into())
    })?;
    let nanos = ticks
        .checked_mul(1_000_000_000)
        .and_then(|value| value.checked_div(u128::from(timescale)))
        .ok_or_else(|| ServeError::InvalidRequest("video timestamp overflows".into()))?;
    let nanos = u64::try_from(nanos)
        .map_err(|_| ServeError::InvalidRequest("video timestamp overflows".into()))?;
    Ok(Duration::from_nanos(nanos))
}

fn mp4_sample_to_annex_b(
    sample: &[u8],
    length_size: u8,
    include_parameter_sets: bool,
    sps: &[Vec<u8>],
    pps: &[Vec<u8>],
    output: &mut Vec<u8>,
) -> Result<(), ServeError> {
    output.clear();
    if include_parameter_sets {
        for nal in sps.iter().chain(pps) {
            append_annex_b_nal(nal, output);
        }
    }
    let length_size = usize::from(length_size);
    let mut remaining = sample;
    while !remaining.is_empty() {
        if remaining.len() < length_size {
            return Err(ServeError::InvalidRequest(
                "MP4 video has a truncated NAL length".into(),
            ));
        }
        let mut nal_len = 0usize;
        for byte in &remaining[..length_size] {
            nal_len = nal_len
                .checked_mul(256)
                .and_then(|value| value.checked_add(usize::from(*byte)))
                .ok_or_else(|| ServeError::InvalidRequest("H.264 NAL length overflows".into()))?;
        }
        remaining = &remaining[length_size..];
        if nal_len == 0 || nal_len > remaining.len() {
            return Err(ServeError::InvalidRequest(
                "MP4 video has an invalid NAL length".into(),
            ));
        }
        append_annex_b_nal(&remaining[..nal_len], output);
        remaining = &remaining[nal_len..];
    }
    Ok(())
}

fn append_annex_b_nal(nal: &[u8], output: &mut Vec<u8>) {
    output.extend_from_slice(&[0, 0, 0, 1]);
    output.extend_from_slice(nal);
}

fn timestamp_at(timestamps: &[Duration], index: usize) -> Result<Duration, ServeError> {
    timestamps.get(index).copied().ok_or_else(|| {
        ServeError::InvalidRequest("H.264 decoder produced more frames than the MP4 track".into())
    })
}

fn emit_frame(
    decoded: openh264::decoder::DecodedYUV<'_>,
    expected_width: u32,
    expected_height: u32,
    timestamp: Duration,
    frame_index: &mut usize,
    on_frame: &mut impl FnMut(Duration, image::RgbImage) -> Result<(), ServeError>,
) -> Result<(), ServeError> {
    let (width, height) = decoded.dimensions();
    if width != expected_width as usize || height != expected_height as usize {
        return Err(ServeError::InvalidRequest(format!(
            "decoded H.264 frame is {width}x{height}; MP4 declares {expected_width}x{expected_height}"
        )));
    }
    let len = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(3))
        .ok_or_else(|| ServeError::RequestTooLarge("decoded video frame size overflows".into()))?;
    let mut rgb = vec![0; len];
    decoded.write_rgb8(&mut rgb);
    let frame =
        image::RgbImage::from_raw(expected_width, expected_height, rgb).ok_or_else(|| {
            ServeError::InvalidRequest("decoded H.264 frame has invalid RGB geometry".into())
        })?;
    on_frame(timestamp, frame)?;
    *frame_index += 1;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_malformed_video_track_metadata() {
        let limits = InputLimits::default();
        assert!(matches!(
            validate_video_track_metadata(64, 64, 1, 0, Duration::from_secs(1), &limits, 2,),
            Err(ServeError::InvalidRequest(_))
        ));
        assert!(matches!(
            validate_video_track_metadata(64, 64, 0, 1_000, Duration::from_secs(1), &limits, 2),
            Err(ServeError::InvalidRequest(_))
        ));
        assert!(matches!(
            validate_video_track_metadata(64, 64, 3, 1_000, Duration::from_secs(1), &limits, 2),
            Err(ServeError::InvalidRequest(_))
        ));
        assert!(matches!(
            validate_video_track_metadata(
                64,
                64,
                1,
                1_000,
                Duration::from_secs(u64::from(limits.max_video_seconds) + 1),
                &limits,
                2,
            ),
            Err(ServeError::InvalidRequest(_))
        ));
    }

    #[test]
    fn rejects_valid_but_unsupported_video_codec() {
        assert!(matches!(
            require_h264(MediaType::AAC),
            Err(ServeError::Unsupported(_))
        ));
    }

    #[test]
    fn rejects_truncated_mp4_nal_lengths() {
        let mut output = Vec::new();
        assert!(matches!(
            mp4_sample_to_annex_b(&[0, 0], 4, false, &[], &[], &mut output),
            Err(ServeError::InvalidRequest(_))
        ));
    }
}
