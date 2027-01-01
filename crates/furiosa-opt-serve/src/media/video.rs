//! Model-independent channel-first video and stereo audio packaging as bounded H.264/AAC MP4.

use std::{io::Cursor, time::Instant};

use mp4::{
    AacConfig, AudioObjectType, AvcConfig, ChannelConfig, FourCC, MediaConfig, Mp4Config,
    Mp4Sample, Mp4Writer, SampleFreqIndex, TrackConfig, TrackType,
};
use openh264::{
    OpenH264API, Timestamp,
    encoder::{BitRate, Encoder, EncoderConfig, FrameRate, FrameType, UsageType},
    formats::{RgbSliceU8, YUVBuffer},
};
use rusty_aac::{AacEncoder, AacEncoderConfig, Error as AacError};

use crate::{ServeError, lifecycle::check_lifecycle};
use tokio_util::sync::CancellationToken;

const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
const VIDEO_TRACK: u32 = 1;
const AUDIO_TRACK: u32 = 2;
const MOVIE_TIMESCALE: u32 = 96_000;

const AUDIO_SAMPLE_RATE: u32 = 32_000;

#[derive(Clone, Copy, Debug)]
pub(crate) struct VideoProfile {
    pub(crate) width: usize,
    pub(crate) height: usize,
    pub(crate) frames: usize,
    pub(crate) fps: u32,
    /// Advertised request duration; encoded track duration follows `frames / fps`.
    pub(crate) seconds: u32,
}

pub(crate) fn encode(
    video: &[u8],
    audio: &[u8],
    profile: VideoProfile,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<Vec<u8>, ServeError> {
    check_lifecycle(cancel, deadline)?;
    let video_len = profile
        .width
        .checked_mul(profile.height)
        .and_then(|n| n.checked_mul(profile.frames))
        .and_then(|n| n.checked_mul(3));
    let video_bytes = video_len.and_then(|len| len.checked_mul(std::mem::size_of::<f32>()));
    if profile.width == 0
        || profile.height == 0
        || profile.frames == 0
        || profile.fps == 0
        || profile.width > usize::from(u16::MAX)
        || profile.height > usize::from(u16::MAX)
        || video_bytes != Some(video.len())
        || audio.is_empty()
        || audio.len() % (2 * std::mem::size_of::<f32>()) != 0
    {
        return Err(ServeError::Device(
            "invalid video or stereo audio geometry".into(),
        ));
    }
    let audio_packets = encode_audio(audio, cancel, deadline)?;
    let mut h264 = Encoder::with_api_config(
        OpenH264API::from_source(),
        EncoderConfig::new()
            .bitrate(BitRate::from_bps(8_000_000))
            .max_frame_rate(FrameRate::from_hz(profile.fps as f32))
            // OpenH264's SVC encoder rejects `CameraVideoNonRealTime`.
            .usage_type(UsageType::CameraVideoRealTime)
            .skip_frames(false),
    )
    .map_err(|error| ServeError::Device(format!("initialize H.264 encoder: {error}")))?;

    let mut writer = Mp4Writer::write_start(
        Cursor::new(Vec::new()),
        &Mp4Config {
            major_brand: FourCC::from(*b"isom"),
            minor_version: 512,
            compatible_brands: vec![
                FourCC::from(*b"isom"),
                FourCC::from(*b"iso2"),
                FourCC::from(*b"avc1"),
                FourCC::from(*b"mp41"),
            ],
            timescale: MOVIE_TIMESCALE,
        },
    )
    .map_err(|error| ServeError::Device(format!("start MP4 muxer: {error}")))?;

    let frame_pixels = profile.width * profile.height;
    let channel_stride = profile.frames * frame_pixels;
    let mut rgb = allocate_vec(frame_pixels * 3, "RGB frame")?;
    let mut sps = None;
    let mut pps = None;
    let mut video_track_added = false;
    let mut output_bytes = 0usize;

    for frame_index in 0..profile.frames {
        check_lifecycle(cancel, deadline)?;
        let frame_start = frame_index * frame_pixels;
        for pixel in 0..frame_pixels {
            for channel in 0..3 {
                let value_offset =
                    (channel * channel_stride + frame_start + pixel) * std::mem::size_of::<f32>();
                let value = f32::from_le_bytes(
                    video[value_offset..value_offset + 4]
                        .try_into()
                        .expect("validated video tensor contains whole FP32 values"),
                );
                if !value.is_finite() {
                    return Err(ServeError::Device(format!(
                        "video frame {frame_index} contains a non-finite value"
                    )));
                }
                rgb[pixel * 3 + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }

        let yuv =
            YUVBuffer::from_rgb_source(RgbSliceU8::new(&rgb, (profile.width, profile.height)));
        let encoded = h264
            .encode_at(
                &yuv,
                Timestamp::from_millis((frame_index as u64 * 1000) / u64::from(profile.fps)),
            )
            .map_err(|error| ServeError::Device(format!("encode video frame: {error}")))?;
        let frame_type = encoded.frame_type();
        let mut sample = Vec::new();
        for layer_index in 0..encoded.num_layers() {
            let layer = encoded.layer(layer_index).ok_or_else(|| {
                ServeError::Device("H.264 encoder returned an invalid layer index".into())
            })?;
            for nal_index in 0..layer.nal_count() {
                let nal = layer.nal_unit(nal_index).ok_or_else(|| {
                    ServeError::Device("H.264 encoder returned an invalid NAL index".into())
                })?;
                let nal = strip_start_code(nal);
                let Some((&header, _)) = nal.split_first() else {
                    return Err(ServeError::Device(
                        "H.264 encoder returned an empty NAL".into(),
                    ));
                };
                match header & 0x1f {
                    7 => sps = Some(nal.to_vec()),
                    8 => pps = Some(nal.to_vec()),
                    _ => {
                        let nal_len = u32::try_from(nal.len()).map_err(|_| {
                            ServeError::Capacity("H.264 NAL exceeds MP4 sample limits".into())
                        })?;
                        sample.extend_from_slice(&nal_len.to_be_bytes());
                        sample.extend_from_slice(nal);
                    }
                }
            }
        }

        if !video_track_added {
            let (Some(seq_param_set), Some(pic_param_set)) = (&sps, &pps) else {
                return Err(ServeError::Device(
                    "H.264 encoder emitted no SPS/PPS for the first video frame".into(),
                ));
            };
            writer
                .add_track(&TrackConfig {
                    track_type: TrackType::Video,
                    timescale: profile.fps,
                    language: "und".into(),
                    media_conf: MediaConfig::AvcConfig(AvcConfig {
                        width: profile.width as u16,
                        height: profile.height as u16,
                        seq_param_set: seq_param_set.clone(),
                        pic_param_set: pic_param_set.clone(),
                    }),
                })
                .map_err(|error| ServeError::Device(format!("add H.264 MP4 track: {error}")))?;
            writer
                .add_track(&TrackConfig {
                    track_type: TrackType::Audio,
                    timescale: AUDIO_SAMPLE_RATE,
                    language: "und".into(),
                    media_conf: MediaConfig::AacConfig(AacConfig {
                        bitrate: 128_000,
                        profile: AudioObjectType::AacLowComplexity,
                        freq_index: SampleFreqIndex::Freq32000,
                        chan_conf: ChannelConfig::Stereo,
                    }),
                })
                .map_err(|error| ServeError::Device(format!("add AAC MP4 track: {error}")))?;
            video_track_added = true;
        }

        if sample.is_empty() || matches!(frame_type, FrameType::Skip | FrameType::Invalid) {
            return Err(ServeError::Device(format!(
                "H.264 encoder emitted no coded sample for frame {frame_index}"
            )));
        }
        add_output_bytes(&mut output_bytes, sample.len())?;
        writer
            .write_sample(
                VIDEO_TRACK,
                &Mp4Sample {
                    start_time: frame_index as u64,
                    duration: 1,
                    rendering_offset: 0,
                    is_sync: matches!(frame_type, FrameType::IDR | FrameType::I),
                    bytes: sample.into(),
                },
            )
            .map_err(|error| ServeError::Device(format!("write H.264 MP4 sample: {error}")))?;
    }

    for packet in audio_packets {
        check_lifecycle(cancel, deadline)?;
        add_output_bytes(&mut output_bytes, packet.data.len())?;
        writer
            .write_sample(
                AUDIO_TRACK,
                &Mp4Sample {
                    start_time: u64::try_from(packet.pts).map_err(|_| {
                        ServeError::Device("AAC encoder returned a negative PTS".into())
                    })?,
                    duration: packet.duration,
                    rendering_offset: 0,
                    is_sync: true,
                    bytes: packet.data.into(),
                },
            )
            .map_err(|error| ServeError::Device(format!("write AAC MP4 sample: {error}")))?;
    }

    writer
        .write_end()
        .map_err(|error| ServeError::Device(format!("finish MP4 artifact: {error}")))?;
    let bytes = writer.into_writer().into_inner();
    if bytes.is_empty() || bytes.len() > MAX_ARTIFACT_BYTES {
        return Err(ServeError::Capacity(format!(
            "MP4 artifact size {} exceeds the {}-byte output limit",
            bytes.len(),
            MAX_ARTIFACT_BYTES
        )));
    }
    Ok(bytes)
}

fn encode_audio(
    values: &[u8],
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<Vec<rusty_aac::EncodedPacket>, ServeError> {
    check_lifecycle(cancel, deadline)?;
    let half = values.len() / 2;
    let (left_bytes, right_bytes) = values.split_at(half);
    let left = decode_audio_channel(left_bytes, cancel, deadline)?;
    let right = decode_audio_channel(right_bytes, cancel, deadline)?;
    let mut encoder = AacEncoder::new(AacEncoderConfig {
        bitrate_bps: 128_000,
        ..AacEncoderConfig::default()
    });
    encoder
        .push_pcm_planar(&[left.as_slice(), right.as_slice()], AUDIO_SAMPLE_RATE)
        .map_err(|error| ServeError::Device(format!("encode AAC audio: {error}")))?;
    check_lifecycle(cancel, deadline)?;
    encoder.finish();

    let mut packets = Vec::new();
    let mut byte_count = 0usize;
    loop {
        check_lifecycle(cancel, deadline)?;
        match encoder.next_packet() {
            Ok(packet) => {
                add_output_bytes(&mut byte_count, packet.data.len())?;
                packets.try_reserve(1).map_err(|error| {
                    ServeError::Capacity(format!("AAC packet allocation failed: {error}"))
                })?;
                packets.push(packet);
            }
            Err(AacError::Eof) => break,
            Err(error) => {
                return Err(ServeError::Device(format!("drain AAC encoder: {error}")));
            }
        }
    }
    if packets.is_empty() {
        return Err(ServeError::Device("AAC encoder returned no packets".into()));
    }
    Ok(packets)
}

fn decode_audio_channel(
    bytes: &[u8],
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<Vec<f32>, ServeError> {
    let mut values = Vec::with_capacity(bytes.len() / std::mem::size_of::<f32>());
    for (index, word) in bytes.chunks_exact(4).enumerate() {
        if index % 16_384 == 0 {
            check_lifecycle(cancel, deadline)?;
        }
        values.push(f32::from_le_bytes(
            word.try_into()
                .expect("audio tensor bytes contain whole FP32 values"),
        ));
    }
    Ok(values)
}

fn strip_start_code(nal: &[u8]) -> &[u8] {
    if nal.starts_with(&[0, 0, 0, 1]) {
        &nal[4..]
    } else if nal.starts_with(&[0, 0, 1]) {
        &nal[3..]
    } else {
        nal
    }
}

fn add_output_bytes(total: &mut usize, bytes: usize) -> Result<(), ServeError> {
    *total = total
        .checked_add(bytes)
        .filter(|&total| total <= MAX_ARTIFACT_BYTES)
        .ok_or_else(|| {
            ServeError::Capacity(format!(
                "MP4 artifact exceeds the {MAX_ARTIFACT_BYTES}-byte output limit"
            ))
        })?;
    Ok(())
}

fn allocate_vec(count: usize, name: &str) -> Result<Vec<u8>, ServeError> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count)
        .map_err(|error| ServeError::Capacity(format!("{name} allocation failed: {error}")))?;
    bytes.resize(count, 0);
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mp4::Mp4Reader;

    #[test]
    fn video_packaging_observes_request_cancellation_before_encoding() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        let result = encode(
            &[],
            &[],
            VideoProfile {
                width: 1,
                height: 1,
                frames: 1,
                fps: 1,
                seconds: 1,
            },
            &cancel,
            None,
        );
        assert!(matches!(result, Err(ServeError::Cancelled)));
    }

    #[test]
    fn small_video_and_audio_encode_to_readable_mp4_tracks() {
        let profile = VideoProfile {
            width: 16,
            height: 16,
            frames: 2,
            fps: 2,
            seconds: 1,
        };
        let mut video = Vec::with_capacity(profile.width * profile.height * profile.frames * 3 * 4);
        for channel in 0..3 {
            for frame in 0..profile.frames {
                for pixel in 0..profile.width * profile.height {
                    let value = match (channel, frame, pixel % profile.width) {
                        (0, 0, 0..=7) => 0.8_f32,
                        (1, 1, 8..=15) => 0.6_f32,
                        _ => 0.2_f32,
                    };
                    video.extend_from_slice(&value.to_le_bytes());
                }
            }
        }
        let mut audio = Vec::with_capacity(2 * 1024 * 4);
        for channel in 0..2 {
            for sample in 0..1024 {
                let phase = sample as f32 / 16.0;
                let value = if channel == 0 {
                    phase.sin() * 0.1
                } else {
                    phase.cos() * 0.1
                };
                audio.extend_from_slice(&value.to_le_bytes());
            }
        }

        let bytes = encode(&video, &audio, profile, &CancellationToken::new(), None).unwrap();
        let mut reader =
            Mp4Reader::read_header(Cursor::new(bytes.clone()), bytes.len() as u64).unwrap();
        assert_eq!(reader.tracks().len(), 2);
        let video_track = reader.tracks().get(&VIDEO_TRACK).unwrap();
        assert_eq!(video_track.track_type().unwrap(), TrackType::Video);
        assert_eq!((video_track.width(), video_track.height()), (16, 16));
        assert_eq!(reader.sample_count(VIDEO_TRACK).unwrap(), 2);
        let audio_track = reader.tracks().get(&AUDIO_TRACK).unwrap();
        assert_eq!(audio_track.track_type().unwrap(), TrackType::Audio);
        assert_eq!(
            audio_track.sample_freq_index().unwrap(),
            SampleFreqIndex::Freq32000
        );
        assert_eq!(audio_track.channel_config().unwrap(), ChannelConfig::Stereo);
        assert!(reader.sample_count(AUDIO_TRACK).unwrap() > 0);
        assert!(reader.read_sample(VIDEO_TRACK, 1).unwrap().is_some());
        assert!(reader.read_sample(AUDIO_TRACK, 1).unwrap().is_some());
    }
}
