//! Fixed-profile H3 FP32 tensor to bounded H.264/AAC MP4 packaging.

use std::io::Cursor;

use furiosa_opt_engine::diffusion::minimax_h3::Decoded;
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

use crate::ServeError;

const VIDEO_WIDTH: usize = 1344;
const VIDEO_HEIGHT: usize = 768;
const VIDEO_FRAMES: usize = 124;
const VIDEO_FPS: u32 = 24;
const AUDIO_SAMPLE_RATE: u32 = 32_000;
const AUDIO_SAMPLES: usize = 165_600;
const MAX_ARTIFACT_BYTES: usize = 64 * 1024 * 1024;
const VIDEO_TRACK: u32 = 1;
const AUDIO_TRACK: u32 = 2;
const MOVIE_TIMESCALE: u32 = 96_000;

/// Encode one H3's channel-first video and channel-major audio tensors to one bounded MP4.
pub(crate) fn encode(video: Decoded<5>, audio: Decoded<3>) -> Result<Vec<u8>, ServeError> {
    let expected_video_shape = [1, 3, VIDEO_FRAMES, VIDEO_HEIGHT, VIDEO_WIDTH];
    let expected_audio_shape = [2, 1, AUDIO_SAMPLES];
    if video.shape != expected_video_shape
        || video.values.len() != expected_video_shape.into_iter().product::<usize>()
    {
        return Err(ServeError::Device(format!(
            "H3 video decoder returned shape {:?} and {} values; expected {:?}",
            video.shape,
            video.values.len(),
            expected_video_shape
        )));
    }
    if audio.shape != expected_audio_shape
        || audio.values.len() != expected_audio_shape.into_iter().product::<usize>()
    {
        return Err(ServeError::Device(format!(
            "H3 audio decoder returned shape {:?} and {} values; expected {:?}",
            audio.shape,
            audio.values.len(),
            expected_audio_shape
        )));
    }

    let audio_packets = encode_audio(&audio.values)?;
    let mut h264 = Encoder::with_api_config(
        OpenH264API::from_source(),
        EncoderConfig::new()
            .bitrate(BitRate::from_bps(8_000_000))
            .max_frame_rate(FrameRate::from_hz(VIDEO_FPS as f32))
            .usage_type(UsageType::CameraVideoNonRealTime)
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

    let frame_pixels = VIDEO_WIDTH * VIDEO_HEIGHT;
    let channel_stride = VIDEO_FRAMES * frame_pixels;
    let mut rgb = allocate_vec(frame_pixels * 3, "H3 RGB frame")?;
    let mut sps = None;
    let mut pps = None;
    let mut video_track_added = false;
    let mut output_bytes = 0usize;

    for frame_index in 0..VIDEO_FRAMES {
        let frame_start = frame_index * frame_pixels;
        for pixel in 0..frame_pixels {
            for channel in 0..3 {
                let value = video.values[channel * channel_stride + frame_start + pixel];
                if !value.is_finite() {
                    return Err(ServeError::Device(format!(
                        "H3 video frame {frame_index} contains a non-finite value"
                    )));
                }
                rgb[pixel * 3 + channel] = (value.clamp(0.0, 1.0) * 255.0).round() as u8;
            }
        }

        let yuv = YUVBuffer::from_rgb_source(RgbSliceU8::new(&rgb, (VIDEO_WIDTH, VIDEO_HEIGHT)));
        let encoded = h264
            .encode_at(
                &yuv,
                Timestamp::from_millis((frame_index as u64 * 1000) / u64::from(VIDEO_FPS)),
            )
            .map_err(|error| ServeError::Device(format!("encode H3 video frame: {error}")))?;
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
                    timescale: VIDEO_FPS,
                    language: "und".into(),
                    media_conf: MediaConfig::AvcConfig(AvcConfig {
                        width: VIDEO_WIDTH as u16,
                        height: VIDEO_HEIGHT as u16,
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
            "H3 MP4 artifact size {} exceeds the {}-byte output limit",
            bytes.len(),
            MAX_ARTIFACT_BYTES
        )));
    }
    Ok(bytes)
}

fn encode_audio(values: &[f32]) -> Result<Vec<rusty_aac::EncodedPacket>, ServeError> {
    let (left, right) = values.split_at(AUDIO_SAMPLES);
    let mut encoder = AacEncoder::new(AacEncoderConfig {
        bitrate_bps: 128_000,
        ..AacEncoderConfig::default()
    });
    encoder
        .push_pcm_planar(&[left, right], AUDIO_SAMPLE_RATE)
        .map_err(|error| ServeError::Device(format!("encode H3 AAC audio: {error}")))?;
    encoder.finish();

    let mut packets = Vec::new();
    let mut byte_count = 0usize;
    loop {
        match encoder.next_packet() {
            Ok(packet) => {
                add_output_bytes(&mut byte_count, packet.data.len())?;
                packets.try_reserve(1).map_err(|error| {
                    ServeError::Capacity(format!("H3 AAC packet allocation failed: {error}"))
                })?;
                packets.push(packet);
            }
            Err(AacError::Eof) => break,
            Err(error) => {
                return Err(ServeError::Device(format!("drain H3 AAC encoder: {error}")));
            }
        }
    }
    if packets.is_empty() {
        return Err(ServeError::Device(
            "H3 AAC encoder returned no packets".into(),
        ));
    }
    Ok(packets)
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
                "H3 MP4 artifact exceeds the {MAX_ARTIFACT_BYTES}-byte output limit"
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
