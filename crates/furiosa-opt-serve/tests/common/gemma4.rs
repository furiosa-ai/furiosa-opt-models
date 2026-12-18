//! Pinned Gemma4 repository identity and deterministic audio input for Gemma4 media tests.

use std::f32::consts::TAU;

pub(crate) const GEMMA4_REPOSITORY: &str = "unsloth/gemma-4-12b-it-NVFP4";
pub(crate) const GEMMA4_REVISION: &str = "b1f649734b34aa5575b03d186abd1b9be3d0d5c4";

pub(crate) fn short_wav() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 16_000;
    const SAMPLES: u32 = 640;
    let data_bytes = SAMPLES * 2;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&(SAMPLE_RATE * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for sample in 0..SAMPLES {
        let phase = TAU * 440.0 * sample as f32 / SAMPLE_RATE as f32;
        let value = (phase.sin() * i16::MAX as f32 * 0.25) as i16;
        wav.extend_from_slice(&value.to_le_bytes());
    }
    wav
}

pub(crate) fn generation_input() -> furiosa_opt_serve::GenerateInput {
    use furiosa_opt_serve::{
        AudioInputTask, ContentPart, GenerateInput, MediaInput, Prompt, SamplingConfig, VideoFrame,
    };
    use std::time::Duration;
    let image = MediaInput {
        bytes: include_bytes!("../../../../docs/assets/favicon-64.png").to_vec(),
        mime_type: "image/png".into(),
    };
    let audio = MediaInput {
        bytes: short_wav(),
        mime_type: "audio/wav".into(),
    };
    let prompt = Prompt::Media(vec![
        ContentPart::Text("Describe these inputs. Image: ".into()),
        ContentPart::Image(image.clone()),
        ContentPart::Text(" Audio: ".into()),
        ContentPart::Audio {
            input: audio.clone(),
            task: AudioInputTask::Perception,
        },
        ContentPart::Text(" Video: ".into()),
        ContentPart::Video {
            frames: vec![VideoFrame {
                timestamp: Duration::from_secs(1),
                image,
            }],
            audio: Some(audio),
        },
        ContentPart::Text(" MP4 video: ".into()),
        ContentPart::VideoContainer(MediaInput {
            bytes: short_h264_mp4(),
            mime_type: "video/mp4".into(),
        }),
    ]);
    GenerateInput::new(prompt, 1, SamplingConfig::default())
        .expect("one-token generation input is valid")
}

fn short_h264_mp4() -> Vec<u8> {
    use mp4::{AvcConfig, FourCC, Mp4Config, Mp4Sample, Mp4Writer, TrackConfig};
    use openh264::{
        encoder::Encoder,
        formats::{RgbSliceU8, YUVBuffer},
    };
    use std::io::Cursor;
    const WIDTH: usize = 64;
    const HEIGHT: usize = 64;

    let mut encoder = Encoder::new().expect("OpenH264 test encoder initializes");
    let mut sps = None;
    let mut pps = None;
    let mut samples = Vec::new();
    for brightness in [32u8, 224] {
        let pixels = vec![brightness; WIDTH * HEIGHT * 3];
        let frame = RgbSliceU8::new(&pixels, (WIDTH, HEIGHT));
        let frame = YUVBuffer::from_rgb_source(frame);
        let encoded = encoder.encode(&frame).expect("test frame encodes as H.264");
        let mut sample = Vec::new();
        for layer_index in 0..encoded.num_layers() {
            let layer = encoded.layer(layer_index).expect("encoded layer exists");
            for nal_index in 0..layer.nal_count() {
                let nal = layer.nal_unit(nal_index).expect("encoded NAL exists");
                // OpenH264 emits Annex-B start codes; MP4 stores bare length-prefixed NALs.
                let nal = nal
                    .strip_prefix(&[0, 0, 0, 1])
                    .or_else(|| nal.strip_prefix(&[0, 0, 1]))
                    .unwrap_or(nal);
                let header = *nal.first().expect("encoded NAL has a header");
                match header & 0x1f {
                    7 => sps = Some(nal.to_vec()),
                    8 => pps = Some(nal.to_vec()),
                    _ => {
                        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
                        sample.extend_from_slice(nal);
                    }
                }
            }
        }
        samples.push(sample);
    }

    let config = Mp4Config {
        major_brand: FourCC::from(*b"isom"),
        minor_version: 512,
        compatible_brands: vec![
            FourCC::from(*b"isom"),
            FourCC::from(*b"iso2"),
            FourCC::from(*b"avc1"),
            FourCC::from(*b"mp41"),
        ],
        timescale: 1_000,
    };
    let mut writer =
        Mp4Writer::write_start(Cursor::new(Vec::new()), &config).expect("MP4 writer initializes");
    writer
        .add_track(&TrackConfig::from(AvcConfig {
            width: WIDTH as u16,
            height: HEIGHT as u16,
            seq_param_set: sps.expect("encoder emits H.264 SPS"),
            pic_param_set: pps.expect("encoder emits H.264 PPS"),
        }))
        .expect("MP4 writer adds an H.264 track");
    for (index, sample) in samples.into_iter().enumerate() {
        writer
            .write_sample(
                1,
                &Mp4Sample {
                    start_time: index as u64 * 1_000,
                    duration: 1_000,
                    rendering_offset: 0,
                    is_sync: index == 0,
                    bytes: sample.into(),
                },
            )
            .expect("MP4 writer adds each test frame");
    }
    writer.write_end().expect("MP4 writer finalizes");
    writer.into_writer().into_inner()
}
