//! Media inputs scoped to the Gemma4 preprocessing unit contract.

pub(super) fn generation_input() -> crate::GenerateInput {
    use crate::{
        AudioInputTask, ContentPart, GenerateInput, MediaInput, Prompt, SamplingConfig, VideoFrame,
    };
    use std::time::Duration;
    let image = MediaInput {
        bytes: include_bytes!("../../../../../docs/assets/favicon-64.png").to_vec(),
        mime_type: "image/png".into(),
    };
    let audio = MediaInput {
        bytes: include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav")
            .to_vec(),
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
