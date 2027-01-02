use super::*;
use ::image::{DynamicImage, ImageFormat, Rgb, RgbImage};

async fn gemma4_processor_snapshot() -> (tempfile::TempDir, furiosa_opt_engine::CheckpointSnapshot)
{
    let directory = tempfile::tempdir().unwrap();
    std::fs::write(
        directory.path().join("config.json"),
        r#"{"model_type":"gemma4"}"#,
    )
    .unwrap();
    std::fs::write(
        directory.path().join("processor_config.json"),
        r#"{
            "processor_class":"Gemma4UnifiedProcessor",
            "image_processor":{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280},
            "video_processor":{"patch_size":16,"pooling_kernel_size":3,"max_soft_tokens":280},
            "feature_extractor":{"audio_samples_per_token":640,"sampling_rate":16000}
        }"#,
    )
    .unwrap();
    let snapshot = furiosa_opt_engine::CheckpointSnapshot::resolve(directory.path(), None)
        .await
        .unwrap();
    (directory, snapshot)
}

#[tokio::test]
async fn gemma4_encoder_preserves_image_audio_and_video_frame_order() {
    use super::Gemma4Processor;
    use crate::{EncodeItem, MediaInput, VideoFrame};
    use furiosa_opt_engine::ProcessedMedia;
    let (_directory, snapshot) = gemma4_processor_snapshot().await;
    let encoder = tokio::task::spawn_blocking(move || Gemma4Processor::load(&snapshot).unwrap())
        .await
        .unwrap();
    let image = MediaInput {
        bytes: include_bytes!("../../../../../docs/assets/favicon-64.png").to_vec(),
        mime_type: "image/png".into(),
    };
    let audio = MediaInput {
        bytes: include_bytes!("../../../tests/fixtures/gemma4/mono-16khz-pcm16-657-samples.wav")
            .to_vec(),
        mime_type: "audio/wav".into(),
    };
    let frames = [(1, 32), (2, 224)]
        .map(|(seconds, brightness)| {
            let pixels = RgbImage::from_pixel(64, 64, Rgb([brightness; 3]));
            let mut bytes = std::io::Cursor::new(Vec::new());
            DynamicImage::ImageRgb8(pixels)
                .write_to(&mut bytes, ImageFormat::Png)
                .unwrap();
            VideoFrame {
                timestamp: std::time::Duration::from_secs(seconds),
                image: MediaInput {
                    bytes: bytes.into_inner(),
                    mime_type: "image/png".into(),
                },
            }
        })
        .to_vec();
    let input = vec![
        EncodeItem::Image { input: image },
        EncodeItem::Audio { input: audio },
        EncodeItem::Video { frames },
    ];
    let output = encoder
        .process_with_check(input, &crate::ProcessingInputLimits::default(), || Ok(()))
        .unwrap();
    assert_eq!(output.len(), 4);
    assert!(matches!(&output[0], ProcessedMedia::Image { shape, .. } if shape[0] > 0));
    assert!(matches!(&output[1], ProcessedMedia::Audio { shape, .. } if shape[0] > 0));
    for (index, seconds, brightness) in [(2, 1, 32.0), (3, 2, 224.0)] {
        let ProcessedMedia::VideoFrame {
            timestamp,
            shape,
            values,
            ..
        } = &output[index]
        else {
            panic!("video frames must produce image features");
        };
        assert_eq!(*timestamp, std::time::Duration::from_secs(seconds));
        assert!(shape[0] > 0);
        assert!(
            values
                .iter()
                .all(|value| (*value - brightness / 255.0).abs() < 1e-6),
            "frame payloads must follow their own timestamps"
        );
    }
}

#[test]
fn expanded_video_features_obey_the_request_pixel_budget_before_frame_decode() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits, VideoFrame};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 1120,
            video_tokens: 1120,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let frames = (0..128)
        .map(|index| VideoFrame {
            timestamp: std::time::Duration::from_millis(index),
            image: MediaInput {
                // This must not reach image decoding: 128 × 1120 expanded rows exceed the
                // request's pixel budget before any frame is resized or patch-expanded.
                bytes: vec![0],
                mime_type: "image/png".into(),
            },
        })
        .collect();
    let error = processor.process_with_check(
        vec![EncodeItem::Video { frames }],
        &ProcessingInputLimits::default(),
        || Ok(()),
    );
    assert!(matches!(error, Err(EngineError::RequestTooLarge(_))));
}

#[test]
fn expanded_video_features_accept_the_exact_derived_pixel_budget() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits, VideoFrame};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 1120,
            video_tokens: 1120,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let mut limits = ProcessingInputLimits::default();
    limits.max_media_pixels = 16 * 1120 * 48 * 48;
    let error = processor.process_with_check(
        vec![EncodeItem::Video {
            frames: (0..16)
                .map(|index| VideoFrame {
                    timestamp: std::time::Duration::from_millis(index),
                    image: MediaInput {
                        bytes: vec![0],
                        mime_type: "image/png".into(),
                    },
                })
                .collect(),
        }],
        &limits,
        || Ok(()),
    );
    assert!(matches!(error, Err(EngineError::InvalidRequest(_))));
}

#[test]
fn decoded_image_pixels_obey_the_shared_request_limit() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let pixels = RgbImage::from_pixel(512, 512, Rgb([10, 20, 30]));
    let mut encoded = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(pixels)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();

    let mut limits = ProcessingInputLimits::default();
    // The profile's maximum 70 patches fit the aggregate feature budget (161,280 pixels),
    // while the decoded image itself exceeds this request limit (262,144 pixels).
    limits.max_media_pixels = 200_000;
    let error = processor.process_with_check(
        vec![EncodeItem::Image {
            input: MediaInput {
                bytes: encoded.into_inner(),
                mime_type: "image/png".into(),
            },
        }],
        &limits,
        || Ok(()),
    );

    assert!(matches!(
        error,
        Err(EngineError::InvalidRequest(message)) if message.contains("262144 pixels")
    ));
}

#[test]
fn decoded_image_at_the_pixel_limit_is_accepted() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let pixels = RgbImage::from_pixel(512, 512, Rgb([10, 20, 30]));
    let mut encoded = std::io::Cursor::new(Vec::new());
    DynamicImage::ImageRgb8(pixels)
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
    let mut limits = ProcessingInputLimits::default();
    limits.max_media_pixels = 512 * 512;

    let result = processor.process_with_check(
        vec![EncodeItem::Image {
            input: MediaInput {
                bytes: encoded.into_inner(),
                mime_type: "image/png".into(),
            },
        }],
        &limits,
        || Ok(()),
    );

    assert!(result.is_ok());
}

#[test]
fn decoded_audio_duration_obeys_the_shared_request_limit() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let input = MediaInput {
        bytes: mono_pcm16_wav(16_000, 16_001),
        mime_type: "audio/wav".into(),
    };
    let mut limits = ProcessingInputLimits::default();
    limits.max_audio_seconds = 1;

    let error = processor.process_with_check(vec![EncodeItem::Audio { input }], &limits, || Ok(()));

    assert!(matches!(
        error,
        Err(EngineError::InvalidRequest(message)) if message.contains("duration exceeds")
    ));
}

#[test]
fn decoded_audio_at_the_duration_limit_is_accepted() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let input = MediaInput {
        bytes: mono_pcm16_wav(16_000, 16_000),
        mime_type: "audio/wav".into(),
    };
    let mut limits = ProcessingInputLimits::default();
    limits.max_audio_seconds = 1;

    let result =
        processor.process_with_check(vec![EncodeItem::Audio { input }], &limits, || Ok(()));

    assert!(result.is_ok());
}

#[test]
fn decoded_audio_sample_bytes_obey_the_shared_request_limit() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let input = MediaInput {
        bytes: mono_pcm16_wav(16_000, 16_000),
        mime_type: "audio/wav".into(),
    };
    let mut limits = ProcessingInputLimits::default();
    limits.max_decoded_audio_bytes = 1024;

    let error = processor.process_with_check(vec![EncodeItem::Audio { input }], &limits, || Ok(()));

    assert!(matches!(
        error,
        Err(EngineError::RequestTooLarge(message)) if message.contains("decoded audio")
    ));
}

#[test]
fn decoded_audio_sample_byte_limit_applies_to_the_whole_request() {
    use super::{Gemma4MediaProfile, Gemma4Processor};
    use crate::{EncodeItem, MediaInput, ProcessingInputLimits};
    use furiosa_opt_engine::EngineError;

    let processor = Gemma4Processor {
        profile: Gemma4MediaProfile {
            patch_size: 16,
            pooling_kernel: 3,
            image_tokens: 70,
            video_tokens: 70,
            audio_samples_per_token: 640,
            audio_sampling_rate: 16_000,
        },
    };
    let audio = || MediaInput {
        bytes: mono_pcm16_wav(16_000, 256),
        mime_type: "audio/wav".into(),
    };
    let mut limits = ProcessingInputLimits::default();
    limits.max_decoded_audio_bytes = 256 * std::mem::size_of::<f32>();

    let error = processor.process_with_check(
        vec![
            EncodeItem::Audio { input: audio() },
            EncodeItem::Audio { input: audio() },
        ],
        &limits,
        || Ok(()),
    );

    assert!(matches!(error, Err(EngineError::RequestTooLarge(_))));
}

fn mono_pcm16_wav(sample_rate: u32, sample_frames: usize) -> Vec<u8> {
    let sample_bytes = u32::try_from(sample_frames * 2).unwrap();
    let mut wav = Vec::with_capacity(44 + sample_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + sample_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16_u32.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&1_u16.to_le_bytes());
    wav.extend_from_slice(&sample_rate.to_le_bytes());
    wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    wav.extend_from_slice(&2_u16.to_le_bytes());
    wav.extend_from_slice(&16_u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&sample_bytes.to_le_bytes());
    wav.resize(44 + sample_bytes as usize, 0);
    wav
}
