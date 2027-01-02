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
