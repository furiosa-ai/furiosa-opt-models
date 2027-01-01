//! Pinned Gemma4 standalone media encoding through the opt-serve Rust service.

use std::time::Duration;

mod common;

use common::gemma4::{GEMMA4_REPOSITORY, GEMMA4_REVISION, short_wav};
use furiosa_opt_engine::{
    EncodeInput, EncodeItem, EncodedFeatures, EngineConfig, Modality, ServiceRequest,
};
use furiosa_opt_serve::{MediaInput, VideoFrame};
use tokio_util::sync::CancellationToken;

fn config() -> EngineConfig {
    serde_json::from_value(serde_json::json!({
        "models": [{
            "alias": "gemma4-encoder",
            "checkpoint": GEMMA4_REPOSITORY,
            "revision": GEMMA4_REVISION,
            "execution": "media_encoder"
        }]
    }))
    .expect("the pinned Gemma4 standalone encoder profile is valid")
}

fn image() -> MediaInput {
    MediaInput {
        bytes: include_bytes!("../../../docs/assets/favicon-64.png").to_vec(),
        mime_type: "image/png".into(),
    }
}

fn frame_image(brightness: u8) -> MediaInput {
    let pixels = image::RgbImage::from_fn(64, 64, |x, y| {
        if (x / 16 + y / 8) % 2 == 0 {
            image::Rgb([brightness, 32, 255 - brightness])
        } else {
            image::Rgb([255 - brightness, brightness, 64])
        }
    });
    let mut bytes = std::io::Cursor::new(Vec::new());
    image::DynamicImage::ImageRgb8(pixels)
        .write_to(&mut bytes, image::ImageFormat::Png)
        .unwrap();
    MediaInput {
        bytes: bytes.into_inner(),
        mime_type: "image/png".into(),
    }
}

fn input(first: MediaInput, second: MediaInput) -> EncodeInput {
    EncodeInput::new(vec![
        EncodeItem::Image { input: image() },
        EncodeItem::Audio {
            input: MediaInput {
                bytes: short_wav(),
                mime_type: "audio/wav".into(),
            },
        },
        EncodeItem::Video {
            frames: vec![
                VideoFrame {
                    timestamp: Duration::from_millis(10),
                    image: first,
                },
                VideoFrame {
                    timestamp: Duration::from_millis(40),
                    image: second,
                },
            ],
        },
    ])
    .unwrap()
}

fn assert_encoded_item(item: &EncodedFeatures) {
    assert_eq!(item.shape().len(), 2, "encoded features are a matrix");
    assert!(item.shape().iter().all(|dimension| *dimension > 0));
    assert_eq!(item.values().len(), item.shape()[0] * item.shape()[1]);
    assert!(item.values().iter().all(|value| value.is_finite()));
}

/// The standalone service processor and encoder preserve modality and video-frame order.
#[tokio::test(flavor = "multi_thread")]
async fn gemma4_standalone_encode_preserves_image_audio_and_video_order() {
    let engine = common::device::build(config())
        .await
        .expect("the pinned Gemma4 standalone media encoder loads");

    let dark = frame_image(32);
    let bright = frame_image(224);
    let media_input = input(dark.clone(), bright.clone());
    let request = ServiceRequest::new("gemma4-encoder", media_input)
        .expect("the configured encoder alias is valid");
    let response = engine
        .encode(request, CancellationToken::new())
        .await
        .expect("the standalone media request is encoded");

    let items = &response.output().items;
    assert_eq!(
        items.len(),
        4,
        "one result per image, audio, or video frame"
    );
    assert_eq!(items[0].modality(), Modality::Image);
    assert_eq!(items[0].timestamp(), None);
    assert_eq!(items[1].modality(), Modality::Audio);
    assert_eq!(items[1].timestamp(), None);
    assert_eq!(items[2].modality(), Modality::Video);
    assert_eq!(items[2].timestamp(), Some(Duration::from_millis(10)));
    assert_eq!(items[3].modality(), Modality::Video);
    assert_eq!(items[3].timestamp(), Some(Duration::from_millis(40)));
    for item in items {
        assert_encoded_item(item);
    }

    let reversed = engine
        .encode(
            ServiceRequest::new("gemma4-encoder", input(bright, dark)).unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let reversed = &reversed.output().items;
    assert_ne!(
        items[2].values(),
        items[3].values(),
        "distinct video frames must produce distinct features"
    );
    assert_eq!(items[2].shape(), reversed[3].shape());
    assert_eq!(items[2].values(), reversed[3].values());
    assert_eq!(items[3].shape(), reversed[2].shape());
    assert_eq!(items[3].values(), reversed[2].values());
    assert_eq!(reversed[2].timestamp(), Some(Duration::from_millis(10)));
    assert_eq!(reversed[3].timestamp(), Some(Duration::from_millis(40)));

    engine
        .shutdown()
        .await
        .expect("the standalone media encoder drains cleanly");
}
