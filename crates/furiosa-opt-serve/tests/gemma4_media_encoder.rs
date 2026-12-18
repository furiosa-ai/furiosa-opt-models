//! Pinned Gemma4 standalone media encoding through the opt-serve Rust service.

use std::time::Duration;

mod common;

use common::gemma4::{GEMMA4_REPOSITORY, GEMMA4_REVISION, short_wav};
use furiosa_opt_serve::{
    EncodeInput, EncodeItem, MediaInput, Modality, ServeConfig, ServeEngine, ServiceRequest,
    VideoFrame,
};
use tokio_util::sync::CancellationToken;

fn config() -> ServeConfig {
    serde_json::from_value(serde_json::json!({
        "bind": "127.0.0.1:0",
        "models": [{
            "alias": "gemma4-encoder",
            "checkpoint": GEMMA4_REPOSITORY,
            "revision": GEMMA4_REVISION,
            "execution": "media_encoder",
            "chips": common::placement::selected_chips(1)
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

fn assert_encoded_item(item: &furiosa_opt_serve::EncodedMedia) {
    assert_eq!(item.shape.len(), 2, "encoded features are a matrix");
    assert!(item.shape.iter().all(|dimension| *dimension > 0));
    assert_eq!(item.values.len(), item.shape[0] * item.shape[1]);
    assert!(item.values.iter().all(|value| value.is_finite()));
}

/// The standalone service processor and encoder preserve modality and video-frame order.
#[tokio::test(flavor = "multi_thread")]
async fn gemma4_standalone_encode_preserves_image_audio_and_video_order() {
    let engine = ServeEngine::builder(config())
        .build()
        .await
        .expect("the pinned Gemma4 standalone media encoder loads");

    let still = image();
    let video_frames = vec![
        VideoFrame {
            timestamp: Duration::from_millis(10),
            image: still.clone(),
        },
        VideoFrame {
            timestamp: Duration::from_millis(40),
            image: still.clone(),
        },
    ];
    let input = EncodeInput::new(vec![
        EncodeItem::Image {
            input: still.clone(),
        },
        EncodeItem::Audio {
            input: MediaInput {
                bytes: short_wav(),
                mime_type: "audio/wav".into(),
            },
        },
        EncodeItem::Video {
            frames: video_frames,
        },
    ])
    .expect("the bounded image, audio, and video request is valid");
    let request = ServiceRequest::new("gemma4-encoder", input)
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
    assert_eq!(items[0].modality, Modality::Image);
    assert_eq!(items[0].timestamp, None);
    assert_eq!(items[1].modality, Modality::Audio);
    assert_eq!(items[1].timestamp, None);
    assert_eq!(items[2].modality, Modality::Video);
    assert_eq!(items[2].timestamp, Some(Duration::from_millis(10)));
    assert_eq!(items[3].modality, Modality::Video);
    assert_eq!(items[3].timestamp, Some(Duration::from_millis(40)));
    for item in items {
        assert_encoded_item(item);
    }

    engine
        .shutdown()
        .await
        .expect("the standalone media encoder drains cleanly");
}
