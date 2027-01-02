//! Pinned Gemma4 standalone media encoding through the opt-serve Rust service.

use std::time::Duration;

mod common;

use common::gemma4::{GEMMA4_REPOSITORY, GEMMA4_REVISION};
use furiosa_opt_engine::{
    EncodeInput, EncodedFeatures, EngineConfig, Modality, ProcessedMedia, ServiceRequest,
};
use tokio_util::sync::CancellationToken;

fn config() -> EngineConfig {
    serde_json::from_value(serde_json::json!({
        "models": [{
            "alias": "gemma4-encoder",
            "checkpoint": GEMMA4_REPOSITORY,
            "revision": GEMMA4_REVISION,
            "chips": [0],
            "execution": "media_encoder"
        }]
    }))
    .expect("the pinned Gemma4 standalone encoder profile is valid")
}

fn image_features(value: f32, timestamp: Option<Duration>) -> ProcessedMedia {
    let shape = [1, 48 * 48 * 3];
    let values = vec![value; shape[0] * shape[1]];
    let positions = vec![[0, 0]];
    match timestamp {
        Some(timestamp) => ProcessedMedia::VideoFrame {
            values,
            shape,
            positions,
            timestamp,
        },
        None => ProcessedMedia::Image {
            values,
            shape,
            positions,
        },
    }
}

fn input(reverse_video: bool) -> EncodeInput {
    let (first, second) = if reverse_video {
        (224.0 / 255.0, 32.0 / 255.0)
    } else {
        (32.0 / 255.0, 224.0 / 255.0)
    };
    EncodeInput::new(vec![
        image_features(0.25, None),
        ProcessedMedia::Audio {
            values: vec![0.0; 640],
            shape: [1, 640],
        },
        image_features(first, Some(Duration::from_millis(10))),
        image_features(second, Some(Duration::from_millis(40))),
    ])
    .unwrap()
}

fn assert_encoded_item(item: &EncodedFeatures) {
    assert_eq!(item.shape().len(), 2, "encoded features are a matrix");
    assert!(item.shape().iter().all(|dimension| *dimension > 0));
    assert_eq!(item.values().len(), item.shape()[0] * item.shape()[1]);
    assert!(item.values().iter().all(|value| value.is_finite()));
}

/// The model encoder preserves processed media modality and video-frame order.
#[tokio::test(flavor = "multi_thread")]
async fn gemma4_standalone_encode_preserves_image_audio_and_video_order() {
    let engine = common::device::build(config())
        .await
        .expect("the pinned Gemma4 standalone media encoder loads");

    let media_input = input(false);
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
            ServiceRequest::new("gemma4-encoder", input(true)).unwrap(),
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
