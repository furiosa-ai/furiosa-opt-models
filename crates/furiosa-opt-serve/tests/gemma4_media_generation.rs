//! Pinned Gemma4 generation through the Rust service, encoder, and decoder path.

mod common;

use furiosa_opt_serve::{GenerationEvent, ServeConfig, ServeEngine, ServiceRequest};
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

use common::gemma4::{GEMMA4_REPOSITORY as REPOSITORY, GEMMA4_REVISION as REVISION};

fn config() -> ServeConfig {
    serde_json::from_value(serde_json::json!({
        "bind": "127.0.0.1:0",
        "models": [{
            "alias": "gemma4",
            "checkpoint": REPOSITORY,
            "revision": REVISION,
            "kv_cache_blocks": 256,
            "chips": common::placement::selected_chips(1)
        }]
    }))
    .expect("the pinned Gemma4 serving profile is valid")
}

/// Image, audio, timestamped video, and MP4 video features reach one pinned Gemma4 generation call.
#[tokio::test(flavor = "multi_thread")]
async fn gemma4_generates_from_pinned_image_audio_and_video_url_media() {
    let engine = ServeEngine::builder(config())
        .build()
        .await
        .expect("the pinned Gemma4 decoder and media encoder load");

    let input = common::gemma4::generation_input();
    let request = ServiceRequest::new("gemma4", input).expect("the model alias is valid");
    let mut stream = engine
        .generate(request, CancellationToken::new())
        .await
        .expect("multimodal request is admitted");

    let (mut prompt_tokens, mut finished) = (0, false);
    while let Some(event) = stream.next().await {
        match event.expect("Gemma4 generation event succeeds") {
            GenerationEvent::Usage {
                prompt_tokens: used,
                ..
            } => prompt_tokens = used,
            GenerationEvent::Finished { .. } => finished = true,
            _ => {}
        }
    }
    assert!(
        prompt_tokens > 0,
        "the media prompt reached token generation"
    );
    assert!(finished, "the pinned media request completed generation");
    engine
        .shutdown()
        .await
        .expect("Gemma4 workers drain cleanly");
}
