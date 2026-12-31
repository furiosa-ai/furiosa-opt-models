//! Pinned Qwen3 generation through one-host opt-serve data-parallel replicas.

use furiosa_opt_serve::{
    GenerateInput, GenerationEvent, GenerationStream, Prompt, SamplingConfig, ServiceRequest,
};
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

mod common;

const PROMPT: [u32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

fn request() -> ServiceRequest<GenerateInput> {
    let input = GenerateInput::new(
        Prompt::TokenIds(PROMPT.to_vec()),
        4,
        SamplingConfig::default(),
    )
    .expect("the bounded greedy request is valid");
    ServiceRequest::new("qwen3", input).expect("the Qwen3 alias is valid")
}

async fn tokens(mut stream: GenerationStream) -> Vec<u32> {
    let mut tokens = Vec::new();
    while let Some(event) = stream.next().await {
        if let GenerationEvent::Delta { token_ids, .. } =
            event.expect("Qwen3 generation event succeeds")
        {
            tokens.extend(token_ids);
        }
    }
    tokens
}

/// Two pinned one-chip Qwen3 replicas load and serve concurrent requests through opt-serve.
#[tokio::test(flavor = "multi_thread")]
async fn qwen3_serves_concurrent_generation_with_dp2() {
    let engine = common::device::build(common::qwen3::config(2))
        .await
        .expect("both pinned Qwen3 decoder replicas load");

    let first = engine
        .generate(request(), CancellationToken::new())
        .await
        .expect("the first request is admitted");
    // Keep the first route lease live while load-profile routing admits the second request.
    let second = engine
        .generate(request(), CancellationToken::new())
        .await
        .expect("the second request is admitted");
    let (first, second) = tokio::join!(tokens(first), tokens(second));
    assert!(!first.is_empty(), "the replicas generate tokens");
    assert_eq!(first, second, "DP2 replicas preserve greedy tokens");

    engine
        .shutdown()
        .await
        .expect("both Qwen3 workers drain cleanly");
}
