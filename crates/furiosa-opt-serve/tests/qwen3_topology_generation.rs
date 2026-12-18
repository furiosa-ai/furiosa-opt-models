//! Pinned Qwen3 generation through one-host opt-serve data-parallel replicas.

use furiosa_opt_serve::{
    GenerateInput, GenerationEvent, GenerationStream, Prompt, SamplingConfig, ServeConfig,
    ServiceRequest,
};
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

#[path = "common/placement.rs"]
mod placement;

#[path = "common/device.rs"]
mod device;

const CHECKPOINT: &str = "Qwen/Qwen3-0.6B";
const REVISION: &str = "c1899de289a04d12100db370d81485cdf75e47ca";
const PROMPT: [u32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

fn config(data_parallel: usize) -> ServeConfig {
    serde_json::from_value(serde_json::json!({
        "bind": "127.0.0.1:0",
        "dp_routing_profile": "load",
        "models": [{
            "alias": "qwen3",
            "checkpoint": CHECKPOINT,
            "revision": REVISION,
            "decoder_output": "tokens",
            "data_parallel": data_parallel,
            "tensor_parallel": 1,
            "pipeline_parallel": 1,
            "chips": placement::selected_chips(2),
            "kv_cache_blocks": 8,
            "max_kv_cache_bytes_per_group": 1073741824
        }]
    }))
    .expect("the pinned Qwen3 DP2 serving profile is valid")
}

fn request() -> ServiceRequest<GenerateInput> {
    let input = GenerateInput::new(
        Prompt::TokenIds(PROMPT.to_vec()),
        4,
        SamplingConfig::default(),
    )
    .expect("the bounded greedy request is valid");
    ServiceRequest::new("qwen3", input).expect("the Qwen3 alias is valid")
}

async fn assert_completed(mut stream: GenerationStream, choice_count: usize) {
    let mut prompt_tokens = 0;
    let mut finished = std::collections::BTreeSet::new();
    while let Some(event) = stream.next().await {
        match event.expect("Qwen3 generation event succeeds") {
            GenerationEvent::Usage {
                prompt_tokens: used,
                ..
            } => {
                assert_eq!(finished.len(), choice_count, "usage follows every choice");
                prompt_tokens = used;
            }
            GenerationEvent::Finished { choice, .. } => {
                assert!(finished.insert(choice), "each choice finishes once");
            }
            _ => {}
        }
    }
    assert!(prompt_tokens > 0, "the request reached token generation");
    assert_eq!(finished, (0..choice_count).collect());
}

/// Two pinned one-chip Qwen3 replicas load and serve concurrent requests through opt-serve.
#[tokio::test(flavor = "multi_thread")]
async fn qwen3_serves_concurrent_generation_with_dp2() {
    let engine = device::build(config(2))
        .await
        .expect("both pinned Qwen3 decoder replicas load");

    let report = engine.inspect(Some("qwen3")).unwrap();
    assert!(report.ready, "the configured model is ready");
    let model = report
        .models
        .iter()
        .find(|model| model.manifest.alias == "qwen3")
        .expect("the configured Qwen3 model is reported");
    assert!(model.loaded, "the Qwen3 task executor is loaded");
    let topology = model
        .configured_topology
        .as_ref()
        .expect("the configured topology is reported");
    assert_eq!(topology.data_parallel, 2);
    assert_eq!(topology.tensor_parallel, 1);
    assert_eq!(topology.pipeline_parallel, 1);
    assert_eq!(topology.chips, placement::selected_chips(2));

    let first = engine
        .generate(request(), CancellationToken::new())
        .await
        .expect("the first request is admitted");
    // Keep the first route lease live while load-profile routing admits the second request.
    let second = engine
        .generate_choices(request(), 2, CancellationToken::new())
        .await
        .expect("the second request's independent choices are admitted");
    tokio::join!(assert_completed(first, 1), assert_completed(second, 2));

    engine
        .shutdown()
        .await
        .expect("both Qwen3 workers drain cleanly");
}
