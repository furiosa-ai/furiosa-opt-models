//! The two required Qwen3 score profiles through the actual Reference task API.

use furiosa_opt_serve::{ClassificationInput, RerankInput, ServeConfig, ServiceRequest};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

#[path = "common/placement.rs"]
mod placement;

#[path = "common/device.rs"]
mod device;

#[tokio::test(flavor = "multi_thread")]
async fn qwen3_serves_reranking_and_single_label_classification() {
    let fixtures: Value =
        serde_json::from_str(include_str!("serving_processor_fixtures.json")).unwrap();
    let fixture = &fixtures["qwen3_rerank"];
    let chips = placement::selected_chips(2);
    let model = |alias: &str, chip: usize, profile: Value| {
        serde_json::json!({
            "alias": alias,
            "checkpoint": fixture["id"],
            "revision": fixture["revision"],
            "decoder_output": "scores",
            "chips": [chip],
            "kv_cache_blocks": 8,
            "max_kv_cache_bytes_per_group": 1073741824_u64,
            "task_profile": profile,
        })
    };
    let config: ServeConfig = serde_json::from_value(serde_json::json!({
        "bind": "127.0.0.1:0",
        "models": [
            model("reranker", chips[0], serde_json::json!({"task": "rerank", "pair_template": "qwen3"})),
            model("classifier", chips[1], serde_json::json!({
                "task": "classification", "labels": ["relevant"], "activation": "sigmoid",
            })),
        ],
    })).unwrap();
    let engine = device::build(config).await.unwrap();
    let document = fixture["document"].as_str().unwrap().to_owned();
    let reranked = engine
        .rerank(
            ServiceRequest::new(
                "reranker",
                RerankInput::new(
                    fixture["query"].as_str().unwrap().to_owned(),
                    vec![
                        document.clone(),
                        "Basketball is a sport played by two teams.".to_owned(),
                    ],
                    None,
                )
                .unwrap(),
            )
            .unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let results = &reranked.output().results;
    assert_eq!(results.len(), 2);
    assert!(reranked.output().prompt_tokens > 0);
    assert!(
        results
            .iter()
            .all(|row| row.score.is_finite() && (0.0..=1.0).contains(&row.score))
    );
    assert!(
        results
            .windows(2)
            .all(|rows| rows[0].score >= rows[1].score)
    );
    assert_eq!(
        results
            .iter()
            .map(|row| row.index)
            .collect::<std::collections::BTreeSet<_>>(),
        std::collections::BTreeSet::from([0_usize, 1])
    );

    let classified = engine
        .classify(
            ServiceRequest::new(
                "classifier",
                ClassificationInput::new(
                    vec![
                        document,
                        "Basketball is a sport played by two teams.".to_owned(),
                    ],
                    true,
                )
                .unwrap(),
            )
            .unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(classified.output().results.len(), 2);
    assert!(classified.output().prompt_tokens > 0);
    for (index, row) in classified.output().results.iter().enumerate() {
        assert_eq!(row.index, index);
        assert_eq!(row.labels.len(), 1);
        assert_eq!(row.labels[0].label, "relevant");
        assert!(row.labels[0].score.is_finite() && (0.0..=1.0).contains(&row.labels[0].score));
    }
    engine.shutdown().await.unwrap();
}
