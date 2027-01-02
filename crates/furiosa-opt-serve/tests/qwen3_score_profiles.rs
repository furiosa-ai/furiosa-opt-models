//! The two required Qwen3 score profiles through the actual Reference task API.

use furiosa_opt_engine::{ClassificationInput, EngineConfig, RerankInput, ServiceRequest};
use furiosa_opt_serve::text::RerankPairTemplate;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

mod common;

#[tokio::test(flavor = "multi_thread")]
async fn qwen3_serves_reranking_and_single_label_classification() {
    let fixtures: Value =
        serde_json::from_str(include_str!("serving_processor_fixtures.json")).unwrap();
    let fixture = &fixtures["qwen3_rerank"];
    let model = |alias: &str, profile: Value| {
        serde_json::json!({
            "alias": alias,
            "checkpoint": fixture["id"],
            "revision": fixture["revision"],
            "decoder_output": "scores",
            "kv_cache_blocks": 8,
            "max_kv_cache_bytes_per_group": 1073741824_u64,
            "chips": [0],
            "task_profile": profile,
        })
    };
    let config: EngineConfig = serde_json::from_value(serde_json::json!({
        "models": [
            model("reranker", serde_json::json!({"task": "rerank", "pair_template": "qwen3"})),
            model("classifier", serde_json::json!({
                "task": "classification", "labels": ["relevant"], "activation": "sigmoid",
            })),
        ],
    }))
    .unwrap();
    let engine = common::device::build(config).await.unwrap();
    let document = fixture["document"].as_str().unwrap().to_owned();
    let unrelated = "Basketball is a sport played by two teams.";
    let processor = common::text::processor(
        fixture["id"].as_str().unwrap(),
        fixture["revision"].as_str(),
    )
    .await;
    let limits = furiosa_opt_serve::ProcessingInputLimits::default();
    let max_prompt_tokens = 32_768;
    let rerank_tokens = [
        processor
            .prepare_rerank_pair(
                fixture["query"].as_str().unwrap(),
                &document,
                RerankPairTemplate::Qwen3,
                &limits,
                max_prompt_tokens,
            )
            .unwrap(),
        processor
            .prepare_rerank_pair(
                fixture["query"].as_str().unwrap(),
                unrelated,
                RerankPairTemplate::Qwen3,
                &limits,
                max_prompt_tokens,
            )
            .unwrap(),
    ];
    let reranked = engine
        .rerank(
            ServiceRequest::new(
                "reranker",
                RerankInput::new(rerank_tokens.to_vec(), None).unwrap(),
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
    let relevant_score = results
        .iter()
        .find(|row| row.index == 0)
        .expect("the relevant document is returned")
        .score;
    let unrelated_score = results
        .iter()
        .find(|row| row.index == 1)
        .expect("the unrelated document is returned")
        .score;
    assert!(
        relevant_score > unrelated_score,
        "the Beijing answer should rank above the unrelated basketball passage"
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
                        common::text::tokenize(&processor, &document, max_prompt_tokens),
                        common::text::tokenize(&processor, unrelated, max_prompt_tokens),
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
    assert!(
        classified.output().results[0].labels[0].score
            > classified.output().results[1].labels[0].score,
        "the relevant document should score above the unrelated basketball passage"
    );
    engine.shutdown().await.unwrap();
}
