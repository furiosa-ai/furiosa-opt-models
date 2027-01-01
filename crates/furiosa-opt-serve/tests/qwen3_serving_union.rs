//! Native coverage of the serving capabilities also exposed by the repository's plugins.

use furiosa_opt_serve::{
    DecoderOutputMode, EmbeddingInput, EmbeddingPooling, GenerateInput, GenerationEvent,
    ModelControl, Prompt, ResidencyTag, SamplingConfig, SchedulerConfig, ServiceRequest,
    SpeculationConfig,
};
use futures_util::StreamExt;
use tokio_util::sync::CancellationToken;

mod common;

const PROMPT: [u32; 25] = [
    641, 1235, 25, 16246, 264, 3482, 2711, 3239, 11, 17179, 9760, 46769, 429, 4226, 279, 3239,
    11361, 25, 3838, 374, 279, 6722, 315, 5616, 30,
];

async fn generate(
    engine: &furiosa_opt_serve::ServingEngine,
    prompt: Vec<u32>,
) -> (Vec<u32>, usize) {
    let mut sampling = SamplingConfig::default();
    sampling.ignore_eos = true;
    let input = GenerateInput::new(Prompt::TokenIds(prompt), 4, sampling).unwrap();
    let mut stream = engine
        .generate(
            ServiceRequest::new("qwen3", input).unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    let mut tokens = Vec::new();
    let mut cached = 0;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            GenerationEvent::Delta { token_ids, .. } => tokens.extend(token_ids),
            GenerationEvent::Usage { cached_tokens, .. } => cached = cached_tokens,
            _ => {}
        }
    }
    (tokens, cached)
}

#[tokio::test(flavor = "multi_thread")]
async fn known_prefill_lookahead_and_draft_model_preserve_greedy_tokens() {
    let mut config = common::qwen3::config(1);
    config
        .update_models(|models| models[0].batch_invariant = true)
        .unwrap();
    let baseline = common::device::build(config.clone()).await.unwrap();
    let inspection = baseline.inspect(Some("qwen3")).unwrap();
    assert_eq!(
        inspection.models[0].supported_tasks,
        vec![furiosa_opt_serve::TaskKind::Generate]
    );
    assert_eq!(inspection.models[0].model.output, "Tokens");
    assert!(inspection.models[0].model.context_window.unwrap() > PROMPT.len());
    assert!(inspection.models[0].model.rows.unwrap() > 0);
    assert!(inspection.models[0].loaded);
    assert_eq!(inspection.models[0].model.alias, config.models()[0].alias);
    assert_eq!(
        inspection.models[0].model.checkpoint,
        config.models()[0].checkpoint
    );
    assert_eq!(
        inspection.models[0].model.revision,
        config.models()[0].revision
    );
    // The device fixture resolves placements in its owned config, leaving this clone unresolved.
    config
        .update_models(|models| {
            models[0].chips = inspection.models[0].configured_topology.chips.clone();
        })
        .unwrap();
    let offline = furiosa_opt_serve::ServingEngine::inspect_config(&config, Some("qwen3"))
        .await
        .unwrap();
    assert!(!offline.models[0].loaded);
    assert_eq!(
        offline.models[0].supported_tasks,
        inspection.models[0].supported_tasks
    );
    assert_eq!(
        offline.models[0].model.revision,
        inspection.models[0].model.revision
    );
    assert!(matches!(
        baseline.inspect(Some("missing")),
        Err(furiosa_opt_serve::ServeError::NotFound(_))
    ));
    assert!(matches!(
        furiosa_opt_serve::ServingEngine::inspect_config(&config, Some("missing")).await,
        Err(furiosa_opt_serve::ServeError::NotFound(_))
    ));
    let expected = generate(&baseline, PROMPT.to_vec()).await.0;
    assert_eq!(
        expected.len(),
        4,
        "the greedy baseline must emit the requested token count"
    );
    baseline.shutdown().await.unwrap();
    drop(baseline);
    let mut scheduler = config.scheduler().clone();
    scheduler.step_token_budget = 4;
    scheduler.prefill_chunk_tokens = 4;
    config = config.with_scheduler(scheduler).unwrap();
    let overlapped = common::device::build(config.clone()).await.unwrap();
    assert_eq!(generate(&overlapped, PROMPT.to_vec()).await.0, expected);
    overlapped.shutdown().await.unwrap();
    drop(overlapped);
    let mut scheduler = config.scheduler().clone();
    scheduler.step_token_budget = 16;
    config = config.with_scheduler(scheduler).unwrap();
    config
        .update_models(|models| {
            let model = &mut models[0];
            model.speculation = Some(SpeculationConfig::DraftModel {
                checkpoint: model.checkpoint.clone(),
                revision: model.revision.clone(),
                chips: Vec::new(),
                max_tokens: 3,
                mask_token_id: None,
                parallel_drafting: false,
            });
        })
        .unwrap();
    let speculative = common::device::build(config).await.unwrap();
    assert_eq!(generate(&speculative, PROMPT.to_vec()).await.0, expected);
    speculative.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn hidden_token_rows_pool_and_normalize_after_dimension_truncation() {
    let mut config = common::qwen3::config(1);
    config
        .update_models(|models| {
            models[0].architecture = Some("Qwen3Model".into());
            models[0].decoder_output = DecoderOutputMode::Hidden;
        })
        .unwrap();
    let engine = common::device::build(config).await.unwrap();
    assert_eq!(
        engine.inspect(Some("qwen3")).unwrap().models[0].supported_tasks,
        vec![furiosa_opt_serve::TaskKind::Embed]
    );
    let input = EmbeddingInput::from_token_ids(vec![PROMPT.to_vec()], Some(8))
        .unwrap()
        .with_pooling(EmbeddingPooling::Mean)
        .with_normalization(false)
        .with_token_embeddings(true);
    let (_, result) = engine
        .embed(
            ServiceRequest::new("qwen3", input).unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        .into_parts();
    let rows = &result.token_embeddings.as_ref().unwrap()[0];
    assert_eq!(rows.len(), PROMPT.len());
    for column in 0..8 {
        let mean = rows.iter().map(|row| row[column]).sum::<f32>() / rows.len() as f32;
        assert!((result.embeddings[0][column] - mean).abs() < 1e-4);
    }
    let input = EmbeddingInput::from_token_ids(vec![PROMPT.to_vec()], Some(8)).unwrap();
    let (_, normalized) = engine
        .embed(
            ServiceRequest::new("qwen3", input).unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap()
        .into_parts();
    let norm = normalized.embeddings[0]
        .iter()
        .map(|v| f64::from(*v).powi(2))
        .sum::<f64>();
    assert!((norm - 1.0).abs() < 1e-5);
    engine.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn weight_sleep_wake_and_reload_preserve_output() {
    let mut config = common::qwen3::config(1);
    config
        .update_models(|models| models[0].enable_sleep_mode = true)
        .unwrap();
    let engine = common::device::build(config).await.unwrap();
    let expected = generate(&engine, PROMPT.to_vec()).await.0;
    let sleeping = engine
        .control(
            ServiceRequest::new(
                "qwen3",
                ModelControl::Sleep {
                    level: furiosa_opt_serve::SleepLevel::KeepHostWeights,
                    tags: vec![ResidencyTag::Weights],
                },
            )
            .unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(!sleeping.output().groups[0].ready);
    let awake = engine
        .control(
            ServiceRequest::new(
                "qwen3",
                ModelControl::Wake {
                    tags: vec![ResidencyTag::Weights],
                },
            )
            .unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert!(awake.output().groups[0].ready);
    assert_eq!(generate(&engine, PROMPT.to_vec()).await.0, expected);
    engine
        .control(
            ServiceRequest::new("qwen3", ModelControl::Reload).unwrap(),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(generate(&engine, PROMPT.to_vec()).await.0, expected);
    engine.shutdown().await.unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn evicted_completed_prefix_restores_from_host_with_fresh_device_pages() {
    let mut config = common::qwen3::config(1);
    config
        .update_models(|models| {
            models[0].kv_cache_blocks = 4;
            models[0].host_kv_cache_bytes = 32 * 1024 * 1024;
        })
        .unwrap();
    let engine = common::device::build(config).await.unwrap();
    let expected = generate(&engine, PROMPT.to_vec()).await.0;
    for token in [50, 51, 52] {
        let mut other = PROMPT.to_vec();
        other[0] = token;
        generate(&engine, other).await;
    }
    let (restored, cached) = generate(&engine, PROMPT.to_vec()).await;
    assert_eq!(restored, expected);
    assert!(cached > 0);
    engine.shutdown().await.unwrap();
}
