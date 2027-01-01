use std::{collections::BTreeMap, time::Instant};

use futures_util::{StreamExt, TryStreamExt};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use tokio_util::sync::CancellationToken;

use crate::{
    EngineError, InspectionModel, ModelConfig, ServingEngine, TopologyInfo,
    request::{FinishReason, GenerateInput, GenerationEvent, SamplingOptions, ServiceRequest},
    text::{GenerationSettings, Prompt, TextProcessors},
};

/// One validated text-generation workload for a configured model alias.
#[derive(Clone, Debug)]
pub struct BenchmarkPlan {
    model: String,
    prompt: BenchmarkPrompt,
    max_output_tokens: std::num::NonZeroUsize,
    workload: BenchmarkWorkload,
    ignore_eos: bool,
}

#[derive(Clone, Debug)]
enum BenchmarkPrompt {
    Text(String),
    RandomTokenIds {
        tokens_per_request: std::num::NonZeroUsize,
        vocabulary_size: std::num::NonZeroUsize,
        seed: u64,
    },
}

/// Prompt shape and deterministic inputs used by a benchmark report.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum BenchmarkPromptReport {
    Text,
    RandomTokenIds {
        tokens_per_request: usize,
        vocabulary_size: usize,
        seed: u64,
    },
}

/// Measured and warmup request counts for one bounded concurrent run.
#[derive(Clone, Debug)]
pub struct BenchmarkWorkload {
    requests: std::num::NonZeroUsize,
    concurrency: std::num::NonZeroUsize,
    warmup_requests: usize,
}

/// Cache tier selected for a benchmarked decoder group.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkCacheTier {
    DeviceHbm,
}

/// Checkpoint and loaded topology identity attached to a benchmark report.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkModel {
    pub alias: String,
    pub checkpoint: String,
    pub revision: Option<String>,
    pub architecture: Option<String>,
    pub size: Option<String>,
    pub topology: TopologyInfo,
    pub cache_tier: BenchmarkCacheTier,
    pub kv_cache_blocks_per_group: usize,
    pub max_kv_cache_bytes_per_group: usize,
}

/// Request shape reported for a completed benchmark run.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkWorkloadReport {
    pub measured_requests: usize,
    pub warmup_requests: usize,
    pub concurrency: usize,
    pub prompt: BenchmarkPromptReport,
    pub max_output_tokens: usize,
    pub ignore_eos: bool,
    pub sampling: BenchmarkSampling,
}

/// Sampling policy supported by the current benchmark command.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkSampling {
    Greedy,
}

/// Aggregate prompt, cached-prompt, and completion token counts.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkTokenTotals {
    pub prompt: usize,
    pub cached_prompt: usize,
    pub output: usize,
}

/// Throughput and per-request latency summaries for measured requests.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkTimingReport {
    pub wall_time_ms: f64,
    pub requests_per_second: f64,
    pub output_tokens_per_second: f64,
    pub ttft_ms: Option<LatencySummary>,
    /// TPOT samples require one token per delta event and at least two emitted tokens.
    pub tpot_ms: Option<LatencySummary>,
    pub end_to_end_ms: LatencySummary,
}

/// Origin of cumulative metrics used to measure serving-engine work during this run.
#[derive(Clone, Copy, Debug, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum BenchmarkMetricsScope {
    ProcessGlobalDelta,
    Unavailable,
}

/// Aggregate histogram observations recorded during the measured interval.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkMetricSummary {
    pub samples: u64,
    pub total_ms: f64,
    pub mean_ms: f64,
}

/// Serving-engine timing breakdown from native model calls and host sampling.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkEngineTimings {
    pub scope: BenchmarkMetricsScope,
    pub host_sampler: Option<BenchmarkMetricSummary>,
    pub decoder_submission: Option<BenchmarkMetricSummary>,
    pub decoder_completion_wait: Option<BenchmarkMetricSummary>,
    /// Runtime submit call through tracked completion, including submission overhead.
    pub decoder_launch_to_completion: Option<BenchmarkMetricSummary>,
    pub decoder_output_transfer: Option<BenchmarkMetricSummary>,
}

/// Nearest-rank latency distribution in milliseconds.
#[derive(Clone, Debug, Serialize)]
pub struct LatencySummary {
    pub samples: usize,
    pub min_ms: f64,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p90_ms: f64,
    pub p99_ms: f64,
    pub max_ms: f64,
}

/// Reproducible workload and aggregate results from one benchmark run.
#[derive(Clone, Debug, Serialize)]
pub struct BenchmarkReport {
    pub model: BenchmarkModel,
    pub workload: BenchmarkWorkloadReport,
    pub tokens: BenchmarkTokenTotals,
    pub timing: BenchmarkTimingReport,
    pub engine_timings: BenchmarkEngineTimings,
    pub finish_reasons: BTreeMap<String, usize>,
}

struct RequestResult {
    prompt_tokens: usize,
    cached_tokens: usize,
    output_tokens: usize,
    ttft_ms: Option<f64>,
    tpot_ms: Option<f64>,
    end_to_end_ms: f64,
    finish_reason: FinishReason,
}

#[derive(Default)]
struct HistogramTotals {
    samples: u64,
    duration_seconds: f64,
}

/// Measure repeated greedy token generation through the native ServingEngine API.
pub async fn benchmark(
    engine: &ServingEngine,
    text_processors: Option<&TextProcessors>,
    plan: BenchmarkPlan,
) -> Result<BenchmarkReport, EngineError> {
    let model_config = engine
        .config()
        .models()
        .iter()
        .find(|model| model.alias == plan.model.as_str())
        .ok_or_else(|| EngineError::NotFound(plan.model.as_str().to_owned()))?;
    if plan.max_output_tokens.get() > engine.config().limits().input.max_output_tokens {
        return Err(EngineError::InvalidRequest(format!(
            "benchmark output limit {} exceeds service limit {}",
            plan.max_output_tokens.get(),
            engine.config().limits().input.max_output_tokens
        )));
    }
    let cancel = CancellationToken::new();
    let text_input = match &plan.prompt {
        BenchmarkPrompt::Text(text) => Some(
            text_processors
                .ok_or_else(|| EngineError::Internal("benchmark text processor is missing".into()))?
                .prepare_generation(
                    plan.model.as_str(),
                    &Prompt::Text(text.clone()),
                    plan.max_output_tokens.get(),
                    GenerationSettings {
                        ignore_eos: plan.ignore_eos,
                        ..GenerationSettings::default()
                    },
                    &cancel,
                )
                .await?
                .input,
        ),
        BenchmarkPrompt::RandomTokenIds { .. } => None,
    };
    let inspection = engine.inspect(Some(plan.model.as_str()))?;
    let inspected = inspection
        .models
        .first()
        .ok_or_else(|| EngineError::NotFound(plan.model.as_str().to_owned()))?;
    if let Some(prompt_tokens) = text_input
        .as_ref()
        .map(|input| input.prompt_tokens().len())
        .or_else(|| plan.prompt.token_count())
    {
        if prompt_tokens > engine.config().limits().input.max_prompt_tokens {
            return Err(EngineError::InvalidRequest(format!(
                "benchmark input length {prompt_tokens} exceeds service prompt limit {}",
                engine.config().limits().input.max_prompt_tokens
            )));
        }
        let requested_context = prompt_tokens
            .checked_add(plan.max_output_tokens.get())
            .ok_or_else(|| {
                EngineError::InvalidRequest("benchmark context length overflows".into())
            })?;
        let context_window = inspected.model.context_window;
        if let Some(context_window) = context_window
            && requested_context > context_window
        {
            return Err(EngineError::InvalidRequest(format!(
                "benchmark input and output require {requested_context} tokens; model context window is {context_window}"
            )));
        }
    }
    let model = benchmark_model(model_config, inspected);

    let _ = crate::metrics::try_prometheus_snapshot();
    for index in 0..plan.workload.warmup_requests {
        run_request(
            engine,
            plan.model.as_str(),
            plan.input(index, text_input.as_ref())?,
        )
        .await?;
    }
    let metrics_before = crate::metrics::try_prometheus_snapshot();

    let started = Instant::now();
    let requests = futures_util::stream::iter(0..plan.workload.requests.get())
        .map(|index| {
            let plan = plan.clone();
            let text_input = text_input.clone();
            let index = plan
                .workload
                .warmup_requests
                .checked_add(index)
                .ok_or_else(|| {
                    EngineError::InvalidRequest("benchmark request index overflows".into())
                });
            async move {
                let input = plan.input(index?, text_input.as_ref())?;
                run_request(engine, plan.model.as_str(), input).await
            }
        })
        .buffer_unordered(plan.workload.concurrency.get())
        .try_collect::<Vec<_>>()
        .await?;
    let elapsed = started.elapsed();
    let metrics_after = crate::metrics::try_prometheus_snapshot();
    let engine_timings =
        BenchmarkEngineTimings::between(metrics_before.as_deref(), metrics_after.as_deref());
    let elapsed_seconds = elapsed.as_secs_f64();
    let output_tokens = requests.iter().map(|request| request.output_tokens).sum();
    let prompt_tokens = requests.iter().map(|request| request.prompt_tokens).sum();
    let cached_tokens = requests.iter().map(|request| request.cached_tokens).sum();
    let ttft_ms = summarize_latencies(requests.iter().filter_map(|request| request.ttft_ms));
    let tpot_ms = summarize_latencies(requests.iter().filter_map(|request| request.tpot_ms));
    let end_to_end_ms = summarize_latencies(requests.iter().map(|request| request.end_to_end_ms))
        .expect("a valid benchmark has at least one measured request");
    let finish_reasons = requests.iter().map(|request| &request.finish_reason).fold(
        BTreeMap::new(),
        |mut counts, reason| {
            *counts
                .entry(finish_reason_name(reason).to_owned())
                .or_insert(0) += 1;
            counts
        },
    );

    Ok(BenchmarkReport {
        model,
        workload: BenchmarkWorkloadReport {
            measured_requests: plan.workload.requests.get(),
            warmup_requests: plan.workload.warmup_requests,
            concurrency: plan.workload.concurrency.get(),
            prompt: plan.prompt.report(),
            max_output_tokens: plan.max_output_tokens.get(),
            ignore_eos: plan.ignore_eos,
            sampling: BenchmarkSampling::Greedy,
        },
        tokens: BenchmarkTokenTotals {
            prompt: prompt_tokens,
            cached_prompt: cached_tokens,
            output: output_tokens,
        },
        timing: BenchmarkTimingReport {
            wall_time_ms: elapsed.as_secs_f64() * 1000.0,
            requests_per_second: requests.len() as f64 / elapsed_seconds,
            output_tokens_per_second: output_tokens as f64 / elapsed_seconds,
            ttft_ms,
            tpot_ms,
            end_to_end_ms,
        },
        engine_timings,
        finish_reasons,
    })
}

impl BenchmarkPlan {
    pub fn requires_text_processing(&self) -> bool {
        matches!(&self.prompt, BenchmarkPrompt::Text(_))
    }

    /// Construct one greedy text workload for a nonempty model alias and prompt.
    pub fn new(
        model: impl Into<String>,
        prompt: impl Into<String>,
        max_output_tokens: usize,
        workload: BenchmarkWorkload,
    ) -> Result<Self, EngineError> {
        let prompt = prompt.into();
        if prompt.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "benchmark text prompt must not be empty".into(),
            ));
        }
        Self::build(
            model,
            BenchmarkPrompt::Text(prompt),
            max_output_tokens,
            workload,
        )
    }

    /// Construct seeded random token prompts with an exact input length for each request.
    pub fn random_token_ids(
        model: impl Into<String>,
        tokens_per_request: usize,
        vocabulary_size: usize,
        seed: u64,
        max_output_tokens: usize,
        workload: BenchmarkWorkload,
    ) -> Result<Self, EngineError> {
        let tokens_per_request =
            std::num::NonZeroUsize::new(tokens_per_request).ok_or_else(|| {
                EngineError::InvalidRequest("benchmark prompt token count must be positive".into())
            })?;
        let vocabulary_size = std::num::NonZeroUsize::new(vocabulary_size).ok_or_else(|| {
            EngineError::InvalidRequest("benchmark vocabulary size must be positive".into())
        })?;
        if u64::try_from(vocabulary_size.get())
            .ok()
            .is_none_or(|size| size > u64::from(u32::MAX) + 1)
        {
            return Err(EngineError::InvalidRequest(
                "benchmark vocabulary does not fit token IDs".into(),
            ));
        }
        Self::build(
            model,
            BenchmarkPrompt::RandomTokenIds {
                tokens_per_request,
                vocabulary_size,
                seed,
            },
            max_output_tokens,
            workload,
        )
    }

    /// Ignore model stop IDs until the output-token limit, for fixed-length serving sweeps.
    pub fn with_ignore_eos(mut self, ignore_eos: bool) -> Self {
        self.ignore_eos = ignore_eos;
        self
    }

    fn build(
        model: impl Into<String>,
        prompt: BenchmarkPrompt,
        max_output_tokens: usize,
        workload: BenchmarkWorkload,
    ) -> Result<Self, EngineError> {
        let model = model.into();
        if model.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "benchmark model alias must not be empty".into(),
            ));
        }
        let max_output_tokens =
            std::num::NonZeroUsize::new(max_output_tokens).ok_or_else(|| {
                EngineError::InvalidRequest("benchmark max_output_tokens must be positive".into())
            })?;
        Ok(Self {
            model,
            prompt,
            max_output_tokens,
            workload,
            ignore_eos: false,
        })
    }

    fn input(
        &self,
        index: usize,
        text_input: Option<&GenerateInput>,
    ) -> Result<GenerateInput, EngineError> {
        if let BenchmarkPrompt::Text(_) = &self.prompt {
            return text_input.cloned().ok_or_else(|| {
                EngineError::Internal("prepared benchmark text input is missing".into())
            });
        }
        let token_ids = match &self.prompt {
            BenchmarkPrompt::RandomTokenIds {
                tokens_per_request,
                vocabulary_size,
                seed,
            } => {
                let mut rng = ChaCha8Rng::seed_from_u64(seed.wrapping_add(index as u64));
                let token_ids = (0..tokens_per_request.get())
                    .map(|_| rng.random_range(0..vocabulary_size.get()) as u32)
                    .collect();
                token_ids
            }
            BenchmarkPrompt::Text(_) => unreachable!("handled above"),
        };
        GenerateInput::new(
            token_ids,
            self.max_output_tokens.get(),
            SamplingOptions {
                temperature: 0.0,
                ..SamplingOptions::default()
            },
            Vec::new(),
        )
    }
}

impl BenchmarkPrompt {
    fn report(&self) -> BenchmarkPromptReport {
        match self {
            Self::Text(_) => BenchmarkPromptReport::Text,
            Self::RandomTokenIds {
                tokens_per_request,
                vocabulary_size,
                seed,
            } => BenchmarkPromptReport::RandomTokenIds {
                tokens_per_request: tokens_per_request.get(),
                vocabulary_size: vocabulary_size.get(),
                seed: *seed,
            },
        }
    }

    fn token_count(&self) -> Option<usize> {
        match self {
            Self::Text(_) => None,
            Self::RandomTokenIds {
                tokens_per_request, ..
            } => Some(tokens_per_request.get()),
        }
    }
}

impl BenchmarkWorkload {
    /// Build a request count and concurrency pair that can run to completion.
    pub fn new(
        measured_requests: usize,
        concurrency: usize,
        warmup_requests: usize,
    ) -> Result<Self, EngineError> {
        let requests = std::num::NonZeroUsize::new(measured_requests).ok_or_else(|| {
            EngineError::InvalidRequest("benchmark measured_requests must be positive".into())
        })?;
        let concurrency = std::num::NonZeroUsize::new(concurrency).ok_or_else(|| {
            EngineError::InvalidRequest("benchmark concurrency must be positive".into())
        })?;
        if concurrency > requests {
            return Err(EngineError::InvalidRequest(
                "benchmark concurrency cannot exceed measured_requests".into(),
            ));
        }
        measured_requests
            .checked_add(warmup_requests)
            .ok_or_else(|| {
                EngineError::InvalidRequest("benchmark request count overflows".into())
            })?;
        Ok(Self {
            requests,
            concurrency,
            warmup_requests,
        })
    }
}

impl BenchmarkEngineTimings {
    fn between(before: Option<&str>, after: Option<&str>) -> Self {
        let metrics = before.zip(after);
        let Some((before, after)) = metrics else {
            return Self {
                scope: BenchmarkMetricsScope::Unavailable,
                host_sampler: None,
                decoder_submission: None,
                decoder_completion_wait: None,
                decoder_launch_to_completion: None,
                decoder_output_transfer: None,
            };
        };
        Self {
            scope: BenchmarkMetricsScope::ProcessGlobalDelta,
            host_sampler: histogram_delta(
                "opt_engine_sampler_operation_duration_seconds",
                before,
                after,
            ),
            decoder_submission: histogram_delta(
                "opt_engine_decoder_submission_duration_seconds",
                before,
                after,
            ),
            decoder_completion_wait: histogram_delta(
                "opt_engine_decoder_completion_wait_duration_seconds",
                before,
                after,
            ),
            decoder_launch_to_completion: histogram_delta(
                "opt_engine_decoder_launch_to_completion_duration_seconds",
                before,
                after,
            ),
            decoder_output_transfer: histogram_delta(
                "opt_engine_decoder_output_transfer_duration_seconds",
                before,
                after,
            ),
        }
    }
}

fn benchmark_model(config: &ModelConfig, inspected: &InspectionModel) -> BenchmarkModel {
    BenchmarkModel {
        alias: config.alias.clone(),
        checkpoint: config.checkpoint.clone(),
        revision: config.revision.clone(),
        architecture: Some(inspected.model.architecture.clone()),
        size: Some(inspected.model.size.clone()),
        topology: inspected.configured_topology.clone(),
        cache_tier: BenchmarkCacheTier::DeviceHbm,
        kv_cache_blocks_per_group: config.kv_cache_blocks,
        max_kv_cache_bytes_per_group: config.max_kv_cache_bytes_per_group,
    }
}

async fn run_request(
    engine: &ServingEngine,
    model: &str,
    input: GenerateInput,
) -> Result<RequestResult, EngineError> {
    let started = Instant::now();
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let mut stream = engine
        .generate(ServiceRequest::new(model, input)?, cancel)
        .await?;
    let mut emitted_started = false;
    let mut emitted_usage = false;
    let mut output_tokens = 0;
    let mut prompt_tokens = 0;
    let mut cached_tokens = 0;
    let mut finish_reason = None;
    let mut first_token_at = None;
    let mut last_token_at = None;
    let mut delta_events = 0;
    let mut delta_tokens = 0;
    let mut single_token_deltas = true;
    while let Some(event) = stream.next().await {
        match event? {
            GenerationEvent::Started { .. } => {
                if std::mem::replace(&mut emitted_started, true) {
                    return Err(EngineError::Internal(
                        "benchmark generation started more than once".into(),
                    ));
                }
            }
            GenerationEvent::Delta {
                choice, token_ids, ..
            } => {
                if !emitted_started || finish_reason.is_some() || emitted_usage || choice != 0 {
                    return Err(EngineError::Internal(
                        "benchmark generation emitted output out of order".into(),
                    ));
                }
                if token_ids.is_empty() {
                    continue;
                }
                let now = Instant::now();
                first_token_at.get_or_insert(now);
                last_token_at = Some(now);
                delta_events += 1;
                delta_tokens += token_ids.len();
                single_token_deltas &= token_ids.len() == 1;
                output_tokens += token_ids.len();
            }
            GenerationEvent::Usage {
                prompt_tokens: prompt,
                cached_tokens: cached,
                completion_tokens,
            } => {
                if !emitted_started
                    || finish_reason.is_none()
                    || std::mem::replace(&mut emitted_usage, true)
                {
                    return Err(EngineError::Internal(
                        "benchmark generation emitted usage out of order".into(),
                    ));
                }
                prompt_tokens = prompt;
                cached_tokens = cached;
                output_tokens = completion_tokens;
            }
            GenerationEvent::Finished { choice, reason } => {
                if !emitted_started
                    || emitted_usage
                    || choice != 0
                    || finish_reason.replace(reason).is_some()
                {
                    return Err(EngineError::Internal(
                        "benchmark generation finished out of order".into(),
                    ));
                }
            }
        }
    }
    if !emitted_started || finish_reason.is_none() || !emitted_usage {
        return Err(EngineError::Internal(
            "benchmark generation ended without start, finish and usage".into(),
        ));
    }
    let end_to_end = started.elapsed();
    let ttft_ms =
        first_token_at.map(|at: Instant| at.duration_since(started).as_secs_f64() * 1000.0);
    let tpot_ms = if single_token_deltas && delta_events == delta_tokens && delta_tokens > 1 {
        first_token_at.zip(last_token_at).map(|(first, last)| {
            last.duration_since(first).as_secs_f64() * 1000.0 / (delta_tokens - 1) as f64
        })
    } else {
        None
    };
    Ok(RequestResult {
        prompt_tokens,
        cached_tokens,
        output_tokens,
        ttft_ms,
        tpot_ms,
        end_to_end_ms: end_to_end.as_secs_f64() * 1000.0,
        finish_reason: finish_reason.ok_or_else(|| {
            EngineError::Internal("benchmark generation ended without finish".into())
        })?,
    })
}

fn summarize_latencies(values: impl IntoIterator<Item = f64>) -> Option<LatencySummary> {
    let mut values = values.into_iter().collect::<Vec<_>>();
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    let sum = values.iter().sum::<f64>();
    let percentile = |percent: usize| {
        let index = values
            .len()
            .saturating_mul(percent)
            .div_ceil(100)
            .saturating_sub(1);
        values[index]
    };
    Some(LatencySummary {
        samples: values.len(),
        min_ms: values[0],
        mean_ms: sum / values.len() as f64,
        p50_ms: percentile(50),
        p90_ms: percentile(90),
        p99_ms: percentile(99),
        max_ms: *values
            .last()
            .expect("nonempty latency samples were checked"),
    })
}

fn histogram_delta(metric_name: &str, before: &str, after: &str) -> Option<BenchmarkMetricSummary> {
    let before = histogram_totals(before, metric_name);
    let after = histogram_totals(after, metric_name);
    let samples = after.samples.saturating_sub(before.samples);
    if samples == 0 {
        return None;
    }
    let total_ms = (after.duration_seconds - before.duration_seconds).max(0.0) * 1000.0;
    Some(BenchmarkMetricSummary {
        samples,
        total_ms,
        mean_ms: total_ms / samples as f64,
    })
}

fn histogram_totals(exposition: &str, metric_name: &str) -> HistogramTotals {
    let mut totals = HistogramTotals::default();
    for line in exposition.lines() {
        let mut fields = line.split_whitespace();
        let Some(sample) = fields.next() else {
            continue;
        };
        let Some(value) = fields.next().and_then(|value| value.parse::<f64>().ok()) else {
            continue;
        };
        let sample_name = sample
            .split_once('{')
            .map_or(sample, |(name, _labels)| name);
        if let Some(name) = sample_name.strip_suffix("_count")
            && name == metric_name
        {
            totals.samples = (totals.samples as f64 + value).round() as u64;
        } else if let Some(name) = sample_name.strip_suffix("_sum")
            && name == metric_name
        {
            totals.duration_seconds += value;
        }
    }
    totals
}

fn finish_reason_name(reason: &FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
    }
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    struct Truncated {
        started: bool,
    }
    #[async_trait::async_trait]
    impl crate::ports::Executor for Truncated {
        fn is_ready(&self) -> bool {
            true
        }
        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }
    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for Truncated {
        fn context_window(&self) -> usize {
            1024
        }
        async fn generate(
            &self,
            _: GenerateInput,
            _: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<crate::GenerationStream, EngineError> {
            let events = self.started.then(|| {
                Ok(GenerationEvent::Started {
                    id: crate::RequestId::new(),
                })
            });
            Ok(Box::pin(futures_util::stream::iter(events)))
        }
    }
    #[tokio::test]
    async fn empty_and_truncated_generations_never_become_successful_benchmarks() {
        for started in [false, true] {
            let engine = furiosa_opt_engine::engine::test_support::engine(
                crate::EngineConfig::default(),
                std::sync::Arc::new(Truncated { started }),
            );
            let input =
                GenerateInput::new(vec![1, 2, 3], 1, SamplingOptions::default(), Vec::new())
                    .unwrap();
            assert!(matches!(
                run_request(&engine, "transport-fixture", input).await,
                Err(EngineError::Internal(_))
            ));
        }
    }
}
