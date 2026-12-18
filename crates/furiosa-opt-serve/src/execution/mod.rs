//! Frontend task adapters that execute accepted work on loaded engine groups.

pub(crate) mod cache;
pub(crate) mod constraint;
pub(crate) mod model;

use std::{
    collections::BTreeMap,
    ops::Range,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    thread,
    time::{Duration, Instant},
};

use crate::topology::ModelTopology;
use async_trait::async_trait;
use futures_util::future::join_all;
use tokio::sync::{Semaphore, mpsc};
use tokio_util::sync::CancellationToken;

use crate::scheduling::ids::GroupId;
use crate::{
    catalog::{SamplerFeature, TaskCapabilities, TaskCapabilitySpec, TaskKind},
    config::{DpRoutingProfile, ModelConfig, RequestLimits},
    error::ServeError,
    execution::{
        cache::CacheNamespace,
        constraint::ConstraintSession,
        model::{CacheBudget, DecoderGroupLoadPlan, DecoderOutput},
    },
    lifecycle::{check_lifecycle, join_shutdowns, wait_with_lifecycle},
    media::processor::{PreparedMediaSegment, Processor},
    scheduling::{
        router::{DpRouter, GroupRouteState, RouteLease, workers_ready},
        scheduler::SchedulerConfig,
    },
    service::{
        ClassificationExecutor, EmbeddingExecutor, GenerationExecutor, GenerationStream,
        RerankExecutor,
    },
    types::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        GenerateInput, GenerationEvent, MediaDigest, Modality, RequestContext, RerankInput,
        RerankResponse, SamplingConfig,
    },
};
use scoring::{finalize_classification_scores, finalize_rerank_scores};

mod group;
mod scoring;
mod stop;

pub use model::EngineModelInfo;
pub(crate) use model::{CheckpointSnapshot, inspect_checkpoint, inspect_checkpoint_async};
pub use scoring::{ClassificationActivation, ScoringTaskProfile};
pub(crate) use stop::{GenerationStopMatcher, StopConditions, StopReason};

use group::{WorkerInfo, run_group_thread};

pub(crate) const GROUP_QUEUE_CAP: usize = 128;
const PREFIX_PROBE_TIMEOUT: Duration = Duration::from_millis(20);

fn task_for_output(
    output: DecoderOutput,
    scoring_profile: Option<&ScoringTaskProfile>,
) -> Result<TaskKind, ServeError> {
    match output {
        output => TaskKind::from_decoder_output(output.into())
            .or_else(|| scoring_profile.map(ScoringTaskProfile::task))
            .ok_or_else(|| {
                ServeError::Unsupported(
                    "score output requires an explicit scoring task profile".into(),
                )
            }),
    }
}

/// A type-erased Rust decoder worker. Each worker thread creates and owns its Device, model and HBM
/// cache for its full lifetime; async callers exchange only host-owned messages and events.
pub(crate) struct EngineExecutor {
    workers: Vec<DecoderGroupHandle>,
    processor: Arc<Processor>,
    limits: RequestLimits,
    preprocessing: Arc<Semaphore>,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<bool>,
    router: Arc<Mutex<DpRouter>>,
    context_window: usize,
    row_limit: usize,
    step_row_budget: usize,
    output: DecoderOutput,
    task: TaskKind,
    scoring_profile: Option<ScoringTaskProfile>,
    topology: ModelTopology,
    cache_namespace_prefix: String,
}

struct DecoderGroupHandle {
    id: GroupId,
    commands: mpsc::Sender<WorkerMessage>,
    healthy: Arc<AtomicBool>,
    accepting: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Receiver<bool>,
    failure: tokio::sync::watch::Receiver<Option<String>>,
}

struct Command {
    generation: PreparedGeneration,
    context: RequestContext,
    choice_index: usize,
    cancel: CancellationToken,
    enqueued_at: Instant,
    accepted: tokio::sync::oneshot::Sender<Result<(), ServeError>>,
    events: mpsc::Sender<Result<GenerationEvent, ServeError>>,
}

/// Tokenized one-choice work accepted by the execution group.
struct PreparedGeneration {
    prompt_tokens: Vec<u32>,
    media_digest: Option<MediaDigest>,
    media_segments: Vec<PreparedMediaSegment>,
    atomic_spans: Vec<Range<usize>>,
    max_cached_prefix_tokens: usize,
    max_output_tokens: usize,
    sampling: SamplingConfig,
    constraint: Option<ConstraintSession>,
}

enum WorkerMessage {
    Submit(Command),
    ProbePrefix {
        namespace: CacheNamespace,
        tokens: Arc<[u32]>,
        reply: tokio::sync::oneshot::Sender<PrefixProbe>,
    },
    Embed {
        inputs: Vec<Vec<u32>>,
        dimensions: Option<usize>,
        cancel: CancellationToken,
        deadline: Option<Instant>,
        reply: tokio::sync::oneshot::Sender<Result<EmbeddingResponse, ServeError>>,
    },
    Score {
        inputs: Vec<Vec<u32>>,
        tenant: String,
        cancel: CancellationToken,
        deadline: Option<Instant>,
        reply: tokio::sync::oneshot::Sender<Result<ScoreOutput, ServeError>>,
    },
    Shutdown,
}

#[derive(Clone, Copy)]
struct PrefixProbe {
    cached_prefix_tokens: usize,
}

struct ScoreOutput {
    rows: Vec<Vec<f32>>,
    prompt_tokens: usize,
}

impl EngineExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        processor: Option<Processor>,
        limits: RequestLimits,
        scheduler: SchedulerConfig,
        router_profile: DpRoutingProfile,
    ) -> Result<Arc<Self>, ServeError> {
        let placement = model.resolve_placement()?;
        let topology = placement.decoder_topology()?;
        let first_group = placement.decoder_group(0)?.clone();
        let cache_budget =
            CacheBudget::new(model.kv_cache_blocks, model.max_kv_cache_bytes_per_group)?;
        let processor = Arc::new(match processor {
            Some(processor) => processor,
            None => Processor::load(&snapshot)?,
        });
        let selected = if processor.supports_media_generation() {
            DecoderGroupLoadPlan::resolve_with_media_encoder(
                &snapshot,
                topology,
                first_group,
                model.decoder_output.execution_output(),
                cache_budget,
            )?
        } else {
            DecoderGroupLoadPlan::resolve(
                &snapshot,
                topology,
                first_group,
                model.decoder_output.execution_output(),
                cache_budget,
            )?
        };
        let output = selected.output();
        let scoring_profile = model.task_profile.clone();
        let task = task_for_output(output, scoring_profile.as_ref())?;
        drop(selected);
        let cache_namespace_prefix = cache_namespace_prefix(&model, &snapshot);

        let mut workers = Vec::with_capacity(model.data_parallel);
        let mut route_states = Vec::with_capacity(model.data_parallel);
        let mut common_info = None;
        let accepting = Arc::new(AtomicBool::new(true));
        for group_index in 0..model.data_parallel {
            let group_placement = placement.decoder_group(group_index)?.clone();
            let chips_for_log = group_placement.chips().to_vec();
            let (commands, receiver) = mpsc::channel(GROUP_QUEUE_CAP);
            let (ready_sender, ready_receiver) = std_mpsc::sync_channel(1);
            let (stopped_sender, stopped_receiver) = tokio::sync::watch::channel(false);
            let (failure_sender, failure_receiver) = tokio::sync::watch::channel(None);
            let healthy = Arc::new(AtomicBool::new(false));
            let thread_healthy = healthy.clone();
            let thread_model = model.clone();
            let thread_snapshot = snapshot.clone();
            let thread_topology = topology;
            let thread_scheduler = scheduler.clone();
            let thread_processor = processor.clone();
            let name = format!("opt-serve-{}-dp{}", model.alias, group_index);
            thread::Builder::new()
                .name(name)
                .spawn(move || {
                    run_group_thread(
                        thread_model,
                        thread_snapshot,
                        thread_topology,
                        group_placement,
                        thread_scheduler,
                        thread_processor,
                        receiver,
                        ready_sender,
                        thread_healthy,
                        stopped_sender,
                        failure_sender,
                    );
                })
                .map_err(ServeError::Io)?;
            let startup = tokio::task::spawn_blocking(move || ready_receiver.recv())
                .await
                .map_err(|error| ServeError::Internal(format!("worker startup join: {error}")))?
                .map_err(|error| {
                    ServeError::ModelUnavailable(format!(
                        "model {:?} DP group {group_index} exited during startup: {error}",
                        model.alias
                    ))
                })?;
            let startup = startup.map_err(|error| {
                ServeError::ModelUnavailable(format!(
                    "model {:?} DP group {group_index}: {error}",
                    model.alias
                ))
            })?;
            healthy.store(true, Ordering::Release);
            if common_info.is_some_and(|info: WorkerInfo| {
                info.window != startup.window
                    || info.rows != startup.rows
                    || info.output != startup.output
            }) {
                return Err(ServeError::Unsupported(
                    "DP replicas expose different decoder limits".into(),
                ));
            }
            common_info = Some(startup);
            let id = GroupId::new(group_index as u32);
            route_states.push((id, GroupRouteState { healthy: true }));
            workers.push(DecoderGroupHandle {
                id,
                commands,
                healthy,
                accepting: accepting.clone(),
                stopped: stopped_receiver,
                failure: failure_receiver,
            });
            tracing::info!(
                model = %model.alias,
                group = group_index,
                chips = ?chips_for_log,
                context_window = startup.window,
                row_limit = startup.rows,
                "loaded opt-engine decoder group"
            );
        }
        let router = DpRouter::new(router_profile, route_states)?;
        let info = common_info.expect("positive DP degree has at least one group");
        let step_row_budget = scheduler.step_token_budget.min(info.rows);
        let preprocessing = Arc::new(Semaphore::new(limits.media_workers));
        Ok(Arc::new(Self {
            workers,
            processor,
            limits,
            preprocessing,
            accepting,
            shutdown_lock: tokio::sync::Mutex::new(false),
            router: Arc::new(Mutex::new(router)),
            context_window: info.window,
            row_limit: info.rows,
            step_row_budget,
            output: info.output,
            task,
            scoring_profile,
            topology,
            cache_namespace_prefix,
        }))
    }

    /// Stop new group submissions and wait until every accepted group command has drained.
    pub(crate) async fn shutdown(&self) -> Result<(), ServeError> {
        let mut complete = self.shutdown_lock.lock().await;
        if *complete {
            return Ok(());
        }
        self.accepting.store(false, Ordering::Release);
        let results = join_shutdowns(self.workers.iter().map(|worker| async move {
            let _ = worker.commands.send(WorkerMessage::Shutdown).await;
            let mut stopped = worker.stopped.clone();
            while !*stopped.borrow() && stopped.changed().await.is_ok() {}
            Ok(())
        }))
        .await;
        *complete = true;
        results.into_iter().collect()
    }

    async fn score_inputs(
        &self,
        inputs: Vec<Vec<u32>>,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<ScoreOutput, ServeError> {
        if self.output != DecoderOutput::Scores
            || !matches!(self.task, TaskKind::Rerank | TaskKind::Classify)
        {
            return Err(ServeError::Unsupported(
                "configured decoder does not expose a score task".into(),
            ));
        }
        if inputs.is_empty() || inputs.iter().any(Vec::is_empty) {
            return Err(ServeError::InvalidRequest(
                "score task inputs must contain non-empty token sequences".into(),
            ));
        }
        if inputs
            .iter()
            .any(|tokens| tokens.len() > self.context_window)
        {
            return Err(ServeError::InvalidRequest(
                "score task input exceeds the engine context window".into(),
            ));
        }
        let prompt_tokens = inputs
            .iter()
            .try_fold(0usize, |total, input| total.checked_add(input.len()))
            .ok_or_else(|| ServeError::InvalidRequest("score token count overflows".into()))?;
        check_lifecycle(cancel, context.deadline())?;
        let tenant = context.tenant().unwrap_or("default").to_owned();
        let namespace =
            CacheNamespace::new(format!("{}|tenant={tenant}", self.cache_namespace_prefix));
        let probe_inputs = inputs
            .iter()
            .map(|tokens| Arc::<[u32]>::from(tokens.clone()))
            .collect::<Vec<_>>();
        let probes = join_all(self.workers.iter().map(|worker| async {
            let cached = join_all(
                probe_inputs
                    .iter()
                    .cloned()
                    .map(|tokens| worker.probe_prefix(namespace.clone(), tokens)),
            )
            .await
            .into_iter()
            .flatten()
            .fold(0usize, |total, probe| {
                total.saturating_add(probe.cached_prefix_tokens)
            });
            (worker.id, cached)
        }))
        .await;
        check_lifecycle(cancel, context.deadline())?;
        let prefix_matches = probes
            .into_iter()
            .filter(|(_, cached)| *cached > 0)
            .collect::<BTreeMap<_, _>>();
        let _route = self.reserve_route(prompt_tokens, &prefix_matches)?;
        let group_index = _route.group().get() as usize;
        let worker = self
            .workers
            .get(group_index)
            .ok_or_else(|| ServeError::Internal("router selected an unknown DP group".into()))?;
        let response = worker
            .score(inputs, tenant, cancel.clone(), context.deadline())
            .await?;
        check_lifecycle(cancel, context.deadline())?;
        Ok(response)
    }

    fn task_capability(&self) -> TaskCapabilities {
        let sampler = if self.task == TaskKind::Generate {
            match self.output {
                DecoderOutput::Tokens => vec![SamplerFeature::Greedy],
                DecoderOutput::Logits => vec![
                    SamplerFeature::Temperature,
                    SamplerFeature::TopP,
                    SamplerFeature::TopK,
                    SamplerFeature::MinP,
                    SamplerFeature::Penalties,
                    SamplerFeature::LogitBias,
                    SamplerFeature::Seed,
                    SamplerFeature::Logprobs,
                ],
                _ => Vec::new(),
            }
        } else {
            Vec::new()
        };
        TaskCapabilities::new(TaskCapabilitySpec {
            task: self.task,
            accepts: vec![Modality::Text],
            generates: (self.task == TaskKind::Generate)
                .then_some(Modality::Text)
                .into_iter()
                .collect(),
            context_window: self.context_window,
            max_rows: self.row_limit,
            topologies: vec![self.topology],
            sampler,
        })
        .expect("a loaded decoder has valid task limits and features")
    }

    /// Refresh replica health and reserve request pressure through the one DP routing policy.
    fn reserve_route(
        &self,
        token_count: usize,
        prefix_matches: &BTreeMap<GroupId, usize>,
    ) -> Result<RouteLease, ServeError> {
        let mut router = self
            .router
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        for worker in &self.workers {
            router.set_health(worker.id, worker.is_healthy())?;
        }
        drop(router);
        RouteLease::reserve(self.router.clone(), token_count, prefix_matches)
    }

    fn is_ready(&self) -> bool {
        workers_ready(
            &self.accepting,
            self.workers.iter().map(|worker| worker.healthy.as_ref()),
        )
    }
}

impl EngineExecutor {
    async fn generate(
        &self,
        request: GenerateInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        let choice_index = context.choice_index();
        match self.output {
            DecoderOutput::Tokens => validate_greedy_request(&request)?,
            DecoderOutput::Logits => {}
            _ => {
                return Err(ServeError::Unsupported(
                    "configured decoder output does not support generation".into(),
                ));
            }
        }
        let deadline = context.deadline();
        let permit = wait_with_lifecycle(
            self.preprocessing.clone().acquire_owned(),
            &cancel,
            deadline,
        )
        .await?
        .map_err(|_| ServeError::Internal("generation preprocessing pool is closed".into()))?;
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let step_row_budget = self.step_row_budget;
        let preprocess = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let prepared = processor.prepare_generation(&request, &limits, step_row_budget)?;
            Ok::<_, ServeError>((prepared, request))
        });
        let (prepared, request) = wait_with_lifecycle(preprocess, &cancel, deadline)
            .await?
            .map_err(|error| {
                ServeError::Internal(format!("generation preprocessing task: {error}"))
            })??;
        let (token_ids, media_segments, media_digest) = prepared.into_parts();
        let atomic_spans = media_segments
            .iter()
            .map(|segment| segment.atomic_token_span())
            .collect::<Vec<_>>();
        if token_ids.is_empty() {
            return Err(ServeError::InvalidRequest(
                "tokenizer produced an empty prompt".into(),
            ));
        }
        check_lifecycle(&cancel, context.deadline())?;
        let max_output_tokens = request.max_output_tokens();
        let sampling = request.sampling().clone();
        let constraint = request
            .constraint()
            .map(|constraint| self.processor.start_constraint(constraint))
            .transpose()?;
        drop(request);
        let namespace = CacheNamespace::new(format!(
            "{}|tenant={}",
            self.cache_namespace_prefix,
            context.tenant().unwrap_or("default")
        ));
        let namespace = match media_digest {
            Some(digest) => namespace.with_media_digest(digest),
            None => namespace,
        };
        let token_ids: Arc<[u32]> = token_ids.into();
        let replies = join_all(self.workers.iter().map(|worker| async {
            (
                worker.id,
                worker
                    .probe_prefix(namespace.clone(), Arc::clone(&token_ids))
                    .await,
            )
        }))
        .await;
        check_lifecycle(&cancel, context.deadline())?;
        let probe_by_group = replies
            .into_iter()
            .filter_map(|(group, probe)| probe.map(|probe| (group, probe)))
            .collect::<BTreeMap<_, _>>();
        let prefix_matches = probe_by_group
            .iter()
            .map(|(group, probe)| {
                (
                    *group,
                    prefix_before_atomic_span(probe.cached_prefix_tokens, &atomic_spans),
                )
            })
            .collect::<BTreeMap<_, _>>();
        let mut route = self.reserve_route(token_ids.len(), &prefix_matches)?;
        let group = route.group();
        let group_index = group.get() as usize;
        let worker = self
            .workers
            .get(group_index)
            .ok_or_else(|| ServeError::Internal("router selected an unknown DP group".into()))?;
        let mut event_receiver = worker
            .submit_generation(
                PreparedGeneration {
                    prompt_tokens: token_ids.to_vec(),
                    media_digest,
                    media_segments,
                    atomic_spans,
                    max_cached_prefix_tokens: prefix_matches.get(&group).copied().unwrap_or(0),
                    max_output_tokens,
                    sampling,
                    constraint,
                },
                context,
                choice_index,
                cancel.clone(),
            )
            .await?;

        let worker_failure = worker.failure.clone();
        let cancel_on_drop = cancel.drop_guard();
        let events = async_stream::stream! {
            let _cancel_on_drop = cancel_on_drop;
            use futures_util::StreamExt;
            while let Some(event) = event_receiver.next().await {
                match &event {
                    Ok(GenerationEvent::Usage {
                        prompt_tokens,
                        cached_tokens,
                        completion_tokens,
                    }) => {
                        route.reconcile_prompt(*prompt_tokens);
                        metrics::counter!(
                            "opt_serve_generation_tokens_total",
                            "kind" => "prompt"
                        )
                        .increment(u64::try_from(*prompt_tokens).unwrap_or(u64::MAX));
                        metrics::counter!(
                            "opt_serve_generation_tokens_total",
                            "kind" => "cached_prompt"
                        )
                        .increment(u64::try_from(*cached_tokens).unwrap_or(u64::MAX));
                        metrics::counter!(
                            "opt_serve_generation_tokens_total",
                            "kind" => "completion"
                        )
                        .increment(u64::try_from(*completion_tokens).unwrap_or(u64::MAX));
                    }
                    Ok(GenerationEvent::Delta { token_ids, .. }) => {
                        route.record_generated_tokens(token_ids.len());
                    }
                    _ => {}
                }
                yield event;
            }
            let failure = worker_failure.borrow().clone();
            if let Some(failure) = failure {
                yield Err(ServeError::ModelUnavailable(failure));
            }
        };
        Ok(Box::pin(events))
    }
}

impl EngineExecutor {
    async fn embed(
        &self,
        request: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        if self.output != DecoderOutput::Hidden {
            return Err(ServeError::Unsupported(
                "configured decoder does not return embedding hidden rows".into(),
            ));
        }
        let mut inputs = Vec::with_capacity(request.inputs().len());
        let limits = self.limits.input.clone();
        for input in request.inputs() {
            check_lifecycle(&cancel, context.deadline())?;
            let tokens = self.processor.prepare_text(input, &limits)?;
            if tokens.len() > self.context_window {
                return Err(ServeError::InvalidRequest(
                    "embedding input exceeds the engine context window".into(),
                ));
            }
            inputs.push(tokens);
        }
        let prompt_tokens = inputs
            .iter()
            .try_fold(0usize, |total, input| total.checked_add(input.len()))
            .ok_or_else(|| ServeError::InvalidRequest("embedding token count overflows".into()))?;
        check_lifecycle(&cancel, context.deadline())?;
        let empty_prefix_matches = BTreeMap::new();
        let route = self.reserve_route(prompt_tokens, &empty_prefix_matches)?;
        let group = route.group();
        let worker = self
            .workers
            .get(group.get() as usize)
            .ok_or_else(|| ServeError::Internal("router selected an unknown DP group".into()))?;
        let response = worker
            .embed(inputs, request.dimensions(), cancel, context.deadline())
            .await?;
        Ok(response)
    }
}

impl EngineExecutor {
    async fn rerank(
        &self,
        request: RerankInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<RerankResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        if self.task != TaskKind::Rerank || self.output != DecoderOutput::Scores {
            return Err(ServeError::Unsupported(
                "configured decoder has no reranking score profile".into(),
            ));
        }
        let pair_template = match self.scoring_profile.as_ref() {
            Some(ScoringTaskProfile::Rerank { pair_template }) => *pair_template,
            _ => {
                return Err(ServeError::Unsupported(
                    "configured score profile is not reranking".into(),
                ));
            }
        };
        let limits = self.limits.input.clone();
        let mut inputs = Vec::with_capacity(request.documents().len());
        for document in request.documents() {
            check_lifecycle(&cancel, context.deadline())?;
            let tokens = self.processor.prepare_rerank_pair(
                request.query(),
                document,
                pair_template,
                &limits,
            )?;
            inputs.push(tokens);
        }
        let scored = self.score_inputs(inputs, &context, &cancel).await?;
        let scalar_scores = scored
            .rows
            .iter()
            .map(|row| {
                if row.len() != 1 {
                    Err(ServeError::Device(format!(
                        "reranker score head returned {} columns; expected one",
                        row.len()
                    )))
                } else {
                    Ok(row[0])
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let response =
            finalize_rerank_scores(&scalar_scores, scored.prompt_tokens, request.top_n())?;
        Ok(response)
    }
}

impl EngineExecutor {
    fn classification_labels(&self) -> &[String] {
        match self.scoring_profile.as_ref() {
            Some(ScoringTaskProfile::Classification { labels, .. }) => labels,
            _ => &[],
        }
    }

    async fn classify(
        &self,
        request: ClassificationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<ClassificationResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        if self.task != TaskKind::Classify || self.output != DecoderOutput::Scores {
            return Err(ServeError::Unsupported(
                "configured decoder has no classification score profile".into(),
            ));
        }
        let profile = match self.scoring_profile.as_ref() {
            Some(profile @ ScoringTaskProfile::Classification { .. }) => profile,
            _ => {
                return Err(ServeError::Unsupported(
                    "configured score profile is not classification".into(),
                ));
            }
        };
        let limits = self.limits.input.clone();
        let mut inputs = Vec::with_capacity(request.inputs().len());
        for input in request.inputs() {
            check_lifecycle(&cancel, context.deadline())?;
            inputs.push(self.processor.prepare_text(input, &limits)?);
        }
        let scored = self.score_inputs(inputs, &context, &cancel).await?;
        let response = finalize_classification_scores(
            &scored.rows,
            scored.prompt_tokens,
            profile,
            request.use_activation(),
        )?;
        Ok(response)
    }
}

#[async_trait]
impl GenerationExecutor for EngineExecutor {
    fn capability(&self) -> TaskCapabilities {
        self.task_capability()
    }

    fn supports_choice_fanout(&self) -> bool {
        true
    }

    fn is_ready(&self) -> bool {
        EngineExecutor::is_ready(self)
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        EngineExecutor::shutdown(self).await
    }

    async fn generate(
        &self,
        request: GenerateInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError> {
        EngineExecutor::generate(self, request, context, cancel).await
    }
}

#[async_trait]
impl EmbeddingExecutor for EngineExecutor {
    fn capability(&self) -> TaskCapabilities {
        self.task_capability()
    }

    fn is_ready(&self) -> bool {
        EngineExecutor::is_ready(self)
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        EngineExecutor::shutdown(self).await
    }

    async fn embed(
        &self,
        request: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError> {
        EngineExecutor::embed(self, request, context, cancel).await
    }
}

#[async_trait]
impl RerankExecutor for EngineExecutor {
    fn capability(&self) -> TaskCapabilities {
        self.task_capability()
    }

    fn is_ready(&self) -> bool {
        EngineExecutor::is_ready(self)
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        EngineExecutor::shutdown(self).await
    }

    async fn rerank(
        &self,
        request: RerankInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<RerankResponse, ServeError> {
        EngineExecutor::rerank(self, request, context, cancel).await
    }
}

#[async_trait]
impl ClassificationExecutor for EngineExecutor {
    fn capability(&self) -> TaskCapabilities {
        self.task_capability()
    }

    fn labels(&self) -> &[String] {
        self.classification_labels()
    }

    fn is_ready(&self) -> bool {
        EngineExecutor::is_ready(self)
    }

    async fn shutdown(&self) -> Result<(), ServeError> {
        EngineExecutor::shutdown(self).await
    }

    async fn classify(
        &self,
        request: ClassificationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<ClassificationResponse, ServeError> {
        EngineExecutor::classify(self, request, context, cancel).await
    }
}

fn validate_greedy_request(request: &GenerateInput) -> Result<(), ServeError> {
    if request.constraint().is_some() {
        return Err(ServeError::Unsupported(
            "structured output requires a logits-output decoder".into(),
        ));
    }
    let sampling = request.sampling();
    let sampler = &sampling.sampler;
    let default_penalties = sampler.repetition_penalty == 1.0
        && sampler.presence_penalty == 0.0
        && sampler.frequency_penalty == 0.0;
    if sampler.temperature != 0.0
        || sampler.top_p != 1.0
        || sampler.top_k.is_some()
        || sampler.min_p.is_some()
        || !default_penalties
        || !sampler.logit_bias.is_empty()
        || sampler.allowed_token_ids.is_some()
        || sampler.logprobs.is_some()
        || sampling.prompt_logprobs.is_some()
        || sampler.min_tokens != 0
    {
        return Err(ServeError::Unsupported(
            "current opt-engine decoder returns greedy tokens; set temperature=0 and avoid sampler processors".into(),
        ));
    }
    Ok(())
}

fn cache_namespace_prefix(model: &ModelConfig, snapshot: &CheckpointSnapshot) -> String {
    format!("{}:{}", model.alias, snapshot.identity())
}

/// Keep prefix reuse before an atomic media span; cached pages must never end inside the span.
fn prefix_before_atomic_span(prefix_tokens: usize, atomic_spans: &[Range<usize>]) -> usize {
    atomic_spans
        .iter()
        .find(|span| span.start < prefix_tokens && prefix_tokens < span.end)
        .map_or(prefix_tokens, |span| span.start)
}
