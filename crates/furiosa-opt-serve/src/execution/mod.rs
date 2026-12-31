//! Serving-task executors that run accepted work on loaded native model groups.

pub(crate) mod cache;
pub(crate) mod model;

use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use futures_util::{StreamExt, future::join_all};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::scheduling::GroupId;
use crate::{
    config::{DpRoutingProfile, ModelConfig, RequestLimits},
    cpu::CpuWorkLimiter,
    error::ServeError,
    execution::{
        cache::CacheNamespace,
        model::{CacheBudget, DecoderGroupLoadPlan, DecoderOutput},
    },
    lifecycle::check_lifecycle,
    ports::{
        ClassificationExecutor, Executor, GenerationExecutor, GenerationStream, RerankExecutor,
    },
    preprocessing::Processor,
    request::{
        ClassificationInput, ClassificationResponse, GenerateInput, GenerationEvent,
        RequestContext, RerankInput, RerankResponse, SamplingConfig,
    },
    scheduling::{DpRouter, GroupRouteState, RouteLease, SchedulerConfig, workers_ready},
    tasks::TaskKind,
};
use scoring::{finalize_classification_scores, finalize_rerank_scores};

mod control;
mod embedding;
mod group;
mod scoring;
mod speculative;
mod stop;

use crate::checkpoint::CheckpointSnapshot;
use crate::profiles::ScoringTaskProfile;
pub use model::ModelInfo;
pub(crate) use model::inspect_checkpoint_async;
pub(crate) use stop::{GenerationStopMatcher, StopConditions, StopReason};

use group::{WorkerInfo, run_group_actor};

// This is a private per-group transport buffer, not a scheduler admission
// limit. Callers await capacity instead of rejecting on a full mailbox, and
// their request payloads remain alive while they wait. Upstream vLLM/SGLang
// scheduler limits do not specify a comparable transport capacity.
pub(crate) const GROUP_QUEUE_CAP: usize = 128;
const PREFIX_PROBE_TIMEOUT: Duration = Duration::from_millis(20);

fn task_for_output(
    output: DecoderOutput,
    scoring_profile: Option<&ScoringTaskProfile>,
) -> Result<TaskKind, ServeError> {
    TaskKind::from_decoder_output(output.into())
        .or_else(|| scoring_profile.map(ScoringTaskProfile::task))
        .ok_or_else(|| {
            ServeError::Unsupported("score output requires an explicit scoring task profile".into())
        })
}

/// A type-erased Rust decoder worker. Each actor task creates and owns its Device, model, and HBM
/// cache for its full lifetime; async callers exchange only host-owned messages and events.
pub(crate) struct DecoderExecutor {
    workers: Vec<DecoderGroupHandle>,
    processor: Arc<Processor>,
    limits: RequestLimits,
    cpu_workers: CpuWorkLimiter,
    accepting: Arc<AtomicBool>,
    shutdown_lock: tokio::sync::Mutex<crate::lifecycle::ShutdownState>,
    router: Arc<Mutex<DpRouter>>,
    context_window: usize,
    output_width: Option<usize>,
    output: DecoderOutput,
    task: TaskKind,
    scoring_profile: Option<ScoringTaskProfile>,
    cache_namespace_prefix: String,
    model_alias: String,
}

struct DecoderGroupHandle {
    id: GroupId,
    commands: mpsc::Sender<WorkerMessage>,
    healthy: Arc<AtomicBool>,
    accepting: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Receiver<bool>,
    failure: tokio::sync::watch::Receiver<Option<String>>,
    task: Mutex<Option<tokio::task::JoinHandle<()>>>,
}

impl DecoderGroupHandle {
    async fn join(&self) -> Result<(), ServeError> {
        let task = self
            .task
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .take();
        if let Some(task) = task {
            task.await
                .map_err(|error| ServeError::Internal(format!("decoder group task: {error}")))?;
        }
        Ok(())
    }
}

async fn stop_decoder_groups(workers: &[DecoderGroupHandle]) {
    let _ = join_all(workers.iter().map(|worker| async move {
        let _ = worker.commands.send(WorkerMessage::Shutdown).await;
        let mut stopped = worker.stopped.clone();
        while !*stopped.borrow() && stopped.changed().await.is_ok() {}
        let _ = worker.join().await;
    }))
    .await;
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
    max_cached_prefix_tokens: usize,
    max_output_tokens: usize,
    sampling: SamplingConfig,
}

#[derive(Clone)]
enum ControlCommand {
    CheckIdle,
    Resume,
    Operate(crate::request::ModelControl),
}

enum WorkerMessage {
    Control {
        command: ControlCommand,
        reply: tokio::sync::oneshot::Sender<Result<crate::request::ModelGroupStatus, ServeError>>,
    },
    Submit(Command),
    ProbePrefix {
        namespace: CacheNamespace,
        tokens: Arc<[u32]>,
        reply: tokio::sync::oneshot::Sender<PrefixProbe>,
    },
    Score {
        inputs: Vec<Vec<u32>>,
        all: bool,
        adapter: Option<String>,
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
    token_rows: Vec<Vec<Vec<f32>>>,
    rows: Vec<Vec<f32>>,
    prompt_tokens: usize,
}

impl DecoderExecutor {
    pub(crate) async fn load(
        model: ModelConfig,
        snapshot: CheckpointSnapshot,
        limits: RequestLimits,
        scheduler: SchedulerConfig,
        router_profile: DpRoutingProfile,
        devices: crate::devices::Devices,
        cpu_workers: CpuWorkLimiter,
    ) -> Result<Arc<Self>, ServeError> {
        let placement = model.resolve_placement()?;
        let topology = placement.decoder_topology()?;
        let first_group = placement.decoder_group(0)?.clone();
        let cache_budget =
            CacheBudget::new(model.kv_cache_blocks, model.max_kv_cache_bytes_per_group)?;
        let processor_snapshot = snapshot.clone();
        let processor = tokio::task::spawn_blocking(move || Processor::load(&processor_snapshot))
            .await
            .map_err(|error| {
                ServeError::Internal(format!("decoder processor load task: {error}"))
            })??;
        let plan_snapshot = snapshot.clone();
        let plan_model = model.clone();
        let selected = tokio::task::spawn_blocking(move || {
            DecoderGroupLoadPlan::resolve(
                &plan_snapshot,
                topology,
                first_group,
                cache_budget,
                0,
                &plan_model,
            )
        })
        .await
        .map_err(|error| ServeError::Internal(format!("decoder plan task: {error}")))??;
        let processor = Arc::new(processor);
        let output = selected.output();
        let scoring_profile = model.task_profile.clone();
        let task = task_for_output(output, scoring_profile.as_ref())?;
        drop(selected);
        let cache_namespace_prefix = cache_namespace_prefix(&model, &snapshot);
        let model_alias = model.alias.clone();
        let mut workers = Vec::with_capacity(model.data_parallel);
        let mut route_states = Vec::with_capacity(model.data_parallel);
        let mut common_info = None;
        let accepting = Arc::new(AtomicBool::new(true));

        for group_index in 0..model.data_parallel {
            let group_placement = placement.decoder_group(group_index)?.clone();
            let chips_for_log = group_placement.chips().to_vec();
            let (commands, receiver) = mpsc::channel(GROUP_QUEUE_CAP);
            let (ready_sender, ready_receiver) = tokio::sync::oneshot::channel();
            let (stopped_sender, stopped_receiver) = tokio::sync::watch::channel(false);
            let (failure_sender, failure_receiver) = tokio::sync::watch::channel(None);
            let healthy = Arc::new(AtomicBool::new(false));
            let task = tokio::spawn(run_group_actor(
                model.clone(),
                group_index,
                snapshot.clone(),
                topology,
                group_placement,
                scheduler.clone(),
                processor.clone(),
                receiver,
                ready_sender,
                healthy.clone(),
                stopped_sender,
                failure_sender,
                devices.clone(),
                cpu_workers.clone(),
            ));
            let startup = match ready_receiver.await {
                Ok(Ok(startup)) => startup,
                Ok(Err(error)) => {
                    let _ = task.await;
                    stop_decoder_groups(&workers).await;
                    return Err(ServeError::ModelUnavailable(format!(
                        "model {:?} DP group {group_index}: {error}",
                        model.alias
                    )));
                }
                Err(error) => {
                    let _ = task.await;
                    stop_decoder_groups(&workers).await;
                    return Err(ServeError::ModelUnavailable(format!(
                        "model {:?} DP group {group_index} exited during startup: {error}",
                        model.alias
                    )));
                }
            };
            healthy.store(true, Ordering::Release);
            let worker = DecoderGroupHandle {
                id: GroupId::new(group_index as u32),
                commands,
                healthy,
                accepting: accepting.clone(),
                stopped: stopped_receiver,
                failure: failure_receiver,
                task: Mutex::new(Some(task)),
            };
            if common_info.is_some_and(|info: WorkerInfo| {
                info.window != startup.window
                    || info.rows != startup.rows
                    || info.output != startup.output
            }) {
                workers.push(worker);
                stop_decoder_groups(&workers).await;
                return Err(ServeError::Unsupported(
                    "DP replicas expose different decoder limits".into(),
                ));
            }
            common_info = Some(startup);
            let id = GroupId::new(group_index as u32);
            route_states.push((id, GroupRouteState { healthy: true }));
            workers.push(worker);
            tracing::info!(
                model = %model.alias,
                group = group_index,
                chips = ?chips_for_log,
                context_window = startup.window,
                row_limit = startup.rows,
                "loaded opt-models decoder group"
            );
        }
        let router = DpRouter::new(router_profile, model.alias.clone(), route_states)?;
        let info = common_info.expect("positive DP degree has at least one group");
        Ok(Arc::new(Self {
            workers,
            processor,
            limits,
            cpu_workers,
            accepting,
            shutdown_lock: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
            router: Arc::new(Mutex::new(router)),
            context_window: info.window,
            output_width: info.output_width,
            output: info.output,
            task,
            scoring_profile,
            cache_namespace_prefix,
            model_alias,
        }))
    }

    async fn score_inputs(
        &self,
        inputs: Vec<Vec<u32>>,
        all: bool,
        context: &RequestContext,
        cancel: &CancellationToken,
    ) -> Result<ScoreOutput, ServeError> {
        if !matches!(self.output, DecoderOutput::Scores | DecoderOutput::Hidden)
            || !matches!(
                self.task,
                TaskKind::Rerank | TaskKind::Classify | TaskKind::Embed
            )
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
                "score task input exceeds the native decoder context window".into(),
            ));
        }
        let prompt_tokens = inputs
            .iter()
            .try_fold(0usize, |total, input| total.checked_add(input.len()))
            .ok_or_else(|| ServeError::InvalidRequest("score token count overflows".into()))?;
        check_lifecycle(cancel, context.deadline())?;
        let tenant = context.tenant().unwrap_or("default").to_owned();
        let namespace = request_namespace(
            &self.cache_namespace_prefix,
            &self.model_alias,
            &tenant,
            context.adapter(),
        );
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
            .score(
                inputs,
                all,
                context.adapter().map(str::to_owned),
                tenant,
                cancel.clone(),
                context.deadline(),
            )
            .await?;
        check_lifecycle(cancel, context.deadline())?;
        Ok(response)
    }

    /// Refresh replica health and reserve request pressure through the one DP routing policy.
    fn reserve_route(
        &self,
        token_count: usize,
        prefix_matches: &BTreeMap<GroupId, usize>,
    ) -> Result<RouteLease, ServeError> {
        let health = self
            .workers
            .iter()
            .map(|worker| (worker.id, worker.is_healthy()));
        RouteLease::reserve_with_health(self.router.clone(), token_count, prefix_matches, health)
    }
}

#[async_trait]
impl Executor for DecoderExecutor {
    fn is_ready(&self) -> bool {
        workers_ready(
            &self.accepting,
            self.workers.iter().map(|worker| worker.healthy.as_ref()),
        )
    }
    async fn shutdown(&self) -> Result<(), ServeError> {
        crate::lifecycle::shutdown_workers(
            &self.accepting,
            &self.shutdown_lock,
            self.workers.iter().map(|worker| async move {
                let _ = worker.commands.send(WorkerMessage::Shutdown).await;
                let mut stopped = worker.stopped.clone();
                while !*stopped.borrow() && stopped.changed().await.is_ok() {}
                worker.join().await
            }),
        )
        .await
    }
}

#[async_trait]
impl GenerationExecutor for DecoderExecutor {
    fn context_window(&self) -> usize {
        self.context_window
    }

    async fn prepare_prompt(&self, request: GenerateInput) -> Result<Vec<u32>, ServeError> {
        crate::scheduling::preflight_generation(&request, &self.limits.input)?;
        let processor = Arc::clone(&self.processor);
        let limits = self.limits.input.clone();
        tokio::task::spawn_blocking(move || processor.prepare_prompt(&request, &limits))
            .await
            .map_err(|error| ServeError::Internal(format!("prompt tokenization task: {error}")))?
    }

    fn external_cache_salt(
        &self,
        tenant: Option<&str>,
        adapter: Option<&str>,
    ) -> Result<String, ServeError> {
        let namespace = request_namespace(
            &self.cache_namespace_prefix,
            &self.model_alias,
            tenant.unwrap_or("default"),
            adapter,
        );
        namespace
            .event_identity()
            .map(|identity| identity.dynamo_cache_salt.clone())
            .ok_or_else(|| {
                ServeError::Internal("loaded model has no external cache identity".into())
            })
    }

    fn supports_choice_fanout(&self) -> bool {
        true
    }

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
            _ => {
                return Err(ServeError::Unsupported(
                    "configured decoder output does not support generation".into(),
                ));
            }
        }
        let namespace = request_namespace(
            &self.cache_namespace_prefix,
            &self.model_alias,
            context.tenant().unwrap_or("default"),
            context.adapter(),
        );
        validate_llmd_cache_salt(&namespace, context.llmd_cache_salt())?;
        let deadline = context.deadline();
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let (token_ids, request) = self
            .cpu_workers
            .spawn_blocking(
                &cancel,
                deadline,
                "generation preprocessing task",
                move || {
                    let token_ids = processor.prepare_prompt(&request, &limits)?;
                    Ok::<_, ServeError>((token_ids, request))
                },
            )
            .await?;
        if token_ids.is_empty() {
            return Err(ServeError::InvalidRequest(
                "tokenizer produced an empty prompt".into(),
            ));
        }
        check_lifecycle(&cancel, context.deadline())?;
        let max_output_tokens = request.max_output_tokens();
        let mut sampling = request.sampling().clone();
        if !sampling.ignore_eos {
            for &token in self.processor.eos_token_ids() {
                if !sampling.sampler.stop_token_ids.contains(&token) {
                    sampling.sampler.stop_token_ids.push(token);
                }
            }
        }
        drop(request);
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
            .map(|(group, probe)| (*group, probe.cached_prefix_tokens))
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
                    max_cached_prefix_tokens: prefix_matches.get(&group).copied().unwrap_or(0),
                    max_output_tokens,
                    sampling,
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
            let mut terminal_seen = false;
            while let Some(event) = event_receiver.next().await {
                terminal_seen |= is_terminal_generation_event(&event);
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
            if !terminal_seen {
                let failure = worker_failure.borrow().clone();
                if let Some(failure) = failure {
                    yield Err(ServeError::ModelUnavailable(failure));
                }
            }
        };
        Ok(Box::pin(events))
    }
}

fn is_terminal_generation_event(event: &Result<GenerationEvent, ServeError>) -> bool {
    event.is_err() || matches!(event, Ok(GenerationEvent::Finished { .. }))
}

#[async_trait]
impl RerankExecutor for DecoderExecutor {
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
        let (query, documents, top_n) = request.into_parts();
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let preprocessing_cancel = cancel.clone();
        let deadline = context.deadline();
        let inputs = self
            .cpu_workers
            .spawn_blocking(&cancel, deadline, "rerank preprocessing task", move || {
                let mut inputs = Vec::with_capacity(documents.len());
                for document in documents.iter() {
                    check_lifecycle(&preprocessing_cancel, deadline)?;
                    inputs.push(processor.prepare_rerank_pair(
                        &query,
                        document,
                        pair_template,
                        &limits,
                    )?);
                }
                Ok::<_, ServeError>(inputs)
            })
            .await?;
        check_lifecycle(&cancel, deadline)?;
        let scored = self.score_inputs(inputs, false, &context, &cancel).await?;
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
        let response = finalize_rerank_scores(&scalar_scores, scored.prompt_tokens, top_n)?;
        Ok(response)
    }
}

#[async_trait]
impl ClassificationExecutor for DecoderExecutor {
    fn labels(&self) -> &[String] {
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
        let (texts, use_activation) = request.into_parts();
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let preprocessing_cancel = cancel.clone();
        let deadline = context.deadline();
        let inputs = self
            .cpu_workers
            .spawn_blocking(
                &cancel,
                deadline,
                "classification preprocessing task",
                move || {
                    texts
                        .iter()
                        .map(|text| {
                            check_lifecycle(&preprocessing_cancel, deadline)?;
                            processor.prepare_text(text, &limits)
                        })
                        .collect::<Result<Vec<_>, ServeError>>()
                },
            )
            .await?;
        check_lifecycle(&cancel, deadline)?;
        let scored = self.score_inputs(inputs, false, &context, &cancel).await?;
        let response = finalize_classification_scores(
            &scored.rows,
            scored.prompt_tokens,
            profile,
            use_activation,
        )?;
        Ok(response)
    }
}

fn validate_greedy_request(request: &GenerateInput) -> Result<(), ServeError> {
    if request.constraint().is_some() {
        return Err(ServeError::Unsupported(
            "structured output is unsupported by this greedy serving engine".into(),
        ));
    }
    request.sampling().validate()?;
    let has_media = match request.prompt() {
        crate::request::Prompt::Media(parts) => parts
            .iter()
            .any(|part| !matches!(part, crate::request::ContentPart::Text(_))),
        crate::request::Prompt::Chat(messages) => messages
            .iter()
            .flat_map(|message| &message.content)
            .any(|part| !matches!(part, crate::request::ContentPart::Text(_))),
        crate::request::Prompt::ChatWithTools { messages, .. } => messages
            .iter()
            .flat_map(|message| &message.content)
            .any(|part| !matches!(part, crate::request::ContentPart::Text(_))),
        _ => false,
    };
    if has_media {
        return Err(ServeError::Unsupported(
            "decoder media-feature overrides are unavailable in this serving engine".into(),
        ));
    }
    Ok(())
}

fn cache_namespace_prefix(model: &ModelConfig, snapshot: &CheckpointSnapshot) -> String {
    format!("{}:{}", model.alias, snapshot.identity())
}

pub(super) fn request_namespace(
    model_revision: &str,
    model_alias: &str,
    tenant: &str,
    adapter: Option<&str>,
) -> CacheNamespace {
    let revision = model_revision
        .strip_prefix(model_alias)
        .and_then(|suffix| suffix.strip_prefix(':'))
        .unwrap_or(model_revision);
    let scope = serde_json::to_string(&(model_revision, tenant, adapter))
        .expect("request namespace strings serialize");
    let llmd_cache_salt = tenant.to_owned();
    let dynamo_cache_salt =
        serde_json::to_string(&(revision, tenant)).expect("request cache salt strings serialize");
    CacheNamespace::new(scope).with_event_identity(crate::execution::cache::CacheEventIdentity {
        model_name: model_alias.to_owned(),
        llmd_cache_salt,
        dynamo_cache_salt,
        llmd_lora_name: adapter.map(str::to_owned),
    })
}

pub(crate) fn validate_llmd_cache_salt(
    namespace: &CacheNamespace,
    supplied: Option<&str>,
) -> Result<(), ServeError> {
    let Some(supplied) = supplied else {
        return Ok(());
    };
    let expected = namespace
        .event_identity()
        .map(|identity| identity.llmd_cache_salt.as_str())
        .ok_or_else(|| {
            ServeError::Internal("llm-d request has no canonical event cache identity".into())
        })?;
    if supplied != expected {
        return Err(ServeError::InvalidRequest(
            "llm-d cache_salt must match the request user tenant".into(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn worker_failure_only_replaces_a_missing_terminal_generation_event() {
        assert!(is_terminal_generation_event(&Err(ServeError::Cancelled)));
        assert!(is_terminal_generation_event(&Ok(
            GenerationEvent::Finished {
                choice: 0,
                reason: crate::request::FinishReason::Stop,
            }
        )));
        assert!(!is_terminal_generation_event(&Ok(GenerationEvent::Usage {
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: 1,
        })));
        assert!(!is_terminal_generation_event(&Ok(GenerationEvent::Delta {
            choice: 0,
            token_ids: vec![1],
            text: "x".into(),
        })));
    }

    #[test]
    fn prefixes_are_separate_for_models_tenants_and_adapters_without_delimiter_collisions() {
        assert_ne!(
            request_namespace("a:b", "a", "c", None),
            request_namespace("a", "a", "b:c", None)
        );
        assert_ne!(
            request_namespace("m", "m", "a", None),
            request_namespace("m", "m", "b", None)
        );
        assert_ne!(
            request_namespace("m", "m", "a", None),
            request_namespace("m", "m", "a", Some("adapter"))
        );
        assert_ne!(
            request_namespace("m", "m", "a", Some("x")),
            request_namespace("m", "m", "a", Some("y"))
        );
    }

    #[test]
    fn external_event_identity_maps_revision_and_tenant_without_changing_native_scope() {
        let namespace = request_namespace(
            "chat-model:file://checkpoint-revision",
            "chat-model",
            "tenant-a",
            Some("adapter-a"),
        );
        let identity = namespace.event_identity().unwrap();
        assert_eq!(identity.model_name, "chat-model");
        assert_eq!(identity.llmd_cache_salt, "tenant-a");
        assert_eq!(
            identity.dynamo_cache_salt,
            "[\"file://checkpoint-revision\",\"tenant-a\"]"
        );
        assert_eq!(identity.llmd_lora_name.as_deref(), Some("adapter-a"));
        assert!(validate_llmd_cache_salt(&namespace, Some(&identity.llmd_cache_salt)).is_ok());
        assert!(matches!(
            validate_llmd_cache_salt(&namespace, Some("tenant-b")),
            Err(ServeError::InvalidRequest(_))
        ));
    }

    #[test]
    fn decoder_admission_refuses_media_in_every_prompt_container() {
        use crate::request::{
            ChatConversationMessage, ChatMessage, ContentPart, MediaInput, Prompt,
        };
        let image = ContentPart::Image(MediaInput {
            bytes: vec![0],
            mime_type: "image/png".into(),
        });
        for prompt in [
            Prompt::Media(vec![image.clone()]),
            Prompt::Chat(vec![ChatMessage {
                role: "user".into(),
                content: vec![image.clone()],
            }]),
            Prompt::ChatWithTools {
                messages: vec![ChatConversationMessage {
                    role: "user".into(),
                    content: vec![image],
                    name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                }],
                tools: Vec::new(),
            },
        ] {
            let request = GenerateInput::new(prompt, 1, SamplingConfig::default()).unwrap();
            assert!(
                matches!(validate_greedy_request(&request), Err(ServeError::Unsupported(message))
                if message == "decoder media-feature overrides are unavailable in this serving engine")
            );
        }
        let text = GenerateInput::new(
            Prompt::Media(vec![ContentPart::Text("hello".into())]),
            1,
            SamplingConfig::default(),
        )
        .unwrap();
        validate_greedy_request(&text).unwrap();
    }
}
