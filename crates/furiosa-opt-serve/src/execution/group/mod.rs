//! The group worker runs accepted requests and retains per-group execution state.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::Instant,
};

use crate::topology::ModelTopology;
use futures_util::{FutureExt, StreamExt, future::BoxFuture, stream::FuturesUnordered};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;

use crate::execution::GenerationStopMatcher;
use crate::{
    checkpoint::CheckpointSnapshot,
    config::ModelConfig,
    error::ServeError,
    execution::model::DecoderGroupLoadPlan,
    execution::{
        cache::{CacheNamespace, SequenceCacheLease},
        model::{CacheBudget, DecoderGroupInstance, DecoderOutput, DecoderStepError},
    },
    placement::ModelGroupPlacement,
    preprocessing::Processor,
    request::{GenerationEvent, RequestContext},
    scheduling::SequenceId,
    scheduling::{Scheduler, SchedulerConfig, SequenceReadiness},
};

use super::{
    Command, DecoderGroupHandle, PREFIX_PROBE_TIMEOUT, PrefixProbe, PreparedGeneration,
    ScoreOutput, WorkerMessage, cache_namespace_prefix, task_for_output,
};

mod control;
mod generation;
mod tasks;

use generation::{admit, cancel_finished, execute_step};
use tasks::execute_scores;

struct RuntimeSequence {
    choice_index: usize,
    prompt_tokens: Arc<[u32]>,
    initial_prompt_tokens: Arc<[u32]>,
    lease: Option<SequenceCacheLease>,
    started_at: Instant,
    last_token_at: Option<Instant>,
    generated_tokens: Vec<u32>,
    decoder: crate::preprocessing::IncrementalDecoder,
    pending_deltas: VecDeque<PendingDelta>,
    pending_token: Option<u32>,
    adapter: Option<furiosa_opt_models::decoder::Adapter>,
    adapter_name: Option<String>,
    namespace: CacheNamespace,
    max_output_tokens: usize,
    skip_special_tokens: bool,
    stop_matcher: GenerationStopMatcher,
    cached_prompt_tokens: usize,
    deadline: Option<Instant>,
    cancel: CancellationToken,
    events: mpsc::Sender<Result<GenerationEvent, ServeError>>,
}

struct PendingDelta {
    choice_index: usize,
    token_id: Option<u32>,
    text: String,
}

#[derive(Default)]
struct CancellationNotifications(FuturesUnordered<BoxFuture<'static, SequenceId>>);

impl CancellationNotifications {
    fn track(&mut self, id: SequenceId, cancel: CancellationToken) {
        self.0.push(Box::pin(async move {
            cancel.cancelled().await;
            id
        }));
    }

    fn try_next(&mut self) -> Option<SequenceId> {
        self.0.next().now_or_never().flatten()
    }

    async fn next(&mut self) -> Option<SequenceId> {
        self.0.next().await
    }
}

struct WorkerState {
    sequences: BTreeMap<SequenceId, RuntimeSequence>,
    cancelled_sequences: CancellationNotifications,
    group: DecoderGroupInstance,
    scheduler: Scheduler,
    processor: Arc<Processor>,
    cache_namespace_prefix: String,
    model_config: ModelConfig,
    snapshot: CheckpointSnapshot,
    paused: bool,
    speculation: super::speculative::Speculation,
    step_budget: usize,
    pressure_sequence: Option<SequenceId>,
}

enum WorkerEvent {
    Cancelled(SequenceId),
    Message(Option<WorkerMessage>),
}

async fn receive_worker_event(
    commands: &mut mpsc::Receiver<WorkerMessage>,
    cancellations: &mut CancellationNotifications,
) -> WorkerEvent {
    tokio::select! {
        biased;
        Some(id) = cancellations.next() => WorkerEvent::Cancelled(id),
        message = commands.recv() => WorkerEvent::Message(message),
    }
}

fn try_receive_worker_event(
    commands: &mut mpsc::Receiver<WorkerMessage>,
    cancellations: &mut CancellationNotifications,
) -> Option<WorkerEvent> {
    if let Some(id) = cancellations.try_next() {
        return Some(WorkerEvent::Cancelled(id));
    }
    match commands.try_recv() {
        Ok(message) => Some(WorkerEvent::Message(Some(message))),
        Err(mpsc::error::TryRecvError::Disconnected) => Some(WorkerEvent::Message(None)),
        Err(mpsc::error::TryRecvError::Empty) => None,
    }
}

#[derive(Clone, Copy)]
pub(super) struct WorkerInfo {
    pub(super) window: usize,
    pub(super) rows: usize,
    pub(super) output_width: Option<usize>,
    pub(super) output: DecoderOutput,
}

impl DecoderGroupHandle {
    pub(super) fn is_healthy(&self) -> bool {
        self.healthy.load(Ordering::Acquire)
    }

    /// Probe a request-local prefix match without exposing the mailbox protocol.
    pub(super) async fn probe_prefix(
        &self,
        namespace: CacheNamespace,
        tokens: Arc<[u32]>,
    ) -> Option<PrefixProbe> {
        if !self.is_healthy() || !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        let (reply, receiver) = tokio::sync::oneshot::channel();
        self.commands
            .try_send(WorkerMessage::ProbePrefix {
                namespace,
                tokens,
                reply,
            })
            .ok()?;
        tokio::time::timeout(PREFIX_PROBE_TIMEOUT, receiver)
            .await
            .ok()?
            .ok()
    }

    /// Admit one generation and return its event stream after the worker accepts the request.
    pub(super) async fn submit_generation(
        &self,
        generation: PreparedGeneration,
        context: RequestContext,
        choice_index: usize,
        cancel: CancellationToken,
    ) -> Result<ReceiverStream<Result<GenerationEvent, ServeError>>, ServeError> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "model DP group {} is shutting down",
                self.id.get()
            )));
        }
        let deadline = context.deadline();
        let submission_cancel = cancel.clone();
        let (events, receiver) = mpsc::channel(16);
        let (accepted, acceptance) = tokio::sync::oneshot::channel();
        let command = Command {
            generation,
            context,
            choice_index,
            cancel: cancel.child_token(),
            enqueued_at: Instant::now(),
            accepted,
            events,
        };
        crate::lifecycle::wait_with_lifecycle(
            self.commands.send(WorkerMessage::Submit(command)),
            &submission_cancel,
            deadline,
        )
        .await?
        .map_err(|_| {
            ServeError::ModelUnavailable(format!(
                "model DP group {} stopped during submission",
                self.id.get()
            ))
        })?;
        match crate::lifecycle::wait_with_lifecycle(acceptance, &submission_cancel, deadline)
            .await?
        {
            Ok(Ok(())) => Ok(ReceiverStream::new(receiver)),
            Ok(Err(error)) => Err(error),
            Err(_) => Err(ServeError::ModelUnavailable(format!(
                "model DP group {} stopped during admission",
                self.id.get()
            ))),
        }
    }

    /// Run host-prepared score rows through the execution group and await its typed result.
    pub(super) async fn score(
        &self,
        inputs: Vec<Vec<u32>>,
        pooling: crate::profiles::EmbeddingPooling,
        return_token_rows: bool,
        adapter: Option<String>,
        tenant: String,
        cancel: CancellationToken,
        deadline: Option<Instant>,
    ) -> Result<ScoreOutput, ServeError> {
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(format!(
                "model DP group {} is shutting down",
                self.id.get()
            )));
        }
        let submission_cancel = cancel.clone();
        let (reply, receiver) = tokio::sync::oneshot::channel();
        crate::lifecycle::wait_with_lifecycle(
            self.commands.send(WorkerMessage::Score {
                inputs,
                pooling,
                return_token_rows,
                adapter,
                tenant,
                cancel,
                deadline,
                reply,
            }),
            &submission_cancel,
            deadline,
        )
        .await?
        .map_err(|_| {
            ServeError::ModelUnavailable(format!(
                "model DP group {} stopped during scoring submission",
                self.id.get()
            ))
        })?;
        crate::lifecycle::wait_with_lifecycle(receiver, &submission_cancel, deadline)
            .await?
            .map_err(|_| {
                ServeError::ModelUnavailable(format!(
                    "model DP group {} stopped during scoring",
                    self.id.get()
                ))
            })?
    }
}

pub(super) async fn run_group_actor(
    model: ModelConfig,
    snapshot: CheckpointSnapshot,
    topology: ModelTopology,
    placement: ModelGroupPlacement,
    scheduler_config: SchedulerConfig,
    processor: Arc<Processor>,
    commands: mpsc::Receiver<WorkerMessage>,
    ready: tokio::sync::oneshot::Sender<Result<(WorkerInfo, crate::devices::Devices), String>>,
    healthy: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Sender<bool>,
    worker_failure: tokio::sync::watch::Sender<Option<String>>,
    devices: crate::devices::Devices,
) {
    let chips_for_log = placement.chips().to_vec();
    let mut ready = Some(ready);
    let mut started = false;
    let result = std::panic::AssertUnwindSafe(async {
        let (mut state, info, devices) = match initialize_worker(
            &model,
            &snapshot,
            topology,
            placement,
            &scheduler_config,
            processor,
            devices,
        )
        .await
        {
            Ok(worker) => worker,
            Err(error) => {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Err(error.to_string()));
                }
                return Ok(());
            }
        };
        for adapter in &model.adapters {
            let operation = crate::request::ModelControl::LoadAdapter {
                name: adapter.name.clone(),
                checkpoint: adapter.checkpoint.clone(),
                revision: adapter.revision.clone(),
                pinned: adapter.pinned,
                replace: false,
            };
            let (next_state, result) = control::operate(state, operation).await;
            state = next_state;
            if let Err(error) = result {
                if let Some(ready) = ready.take() {
                    let _ = ready.send(Err(error.to_string()));
                }
                return Ok(());
            }
        }
        if ready
            .take()
            .expect("startup sender is present until worker becomes ready")
            .send(Ok((info, devices)))
            .is_err()
        {
            return Ok(());
        }
        started = true;
        healthy.store(true, Ordering::Release);
        if let Err(payload) = std::panic::AssertUnwindSafe(run_worker(state, commands, &healthy))
            .catch_unwind()
            .await
        {
            Err(payload)
        } else {
            Ok(())
        }
    })
    .catch_unwind()
    .await;
    let panic = match result {
        Ok(Ok(())) => None,
        Ok(Err(payload)) | Err(payload) => Some(payload),
    };
    if let Some(payload) = panic {
        healthy.store(false, Ordering::Release);
        let reason = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic payload");
        let failure = format!(
            "model {:?} decoder worker on chips {:?} panicked: {reason}",
            model.alias, chips_for_log
        );
        tracing::error!(model = %model.alias, chips = ?chips_for_log, panic = reason, "opt-models worker panicked");
        if started {
            worker_failure.send_replace(Some(failure));
        } else if let Some(ready) = ready.take() {
            let _ = ready.send(Err(failure));
        }
    }
    healthy.store(false, Ordering::Release);
    stopped.send_replace(true);
}

async fn initialize_worker(
    model: &ModelConfig,
    snapshot: &CheckpointSnapshot,
    topology: ModelTopology,
    placement: ModelGroupPlacement,
    scheduler_config: &SchedulerConfig,
    processor: Arc<Processor>,
    devices: crate::devices::Devices,
) -> Result<(WorkerState, WorkerInfo, crate::devices::Devices), ServeError> {
    let draft_plan =
        crate::execution::model::draft_plan(model, snapshot, topology.tensor_parallel()).await?;
    if let Some(requested) = draft_plan
        .as_ref()
        .and_then(|draft| draft.placement.as_ref())
    {
        if requested.chips.len() != topology.tensor_parallel()
            || requested
                .chips
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != requested.chips.len()
        {
            return Err(ServeError::Config(
                "draft placement requires one distinct chip per rank".into(),
            ));
        }
        if requested.chips.as_slice() != placement.chips()
            && requested
                .chips
                .iter()
                .any(|chip| placement.chips().contains(chip))
        {
            return Err(ServeError::Config(
                "draft placement partially overlaps target".into(),
            ));
        }
    }
    let mut blocks = model.kv_cache_blocks;
    if let Some(draft) = &draft_plan {
        let target_snapshot = snapshot.clone();
        let target_model = model.clone();
        let target_bytes = tokio::task::spawn_blocking(move || {
            let target = crate::execution::model::decoder::DecoderLoadPlan::resolve(
                &target_snapshot,
                target_model.decoder_options(topology.tensor_parallel()),
                target_model.decoder_output.execution_output(),
            )?;
            crate::execution::model::decoder::DecoderInstance::required_cache_bytes(
                target.spec(),
                topology.tensor_parallel(),
                1,
            )
        })
        .await
        .map_err(|error| ServeError::Internal(format!("target decoder plan task: {error}")))??;
        let draft_bytes = crate::execution::model::decoder::DecoderInstance::required_cache_bytes(
            draft.plan.spec(),
            topology.tensor_parallel(),
            1,
        )?;
        let colocated = draft
            .placement
            .as_ref()
            .is_none_or(|requested| requested.chips.as_slice() == placement.chips());
        let bytes = if colocated {
            target_bytes
                .checked_add(draft_bytes)
                .ok_or_else(|| ServeError::Config("target/draft KV byte budget overflows".into()))?
        } else {
            draft_bytes
        };
        blocks = blocks.min(model.max_kv_cache_bytes_per_group / bytes);
        blocks = blocks.min(
            draft
                .plan
                .spec()
                .cache
                .iter()
                .map(furiosa_opt_models::decoder::cache::Spec::capacity)
                .min()
                .unwrap_or(0),
        );
    }
    let cache_budget = CacheBudget::new(blocks, model.max_kv_cache_bytes_per_group)?;
    let plan_snapshot = snapshot.clone();
    let plan_model = model.clone();
    let load_plan = tokio::task::spawn_blocking(move || {
        DecoderGroupLoadPlan::resolve(
            &plan_snapshot,
            topology,
            placement,
            cache_budget,
            &plan_model,
        )
    })
    .await
    .map_err(|error| ServeError::Internal(format!("decoder group plan task: {error}")))??;
    task_for_output(load_plan.output(), model.task_profile.as_ref())?;
    let enable_sleep_mode = model.enable_sleep_mode;
    let (group, devices) = tokio::task::spawn_blocking(move || {
        let mut devices = devices;
        let mut group = load_plan.load(&mut devices)?;
        if let Some(draft) = draft_plan {
            group.attach_draft(draft, cache_budget, &mut devices, enable_sleep_mode)?;
        }
        Ok::<_, ServeError>((group, devices))
    })
    .await
    .map_err(|error| {
        ServeError::Internal(format!("decoder group initialization task: {error}"))
    })??;
    let profile = group.profile().decoder();
    let output = profile.output();
    if profile.row_limit() == 0 || profile.context_window() == 0 {
        return Err(ServeError::Unsupported(
            "native decoder exposes zero row or context limit".into(),
        ));
    }
    let mut effective_scheduler = scheduler_config.clone();
    effective_scheduler.step_token_budget = effective_scheduler
        .step_token_budget
        .min(profile.row_limit());
    effective_scheduler.prefill_chunk_tokens = effective_scheduler
        .prefill_chunk_tokens
        .min(effective_scheduler.step_token_budget);
    let step_budget = effective_scheduler.step_token_budget;
    let scheduler = Scheduler::new(effective_scheduler)?.with_prompt_slots(profile.prompt_slots());
    let cache_namespace_prefix = cache_namespace_prefix(model, snapshot);
    Ok((
        WorkerState {
            group,
            scheduler,
            processor,
            sequences: BTreeMap::new(),
            cancelled_sequences: CancellationNotifications::default(),
            cache_namespace_prefix,
            model_config: model.clone(),
            snapshot: snapshot.clone(),
            paused: false,
            speculation: super::speculative::Speculation::new(model.speculation.clone()),
            step_budget,
            pressure_sequence: None,
        },
        WorkerInfo {
            window: profile.context_window(),
            rows: profile.row_limit(),
            output_width: profile.output_width(),
            output,
        },
        devices,
    ))
}

async fn run_worker(
    mut state: WorkerState,
    mut commands: mpsc::Receiver<WorkerMessage>,
    healthy: &AtomicBool,
) {
    let mut commands_closed = false;
    loop {
        match try_receive_worker_event(&mut commands, &mut state.cancelled_sequences) {
            Some(WorkerEvent::Cancelled(id)) => {
                generation::finish_cancelled_sequences(
                    &mut state,
                    generation::CancelledSequenceIds::One(id),
                );
            }
            Some(WorkerEvent::Message(Some(WorkerMessage::Shutdown))) => {
                healthy.store(false, Ordering::Release);
                commands.close();
                commands_closed = true;
            }
            Some(WorkerEvent::Message(Some(message))) => {
                let (next_state, should_stop) = handle_message(state, message, healthy).await;
                state = next_state;
                if should_stop {
                    return;
                }
            }
            Some(WorkerEvent::Message(None)) => commands_closed = true,
            None => {}
        }
        cancel_finished(&mut state);
        if commands_closed
            && commands.is_empty()
            && state.scheduler.active_len() == 0
            && state.scheduler.queued_len() == 0
        {
            return;
        }
        let readiness = state
            .scheduler
            .readiness_ids()
            .into_iter()
            .map(|id| {
                let sequence = state.sequences.get(&id).ok_or_else(|| {
                    ServeError::Internal(format!(
                        "scheduler sequence {} has no execution state",
                        id.get()
                    ))
                })?;
                if state.pressure_sequence.is_some_and(|chosen| chosen != id) {
                    return Ok(SequenceReadiness::Idle { sequence_id: id });
                }
                let prompt_rows_remaining = sequence.lease.as_ref().map_or(0, |lease| {
                    sequence
                        .prompt_tokens
                        .len()
                        .saturating_sub(lease.committed_tokens())
                });
                let decode_ready = sequence.pending_token.is_some()
                    && sequence.generated_tokens.len() < sequence.max_output_tokens;
                match (
                    std::num::NonZeroUsize::new(prompt_rows_remaining),
                    decode_ready,
                ) {
                    (Some(_), true) => Err(ServeError::Internal(format!(
                        "sequence {} cannot be prefill-ready and decode-ready together",
                        id.get()
                    ))),
                    (Some(prompt_rows_remaining), false) => Ok(SequenceReadiness::Prefill {
                        sequence_id: id,
                        prompt_rows_remaining,
                    }),
                    (None, true) => Ok(SequenceReadiness::Decode { sequence_id: id }),
                    (None, false) => Ok(SequenceReadiness::Idle { sequence_id: id }),
                }
            })
            .collect::<Result<Vec<_>, _>>();
        let readiness = match readiness {
            Ok(readiness) => readiness,
            Err(error) => {
                fail_worker(&mut state, healthy, error.to_string());
                return;
            }
        };
        let plan = match state.scheduler.plan_step(&readiness) {
            Ok(Some(mut plan)) => {
                let status = state.group.status(0);
                let pinned = status
                    .adapters
                    .iter()
                    .filter(|adapter| adapter.pinned)
                    .map(|adapter| adapter.name.clone())
                    .collect();
                if let Some(id) = state.pressure_sequence {
                    plan.retain_sequence(id);
                }
                plan.limit_adapters(state.group.adapter_slots(), pinned, |id| {
                    state
                        .sequences
                        .get(&id)
                        .and_then(|sequence| sequence.adapter_name.clone())
                });
                plan
            }
            Ok(None) => {
                if commands_closed {
                    if commands.is_empty() {
                        return;
                    }
                    continue;
                }
                match receive_worker_event(&mut commands, &mut state.cancelled_sequences).await {
                    WorkerEvent::Cancelled(id) => {
                        generation::finish_cancelled_sequences(
                            &mut state,
                            generation::CancelledSequenceIds::One(id),
                        );
                    }
                    WorkerEvent::Message(message) => match message {
                        Some(WorkerMessage::Shutdown) => {
                            healthy.store(false, Ordering::Release);
                            commands.close();
                            commands_closed = true;
                        }
                        Some(message) => {
                            let (next_state, should_stop) =
                                handle_message(state, message, healthy).await;
                            state = next_state;
                            if should_stop {
                                return;
                            }
                        }
                        None => commands_closed = true,
                    },
                }
                continue;
            }
            Err(error) => {
                fail_worker(&mut state, healthy, error.to_string());
                return;
            }
        };
        if let Err(error) = execute_step(&mut state, plan).await {
            fail_worker(&mut state, healthy, error.to_string());
            return;
        }
    }
}

async fn handle_message(
    mut state: WorkerState,
    message: WorkerMessage,
    healthy: &AtomicBool,
) -> (WorkerState, bool) {
    match message {
        WorkerMessage::Control { command, reply } => {
            let (next_state, result) = control::handle(state, command).await;
            state = next_state;
            healthy.store(state.group.is_ready(), Ordering::Release);
            let _ = reply.send(result);
            (state, false)
        }
        WorkerMessage::Shutdown => unreachable!("shutdown is handled by the worker loop"),
        WorkerMessage::Submit(command) => {
            if state.paused {
                let _ = command.accepted.send(Err(ServeError::ModelUnavailable(
                    "model admission is paused".into(),
                )));
                return (state, false);
            }
            admit(&mut state, command).await;
            if state.group.is_poisoned() {
                fail_worker(
                    &mut state,
                    healthy,
                    "decoder group cache restore failed".into(),
                );
                (state, true)
            } else {
                (state, false)
            }
        }
        WorkerMessage::ProbePrefix {
            namespace,
            tokens,
            reply,
        } => {
            let cached_prefix_tokens = state.group.probe_prefix(&namespace, &tokens);
            let _ = reply.send(PrefixProbe {
                cached_prefix_tokens,
            });
            (state, false)
        }
        WorkerMessage::Score {
            inputs,
            pooling,
            return_token_rows,
            adapter,
            tenant,
            cancel,
            deadline,
            reply,
        } => {
            if state.paused {
                let _ = reply.send(Err(ServeError::ModelUnavailable(
                    "model admission is paused".into(),
                )));
                return (state, false);
            }
            let result = execute_scores(
                &mut state,
                inputs,
                pooling,
                return_token_rows,
                adapter,
                tenant,
                cancel,
                deadline,
            )
            .await;
            let failure = result
                .as_ref()
                .err()
                .filter(|error| error.retires_group)
                .map(|error| error.error.to_string());
            let _ = reply.send(result.map_err(|error| error.error));
            if let Some(message) = failure {
                fail_worker(&mut state, healthy, message);
                (state, true)
            } else {
                (state, false)
            }
        }
    }
}

fn fail_worker(state: &mut WorkerState, healthy: &AtomicBool, message: String) {
    healthy.store(false, Ordering::Release);
    state.group.retire_cache();
    for (_, sequence) in std::mem::take(&mut state.sequences) {
        let _ = sequence
            .events
            .try_send(Err(ServeError::Device(message.clone())));
    }
}

fn decoder_step_error(error: DecoderStepError) -> ServeError {
    match error {
        DecoderStepError::Rejected { cause, .. }
        | DecoderStepError::CacheInvalidated(cause)
        | DecoderStepError::FailedAfterAccept(cause) => cause.into(),
    }
}

#[cfg(test)]
mod mailbox_tests {
    use super::*;
    use crate::request::{Prompt, RequestMetadata, SamplingConfig};

    fn decoder_group_handle(commands: mpsc::Sender<WorkerMessage>) -> DecoderGroupHandle {
        let (_, stopped) = tokio::sync::watch::channel(false);
        let (_, failure) = tokio::sync::watch::channel(None);
        DecoderGroupHandle {
            id: crate::scheduling::GroupId::new(0),
            commands,
            healthy: Arc::new(AtomicBool::new(true)),
            accepting: Arc::new(AtomicBool::new(true)),
            stopped,
            failure,
            task: std::sync::Mutex::new(None),
        }
    }

    fn submission() -> (PreparedGeneration, RequestContext) {
        let generation = PreparedGeneration {
            prompt_tokens: vec![1],
            max_cached_prefix_tokens: 0,
            max_output_tokens: 1,
            sampling: crate::request::SamplingConfig::default(),
        };
        let input = crate::request::GenerateInput::new(
            Prompt::Text("test".into()),
            1,
            SamplingConfig::default(),
        )
        .unwrap();
        let context = crate::request::ServiceRequest::new("test", input)
            .unwrap()
            .with_metadata(RequestMetadata::default())
            .into_parts()
            .1
            .into_context();
        (generation, context)
    }

    #[tokio::test]
    async fn a_full_mailbox_backpressures_generation_submission_until_capacity_opens() {
        let (commands, mut receiver) = mpsc::channel(1);
        assert!(commands.try_send(WorkerMessage::Shutdown).is_ok());
        let handle = decoder_group_handle(commands);
        let cancel = CancellationToken::new();
        let (generation, context) = submission();
        let submit = tokio::spawn(async move {
            handle
                .submit_generation(generation, context, 0, cancel)
                .await
        });
        tokio::task::yield_now().await;
        assert!(!submit.is_finished());

        assert!(matches!(
            receiver.recv().await,
            Some(WorkerMessage::Shutdown)
        ));
        let Some(WorkerMessage::Submit(command)) = receiver.recv().await else {
            panic!("submission should enter after one mailbox slot opens");
        };
        command.accepted.send(Ok(())).unwrap();
        assert!(submit.await.unwrap().is_ok());
    }

    #[tokio::test]
    async fn a_cancelled_submission_does_not_wait_for_a_full_mailbox() {
        let (commands, _receiver) = mpsc::channel(1);
        assert!(commands.try_send(WorkerMessage::Shutdown).is_ok());
        let handle = decoder_group_handle(commands);
        let cancel = CancellationToken::new();
        let submit_cancel = cancel.clone();
        let (generation, context) = submission();
        let submit = tokio::spawn(async move {
            handle
                .submit_generation(generation, context, 0, submit_cancel)
                .await
        });
        tokio::task::yield_now().await;
        cancel.cancel();
        assert!(matches!(submit.await.unwrap(), Err(ServeError::Cancelled)));
    }
}
