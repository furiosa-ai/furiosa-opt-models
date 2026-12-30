//! The group worker runs accepted requests and retains per-group execution state.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc as std_mpsc,
    },
    time::Instant,
};

use crate::topology::ModelTopology;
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
    lifecycle::worker_runtime,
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

struct WorkerState {
    sequences: BTreeMap<SequenceId, RuntimeSequence>,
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
        let (events, receiver) = mpsc::channel(16);
        let (accepted, acceptance) = tokio::sync::oneshot::channel();
        let command = Command {
            generation,
            context,
            choice_index,
            cancel,
            enqueued_at: Instant::now(),
            accepted,
            events,
        };
        self.commands
            .try_send(WorkerMessage::Submit(command))
            .map_err(|error| match error {
                mpsc::error::TrySendError::Full(_) => {
                    ServeError::Capacity("model-group command queue is full".into())
                }
                mpsc::error::TrySendError::Closed(_) => {
                    ServeError::ModelUnavailable("model-group command queue is closed".into())
                }
            })?;
        match acceptance.await {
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
        all: bool,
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
        let (reply, receiver) = tokio::sync::oneshot::channel();
        self.commands
            .try_send(WorkerMessage::Score {
                inputs,
                all,
                adapter,
                tenant,
                cancel,
                deadline,
                reply,
            })
            .map_err(|_| {
                ServeError::Capacity(format!(
                    "model DP group {} command queue is full or closed",
                    self.id.get()
                ))
            })?;
        receiver.await.map_err(|_| {
            ServeError::ModelUnavailable(format!(
                "model DP group {} stopped during scoring",
                self.id.get()
            ))
        })?
    }
}

pub(super) fn run_group_thread(
    model: ModelConfig,
    snapshot: CheckpointSnapshot,
    topology: ModelTopology,
    placement: ModelGroupPlacement,
    scheduler_config: SchedulerConfig,
    processor: Arc<Processor>,
    commands: mpsc::Receiver<WorkerMessage>,
    ready: std_mpsc::SyncSender<Result<WorkerInfo, String>>,
    healthy: Arc<AtomicBool>,
    stopped: tokio::sync::watch::Sender<bool>,
    worker_failure: tokio::sync::watch::Sender<Option<String>>,
    devices: crate::devices::Devices,
) {
    let chips_for_log = placement.chips().to_vec();
    let runtime = match worker_runtime() {
        Ok(runtime) => runtime,
        Err(error) => {
            let _ = ready.send(Err(format!("create worker runtime: {error}")));
            return;
        }
    };
    let worker = runtime.block_on(async {
        initialize_worker(
            &model,
            &snapshot,
            topology,
            placement,
            &scheduler_config,
            processor,
            devices,
        )
        .await
    });
    let (mut state, info) = match worker {
        Ok(worker) => worker,
        Err(error) => {
            let _ = ready.send(Err(error.to_string()));
            return;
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
        if let Err(error) = runtime.block_on(control::operate(&mut state, operation)) {
            let _ = ready.send(Err(error.to_string()));
            return;
        }
    }
    if ready.send(Ok(info)).is_err() {
        return;
    }
    healthy.store(true, Ordering::Release);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        runtime.block_on(run_worker(&mut state, commands, &healthy))
    }));
    if let Err(payload) = result {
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
        worker_failure.send_replace(Some(failure));
    }
    drop(state);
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
) -> Result<(WorkerState, WorkerInfo), ServeError> {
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
        let target = crate::execution::model::decoder::DecoderLoadPlan::resolve(
            snapshot,
            model.decoder_options(topology.tensor_parallel()),
            model.decoder_output.execution_output(),
        )?;
        let target_bytes = crate::execution::model::decoder::DecoderInstance::required_cache_bytes(
            target.spec(),
            topology.tensor_parallel(),
            1,
        )?;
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
    let load_plan =
        DecoderGroupLoadPlan::resolve(snapshot, topology, placement, cache_budget, model)?;
    task_for_output(load_plan.output(), model.task_profile.as_ref())?;
    let mut group = load_plan.load(&devices)?;
    if let Some(draft) = draft_plan {
        group.attach_draft(draft, cache_budget, &devices, model.enable_sleep_mode)?;
    }
    let profile = group.profile().decoder();
    let output = profile.output();
    if profile.row_limit() == 0 || profile.context_window() == 0 {
        return Err(ServeError::Unsupported(
            "engine decoder exposes zero row or context limit".into(),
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
    ))
}

async fn run_worker(
    state: &mut WorkerState,
    mut commands: mpsc::Receiver<WorkerMessage>,
    healthy: &AtomicBool,
) {
    let mut commands_closed = false;
    loop {
        match commands.try_recv() {
            Ok(WorkerMessage::Shutdown) => {
                healthy.store(false, Ordering::Release);
                commands.close();
                commands_closed = true;
            }
            Ok(message) => {
                if handle_message(state, message, healthy).await {
                    return;
                }
            }
            Err(mpsc::error::TryRecvError::Empty) => {}
            Err(mpsc::error::TryRecvError::Disconnected) => commands_closed = true,
        }
        cancel_finished(state);
        if commands_closed
            && commands.is_empty()
            && state.scheduler.active_len() == 0
            && state.scheduler.queued_len() == 0
        {
            return;
        }
        let readiness = state
            .sequences
            .iter()
            .map(|(id, sequence)| {
                if state.pressure_sequence.is_some_and(|chosen| chosen != *id) {
                    return Ok(SequenceReadiness::Idle { sequence_id: *id });
                }
                let prompt_start = sequence
                    .lease
                    .as_ref()
                    .map_or(sequence.prompt_tokens.len(), |lease| {
                        lease.committed_tokens()
                    });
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
                        sequence_id: *id,
                        prompt_start,
                        prompt_rows_remaining,
                    }),
                    (None, true) => Ok(SequenceReadiness::Decode { sequence_id: *id }),
                    (None, false) => Ok(SequenceReadiness::Idle { sequence_id: *id }),
                }
            })
            .collect::<Result<Vec<_>, _>>();
        let readiness = match readiness {
            Ok(readiness) => readiness,
            Err(error) => {
                fail_worker(state, healthy, error.to_string());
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
                match commands.recv().await {
                    Some(WorkerMessage::Shutdown) => {
                        healthy.store(false, Ordering::Release);
                        commands.close();
                        commands_closed = true;
                    }
                    Some(message) => {
                        if handle_message(state, message, healthy).await {
                            return;
                        }
                    }
                    None => commands_closed = true,
                }
                continue;
            }
            Err(error) => {
                fail_worker(state, healthy, error.to_string());
                return;
            }
        };
        if let Err(error) = execute_step(state, plan).await {
            fail_worker(state, healthy, error.to_string());
            return;
        }
    }
}

async fn handle_message(
    state: &mut WorkerState,
    message: WorkerMessage,
    healthy: &AtomicBool,
) -> bool {
    match message {
        WorkerMessage::Control { command, reply } => {
            let result = control::handle(state, command).await;
            healthy.store(state.group.is_ready(), Ordering::Release);
            let _ = reply.send(result);
            false
        }
        WorkerMessage::Shutdown => unreachable!("shutdown is handled by the worker loop"),
        WorkerMessage::Submit(command) => {
            if state.paused {
                let _ = command.accepted.send(Err(ServeError::ModelUnavailable(
                    "model admission is paused".into(),
                )));
                return false;
            }
            admit(state, command).await;
            false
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
            false
        }
        WorkerMessage::Score {
            inputs,
            all,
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
                return false;
            }
            let result =
                execute_scores(state, inputs, all, adapter, tenant, cancel, deadline).await;
            let failure = match &result {
                Err(ServeError::Device(message)) => Some(message.clone()),
                _ => None,
            };
            let _ = reply.send(result);
            if let Some(message) = failure {
                fail_worker(state, healthy, message);
                true
            } else {
                false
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
