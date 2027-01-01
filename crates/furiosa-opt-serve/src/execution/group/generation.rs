//! Admit, schedule, execute, and finish generation sequences.

use std::{
    collections::{BTreeMap, VecDeque},
    sync::Arc,
    time::Instant,
};

use furiosa_opt_models::decoder::Keep;
use tokio::sync::mpsc;

use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
use crate::{
    error::ServeError,
    execution::model::{
        CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderRows,
        DecoderStepError,
    },
    lifecycle::check_lifecycle,
    request::{FinishReason, GenerationEvent},
    scheduling::SequenceId,
    scheduling::{ScheduledWork, Scheduler, StepPlan, WorkKind},
};

use super::{Command, PendingDelta, PreparedGeneration, RuntimeSequence, WorkerState};

pub(super) async fn admit(state: &mut WorkerState, command: Command) {
    metrics::histogram!("opt_serve_group_mailbox_wait_seconds")
        .record(command.enqueued_at.elapsed().as_secs_f64());
    if let Err(error) = check_lifecycle(&command.cancel, command.context.deadline()) {
        let _ = command.accepted.send(Err(error.into()));
        return;
    }
    let Command {
        generation,
        context,
        choice_index,
        cancel,
        enqueued_at,
        accepted,
        events,
    } = command;
    let PreparedGeneration {
        prompt_tokens: token_ids,
        max_cached_prefix_tokens,
        max_output_tokens,
        sampling,
    } = generation;
    let ids = token_ids
        .iter()
        .map(|&token| i64::from(token))
        .collect::<Vec<_>>();
    if let Err(error) = furiosa_opt_models::decoder::validate_token_ids(
        &ids,
        state.group.profile().decoder().vocabulary(),
    ) {
        let _ = accepted.send(Err(error.into()));
        return;
    }
    let request_id = context.id().clone();
    let max_context = token_ids
        .len()
        .checked_add(max_output_tokens)
        .ok_or_else(|| ServeError::InvalidRequest("requested context length overflows".into()));
    let max_context = match max_context {
        Ok(max_context) => max_context,
        Err(error) => {
            let _ = accepted.send(Err(error));
            return;
        }
    };
    if max_context > state.group.profile().decoder().context_window() {
        let _ = accepted.send(Err(ServeError::InvalidRequest(
            "prompt plus output exceeds the native decoder context window".into(),
        )));
        return;
    }
    let adapter_name = context.adapter().map(str::to_owned);
    let adapter = match adapter_name
        .as_deref()
        .map(|name| state.group.adapter(name))
        .transpose()
    {
        Ok(adapter) => adapter,
        Err(error) => {
            let _ = accepted.send(Err(error));
            return;
        }
    };
    let namespace = crate::execution::request_namespace(
        &state.cache_namespace_prefix,
        context.tenant().unwrap_or("default"),
        context.adapter(),
    );
    let prompt_tokens: Arc<[u32]> = token_ids.into();
    let lease = match state
        .group
        .reserve_restored(
            namespace.clone(),
            prompt_tokens.to_vec(),
            max_cached_prefix_tokens,
        )
        .await
    {
        Ok(lease) => lease,
        Err(error) => {
            let _ = accepted.send(Err(error.into()));
            return;
        }
    };
    let cached_prompt_tokens = lease.cached_prefix_tokens();
    let stop_matcher = match GenerationStopMatcher::new_with_stop_string_output(
        StopConditions {
            stop_strings: sampling.stop.clone(),
            stop_token_ids: sampling.sampler.stop_token_ids.clone(),
            min_tokens: sampling.sampler.min_tokens,
        },
        sampling.include_stop_str_in_output,
    ) {
        Ok(matcher) => matcher,
        Err(error) => {
            drop(lease);
            let _ = accepted.send(Err(error.into()));
            return;
        }
    };
    let id = match state.scheduler.enqueue(prompt_tokens.len()) {
        Ok(id) => id,
        Err(error) => {
            drop(lease);
            let _ = accepted.send(Err(error));
            return;
        }
    };
    let sequence = RuntimeSequence {
        choice_index,
        initial_prompt_tokens: prompt_tokens.clone(),
        prompt_tokens,
        lease: Some(lease),
        started_at: enqueued_at,
        last_token_at: None,
        generated_tokens: Vec::new(),
        decoder: Default::default(),
        pending_deltas: VecDeque::new(),
        pending_token: None,
        adapter,
        adapter_name,
        namespace,
        max_output_tokens,
        skip_special_tokens: sampling.skip_special_tokens,
        stop_matcher,
        cached_prompt_tokens,
        deadline: context.deadline(),
        cancel,
        events,
    };
    let _ = sequence
        .events
        .try_send(Ok(GenerationEvent::Started { id: request_id }));
    let sequence_cancel = sequence.cancel.clone();
    state.sequences.insert(id, sequence);
    state.cancelled_sequences.track(id, sequence_cancel);
    let _ = accepted.send(Ok(()));
}

pub(super) enum CancelledSequenceIds {
    One(SequenceId),
    Many(Vec<SequenceId>),
}

pub(super) fn cancel_finished(state: &mut WorkerState) {
    let Some(first) = next_live_cancelled(state) else {
        return;
    };
    let Some(second) = next_live_cancelled(state) else {
        finish_cancelled_sequences(state, CancelledSequenceIds::One(first));
        return;
    };
    let mut cancelled = vec![first, second];
    while let Some(id) = next_live_cancelled(state) {
        cancelled.push(id);
    }
    finish_cancelled_sequences(state, CancelledSequenceIds::Many(cancelled));
}

fn next_live_cancelled(state: &mut WorkerState) -> Option<SequenceId> {
    while let Some(id) = state.cancelled_sequences.try_next() {
        if state.sequences.contains_key(&id) {
            return Some(id);
        }
    }
    None
}

pub(super) fn finish_cancelled_sequences(state: &mut WorkerState, ids: CancelledSequenceIds) {
    finish_cancelled_requests(
        &mut state.scheduler,
        &mut state.sequences,
        &mut state.pressure_sequence,
        &mut state.speculation,
        ids,
    );
}

fn finish_cancelled_requests(
    scheduler: &mut Scheduler,
    sequences: &mut BTreeMap<SequenceId, RuntimeSequence>,
    pressure_sequence: &mut Option<SequenceId>,
    speculation: &mut super::super::speculative::Speculation,
    ids: CancelledSequenceIds,
) {
    match ids {
        CancelledSequenceIds::One(id) => {
            if sequences.contains_key(&id) {
                scheduler.finish(id);
                finish_sequence_fields(
                    sequences,
                    pressure_sequence,
                    speculation,
                    id,
                    Some(Err(ServeError::Cancelled)),
                );
            }
        }
        CancelledSequenceIds::Many(ids) => {
            if ids.is_empty() {
                return;
            }
            scheduler.finish_many(ids.iter().copied());
            for id in ids {
                finish_sequence_fields(
                    sequences,
                    pressure_sequence,
                    speculation,
                    id,
                    Some(Err(ServeError::Cancelled)),
                );
            }
        }
    }
}

pub(super) async fn execute_step(
    state: &mut WorkerState,
    plan: StepPlan,
) -> Result<(), ServeError> {
    let work = plan.work().to_vec();
    let mut calls = Vec::with_capacity(work.len());
    let mut executed_work = Vec::new();
    let mut lookahead = Vec::new();
    let used_rows: usize = work
        .iter()
        .map(|item| match item.kind() {
            WorkKind::Prefill { token_count } => token_count,
            WorkKind::Decode => 1,
        })
        .sum();
    let mut spare_rows = state.step_budget.saturating_sub(used_rows);
    let mut prompt_slots = state.group.profile().decoder().prompt_slots().unwrap_or(usize::MAX)
        .saturating_sub(work.iter().filter(|item| matches!(item.kind(), WorkKind::Prefill { token_count } if token_count > 1)).count());
    for item in &work {
        let sequence_id = item.sequence();
        let Some(sequence) = state.sequences.get(&sequence_id) else {
            state.scheduler.abort_step(plan)?;
            return Err(ServeError::Internal(format!(
                "missing sequence {}",
                sequence_id.get()
            )));
        };
        if let Err(error) = check_lifecycle(&sequence.cancel, sequence.deadline) {
            restore_decoder_calls(state, calls)?;
            state.scheduler.abort_step(plan)?;
            finish_sequence(state, sequence_id, Some(Err(error.into())));
            return Ok(());
        }
        let input_start = sequence
            .lease
            .as_ref()
            .ok_or_else(|| ServeError::Internal("live sequence has no cache lease".into()))?
            .committed_tokens();
        let (mut tokens, mut keep) = match item.kind() {
            WorkKind::Prefill { token_count } => {
                let end = input_start
                    .checked_add(token_count)
                    .filter(|end| *end <= sequence.prompt_tokens.len())
                    .ok_or_else(|| ServeError::Internal("prefill range is out of bounds".into()))?;
                let keep = if end == sequence.prompt_tokens.len() {
                    Keep::Last
                } else {
                    Keep::None
                };
                (sequence.prompt_tokens[input_start..end].to_vec(), keep)
            }
            WorkKind::Decode => {
                let token = sequence.pending_token.ok_or_else(|| {
                    ServeError::Internal("decode sequence has no pending token".into())
                })?;
                (vec![token], Keep::Last)
            }
        };
        let mut verifying = false;
        if matches!(item.kind(), WorkKind::Decode)
            && spare_rows > 0
            && prompt_slots > 0
            && state.speculation.width() > 0
        {
            let count = spare_rows
                .min(state.speculation.width())
                .min(
                    sequence
                        .max_output_tokens
                        .saturating_sub(sequence.generated_tokens.len())
                        .saturating_sub(1),
                )
                .min(
                    state
                        .group
                        .profile()
                        .decoder()
                        .context_window()
                        .saturating_sub(input_start + 1),
                );
            let proposed = if state.speculation.is_model() {
                match state
                    .group
                    .propose_draft(
                        &sequence.namespace,
                        &sequence.initial_prompt_tokens,
                        &sequence.generated_tokens,
                        count,
                        &sequence.cancel,
                        sequence.deadline,
                    )
                    .await
                {
                    Ok(proposed) => proposed,
                    Err(crate::execution::model::DraftProposalError::Rejected(
                        error @ (ServeError::Cancelled | ServeError::Timeout),
                    )) => {
                        restore_decoder_calls(state, calls)?;
                        state.scheduler.abort_step(plan)?;
                        finish_sequence(state, sequence_id, Some(Err(error)));
                        return Ok(());
                    }
                    Err(crate::execution::model::DraftProposalError::Rejected(_)) => Vec::new(),
                    Err(crate::execution::model::DraftProposalError::Failed(error)) => {
                        state.scheduler.abort_step(plan)?;
                        return Err(error);
                    }
                }
            } else {
                state.speculation.propose_parts(
                    &sequence.initial_prompt_tokens,
                    &sequence.generated_tokens,
                    count,
                )
            };
            if !proposed.is_empty() {
                spare_rows -= proposed.len();
                prompt_slots -= 1;
                tokens.extend(proposed);
                keep = Keep::All;
                verifying = true;
            }
        }
        let append_end = input_start + tokens.len();
        let cancel = sequence.cancel.clone();
        let deadline = sequence.deadline;
        if lookahead.is_empty() && matches!(item.kind(), WorkKind::Prefill { .. }) {
            let sequence = &state.sequences[&sequence_id];
            let rows = if state.group.profile().decoder().prompt_slots() == Some(0) {
                1
            } else {
                state.step_budget
            };
            let end = append_end
                .saturating_add(rows)
                .min(sequence.prompt_tokens.len());
            if end > append_end {
                lookahead.push(crate::execution::model::decoder::PrefillLookahead {
                    lease_id: sequence.lease.as_ref().expect("owned lease").id(),
                    start: append_end,
                    tokens: sequence.prompt_tokens[append_end..end].to_vec(),
                    keep: if end == sequence.prompt_tokens.len() {
                        Keep::Last
                    } else {
                        Keep::None
                    },
                });
            }
        }
        let lease = state
            .sequences
            .get_mut(&sequence_id)
            .and_then(|sequence| sequence.lease.take())
            .ok_or_else(|| ServeError::Internal("live sequence has no cache lease".into()))?;
        let mut call = DecoderCall::new(Some(sequence_id), lease, input_start, tokens, keep)
            .with_adapter(state.sequences[&sequence_id].adapter.clone())
            .with_lifecycle(cancel.clone(), deadline);
        if verifying {
            call = call.verifying();
        }
        calls.push(call);
        executed_work.push(*item);
    }
    if calls.is_empty() {
        state.scheduler.abort_step(plan)?;
        for item in &work {
            let sequence_id = item.sequence();
            let lifecycle_error = state
                .sequences
                .get(&sequence_id)
                .and_then(|sequence| check_lifecycle(&sequence.cancel, sequence.deadline).err());
            if let Some(error) = lifecycle_error {
                finish_sequence(state, sequence_id, Some(Err(error.into())));
            }
        }
        return Ok(());
    }
    let batch = match DecoderBatch::try_new(calls) {
        Ok(batch) => batch,
        Err(error) => {
            let message = error.cause().to_string();
            restore_decoder_calls(state, error.into_calls())?;
            state.scheduler.abort_step(plan)?;
            return Err(ServeError::Internal(format!(
                "opt-models rejected scheduled decoder batch: {message}"
            )));
        }
    };
    let step_started = Instant::now();
    let result = match state.group.run_step(batch, lookahead).await {
        Ok(result) => result,
        Err(DecoderStepError::Rejected { batch, cause }) => {
            restore_decoder_calls(state, batch.into_calls())?;
            state.scheduler.abort_step(plan)?;
            let cause: ServeError = cause.into();
            if matches!(&cause, ServeError::Cancelled | ServeError::Timeout) {
                for item in &executed_work {
                    let id = item.sequence();
                    let lifecycle_error = state.sequences.get(&id).and_then(|sequence| {
                        check_lifecycle(&sequence.cancel, sequence.deadline).err()
                    });
                    if let Some(error) = lifecycle_error {
                        finish_sequence(state, id, Some(Err(error.into())));
                    }
                }
                return Ok(());
            }
            if matches!(cause, ServeError::Capacity(_))
                && state.pressure_sequence.is_none()
                && state.sequences.len() > 1
            {
                let chosen = executed_work[0].sequence();
                for (&id, sequence) in &mut state.sequences {
                    if id == chosen {
                        continue;
                    }
                    let Some(old) = sequence.lease.take() else {
                        continue;
                    };
                    drop(old);
                    let mut known = sequence.initial_prompt_tokens.to_vec();
                    known.extend_from_slice(&sequence.generated_tokens);
                    sequence.prompt_tokens = known.into();
                    sequence.pending_token = None;
                    let namespace = sequence.namespace.clone();
                    sequence.lease = Some(state.group.reserve_sequence_with_prefix_limit(
                        namespace,
                        sequence.prompt_tokens.to_vec(),
                        0,
                    )?);
                }
                state.pressure_sequence = Some(chosen);
                metrics::counter!("opt_serve_cache_preemptions_total").increment(1);
                return Ok(());
            }
            enum Refusal {
                Capacity(String),
                InvalidRequest(String),
            }
            let refusal = match cause {
                ServeError::Capacity(message) => Refusal::Capacity(message),
                ServeError::InvalidRequest(message) => Refusal::InvalidRequest(message),
                error => return Err(error),
            };
            for item in &executed_work {
                let error = match &refusal {
                    Refusal::Capacity(message) => ServeError::Capacity(message.clone()),
                    Refusal::InvalidRequest(message) => ServeError::InvalidRequest(message.clone()),
                };
                finish_sequence(state, item.sequence(), Some(Err(error)));
            }
            return Ok(());
        }
        Err(DecoderStepError::FailedAfterAccept(cause)) => {
            state.scheduler.abort_step(plan)?;
            return Err(cause.into());
        }
        Err(DecoderStepError::CacheInvalidated(cause)) => {
            state.scheduler.abort_step(plan)?;
            return Err(cause.into());
        }
    };
    metrics::histogram!("opt_serve_scheduler_step_duration_seconds")
        .record(step_started.elapsed().as_secs_f64());
    let (rows, completed_sequences) = result.into_parts();
    if completed_sequences.len() != executed_work.len()
        || rows.rows_per_call().len() != executed_work.len()
    {
        restore_completed_sequences(state, completed_sequences)?;
        state.scheduler.abort_step(plan)?;
        return Err(ServeError::Device(
            "decoder result does not match scheduled call count".into(),
        ));
    }
    restore_completed_sequences(state, completed_sequences)?;
    let admitted_queue_waits = plan.admitted_queue_waits().to_vec();
    state.scheduler.commit_step(plan)?;
    for wait in admitted_queue_waits {
        metrics::histogram!("opt_serve_scheduler_queue_wait_seconds").record(wait.as_secs_f64());
    }
    let (prefill_tokens, decode_tokens) =
        executed_work
            .iter()
            .fold((0u64, 0u64), |(prefill, decode), item| match item.kind() {
                WorkKind::Prefill { token_count } => (prefill + token_count as u64, decode),
                WorkKind::Decode => (prefill, decode + 1),
            });
    metrics::histogram!("opt_serve_scheduler_step_work_calls").record(executed_work.len() as f64);
    metrics::histogram!("opt_serve_scheduler_step_token_rows")
        .record((prefill_tokens + decode_tokens) as f64);
    metrics::counter!("opt_serve_scheduler_step_tokens_total", "phase" => "prefill")
        .increment(prefill_tokens);
    metrics::counter!("opt_serve_scheduler_step_tokens_total", "phase" => "decode")
        .increment(decode_tokens);

    publish_step_outputs(state, &executed_work, &rows)
}

/// Validate and publish the completed rows only after cache ownership and scheduler commit settle.
fn publish_step_outputs(
    state: &mut WorkerState,
    executed_work: &[ScheduledWork],
    rows: &DecoderRows,
) -> Result<(), ServeError> {
    let mut output_at = 0usize;
    for (call_index, item) in executed_work.iter().enumerate() {
        let sequence_id = item.sequence();
        let kind = item.kind();
        let sequence = state.sequences.get(&sequence_id).ok_or_else(|| {
            ServeError::Internal(format!("missing sequence {}", sequence_id.get()))
        })?;
        let prefill_finishes = match kind {
            WorkKind::Prefill { .. } => sequence
                .lease
                .as_ref()
                .is_some_and(|lease| lease.committed_tokens() == sequence.prompt_tokens.len()),
            WorkKind::Decode => true,
        };
        let retained_rows = rows.rows_per_call()[call_index];
        let expected_rows = match kind {
            WorkKind::Prefill { .. } => {
                if prefill_finishes {
                    1
                } else {
                    0
                }
            }
            WorkKind::Decode => retained_rows.max(1),
        };
        if retained_rows != expected_rows {
            return Err(ServeError::Device(format!(
                "generation decoder retained {retained_rows} rows, expected {expected_rows}"
            )));
        }
        let tokens = match rows.output() {
            DecoderOutput::Tokens => rows
                .tokens()
                .ok_or_else(|| ServeError::Device("decoder token rows are missing".into()))?,
            mode => {
                return Err(ServeError::Unsupported(format!(
                    "generation received unsupported decoder output {mode:?}"
                )));
            }
        };
        let output_tokens = tokens
            .get(output_at..output_at + retained_rows)
            .ok_or_else(|| ServeError::Device("decoder token rows are missing".into()))?
            .iter()
            .map(|&token| checked_output_token(token))
            .collect::<Result<Vec<_>, _>>()?;
        output_at += retained_rows;
        if prefill_finishes != !output_tokens.is_empty() {
            return Err(ServeError::Device(
                "decoder output selection disagrees with prompt completion".into(),
            ));
        }
        for token in output_tokens {
            let Some(sequence) = state.sequences.get(&sequence_id) else {
                break;
            };
            if let Err(error) = check_lifecycle(&sequence.cancel, sequence.deadline) {
                finish_sequence(state, sequence_id, Some(Err(error.into())));
                break;
            }
            emit_token(state, sequence_id, token)?;
        }
    }
    Ok(())
}

fn restore_decoder_calls(
    state: &mut WorkerState,
    calls: Vec<DecoderCall>,
) -> Result<(), ServeError> {
    for call in calls {
        let parts = call.into_parts();
        let DecoderCallParts {
            sequence_id, lease, ..
        } = parts;
        let sequence_id = sequence_id.ok_or_else(|| {
            ServeError::Internal("generation decoder call has no sequence identity".into())
        })?;
        let sequence = state.sequences.get_mut(&sequence_id).ok_or_else(|| {
            ServeError::Internal(format!("missing sequence {}", sequence_id.get()))
        })?;
        if sequence.lease.is_some() {
            return Err(ServeError::Internal(format!(
                "sequence {} already owns a cache lease",
                sequence_id.get()
            )));
        }
        sequence.lease = Some(lease);
    }
    Ok(())
}

fn restore_completed_sequences(
    state: &mut WorkerState,
    sequences: Vec<CompletedSequence>,
) -> Result<(), ServeError> {
    for completed in sequences {
        let (sequence_id, lease) = completed.into_parts();
        let sequence_id = sequence_id.ok_or_else(|| {
            ServeError::Internal("generation result has no sequence identity".into())
        })?;
        let sequence = state.sequences.get_mut(&sequence_id).ok_or_else(|| {
            ServeError::Internal(format!("missing sequence {}", sequence_id.get()))
        })?;
        if sequence.lease.is_some() {
            return Err(ServeError::Internal(format!(
                "sequence {} already owns a cache lease",
                sequence_id.get()
            )));
        }
        sequence.lease = Some(lease);
    }
    Ok(())
}

fn emit_token(state: &mut WorkerState, id: SequenceId, token: u32) -> Result<(), ServeError> {
    let processor = state.processor.clone();
    let (event_sender, events, finish) = {
        let sequence = state
            .sequences
            .get_mut(&id)
            .ok_or_else(|| ServeError::Internal(format!("missing sequence {}", id.get())))?;
        let stopped_by_token = sequence.stop_matcher.stops_on(token);
        let mut decoded_delta = if stopped_by_token {
            sequence.decoder.finish(
                &processor,
                &sequence.generated_tokens,
                sequence.skip_special_tokens,
            )?
        } else {
            let mut delta =
                sequence
                    .decoder
                    .push(&processor, token, sequence.skip_special_tokens)?;
            sequence.generated_tokens.push(token);
            if sequence.generated_tokens.len() >= sequence.max_output_tokens {
                delta.push_str(&sequence.decoder.finish(
                    &processor,
                    &sequence.generated_tokens,
                    sequence.skip_special_tokens,
                )?);
            }
            delta
        };
        let decision = if stopped_by_token {
            let mut tail = sequence.stop_matcher.observe_text(&decoded_delta);
            let stopped = sequence.stop_matcher.observe(token, "");
            tail.released_text.push_str(&stopped.released_text);
            tail.stop_reason = stopped.stop_reason;
            tail.pending_text_bytes = stopped.pending_text_bytes;
            tail
        } else {
            sequence.stop_matcher.observe(token, &decoded_delta)
        };
        if !stopped_by_token {
            let token_at = Instant::now();
            if let Some(previous) = sequence.last_token_at.replace(token_at) {
                metrics::histogram!("opt_serve_generation_time_per_output_token_seconds")
                    .record(token_at.duration_since(previous).as_secs_f64());
            } else {
                metrics::histogram!("opt_serve_generation_time_to_first_token_seconds")
                    .record(token_at.duration_since(sequence.started_at).as_secs_f64());
            }
        }
        if !stopped_by_token || !decoded_delta.is_empty() {
            sequence.pending_deltas.push_back(PendingDelta {
                choice_index: sequence.choice_index,
                token_id: (!stopped_by_token).then_some(token),
                text: std::mem::take(&mut decoded_delta),
            });
        }
        if decision.stop_reason == Some(StopReason::StopString) {
            sequence.decoder.finish(
                &processor,
                &sequence.generated_tokens,
                sequence.skip_special_tokens,
            )?;
        }

        let mut released_text = decision.released_text;
        let mut finish = decision.stop_reason.map(|_| FinishReason::Stop);
        if finish.is_none() && sequence.generated_tokens.len() >= sequence.max_output_tokens {
            released_text.push_str(&sequence.stop_matcher.finish());
            finish = Some(FinishReason::Length);
        }
        sequence.pending_token = finish.is_none().then_some(token);

        let terminal = finish.is_some();
        let events = release_pending_deltas(
            &mut sequence.pending_deltas,
            released_text.len(),
            if terminal {
                0
            } else {
                decision.pending_text_bytes
            },
            terminal,
        );
        let pending_text_bytes = sequence
            .pending_deltas
            .iter()
            .map(|delta| delta.text.len())
            .sum::<usize>();
        debug_assert_eq!(
            pending_text_bytes,
            if terminal {
                0
            } else {
                decision.pending_text_bytes
            }
        );
        (sequence.events.clone(), events, finish)
    };
    for event in events {
        if let Err(error) = send_delta(&event_sender, event) {
            finish_sequence(state, id, Some(Err(error)));
            return Ok(());
        }
    }
    if let Some(reason) = finish {
        finish_sequence(state, id, Some(Ok(reason)));
    }
    Ok(())
}

fn send_delta(
    sender: &mpsc::Sender<Result<GenerationEvent, ServeError>>,
    event: GenerationEvent,
) -> Result<(), ServeError> {
    // Keep both terminal events deliverable without blocking the NPU worker on the client.
    if sender.capacity() <= 2 {
        return Err(ServeError::Capacity(
            "generation client is too slow to consume events".into(),
        ));
    }
    sender.try_send(Ok(event)).map_err(|error| match error {
        mpsc::error::TrySendError::Closed(_) => ServeError::Cancelled,
        mpsc::error::TrySendError::Full(_) => {
            ServeError::Capacity("generation client is too slow to consume events".into())
        }
    })
}

fn release_pending_deltas(
    pending: &mut VecDeque<PendingDelta>,
    mut safe_text_bytes: usize,
    pending_text_bytes: usize,
    terminal: bool,
) -> Vec<GenerationEvent> {
    let mut events = Vec::new();
    loop {
        let Some(front) = pending.front_mut() else {
            break;
        };
        if front.text.is_empty() {
            if safe_text_bytes == 0 && pending_text_bytes != 0 && !terminal {
                break;
            }
            let delta = pending.pop_front().expect("front exists");
            events.push(generation_delta(delta));
            continue;
        }
        if safe_text_bytes == 0 {
            if !terminal {
                break;
            }
            let delta = pending.pop_front().expect("front exists");
            events.push(generation_delta(delta));
            continue;
        }
        let visible_bytes = safe_text_bytes.min(front.text.len());
        debug_assert!(front.text.is_char_boundary(visible_bytes));
        let delta = if visible_bytes == front.text.len() {
            let delta = pending.pop_front().expect("front exists");
            safe_text_bytes -= visible_bytes;
            delta
        } else {
            let front = pending.front_mut().expect("front exists");
            let hidden_text = front.text.split_off(visible_bytes);
            let visible_text = std::mem::replace(&mut front.text, hidden_text);
            let delta = PendingDelta {
                choice_index: front.choice_index,
                token_id: front.token_id.take(),
                text: visible_text,
            };
            safe_text_bytes = 0;
            delta
        };
        events.push(generation_delta(delta));
    }

    if terminal {
        while let Some(delta) = pending.pop_front() {
            events.push(generation_delta(delta));
        }
    }
    events
}

fn generation_delta(delta: PendingDelta) -> GenerationEvent {
    GenerationEvent::Delta {
        choice: delta.choice_index,
        token_ids: delta.token_id.into_iter().collect(),
        text: delta.text,
    }
}

fn checked_output_token(token: i32) -> Result<u32, ServeError> {
    u32::try_from(token).map_err(|_| {
        ServeError::Device(format!("native decoder returned invalid token ID {token}"))
    })
}

fn finish_sequence(
    state: &mut WorkerState,
    id: SequenceId,
    terminal: Option<Result<FinishReason, ServeError>>,
) {
    state.scheduler.finish(id);
    finish_sequence_fields(
        &mut state.sequences,
        &mut state.pressure_sequence,
        &mut state.speculation,
        id,
        terminal,
    );
}

pub(super) fn finish_sequence_fields(
    sequences: &mut BTreeMap<SequenceId, RuntimeSequence>,
    pressure_sequence: &mut Option<SequenceId>,
    speculation: &mut super::super::speculative::Speculation,
    id: SequenceId,
    terminal: Option<Result<FinishReason, ServeError>>,
) {
    let Some(sequence) = sequences.remove(&id) else {
        return;
    };
    sequence.cancel.cancel();
    metrics::histogram!("opt_serve_generation_worker_lifetime_seconds")
        .record(sequence.started_at.elapsed().as_secs_f64());
    if *pressure_sequence == Some(id) {
        *pressure_sequence = None;
    }
    if terminal.as_ref().is_some_and(Result::is_ok) && speculation.remembers_history() {
        let mut history = sequence.initial_prompt_tokens.to_vec();
        history.extend_from_slice(&sequence.generated_tokens);
        speculation.remember(history);
    }
    let outcome = match terminal.as_ref() {
        Some(Ok(FinishReason::Stop)) => Some("stop"),
        Some(Ok(FinishReason::Length)) => Some("length"),
        Some(Ok(FinishReason::ToolCalls)) => Some("tool_calls"),
        Some(Err(ServeError::Cancelled)) => Some("cancelled"),
        Some(Err(ServeError::Timeout)) => Some("timeout"),
        Some(Err(ServeError::Capacity(_))) => Some("capacity"),
        Some(Err(ServeError::ModelUnavailable(_))) => Some("unavailable"),
        Some(Err(_)) => Some("failed"),
        None => None,
    };
    if let Some(outcome) = outcome {
        metrics::counter!("opt_serve_generation_outcomes_total", "outcome" => outcome).increment(1);
    }
    match terminal {
        Some(Ok(reason)) => {
            let _ = sequence.events.try_send(Ok(GenerationEvent::Finished {
                choice: sequence.choice_index,
                reason,
            }));
            let _ = sequence.events.try_send(Ok(GenerationEvent::Usage {
                prompt_tokens: sequence.initial_prompt_tokens.len(),
                cached_tokens: sequence.cached_prompt_tokens,
                completion_tokens: sequence.generated_tokens.len(),
            }));
        }
        Some(Err(error)) => {
            let _ = sequence.events.try_send(Err(error));
        }
        None => {}
    }
}

#[cfg(test)]
mod cancellation_tests {
    use super::super::{
        CancellationNotifications, WorkerEvent, receive_worker_event, try_receive_worker_event,
    };
    use super::*;
    use crate::{
        execution::cache::CacheNamespace,
        scheduling::{Scheduler, SchedulerConfig},
    };
    use tokio_util::sync::CancellationToken;

    fn runtime_sequence(
        cancel: CancellationToken,
        events: mpsc::Sender<Result<GenerationEvent, ServeError>>,
    ) -> RuntimeSequence {
        let prompt_tokens: Arc<[u32]> = vec![7].into();
        RuntimeSequence {
            choice_index: 0,
            initial_prompt_tokens: Arc::clone(&prompt_tokens),
            prompt_tokens,
            lease: None,
            started_at: Instant::now(),
            last_token_at: None,
            generated_tokens: Vec::new(),
            decoder: Default::default(),
            pending_deltas: VecDeque::new(),
            pending_token: None,
            adapter: None,
            adapter_name: None,
            namespace: CacheNamespace::new("cancel-test"),
            max_output_tokens: 1,
            skip_special_tokens: false,
            stop_matcher: GenerationStopMatcher::new_with_stop_string_output(
                StopConditions::default(),
                false,
            )
            .unwrap(),
            cached_prompt_tokens: 0,
            deadline: None,
            cancel,
            events,
        }
    }

    #[tokio::test]
    async fn idle_worker_finalizes_cancelled_queued_sequence_before_command() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let first_id = scheduler.enqueue(1).unwrap();
        let sibling_id = scheduler.enqueue(1).unwrap();
        let mut sequences = BTreeMap::new();
        let (first_events, mut first_receiver) = mpsc::channel(2);
        let (sibling_events, mut sibling_receiver) = mpsc::channel(2);
        let parent = CancellationToken::new();
        let first_cancel = parent.child_token();
        let sibling_cancel = parent.child_token();
        sequences.insert(
            first_id,
            runtime_sequence(first_cancel.clone(), first_events),
        );
        sequences.insert(
            sibling_id,
            runtime_sequence(sibling_cancel.clone(), sibling_events),
        );
        let mut pressure_sequence = None;
        let mut speculation = super::super::super::speculative::Speculation::new(None);
        let mut notifications = CancellationNotifications::default();
        notifications.track(first_id, first_cancel.clone());
        notifications.track(sibling_id, sibling_cancel.clone());
        let (commands, mut command_receiver) = mpsc::channel(1);
        commands
            .try_send(super::super::WorkerMessage::Shutdown)
            .unwrap();

        first_cancel.cancel();
        assert!(!parent.is_cancelled());
        assert!(!sibling_cancel.is_cancelled());
        let WorkerEvent::Cancelled(id) =
            try_receive_worker_event(&mut command_receiver, &mut notifications).unwrap()
        else {
            panic!("idle worker should process cancellation before the queued command");
        };
        assert_eq!(id, first_id);
        finish_cancelled_requests(
            &mut scheduler,
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            CancelledSequenceIds::One(id),
        );
        assert_eq!(scheduler.queued_len(), 1);
        assert!(!sequences.contains_key(&first_id));
        assert!(matches!(
            first_receiver.recv().await,
            Some(Err(ServeError::Cancelled))
        ));
        parent.cancel();
        assert!(sibling_cancel.is_cancelled());
        let WorkerEvent::Cancelled(id) =
            try_receive_worker_event(&mut command_receiver, &mut notifications).unwrap()
        else {
            panic!("parent cancellation should wake the idle worker");
        };
        assert_eq!(id, sibling_id);
        finish_cancelled_requests(
            &mut scheduler,
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            CancelledSequenceIds::One(id),
        );
        assert_eq!(scheduler.queued_len(), 0);
        assert!(sequences.is_empty());
        assert!(matches!(
            sibling_receiver.recv().await,
            Some(Err(ServeError::Cancelled))
        ));
        assert!(matches!(
            try_receive_worker_event(&mut command_receiver, &mut notifications),
            Some(WorkerEvent::Message(Some(
                super::super::WorkerMessage::Shutdown
            )))
        ));
    }

    #[tokio::test]
    async fn batched_cancellation_finishes_scheduler_entries_and_streams() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let first_id = scheduler.enqueue(1).unwrap();
        let second_id = scheduler.enqueue(1).unwrap();
        let mut sequences = BTreeMap::new();
        let (first_events, mut first_receiver) = mpsc::channel(2);
        let (second_events, mut second_receiver) = mpsc::channel(2);
        sequences.insert(
            first_id,
            runtime_sequence(CancellationToken::new(), first_events),
        );
        sequences.insert(
            second_id,
            runtime_sequence(CancellationToken::new(), second_events),
        );
        let mut pressure_sequence = Some(second_id);
        let mut speculation = super::super::super::speculative::Speculation::new(None);

        finish_cancelled_requests(
            &mut scheduler,
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            CancelledSequenceIds::Many(vec![first_id, second_id]),
        );

        assert_eq!(scheduler.queued_len(), 0);
        assert!(sequences.is_empty());
        assert_eq!(pressure_sequence, None);
        assert!(matches!(
            first_receiver.recv().await,
            Some(Err(ServeError::Cancelled))
        ));
        assert!(matches!(
            second_receiver.recv().await,
            Some(Err(ServeError::Cancelled))
        ));
    }

    #[tokio::test]
    async fn stale_cancellation_notification_does_not_refinish_sequence() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let id = scheduler.enqueue(1).unwrap();
        let mut sequences = BTreeMap::new();
        let (events, mut receiver) = mpsc::channel(2);
        let cancel = CancellationToken::new();
        sequences.insert(id, runtime_sequence(cancel.clone(), events));
        let mut pressure_sequence = None;
        let mut speculation = super::super::super::speculative::Speculation::new(None);
        let mut notifications = CancellationNotifications::default();
        notifications.track(id, cancel);

        scheduler.finish(id);
        finish_sequence_fields(
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            id,
            Some(Ok(FinishReason::Stop)),
        );
        let (commands, mut command_receiver) = mpsc::channel(1);
        let WorkerEvent::Cancelled(stale_id) =
            receive_worker_event(&mut command_receiver, &mut notifications).await
        else {
            panic!("natural completion should wake its cancellation notification");
        };
        finish_cancelled_requests(
            &mut scheduler,
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            CancelledSequenceIds::One(stale_id),
        );
        drop(commands);

        assert_eq!(stale_id, id);
        assert_eq!(scheduler.queued_len(), 0);
        assert!(matches!(
            receiver.recv().await,
            Some(Ok(GenerationEvent::Finished {
                reason: FinishReason::Stop,
                ..
            }))
        ));
        assert!(matches!(
            receiver.recv().await,
            Some(Ok(GenerationEvent::Usage { .. }))
        ));
        assert!(receiver.try_recv().is_err());
    }
}

#[cfg(test)]
mod delivery_tests {
    use super::*;
    #[tokio::test]
    async fn a_retained_slow_stream_leaves_capacity_for_terminal_delivery() {
        let (sender, mut receiver) = mpsc::channel(16);
        for _ in 0..14 {
            send_delta(
                &sender,
                GenerationEvent::Delta {
                    choice: 0,
                    text: "x".into(),
                    token_ids: vec![1],
                },
            )
            .unwrap();
        }
        assert!(matches!(
            send_delta(
                &sender,
                GenerationEvent::Delta {
                    choice: 0,
                    text: "x".into(),
                    token_ids: vec![1]
                }
            ),
            Err(ServeError::Capacity(_))
        ));
        sender
            .try_send(Ok(GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Length,
            }))
            .unwrap();
        sender
            .try_send(Ok(GenerationEvent::Usage {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 14,
            }))
            .unwrap();
        drop(sender);
        let mut events = Vec::new();
        while let Some(event) = receiver.recv().await {
            events.push(event.unwrap());
        }
        assert!(matches!(&events[14], GenerationEvent::Finished { .. }));
        assert!(matches!(&events[15], GenerationEvent::Usage { .. }));
    }

    #[test]
    fn a_partial_stop_prefix_keeps_text_and_emits_each_token_id_once() {
        let mut pending = VecDeque::from([PendingDelta {
            choice_index: 0,
            token_id: Some(1),
            text: "hello E".into(),
        }]);
        let first = release_pending_deltas(&mut pending, 6, 1, false);
        assert!(
            matches!(&first[0], GenerationEvent::Delta { text, token_ids, .. } if text == "hello " && token_ids == &[1])
        );
        pending.push_back(PendingDelta {
            choice_index: 0,
            token_id: Some(2),
            text: "X".into(),
        });
        let rest = release_pending_deltas(&mut pending, 2, 0, false);
        let mut text = String::new();
        let mut ids = Vec::new();
        for event in first.into_iter().chain(rest) {
            if let GenerationEvent::Delta {
                text: delta,
                token_ids,
                ..
            } = event
            {
                text.push_str(&delta);
                ids.extend(token_ids);
            }
        }
        assert_eq!(text, "hello EX");
        assert_eq!(ids, [1, 2]);
        assert!(pending.is_empty());
    }
}
