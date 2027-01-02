//! Admit, schedule, execute, and finish generation sequences.

use std::{collections::BTreeMap, sync::Arc, time::Instant};

use furiosa_opt_models::decoder::Keep;
use tokio::sync::mpsc;

use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
use crate::{
    error::EngineError,
    execution::model::{
        CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput, DecoderRows,
        DecoderStepError,
    },
    lifecycle::check_lifecycle,
    request::{FinishReason, GenerationEvent, SamplingOptions, TokenStopSequence},
    scheduling::SequenceId,
    scheduling::{ScheduledWork, Scheduler, StepPlan, WorkKind},
};

use super::{Command, PreparedGeneration, RuntimeSequence, WorkerState};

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
        stop_sequences,
    } = generation;
    let ids = token_ids
        .iter()
        .map(|&token| i64::from(token))
        .collect::<Vec<_>>();
    let vocabulary = state.group.profile().decoder().vocabulary();
    if let Err(error) = furiosa_opt_models::decoder::validate_token_ids(&ids, vocabulary) {
        let _ = accepted.send(Err(error.into()));
        return;
    }
    if let Err(error) = validate_stopping_token_ids(&sampling, &stop_sequences, vocabulary) {
        let _ = accepted.send(Err(error));
        return;
    }
    let request_id = context.id().clone();
    let max_context = token_ids
        .len()
        .checked_add(max_output_tokens)
        .ok_or_else(|| EngineError::InvalidRequest("requested context length overflows".into()));
    let max_context = match max_context {
        Ok(max_context) => max_context,
        Err(error) => {
            let _ = accepted.send(Err(error));
            return;
        }
    };
    if max_context > state.group.profile().decoder().context_window() {
        let _ = accepted.send(Err(EngineError::InvalidRequest(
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
    let prompt_tokens: Arc<[u32]> = token_ids;
    let draft_history = if state.speculation.is_model() {
        let mut history = Vec::new();
        if let Err(error) = history.try_reserve_exact(prompt_tokens.len()) {
            let _ = accepted.send(Err(EngineError::Capacity(format!(
                "draft history allocation failed: {error}"
            ))));
            return;
        }
        history.extend_from_slice(&prompt_tokens);
        Some(Arc::new(history))
    } else {
        None
    };
    let lease = match state
        .group
        .reserve_restored(
            namespace.clone(),
            Arc::clone(&prompt_tokens),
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
    let stop_matcher = match GenerationStopMatcher::new(StopConditions {
        sequences: stop_sequences,
        token_ids: sampling.stop_token_ids.clone(),
        min_tokens: sampling.min_tokens,
    }) {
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
        draft_history,
        lease: Some(lease),
        started_at: enqueued_at,
        last_token_at: None,
        generated_tokens: Vec::new(),
        pending_token: None,
        adapter,
        adapter_name,
        namespace,
        max_output_tokens,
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

fn validate_stopping_token_ids(
    sampling: &SamplingOptions,
    stop_sequences: &[TokenStopSequence],
    vocabulary: usize,
) -> Result<(), EngineError> {
    for token_id in sampling.stop_token_ids.iter().copied().chain(
        stop_sequences
            .iter()
            .flat_map(|sequence| sequence.token_ids.iter().copied()),
    ) {
        furiosa_opt_models::decoder::validate_token_ids(&[i64::from(token_id)], vocabulary)?;
    }
    Ok(())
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
                    Some(Err(EngineError::Cancelled)),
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
                    Some(Err(EngineError::Cancelled)),
                );
            }
        }
    }
}

pub(super) async fn execute_step(
    state: &mut WorkerState,
    plan: StepPlan,
) -> Result<(), EngineError> {
    let work = plan.work().to_vec();
    let mut calls = Vec::with_capacity(work.len());
    let mut executed_work = Vec::new();
    let mut lookahead = Vec::new();
    let used_rows = work
        .iter()
        .try_fold(0usize, |rows, item| {
            rows.checked_add(match item.kind() {
                WorkKind::Prefill { token_count } => token_count,
                WorkKind::Decode => 1,
            })
        })
        .ok_or_else(|| EngineError::Capacity("decoder step row count overflows".into()))?;
    let mut spare_rows = state.step_budget.saturating_sub(used_rows);
    let mut prompt_slots = state.group.profile().decoder().prompt_slots().unwrap_or(usize::MAX)
        .saturating_sub(work.iter().filter(|item| matches!(item.kind(), WorkKind::Prefill { token_count } if token_count > 1)).count());
    for item in &work {
        let sequence_id = item.sequence();
        if finish_if_lifecycle_expired(state, sequence_id) {
            restore_decoder_calls(state, calls)?;
            state.scheduler.abort_step(plan)?;
            return Ok(());
        }
        let Some(sequence) = state.sequences.get(&sequence_id) else {
            state.scheduler.abort_step(plan)?;
            return Err(EngineError::Internal(format!(
                "scheduler sequence {} has no execution state",
                sequence_id.get()
            )));
        };
        let input_start = sequence
            .lease
            .as_ref()
            .ok_or_else(|| EngineError::Internal("live sequence has no cache lease".into()))?
            .committed_tokens();
        let (mut tokens, mut keep) = match item.kind() {
            WorkKind::Prefill { token_count } => {
                let end = input_start
                    .checked_add(token_count)
                    .filter(|end| *end <= sequence.prompt_tokens.len())
                    .ok_or_else(|| {
                        EngineError::Internal("prefill range is out of bounds".into())
                    })?;
                let keep = if end == sequence.prompt_tokens.len() {
                    Keep::Last
                } else {
                    Keep::None
                };
                (sequence.prompt_tokens[input_start..end].to_vec(), keep)
            }
            WorkKind::Decode => {
                let token = sequence.pending_token.ok_or_else(|| {
                    EngineError::Internal("decode sequence has no pending token".into())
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
                        .saturating_sub(input_start.saturating_add(1)),
                );
            let proposed = if state.speculation.is_model() {
                let Some(draft_history) = sequence.draft_history.as_ref() else {
                    restore_decoder_calls(state, calls)?;
                    state.scheduler.abort_step(plan)?;
                    return Err(EngineError::Internal(
                        "model drafting has no sequence token history".into(),
                    ));
                };
                match state
                    .group
                    .propose_draft(
                        &sequence.namespace,
                        Arc::clone(draft_history),
                        count,
                        &sequence.cancel,
                        sequence.deadline,
                    )
                    .await
                {
                    Ok(proposed) => proposed,
                    Err(crate::execution::model::DraftProposalError::Rejected(
                        error @ (EngineError::Cancelled | EngineError::Timeout),
                    )) => {
                        restore_decoder_calls(state, calls)?;
                        state.scheduler.abort_step(plan)?;
                        finish_sequence(state, sequence_id, Some(Err(error)));
                        return Ok(());
                    }
                    Err(crate::execution::model::DraftProposalError::Rejected(_)) => Vec::new(),
                    Err(crate::execution::model::DraftProposalError::Failed(error)) => {
                        restore_decoder_calls(state, calls)?;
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
        let Some(append_end) = input_start.checked_add(tokens.len()) else {
            restore_decoder_calls(state, calls)?;
            state.scheduler.abort_step(plan)?;
            return Err(EngineError::Capacity("decoder append end overflows".into()));
        };
        let cancel = sequence.cancel.clone();
        let deadline = sequence.deadline;
        let adapter = sequence.adapter.clone();
        if lookahead.is_empty() && matches!(item.kind(), WorkKind::Prefill { .. }) {
            let Some(sequence) = state.sequences.get(&sequence_id) else {
                restore_decoder_calls(state, calls)?;
                state.scheduler.abort_step(plan)?;
                return Err(EngineError::Internal(format!(
                    "scheduler sequence {} disappeared during step preparation",
                    sequence_id.get()
                )));
            };
            let rows = if state.group.profile().decoder().prompt_slots() == Some(0) {
                1
            } else {
                state.step_budget
            };
            let end = append_end
                .saturating_add(rows)
                .min(sequence.prompt_tokens.len());
            if end > append_end {
                let Some(lease) = sequence.lease.as_ref() else {
                    restore_decoder_calls(state, calls)?;
                    state.scheduler.abort_step(plan)?;
                    return Err(EngineError::Internal(format!(
                        "sequence {} has no cache lease for lookahead",
                        sequence_id.get()
                    )));
                };
                lookahead.push(crate::execution::model::decoder::PrefillLookahead {
                    lease_id: lease.id(),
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
            .ok_or_else(|| EngineError::Internal("live sequence has no cache lease".into()))?;
        let mut call = DecoderCall::new(Some(sequence_id), lease, input_start, tokens, keep)
            .with_adapter(adapter)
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
            finish_if_lifecycle_expired(state, item.sequence());
        }
        return Ok(());
    }
    let batch = match DecoderBatch::try_new(calls) {
        Ok(batch) => batch,
        Err(error) => {
            let message = error.cause().to_string();
            restore_decoder_calls(state, error.into_calls())?;
            state.scheduler.abort_step(plan)?;
            return Err(EngineError::Internal(format!(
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
            let cause: EngineError = cause.into();
            if matches!(&cause, EngineError::Cancelled | EngineError::Timeout) {
                for item in &executed_work {
                    finish_if_lifecycle_expired(state, item.sequence());
                }
                return Ok(());
            }
            if matches!(cause, EngineError::Capacity(_))
                && state.pressure_sequence.is_none()
                && state.sequences.len() > 1
            {
                let chosen = capacity_pressure_survivor(
                    &state.sequences,
                    executed_work.iter().map(|item| item.sequence()),
                )?;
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
                EngineError::Capacity(message) => Refusal::Capacity(message),
                EngineError::InvalidRequest(message) => Refusal::InvalidRequest(message),
                error => return Err(error),
            };
            for item in &executed_work {
                let error = match &refusal {
                    Refusal::Capacity(message) => EngineError::Capacity(message.clone()),
                    Refusal::InvalidRequest(message) => {
                        EngineError::InvalidRequest(message.clone())
                    }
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
        return Err(EngineError::Device(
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

/// Preserve the request with the most generated work when KV pressure serializes the group.
/// Ties favor the shorter prompt, then the earliest admitted sequence.
fn capacity_pressure_survivor(
    sequences: &BTreeMap<SequenceId, RuntimeSequence>,
    candidates: impl IntoIterator<Item = SequenceId>,
) -> Result<SequenceId, EngineError> {
    let mut selected = None;
    for id in candidates {
        let sequence = sequences.get(&id).ok_or_else(|| {
            EngineError::Internal(format!(
                "capacity survivor selection lost sequence {}",
                id.get()
            ))
        })?;
        let generated = sequence.generated_tokens.len();
        let prompt = sequence.initial_prompt_tokens.len();
        if selected.as_ref().is_none_or(
            |(selected_id, selected_generated, selected_prompt, selected_started)| {
                generated > *selected_generated
                    || (generated == *selected_generated && prompt < *selected_prompt)
                    || (generated == *selected_generated
                        && prompt == *selected_prompt
                        && sequence.started_at < *selected_started)
                    || (generated == *selected_generated
                        && prompt == *selected_prompt
                        && sequence.started_at == *selected_started
                        && id < *selected_id)
            },
        ) {
            selected = Some((id, generated, prompt, sequence.started_at));
        }
    }
    selected.map(|(id, ..)| id).ok_or_else(|| {
        EngineError::Internal("capacity survivor selection has no candidates".into())
    })
}

/// Validate and publish the completed rows only after cache ownership and scheduler commit settle.
fn publish_step_outputs(
    state: &mut WorkerState,
    executed_work: &[ScheduledWork],
    rows: &DecoderRows,
) -> Result<(), EngineError> {
    let mut output_at = 0usize;
    for (call_index, item) in executed_work.iter().enumerate() {
        let sequence_id = item.sequence();
        let kind = item.kind();
        let sequence = state.sequences.get(&sequence_id).ok_or_else(|| {
            EngineError::Internal(format!("missing sequence {}", sequence_id.get()))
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
            return Err(EngineError::Device(format!(
                "generation decoder retained {retained_rows} rows, expected {expected_rows}"
            )));
        }
        let tokens = match rows.output() {
            DecoderOutput::Tokens => rows
                .tokens()
                .ok_or_else(|| EngineError::Device("decoder token rows are missing".into()))?,
            mode => {
                return Err(EngineError::Unsupported(format!(
                    "generation received unsupported decoder output {mode:?}"
                )));
            }
        };
        let output_tokens = tokens
            .get(output_at..output_at + retained_rows)
            .ok_or_else(|| EngineError::Device("decoder token rows are missing".into()))?;
        output_at += retained_rows;
        if prefill_finishes != (retained_rows != 0) {
            return Err(EngineError::Device(
                "decoder output selection disagrees with prompt completion".into(),
            ));
        }

        if retained_rows == 0 {
            finish_if_lifecycle_expired(state, sequence_id);
            continue;
        } else if retained_rows == 1 {
            let token = checked_output_token(output_tokens[0])?;
            if finish_if_lifecycle_expired(state, sequence_id) {
                continue;
            }
            emit_token(state, sequence_id, token)?;
            continue;
        }

        let output_tokens = output_tokens
            .iter()
            .map(|&token| checked_output_token(token))
            .collect::<Result<Vec<_>, _>>()?;
        for token in output_tokens {
            if finish_if_lifecycle_expired(state, sequence_id) {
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
) -> Result<(), EngineError> {
    for call in calls {
        let parts = call.into_parts();
        let DecoderCallParts {
            sequence_id, lease, ..
        } = parts;
        let sequence_id = sequence_id.ok_or_else(|| {
            EngineError::Internal("generation decoder call has no sequence identity".into())
        })?;
        let sequence = state.sequences.get_mut(&sequence_id).ok_or_else(|| {
            EngineError::Internal(format!("missing sequence {}", sequence_id.get()))
        })?;
        if sequence.lease.is_some() {
            return Err(EngineError::Internal(format!(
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
) -> Result<(), EngineError> {
    for completed in sequences {
        let (sequence_id, lease) = completed.into_parts();
        let sequence_id = sequence_id.ok_or_else(|| {
            EngineError::Internal("generation result has no sequence identity".into())
        })?;
        let sequence = state.sequences.get_mut(&sequence_id).ok_or_else(|| {
            EngineError::Internal(format!("missing sequence {}", sequence_id.get()))
        })?;
        if sequence.lease.is_some() {
            return Err(EngineError::Internal(format!(
                "sequence {} already owns a cache lease",
                sequence_id.get()
            )));
        }
        sequence.lease = Some(lease);
    }
    Ok(())
}

fn emit_token(state: &mut WorkerState, id: SequenceId, token: u32) -> Result<(), EngineError> {
    let (sender, choice_index, released_tokens, finish) = {
        let sequence = state
            .sequences
            .get_mut(&id)
            .ok_or_else(|| EngineError::Internal(format!("missing sequence {}", id.get())))?;
        let decision = sequence.stop_matcher.observe(token);
        let stopped_by_token = decision.stop_reason == Some(StopReason::StopTokenId);
        if !stopped_by_token {
            sequence.generated_tokens.push(token);
            if let Some(history) = &mut sequence.draft_history {
                Arc::make_mut(history).push(token);
            }
            let token_at = Instant::now();
            if let Some(previous) = sequence.last_token_at.replace(token_at) {
                metrics::histogram!("opt_serve_generation_time_per_output_token_seconds")
                    .record(token_at.duration_since(previous).as_secs_f64());
            } else {
                metrics::histogram!("opt_serve_generation_time_to_first_token_seconds")
                    .record(token_at.duration_since(sequence.started_at).as_secs_f64());
            }
        }
        let mut released_tokens = decision.released_tokens;
        let mut finish = decision.stop_reason.map(|_| FinishReason::Stop);
        if finish.is_none() && sequence.generated_tokens.len() >= sequence.max_output_tokens {
            released_tokens.extend(sequence.stop_matcher.finish());
            finish = Some(FinishReason::Length);
        }
        sequence.pending_token = finish.is_none().then_some(token);
        (
            sequence.events.clone(),
            sequence.choice_index,
            released_tokens,
            finish,
        )
    };
    if !released_tokens.is_empty() {
        if let Err(error) = send_delta(&sender, generation_delta(choice_index, released_tokens)) {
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
    sender: &mpsc::Sender<Result<GenerationEvent, EngineError>>,
    event: GenerationEvent,
) -> Result<(), EngineError> {
    // Keep both terminal events deliverable without blocking the NPU worker on the client.
    if sender.capacity() <= 2 {
        return Err(EngineError::Capacity(
            "generation client is too slow to consume events".into(),
        ));
    }
    sender.try_send(Ok(event)).map_err(|error| match error {
        mpsc::error::TrySendError::Closed(_) => EngineError::Cancelled,
        mpsc::error::TrySendError::Full(_) => {
            EngineError::Capacity("generation client is too slow to consume events".into())
        }
    })
}

fn generation_delta(choice: usize, token_ids: Vec<u32>) -> GenerationEvent {
    GenerationEvent::Delta { choice, token_ids }
}

fn checked_output_token(token: i32) -> Result<u32, EngineError> {
    u32::try_from(token).map_err(|_| {
        EngineError::Device(format!("native decoder returned invalid token ID {token}"))
    })
}

#[cfg(test)]
mod stopping_token_validation_tests {
    use super::*;

    #[test]
    fn direct_stop_ids_accept_the_last_vocabulary_id_and_reject_the_first_outside_id() {
        let last_valid = SamplingOptions {
            stop_token_ids: vec![7],
            ..SamplingOptions::default()
        };
        assert!(validate_stopping_token_ids(&last_valid, &[], 8).is_ok());

        let outside_vocabulary = SamplingOptions {
            stop_token_ids: vec![8],
            ..SamplingOptions::default()
        };
        assert!(matches!(
            validate_stopping_token_ids(&outside_vocabulary, &[], 8),
            Err(EngineError::InvalidRequest(_))
        ));
    }

    #[test]
    fn tokenized_stop_sequences_accept_the_last_vocabulary_id_and_reject_the_first_outside_id() {
        let last_valid = TokenStopSequence {
            token_ids: vec![7],
            include_in_output: false,
        };
        assert!(validate_stopping_token_ids(&SamplingOptions::default(), &[last_valid], 8).is_ok());

        let outside_vocabulary = TokenStopSequence {
            token_ids: vec![8],
            include_in_output: false,
        };
        assert!(matches!(
            validate_stopping_token_ids(&SamplingOptions::default(), &[outside_vocabulary], 8),
            Err(EngineError::InvalidRequest(_))
        ));
    }
}

fn finish_sequence(
    state: &mut WorkerState,
    id: SequenceId,
    terminal: Option<Result<FinishReason, EngineError>>,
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

fn finish_if_lifecycle_expired(state: &mut WorkerState, id: SequenceId) -> bool {
    finish_expired_sequence(
        &mut state.scheduler,
        &mut state.sequences,
        &mut state.pressure_sequence,
        &mut state.speculation,
        id,
    )
}

fn finish_expired_sequence(
    scheduler: &mut Scheduler,
    sequences: &mut BTreeMap<SequenceId, RuntimeSequence>,
    pressure_sequence: &mut Option<SequenceId>,
    speculation: &mut super::super::speculative::Speculation,
    id: SequenceId,
) -> bool {
    let Some(error) = sequences
        .get(&id)
        .and_then(|sequence| check_lifecycle(&sequence.cancel, sequence.deadline).err())
    else {
        return false;
    };
    scheduler.finish(id);
    finish_sequence_fields(
        sequences,
        pressure_sequence,
        speculation,
        id,
        Some(Err(error)),
    );
    true
}

pub(super) fn finish_sequence_fields(
    sequences: &mut BTreeMap<SequenceId, RuntimeSequence>,
    pressure_sequence: &mut Option<SequenceId>,
    speculation: &mut super::super::speculative::Speculation,
    id: SequenceId,
    terminal: Option<Result<FinishReason, EngineError>>,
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
        Some(Err(EngineError::Cancelled)) => Some("cancelled"),
        Some(Err(EngineError::Timeout)) => Some("timeout"),
        Some(Err(EngineError::Capacity(_))) => Some("capacity"),
        Some(Err(EngineError::ModelUnavailable(_))) => Some("unavailable"),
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
        execution::cache::{CacheNamespace, PagedCache, PagedPoolConfig},
        scheduling::{Scheduler, SchedulerConfig},
    };
    use tokio_util::sync::CancellationToken;

    fn runtime_sequence(
        cancel: CancellationToken,
        events: mpsc::Sender<Result<GenerationEvent, EngineError>>,
    ) -> RuntimeSequence {
        let prompt_tokens: Arc<[u32]> = vec![7].into();
        RuntimeSequence {
            choice_index: 0,
            initial_prompt_tokens: Arc::clone(&prompt_tokens),
            prompt_tokens,
            draft_history: None,
            lease: None,
            started_at: Instant::now(),
            last_token_at: None,
            generated_tokens: Vec::new(),
            pending_token: None,
            adapter: None,
            adapter_name: None,
            namespace: CacheNamespace::new("cancel-test"),
            max_output_tokens: 1,
            stop_matcher: GenerationStopMatcher::new(StopConditions::default()).unwrap(),
            cached_prompt_tokens: 0,
            deadline: None,
            cancel,
            events,
        }
    }

    #[test]
    fn capacity_pressure_preserves_generated_work_then_short_prompt_then_fifo() {
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let first_id = scheduler.enqueue(1).unwrap();
        let second_id = scheduler.enqueue(1).unwrap();
        let mut sequences = BTreeMap::new();
        let (first_events, _) = mpsc::channel(1);
        let (second_events, _) = mpsc::channel(1);
        let mut first = runtime_sequence(CancellationToken::new(), first_events);
        let mut second = runtime_sequence(CancellationToken::new(), second_events);
        first.max_output_tokens = 20;
        first.initial_prompt_tokens = vec![7].into();
        first.prompt_tokens = Arc::clone(&first.initial_prompt_tokens);
        first.generated_tokens = vec![1; 8];
        second.max_output_tokens = 20;
        second.initial_prompt_tokens = vec![7; 4].into();
        second.prompt_tokens = Arc::clone(&second.initial_prompt_tokens);
        second.generated_tokens = vec![1; 9];
        sequences.insert(first_id, first);
        sequences.insert(second_id, second);

        assert_eq!(
            capacity_pressure_survivor(&sequences, [first_id, second_id]).unwrap(),
            second_id
        );

        sequences.get_mut(&second_id).unwrap().generated_tokens = vec![1; 8];
        assert_eq!(
            capacity_pressure_survivor(&sequences, [second_id, first_id]).unwrap(),
            first_id
        );

        let second = sequences.get_mut(&second_id).unwrap();
        second.initial_prompt_tokens = vec![7].into();
        second.prompt_tokens = Arc::clone(&second.initial_prompt_tokens);
        assert_eq!(
            capacity_pressure_survivor(&sequences, [second_id, first_id]).unwrap(),
            first_id
        );
    }

    #[test]
    fn expired_prefill_without_output_releases_only_its_sequence() {
        let cache = PagedCache::new(vec![PagedPoolConfig::new(1, 2).unwrap()]).unwrap();
        let namespace = CacheNamespace::new("expired-prefill");
        let mut expired_lease = cache.reserve_sequence(namespace.clone(), vec![7]).unwrap();
        expired_lease.reserve_append(0, &[7]).unwrap();
        let mut sibling_lease = cache.reserve_sequence(namespace, vec![7]).unwrap();
        sibling_lease.reserve_append(0, &[7]).unwrap();
        let mut scheduler = Scheduler::new(SchedulerConfig::default()).unwrap();
        let expired_id = scheduler.enqueue(1).unwrap();
        let sibling_id = scheduler.enqueue(1).unwrap();
        let mut sequences = BTreeMap::new();
        let (expired_events, mut expired_receiver) = mpsc::channel(2);
        let (sibling_events, mut sibling_receiver) = mpsc::channel(2);
        let mut expired = runtime_sequence(CancellationToken::new(), expired_events);
        expired.deadline = Some(Instant::now() - std::time::Duration::from_millis(1));
        expired.lease = Some(expired_lease);
        sequences.insert(expired_id, expired);
        let mut sibling = runtime_sequence(CancellationToken::new(), sibling_events);
        sibling.lease = Some(sibling_lease);
        sequences.insert(sibling_id, sibling);
        let mut pressure_sequence = None;
        let mut speculation = super::super::super::speculative::Speculation::new(None);

        assert_eq!(cache.available(0).unwrap(), 0);
        assert!(finish_expired_sequence(
            &mut scheduler,
            &mut sequences,
            &mut pressure_sequence,
            &mut speculation,
            expired_id,
        ));

        assert_eq!(scheduler.queued_len(), 1);
        assert!(!sequences.contains_key(&expired_id));
        assert!(sequences.contains_key(&sibling_id));
        assert!(sequences[&sibling_id].lease.is_some());
        assert_eq!(cache.available(0).unwrap(), 1);
        assert!(matches!(
            expired_receiver.try_recv(),
            Ok(Err(EngineError::Timeout))
        ));
        assert!(sibling_receiver.try_recv().is_err());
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
            Some(Err(EngineError::Cancelled))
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
            Some(Err(EngineError::Cancelled))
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
            Some(Err(EngineError::Cancelled))
        ));
        assert!(matches!(
            second_receiver.recv().await,
            Some(Err(EngineError::Cancelled))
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
                    token_ids: vec![1]
                }
            ),
            Err(EngineError::Capacity(_))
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
    fn generation_delta_carries_only_token_ids_and_choice_identity() {
        assert!(
            matches!(generation_delta(3, vec![10, 11]), GenerationEvent::Delta {
            choice: 3,
            token_ids,
        } if token_ids == [10, 11])
        );
    }
}
