//! Admit, schedule, execute, and finish generation sequences.

use std::{collections::VecDeque, sync::Arc, time::Instant};

use crate::sampling::{HostLogitsSampler, SampleResult, SamplerContext, TokenConstraint};
use furiosa_opt_engine::decoder::Keep;

use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
use crate::{
    error::ServeError,
    execution::{
        cache::CacheNamespace,
        constraint::ConstraintSession,
        model::{
            CompletedSequence, DecoderBatch, DecoderCall, DecoderCallParts, DecoderOutput,
            DecoderStepError,
        },
    },
    lifecycle::check_lifecycle,
    media::processor::Processor,
    scheduling::ids::SequenceId,
    scheduling::scheduler::{StepPlan, WorkKind},
    types::{DecodedSample, FinishReason, GenerationEvent, PromptLogprobEntry},
};

use super::{Command, PendingDelta, PreparedGeneration, RuntimeSequence, WorkerState};

pub(super) fn admit(state: &mut WorkerState, command: Command) {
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
        media_digest,
        media_segments,
        atomic_spans,
        max_cached_prefix_tokens,
        max_output_tokens,
        mut sampling,
        constraint,
    } = generation;
    if let Some(constraint) = &constraint {
        for &eos_token_id in constraint.eos_token_ids() {
            if !sampling.sampler.stop_token_ids.contains(&eos_token_id) {
                sampling.sampler.stop_token_ids.push(eos_token_id);
            }
        }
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
            "prompt plus output exceeds the engine context window".into(),
        )));
        return;
    }
    if !media_segments.is_empty() && !state.group.profile().decoder().supports_input_overrides() {
        let _ = accepted.send(Err(ServeError::Unsupported(
            "loaded decoder does not accept media feature rows".into(),
        )));
        return;
    }
    let namespace = CacheNamespace::new(format!(
        "{}|tenant={}",
        state.cache_namespace_prefix,
        context.tenant().unwrap_or("default")
    ));
    let namespace = match media_digest {
        Some(digest) => namespace.with_media_digest(digest),
        None => namespace,
    };
    let prompt_tokens: Arc<[u32]> = token_ids.into();
    let lease = match state.group.reserve_sequence_with_prefix_limit(
        namespace,
        prompt_tokens.clone(),
        max_cached_prefix_tokens,
    ) {
        Ok(lease) => lease,
        Err(error) => {
            let _ = accepted.send(Err(error.into()));
            return;
        }
    };
    let cached_prompt_tokens = lease.cached_prefix_tokens();
    let media_segments = media_segments
        .into_iter()
        .filter(|segment| segment.atomic_token_span().end > cached_prompt_tokens)
        .collect();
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
    let logprobs = sampling.sampler.logprobs.is_some();
    let prompt_logprobs = sampling.prompt_logprobs;
    let sampler = match HostLogitsSampler::new(
        sampling.sampler,
        &request_id,
        choice_index,
        &prompt_tokens,
        &[],
    ) {
        Ok(sampler) => sampler,
        Err(error) => {
            drop(lease);
            let _ = accepted.send(Err(error.into()));
            return;
        }
    };
    let id = match state
        .scheduler
        .enqueue_with_atomic_spans(prompt_tokens.len(), &atomic_spans)
    {
        Ok(id) => id,
        Err(error) => {
            drop(lease);
            let _ = accepted.send(Err(error));
            return;
        }
    };
    let sequence = RuntimeSequence {
        choice_index,
        prompt_tokens,
        media_segments,
        atomic_spans,
        lease: Some(lease),
        started_at: enqueued_at,
        last_token_at: None,
        generated_tokens: Vec::new(),
        visible_text: String::new(),
        pending_deltas: VecDeque::new(),
        pending_token: None,
        max_output_tokens,
        stop_matcher,
        logprobs,
        prompt_logprobs,
        sampler,
        constraint,
        cached_prompt_tokens,
        deadline: context.deadline(),
        cancel,
        events,
    };
    let _ = sequence
        .events
        .try_send(Ok(GenerationEvent::Started { id: request_id }));
    state.sequences.insert(id, sequence);
    let _ = accepted.send(Ok(()));
}

pub(super) async fn cancel_finished(state: &mut WorkerState) {
    let cancelled: Vec<_> = state
        .sequences
        .iter()
        .filter_map(|(id, sequence)| sequence.cancel.is_cancelled().then_some(*id))
        .collect();
    for id in cancelled {
        finish_sequence(state, id, Some(Err(ServeError::Cancelled))).await;
    }
}

pub(super) async fn execute_step(
    state: &mut WorkerState,
    plan: StepPlan,
) -> Result<(), ServeError> {
    let work = plan.work().to_vec();
    let mut calls = Vec::with_capacity(work.len());
    let mut executed_work = Vec::new();
    let mut call_input_starts = Vec::with_capacity(work.len());
    for item in &work {
        let sequence_id = item.sequence();
        let Some(sequence) = state.sequences.get(&sequence_id) else {
            state.scheduler.abort_step(plan)?;
            return Err(ServeError::Internal(format!(
                "missing sequence {}",
                sequence_id.get()
            )));
        };
        if check_lifecycle(&sequence.cancel, sequence.deadline).is_err() {
            continue;
        }
        let input_start = sequence
            .lease
            .as_ref()
            .ok_or_else(|| ServeError::Internal("live sequence has no cache lease".into()))?
            .committed_tokens();
        let (tokens, keep) = match item.kind() {
            WorkKind::Prefill { token_count } => {
                let end = input_start
                    .checked_add(token_count)
                    .filter(|end| *end <= sequence.prompt_tokens.len())
                    .ok_or_else(|| ServeError::Internal("prefill range is out of bounds".into()))?;
                let keep = if sequence.prompt_logprobs.is_some() {
                    Keep::All
                } else if end == sequence.prompt_tokens.len() {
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
        let append_end = input_start + tokens.len();
        let mut media_features = Vec::new();
        let cancel = sequence.cancel.clone();
        let deadline = sequence.deadline;
        for segment in state.sequences[&sequence_id]
            .media_segments
            .iter()
            .filter(|segment| {
                let span = segment.atomic_token_span();
                span.start < append_end && input_start < span.end
            })
        {
            let atomic_span = segment.atomic_token_span();
            if atomic_span.start < input_start || atomic_span.end > append_end {
                restore_decoder_calls(state, calls)?;
                state.scheduler.abort_step(plan)?;
                finish_sequence(
                    state,
                    sequence_id,
                    Some(Err(ServeError::Internal(
                        "scheduler split an atomic media span".into(),
                    ))),
                )
                .await;
                return Ok(());
            }
            let encoded = state
                .group
                .encode_prepared_media_segment_rows_with_check(segment, || {
                    check_lifecycle(&cancel, deadline)
                })
                .await;
            match encoded {
                Ok(features) => media_features.push(features),
                Err(error) => {
                    restore_decoder_calls(state, calls)?;
                    state.scheduler.abort_step(plan)?;
                    finish_sequence(state, sequence_id, Some(Err(error.into()))).await;
                    return Ok(());
                }
            }
        }
        let reserve = state
            .sequences
            .get_mut(&sequence_id)
            .and_then(|sequence| sequence.lease.as_mut())
            .ok_or_else(|| ServeError::Internal("live sequence has no cache lease".into()))?
            .reserve_append(input_start, &tokens);
        if let Err(error) = reserve {
            restore_decoder_calls(state, calls)?;
            state.scheduler.abort_step(plan)?;
            finish_sequence(state, sequence_id, Some(Err(error.into()))).await;
            return Ok(());
        }
        let lease = state
            .sequences
            .get_mut(&sequence_id)
            .and_then(|sequence| sequence.lease.take())
            .ok_or_else(|| ServeError::Internal("live sequence has no cache lease".into()))?;
        let mut call = DecoderCall::new(Some(sequence_id), lease, input_start, tokens, keep);
        for features in media_features {
            call = call.with_media_features(features);
        }
        calls.push(call);
        call_input_starts.push(input_start);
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
                finish_sequence(state, sequence_id, Some(Err(error.into()))).await;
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
                "opt-engine rejected scheduled decoder batch: {message}"
            )));
        }
    };
    let step_started = Instant::now();
    let result = match state.group.run_step(batch).await {
        Ok(result) => result,
        Err(DecoderStepError::Rejected { batch, cause }) => {
            restore_decoder_calls(state, batch.into_calls())?;
            state.scheduler.abort_step(plan)?;
            let cause: ServeError = cause.into();
            let (kind, message) = match cause {
                ServeError::Capacity(message) => (0, message),
                ServeError::InvalidRequest(message) => (1, message),
                error => return Err(error),
            };
            for item in &executed_work {
                let error = match kind {
                    0 => ServeError::Capacity(message.clone()),
                    _ => ServeError::InvalidRequest(message.clone()),
                };
                finish_sequence(state, item.sequence(), Some(Err(error))).await;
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
            WorkKind::Prefill { token_count } => {
                if state
                    .sequences
                    .get(&sequence_id)
                    .is_some_and(|sequence| sequence.prompt_logprobs.is_some())
                {
                    token_count
                } else if prefill_finishes {
                    1
                } else {
                    0
                }
            }
            WorkKind::Decode => 1,
        };
        if retained_rows != expected_rows {
            return Err(ServeError::Device(format!(
                "generation decoder retained {retained_rows} rows, expected {expected_rows}"
            )));
        }
        let mut output_token = None;
        match rows.output() {
            DecoderOutput::Tokens => {
                if retained_rows == 1 {
                    let token = *rows
                        .tokens()
                        .and_then(|tokens| tokens.get(output_at))
                        .ok_or_else(|| ServeError::Device("decoder token row is missing".into()))?;
                    output_token = Some((checked_output_token(token)?, None));
                }
                output_at += retained_rows;
            }
            DecoderOutput::Logits => {
                let vocabulary = rows.shape()[1];
                let input_start = call_input_starts[call_index];
                let mut prompt_entries = Vec::new();
                let mut output_error = None;
                for row_offset in 0..retained_rows {
                    let row = output_at.checked_add(row_offset).ok_or_else(|| {
                        ServeError::Device("decoder logits row offset overflows".into())
                    })?;
                    let start = row.checked_mul(vocabulary).ok_or_else(|| {
                        ServeError::Device("decoder logits offset overflows".into())
                    })?;
                    let end = start.checked_add(vocabulary).ok_or_else(|| {
                        ServeError::Device("decoder logits extent overflows".into())
                    })?;
                    let logits = rows
                        .values()
                        .and_then(|values| values.get(start..end))
                        .ok_or_else(|| {
                            ServeError::Device("decoder logits row is missing".into())
                        })?;
                    let prompt_position = input_start.checked_add(row_offset).ok_or_else(|| {
                        ServeError::Device("prompt token position overflows".into())
                    })?;
                    let target_position = prompt_position.checked_add(1);
                    let target = state.sequences.get(&sequence_id).and_then(|sequence| {
                        sequence.prompt_logprobs.and_then(|top_count| {
                            target_position.and_then(|target_position| {
                                sequence
                                    .prompt_tokens
                                    .get(target_position)
                                    .copied()
                                    .map(|token| (top_count, token, target_position))
                            })
                        })
                    });
                    if let Some((top_count, token_id, token_index)) = target {
                        let sample = crate::sampling::score_token(logits, token_id, top_count)?;
                        let decoded_top_tokens = decode_top_tokens(&state.processor, &sample)?;
                        let sample = DecodedSample::new(sample, decoded_top_tokens);
                        let token = state
                            .processor
                            .decode_tokens(&[token_id], false)
                            .map_err(ServeError::from)?;
                        prompt_entries.push(PromptLogprobEntry {
                            token_index,
                            token,
                            sample,
                        });
                    }

                    let is_generation_row = matches!(kind, WorkKind::Decode)
                        || (prefill_finishes && row_offset + 1 == retained_rows);
                    if is_generation_row {
                        let sequence = state.sequences.get_mut(&sequence_id).ok_or_else(|| {
                            ServeError::Internal(format!("missing sequence {}", sequence_id.get()))
                        })?;
                        let allowed_token_ids = match sequence
                            .constraint
                            .as_mut()
                            .map(ConstraintSession::allowed_token_ids)
                            .transpose()
                        {
                            Ok(allowed) => allowed,
                            Err(error) => {
                                output_error = Some(error.into());
                                break;
                            }
                        };
                        let sample = crate::sampling::sample(
                            &mut sequence.sampler,
                            logits,
                            SamplerContext {
                                token_constraint: allowed_token_ids
                                    .as_deref()
                                    .map(TokenConstraint::Ids),
                            },
                        )?;
                        let token = sample.token_id;
                        if let Some(constraint) = &mut sequence.constraint {
                            if let Err(error) = constraint.consume_token(token) {
                                output_error = Some(error.into());
                                break;
                            }
                        }
                        let metadata = sequence.logprobs.then_some(sample);
                        output_token = Some((token, metadata));
                    }
                }
                output_at += retained_rows;
                if let Some(error) = output_error {
                    finish_sequence(state, sequence_id, Some(Err(error))).await;
                    continue;
                }
                let prompt_info = state.sequences.get(&sequence_id).and_then(|sequence| {
                    sequence.prompt_logprobs.map(|_| {
                        (
                            sequence.choice_index,
                            sequence.prompt_tokens.len(),
                            sequence.events.clone(),
                        )
                    })
                });
                if let Some((choice, prompt_tokens, events)) = prompt_info
                    && matches!(kind, WorkKind::Prefill { .. })
                {
                    let event = GenerationEvent::PromptLogprobs {
                        choice,
                        prompt_tokens,
                        entries: prompt_entries,
                    };
                    if events.send(Ok(event)).await.is_err()
                        && let Some(sequence) = state.sequences.get(&sequence_id)
                    {
                        sequence.cancel.cancel();
                    }
                }
            }
            output_mode => {
                return Err(ServeError::Unsupported(format!(
                    "generation received unsupported decoder output {output_mode:?}"
                )));
            }
        }
        if prefill_finishes != output_token.is_some() {
            return Err(ServeError::Device(
                "decoder output selection disagrees with prompt completion".into(),
            ));
        }
        let lifecycle_error = state
            .sequences
            .get(&sequence_id)
            .and_then(|sequence| check_lifecycle(&sequence.cancel, sequence.deadline).err());
        if let Some(error) = lifecycle_error {
            finish_sequence(state, sequence_id, Some(Err(error.into()))).await;
            continue;
        }
        if let Some((token, sample)) = output_token {
            emit_token(state, sequence_id, token, sample).await?;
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
            sequence_id,
            lease,
            media_features: _media_features,
            ..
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
        let committed_tokens = lease.committed_tokens();
        sequence
            .media_segments
            .retain(|segment| segment.atomic_token_span().end > committed_tokens);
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
        let committed_tokens = lease.committed_tokens();
        sequence
            .media_segments
            .retain(|segment| segment.atomic_token_span().end > committed_tokens);
        sequence.lease = Some(lease);
    }
    Ok(())
}

async fn emit_token(
    state: &mut WorkerState,
    id: SequenceId,
    token: u32,
    sample: Option<SampleResult>,
) -> Result<(), ServeError> {
    let processor = state.processor.clone();
    let (event_sender, events, finish) = {
        let sequence = state
            .sequences
            .get_mut(&id)
            .ok_or_else(|| ServeError::Internal(format!("missing sequence {}", id.get())))?;
        sequence.generated_tokens.push(token);
        let decoded = processor.decode_tokens(&sequence.generated_tokens, true);
        sequence.generated_tokens.pop();
        let full_text = decoded?;
        let decoded_delta = full_text
            .strip_prefix(&sequence.visible_text)
            .unwrap_or(&full_text)
            .to_owned();
        let decision = sequence.stop_matcher.observe(token, &decoded_delta);
        let stopped_by_token = decision.stop_reason == Some(StopReason::StopTokenId);
        if !stopped_by_token {
            let sample = if let Some(sample) = sample {
                let decoded_top_tokens = decode_top_tokens(&processor, &sample)?;
                Some(DecodedSample::new(sample, decoded_top_tokens))
            } else {
                None
            };
            let token_at = Instant::now();
            if let Some(previous) = sequence.last_token_at.replace(token_at) {
                metrics::histogram!("opt_serve_generation_time_per_output_token_seconds")
                    .record(token_at.duration_since(previous).as_secs_f64());
            } else {
                metrics::histogram!("opt_serve_generation_time_to_first_token_seconds")
                    .record(token_at.duration_since(sequence.started_at).as_secs_f64());
            }
            sequence.generated_tokens.push(token);
            sequence.pending_deltas.push_back(PendingDelta {
                choice_index: sequence.choice_index,
                token_id: token,
                text: decoded_delta,
                sample,
            });
            sequence.visible_text = full_text;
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
        if event_sender.send(Ok(event)).await.is_err() {
            if let Some(sequence) = state.sequences.get(&id) {
                sequence.cancel.cancel();
            }
            return Ok(());
        }
    }
    if let Some(reason) = finish {
        finish_sequence(state, id, Some(Ok(reason))).await;
    }
    Ok(())
}

fn decode_top_tokens(
    processor: &Processor,
    sample: &SampleResult,
) -> Result<Vec<String>, ServeError> {
    sample
        .top_logprobs
        .iter()
        .map(|(token_id, _)| {
            processor
                .decode_tokens(&[*token_id], false)
                .map_err(ServeError::from)
        })
        .collect()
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
            events.push(generation_delta(delta, String::new()));
            continue;
        }
        if safe_text_bytes == 0 {
            if !terminal {
                break;
            }
            let delta = pending.pop_front().expect("front exists");
            events.push(generation_delta(delta, String::new()));
            continue;
        }
        let visible_bytes = safe_text_bytes.min(front.text.len());
        debug_assert!(front.text.is_char_boundary(visible_bytes));
        let (delta, visible_text) = if visible_bytes == front.text.len() {
            let visible_text = front.text.clone();
            let delta = pending.pop_front().expect("front exists");
            safe_text_bytes -= visible_bytes;
            (delta, visible_text)
        } else {
            let delta = pending.front_mut().expect("front exists");
            let hidden_text = delta.text.split_off(visible_bytes);
            let visible_text = std::mem::replace(&mut delta.text, hidden_text);
            let delta = pending.pop_front().expect("front exists");
            safe_text_bytes = 0;
            (delta, visible_text)
        };
        events.push(generation_delta(delta, visible_text));
    }

    if terminal {
        while let Some(delta) = pending.pop_front() {
            events.push(generation_delta(delta, String::new()));
        }
    }
    events
}

fn generation_delta(delta: PendingDelta, text: String) -> GenerationEvent {
    GenerationEvent::Delta {
        choice: delta.choice_index,
        token_ids: vec![delta.token_id],
        text,
        sample: delta.sample,
    }
}

fn checked_output_token(token: i32) -> Result<u32, ServeError> {
    u32::try_from(token)
        .map_err(|_| ServeError::Device(format!("engine returned invalid token ID {token}")))
}

async fn finish_sequence(
    state: &mut WorkerState,
    id: SequenceId,
    terminal: Option<Result<FinishReason, ServeError>>,
) {
    let Some(sequence) = state.sequences.remove(&id) else {
        return;
    };
    metrics::histogram!("opt_serve_generation_worker_lifetime_seconds")
        .record(sequence.started_at.elapsed().as_secs_f64());
    state.scheduler.finish(id);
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
            let _ = sequence
                .events
                .send(Ok(GenerationEvent::Finished {
                    choice: sequence.choice_index,
                    reason,
                }))
                .await;
            let _ = sequence
                .events
                .send(Ok(GenerationEvent::Usage {
                    prompt_tokens: sequence.prompt_tokens.len(),
                    cached_tokens: sequence.cached_prompt_tokens,
                    completion_tokens: sequence.generated_tokens.len(),
                }))
                .await;
        }
        Some(Err(error)) => {
            let _ = sequence.events.send(Err(error)).await;
        }
        None => {}
    }
}
