//! Run pooled embedding and scoring tasks on the owning execution group.

use std::time::Instant;

use furiosa_opt_engine::decoder::Keep;
use tokio_util::sync::CancellationToken;

use crate::{
    error::ServeError,
    execution::{
        cache::CacheNamespace,
        model::{DecoderBatch, DecoderCall, DecoderOutput, DecoderStepError},
    },
    lifecycle::check_lifecycle,
    request::EmbeddingResponse,
};

use super::{ScoreOutput, WorkerState, decoder_step_error};

pub(super) async fn execute_embeddings(
    state: &mut WorkerState,
    inputs: Vec<Vec<u32>>,
    dimensions: Option<usize>,
    cancel: CancellationToken,
    deadline: Option<Instant>,
) -> Result<EmbeddingResponse, ServeError> {
    let _ = (state, inputs, dimensions, cancel, deadline);
    Err(ServeError::Unsupported(
        "pooled embedding serving is unavailable".into(),
    ))
}

pub(super) async fn execute_scores(
    state: &mut WorkerState,
    inputs: Vec<Vec<u32>>,
    tenant: String,
    cancel: CancellationToken,
    deadline: Option<Instant>,
) -> Result<ScoreOutput, ServeError> {
    if state.group.profile().decoder().output() != DecoderOutput::Scores {
        return Err(ServeError::Unsupported(
            "engine decoder does not return score rows".into(),
        ));
    }
    if inputs.is_empty() || inputs.iter().any(Vec::is_empty) {
        return Err(ServeError::InvalidRequest(
            "score task inputs must contain non-empty token sequences".into(),
        ));
    }
    let prompt_tokens = inputs
        .iter()
        .try_fold(0usize, |total, input| total.checked_add(input.len()))
        .ok_or_else(|| ServeError::InvalidRequest("score token count overflows".into()))?;
    let namespace =
        CacheNamespace::new(format!("{}|tenant={tenant}", state.cache_namespace_prefix));
    let mut batch_row_limit = state.group.profile().decoder().row_limit();
    let context_window = state.group.profile().decoder().context_window();
    if inputs.iter().any(|tokens| tokens.len() > context_window) {
        return Err(ServeError::InvalidRequest(
            "score task input exceeds the engine context window".into(),
        ));
    }
    let mut leases = Vec::with_capacity(inputs.len());
    for tokens in &inputs {
        check_lifecycle(&cancel, deadline)?;
        leases.push(Some(
            state
                .group
                .reserve_sequence(namespace.clone(), tokens.clone())?,
        ));
    }
    let mut output_rows = vec![None; inputs.len()];
    loop {
        check_lifecycle(&cancel, deadline)?;
        let mut row_budget = batch_row_limit;
        let mut calls = Vec::new();
        let mut indices = Vec::new();
        for (index, tokens) in inputs.iter().enumerate() {
            let Some(lease) = leases[index].take() else {
                continue;
            };
            let input_start = lease.committed_tokens();
            if input_start >= tokens.len() {
                continue;
            }
            if row_budget == 0 {
                leases[index] = Some(lease);
                break;
            }
            let token_count = (tokens.len() - input_start).min(row_budget);
            let token_end = input_start + token_count;
            calls.push(DecoderCall::new(
                None,
                lease,
                input_start,
                tokens[input_start..token_end].to_vec(),
                Keep::Last,
            ));
            indices.push(index);
            row_budget -= token_count;
        }
        if calls.is_empty() {
            break;
        }
        let batch = DecoderBatch::try_new(calls)
            .map_err(|error| ServeError::InvalidRequest(error.cause().to_string()))?;
        let result = match state.group.run_step(batch).await {
            Ok(result) => result,
            Err(DecoderStepError::Rejected { batch, cause })
                if matches!(&cause, ServeError::Capacity(_)) && batch_row_limit > 1 =>
            {
                for (index, call) in indices.into_iter().zip(batch.into_calls()) {
                    leases[index] = Some(call.into_parts().lease);
                }
                batch_row_limit = (batch_row_limit / 2).max(1);
                continue;
            }
            Err(error) => return Err(decoder_step_error(error)),
        };
        let (output, completed) = result.into_parts();
        let valid_shape = match output.shape() {
            [rows] => *rows == indices.len(),
            [rows, width] => *rows == indices.len() && *width > 0,
            _ => false,
        };
        if output.rows_per_call().len() != indices.len()
            || output.rows_per_call().iter().any(|count| *count != 1)
            || completed.len() != indices.len()
            || !valid_shape
        {
            return Err(ServeError::Device(format!(
                "score decoder returned shape {:?} and {} leases for {} calls",
                output.shape(),
                completed.len(),
                indices.len()
            )));
        }
        let width = match output.shape() {
            [_] => 1,
            [_, width] => *width,
            _ => unreachable!("score output shape was validated above"),
        };
        let values = output
            .values()
            .ok_or_else(|| ServeError::Device("score output is not floating point".into()))?;
        if values.len()
            != indices
                .len()
                .checked_mul(width)
                .ok_or_else(|| ServeError::Device("score output value count overflows".into()))?
        {
            return Err(ServeError::Device(
                "score decoder value count does not match its shape".into(),
            ));
        }
        for (row, (index, completed)) in indices.into_iter().zip(completed).enumerate() {
            let (sequence_id, lease) = completed.into_parts();
            if sequence_id.is_some() {
                return Err(ServeError::Device(
                    "score decoder returned a generation sequence identity".into(),
                ));
            }
            let start = row * width;
            let end = start + width;
            if lease.committed_tokens() < inputs[index].len() {
                leases[index] = Some(lease);
            }
            output_rows[index] = Some(values[start..end].to_vec());
        }
    }
    let rows = output_rows
        .into_iter()
        .map(|row| {
            row.ok_or_else(|| ServeError::Internal("score input produced no decoder output".into()))
        })
        .collect::<Result<Vec<_>, _>>()?;
    check_lifecycle(&cancel, deadline)?;
    Ok(ScoreOutput {
        rows,
        prompt_tokens,
    })
}
