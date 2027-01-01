//! Collect floating model rows on their owning group, preserving input and token order.
use super::{ScoreOutput, WorkerState, decoder_step_error};
use crate::{
    ServeError,
    execution::model::{DecoderBatch, DecoderCall, DecoderOutput, DecoderStepError},
    lifecycle::check_lifecycle,
};
use furiosa_opt_models::decoder::Keep;
use std::time::Instant;
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
pub(super) struct ScoreFailure {
    pub(super) error: ServeError,
    pub(super) retires_group: bool,
}

impl From<ServeError> for ScoreFailure {
    fn from(error: ServeError) -> Self {
        Self {
            error,
            retires_group: false,
        }
    }
}

pub(super) async fn execute_scores(
    state: &mut WorkerState,
    inputs: Vec<Vec<u32>>,
    all: bool,
    adapter_name: Option<String>,
    tenant: String,
    cancel: CancellationToken,
    deadline: Option<Instant>,
) -> Result<ScoreOutput, ScoreFailure> {
    let profile = state.group.profile().decoder();
    if !matches!(
        profile.output(),
        DecoderOutput::Scores | DecoderOutput::Hidden
    ) {
        return Err(ServeError::Unsupported("model does not return floating rows".into()).into());
    }
    if inputs.is_empty()
        || inputs.iter().any(Vec::is_empty)
        || inputs
            .iter()
            .any(|input| input.len() > profile.context_window())
    {
        return Err(ServeError::InvalidRequest(
            "floating task requires nonempty sequences within the model context".into(),
        )
        .into());
    }
    let prompt_tokens = inputs
        .iter()
        .try_fold(0usize, |total, input| total.checked_add(input.len()))
        .ok_or_else(|| ServeError::InvalidRequest("task token count overflows".into()))?;
    let namespace = crate::execution::request_namespace(
        &state.cache_namespace_prefix,
        &state.model_config.alias,
        &tenant,
        adapter_name.as_deref(),
    );
    let adapter = adapter_name
        .as_deref()
        .map(|name| state.group.adapter(name))
        .transpose()?;
    let mut leases = Vec::with_capacity(inputs.len());
    for tokens in &inputs {
        check_lifecycle(&cancel, deadline)?;
        let limit = if all {
            0
        } else {
            tokens.len().saturating_sub(1)
        };
        leases.push(Some(
            state
                .group
                .reserve_restored(namespace.clone(), tokens.clone(), limit)
                .await?,
        ));
    }
    let mut rows = vec![Vec::new(); inputs.len()];
    let mut token_rows = vec![Vec::new(); inputs.len()];
    let mut batch_limit = profile.row_limit();
    loop {
        check_lifecycle(&cancel, deadline)?;
        let mut remaining = batch_limit;
        let mut prompts = 0;
        let mut calls = Vec::new();
        let mut indices = Vec::new();
        for (index, tokens) in inputs.iter().enumerate() {
            let Some(lease) = leases[index].take() else {
                continue;
            };
            let start = lease.committed_tokens();
            if start >= tokens.len() {
                continue;
            }
            if remaining == 0 {
                leases[index] = Some(lease);
                break;
            }
            let mut count = (tokens.len() - start).min(remaining);
            if profile.prompt_slots().is_some_and(|slots| prompts >= slots) {
                count = count.min(1);
            }
            prompts += usize::from(count > 1);
            calls.push(
                DecoderCall::new(
                    None,
                    lease,
                    start,
                    tokens[start..start + count].to_vec(),
                    if all { Keep::All } else { Keep::Last },
                )
                .with_adapter(adapter.clone())
                .with_lifecycle(cancel.clone(), deadline),
            );
            indices.push(index);
            remaining -= count;
        }
        if calls.is_empty() {
            break;
        }
        let batch = DecoderBatch::try_new(calls)
            .map_err(|error| ServeError::InvalidRequest(error.cause().to_string()))?;
        let result = match state
            .group
            .run_step(batch, Vec::new(), state.cpu_workers.clone())
            .await
        {
            Ok(result) => result,
            Err(DecoderStepError::Rejected { batch, cause })
                if matches!(cause, ServeError::Capacity(_)) && batch_limit > 1 =>
            {
                for (index, call) in indices.into_iter().zip(batch.into_calls()) {
                    leases[index] = Some(call.into_parts().lease);
                }
                batch_limit = (batch_limit / 2).max(1);
                continue;
            }
            Err(error) => {
                let retires_group = error.retires_group();
                return Err(ScoreFailure {
                    error: decoder_step_error(error),
                    retires_group,
                });
            }
        };
        let (output, completed) = result.into_parts();
        let counts = output.rows_per_call();
        let total: usize = counts.iter().sum();
        let width = match output.shape() {
            [count] if *count == total => 1,
            [count, width] if *count == total && *width > 0 => *width,
            _ => {
                return Err(
                    ServeError::Device("floating model output has invalid shape".into()).into(),
                );
            }
        };
        let values = output
            .values()
            .ok_or_else(|| ServeError::Device("floating model returned token IDs".into()))?;
        if counts.len() != indices.len()
            || completed.len() != indices.len()
            || values.len()
                != total
                    .checked_mul(width)
                    .ok_or_else(|| ServeError::Device("floating output size overflows".into()))?
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(ServeError::Device(
                "floating model output has invalid count or values".into(),
            )
            .into());
        }
        let mut cursor = 0;
        for ((index, completed), &count) in indices.into_iter().zip(completed).zip(counts) {
            let (sequence, lease) = completed.into_parts();
            if sequence.is_some() || count == 0 {
                return Err(ServeError::Device(
                    "floating task returned an invalid sequence or empty rows".into(),
                )
                .into());
            }
            for row in values[cursor * width..(cursor + count) * width].chunks_exact(width) {
                rows[index] = row.to_vec();
                if all {
                    token_rows[index].push(row.to_vec());
                }
            }
            cursor += count;
            if lease.committed_tokens() < inputs[index].len() {
                leases[index] = Some(lease);
            }
        }
    }
    if rows.iter().any(Vec::is_empty)
        || (all
            && token_rows
                .iter()
                .zip(&inputs)
                .any(|(rows, tokens)| rows.len() != tokens.len()))
    {
        return Err(
            ServeError::Device("floating task did not return every requested row".into()).into(),
        );
    }
    check_lifecycle(&cancel, deadline)?;
    Ok(ScoreOutput {
        rows,
        token_rows,
        prompt_tokens,
    })
}
