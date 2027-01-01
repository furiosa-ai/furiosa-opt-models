//! Collect floating model rows on their owning group, preserving input and token order.
use super::{ScoreOutput, WorkerState, decoder_step_error};
use crate::{
    EngineError,
    execution::model::{DecoderBatch, DecoderCall, DecoderOutput, DecoderStepError},
    lifecycle::check_lifecycle,
    profiles::EmbeddingPooling,
};
use furiosa_opt_models::decoder::Keep;
use std::{sync::Arc, time::Instant};
use tokio_util::sync::CancellationToken;

#[derive(Debug)]
pub(super) struct ScoreFailure {
    pub(super) error: EngineError,
    pub(super) retires_group: bool,
}

impl From<EngineError> for ScoreFailure {
    fn from(error: EngineError) -> Self {
        Self {
            error,
            retires_group: false,
        }
    }
}

pub(super) async fn execute_scores(
    state: &mut WorkerState,
    inputs: Vec<Arc<[u32]>>,
    pooling: EmbeddingPooling,
    return_token_rows: bool,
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
        return Err(EngineError::Unsupported("model does not return floating rows".into()).into());
    }
    if inputs.is_empty()
        || inputs.iter().any(|input| input.is_empty())
        || inputs
            .iter()
            .any(|input| input.len() > profile.context_window())
    {
        return Err(EngineError::InvalidRequest(
            "floating task requires nonempty sequences within the model context".into(),
        )
        .into());
    }
    let prompt_tokens = inputs
        .iter()
        .try_fold(0usize, |total, input| total.checked_add(input.len()))
        .ok_or_else(|| EngineError::InvalidRequest("task token count overflows".into()))?;
    let namespace = crate::execution::request_namespace(
        &state.cache_namespace_prefix,
        &tenant,
        adapter_name.as_deref(),
    );
    let adapter = adapter_name
        .as_deref()
        .map(|name| state.group.adapter(name))
        .transpose()?;
    let must_recompute_prompt = return_token_rows || pooling != EmbeddingPooling::Last;
    let mut leases = Vec::with_capacity(inputs.len());
    for tokens in &inputs {
        check_lifecycle(&cancel, deadline)?;
        let limit = if must_recompute_prompt {
            0
        } else {
            tokens.len().saturating_sub(1)
        };
        let lease = match state
            .group
            .reserve_restored(namespace.clone(), tokens.clone(), limit)
            .await
        {
            Ok(lease) => lease,
            Err(error) => {
                return Err(ScoreFailure {
                    error,
                    retires_group: state.group.is_poisoned(),
                });
            }
        };
        leases.push(Some(lease));
    }
    let mut pooled = (0..inputs.len())
        .map(|_| PoolAccumulator::new(pooling))
        .collect::<Vec<_>>();
    let mut token_rows = if return_token_rows {
        vec![Vec::new(); inputs.len()]
    } else {
        Vec::new()
    };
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
                    decoder_output_keep(pooling, return_token_rows),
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
            .map_err(|error| EngineError::InvalidRequest(error.cause().to_string()))?;
        let result = match state.group.run_step(batch, Vec::new()).await {
            Ok(result) => result,
            Err(DecoderStepError::Rejected { batch, cause })
                if matches!(cause, EngineError::Capacity(_)) && batch_limit > 1 =>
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
                    EngineError::Device("floating model output has invalid shape".into()).into(),
                );
            }
        };
        let values = output
            .values()
            .ok_or_else(|| EngineError::Device("floating model returned token IDs".into()))?;
        if counts.len() != indices.len()
            || completed.len() != indices.len()
            || values.len()
                != total
                    .checked_mul(width)
                    .ok_or_else(|| EngineError::Device("floating output size overflows".into()))?
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(EngineError::Device(
                "floating model output has invalid count or values".into(),
            )
            .into());
        }
        let mut cursor = 0;
        for ((index, completed), &count) in indices.into_iter().zip(completed).zip(counts) {
            let (sequence, lease) = completed.into_parts();
            if sequence.is_some() || count == 0 {
                return Err(EngineError::Device(
                    "floating task returned an invalid sequence or empty rows".into(),
                )
                .into());
            }
            for row in values[cursor * width..(cursor + count) * width].chunks_exact(width) {
                pooled[index].push(row)?;
                if return_token_rows {
                    token_rows[index].push(row.to_vec());
                }
            }
            cursor += count;
            if lease.committed_tokens() < inputs[index].len() {
                leases[index] = Some(lease);
            }
        }
    }
    if pooled.iter().any(|row| row.count == 0)
        || (return_token_rows
            && token_rows
                .iter()
                .zip(&inputs)
                .any(|(rows, tokens)| rows.len() != tokens.len()))
    {
        return Err(
            EngineError::Device("floating task did not return every requested row".into()).into(),
        );
    }
    check_lifecycle(&cancel, deadline)?;
    let rows = pooled
        .into_iter()
        .map(PoolAccumulator::finish)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(ScoreOutput {
        rows,
        token_rows,
        prompt_tokens,
    })
}

fn decoder_output_keep(pooling: EmbeddingPooling, return_token_rows: bool) -> Keep {
    if return_token_rows {
        return Keep::All;
    }
    match pooling {
        EmbeddingPooling::First => Keep::Range(0..1),
        EmbeddingPooling::Last => Keep::Last,
        EmbeddingPooling::Mean | EmbeddingPooling::All => Keep::All,
    }
}

struct PoolAccumulator {
    pooling: EmbeddingPooling,
    values: Option<Vec<f32>>,
    count: usize,
}

impl PoolAccumulator {
    fn new(pooling: EmbeddingPooling) -> Self {
        Self {
            pooling,
            values: None,
            count: 0,
        }
    }

    fn push(&mut self, row: &[f32]) -> Result<(), EngineError> {
        if row.is_empty() {
            return Err(EngineError::Device("empty hidden sequence".into()));
        }
        if self
            .values
            .as_ref()
            .is_some_and(|values| values.len() != row.len())
        {
            return Err(EngineError::Device(
                "hidden rows have inconsistent width".into(),
            ));
        }
        match self.pooling {
            EmbeddingPooling::First if self.values.is_none() => {
                self.values = Some(row.to_vec());
            }
            EmbeddingPooling::First => {}
            EmbeddingPooling::Last | EmbeddingPooling::All => {
                self.values = Some(row.to_vec());
            }
            EmbeddingPooling::Mean => {
                let values = self.values.get_or_insert_with(|| vec![0.0; row.len()]);
                for (sum, value) in values.iter_mut().zip(row) {
                    *sum += *value;
                }
            }
        }
        self.count = self
            .count
            .checked_add(1)
            .ok_or_else(|| EngineError::Capacity("hidden row count overflows".into()))?;
        Ok(())
    }

    fn finish(mut self) -> Result<Vec<f32>, EngineError> {
        let mut values = self
            .values
            .take()
            .ok_or_else(|| EngineError::Device("empty hidden sequence".into()))?;
        if self.pooling == EmbeddingPooling::Mean {
            for value in &mut values {
                *value /= self.count as f32;
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::{PoolAccumulator, decoder_output_keep};
    use crate::{EngineError, profiles::EmbeddingPooling};
    use furiosa_opt_models::decoder::Keep;

    #[test]
    fn first_pooling_keeps_only_the_first_row_of_each_chunk() {
        assert_eq!(
            decoder_output_keep(EmbeddingPooling::First, false),
            Keep::Range(0..1)
        );
        assert_eq!(
            decoder_output_keep(EmbeddingPooling::First, true),
            Keep::All
        );
    }

    #[test]
    fn sequence_pooling_keeps_one_row_for_first_last_mean_and_all() {
        let rows = [[3.0, 4.0, 9.0], [5.0, 8.0, 1.0]];
        for (pooling, expected) in [
            (EmbeddingPooling::First, vec![3.0, 4.0, 9.0]),
            (EmbeddingPooling::Last, vec![5.0, 8.0, 1.0]),
            (EmbeddingPooling::Mean, vec![4.0, 6.0, 5.0]),
            (EmbeddingPooling::All, vec![5.0, 8.0, 1.0]),
        ] {
            let mut accumulator = PoolAccumulator::new(pooling);
            for row in rows {
                accumulator.push(&row).unwrap();
            }
            assert_eq!(accumulator.finish().unwrap(), expected);
        }
    }

    #[test]
    fn first_last_and_mean_accumulators_retain_one_hidden_width() {
        let row = [1.0, 2.0, 3.0];
        for pooling in [
            EmbeddingPooling::First,
            EmbeddingPooling::Last,
            EmbeddingPooling::Mean,
        ] {
            let mut accumulator = PoolAccumulator::new(pooling);
            for _ in 0..1024 {
                accumulator.push(&row).unwrap();
                assert_eq!(accumulator.values.as_ref().unwrap().len(), row.len());
            }
        }
    }

    #[test]
    fn sequence_pooling_rejects_empty_and_inconsistent_rows() {
        let mut accumulator = PoolAccumulator::new(EmbeddingPooling::First);
        assert!(matches!(accumulator.push(&[]), Err(EngineError::Device(_))));
        accumulator.push(&[1.0, 2.0]).unwrap();
        assert!(matches!(
            accumulator.push(&[3.0]),
            Err(EngineError::Device(_))
        ));
    }
}
