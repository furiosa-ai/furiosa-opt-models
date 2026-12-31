//! Pool native hidden rows and format bounded sequence or token embeddings.
use super::DecoderExecutor;
use crate::{
    ServeError,
    lifecycle::check_lifecycle,
    ports::EmbeddingExecutor,
    profiles::EmbeddingPooling,
    request::{EmbeddingInput, EmbeddingInputs, EmbeddingResponse, RequestContext},
};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

#[async_trait]
impl EmbeddingExecutor for DecoderExecutor {
    async fn embed(
        &self,
        input: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let (inputs, dimensions, pooling, normalize, return_token_embeddings) = input.into_parts();
        let tokens = match inputs {
            EmbeddingInputs::TokenIds(tokens) => tokens,
            EmbeddingInputs::Text(texts) => {
                let preprocessing_cancel = cancel.clone();
                let deadline = context.deadline();
                self.cpu_workers
                    .spawn_blocking(
                        &cancel,
                        deadline,
                        "embedding preprocessing task",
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
                    .await?
            }
        };
        let return_token_embeddings = return_token_embeddings || pooling == EmbeddingPooling::All;
        let all = pooling != EmbeddingPooling::Last || return_token_embeddings;
        let width = self
            .output_width
            .ok_or_else(|| ServeError::Unsupported("hidden model has no declared width".into()))?;
        if all
            && tokens
                .iter()
                .map(Vec::len)
                .try_fold(0usize, |sum, len| sum.checked_add(len))
                .and_then(|count| count.checked_mul(width))
                .and_then(|count| count.checked_mul(4))
                .is_none_or(|bytes| bytes > 256 * 1024 * 1024)
        {
            return Err(ServeError::Capacity(
                "token embeddings exceed the 256 MiB per-request output bound".into(),
            ));
        }
        let output = self.score_inputs(tokens, all, &context, &cancel).await?;
        let deadline = context.deadline();
        let output_cancel = cancel.clone();
        let (embeddings, token_embeddings, prompt_tokens) = self
            .cpu_workers
            .spawn_blocking(&cancel, deadline, "embedding output task", move || {
                let mut embeddings = Vec::with_capacity(output.rows.len());
                for (last, rows) in output.rows.iter().zip(&output.token_rows) {
                    check_lifecycle(&output_cancel, deadline)?;
                    let values = if all {
                        pool(rows, pooling, &output_cancel, deadline)?
                    } else {
                        last.clone()
                    };
                    embeddings.push(finish(
                        values,
                        dimensions,
                        normalize,
                        &output_cancel,
                        deadline,
                    )?);
                }
                let token_embeddings = if return_token_embeddings {
                    Some(
                        output
                            .token_rows
                            .into_iter()
                            .map(|rows| {
                                rows.into_iter()
                                    .map(|row| {
                                        check_lifecycle(&output_cancel, deadline)?;
                                        finish(row, dimensions, normalize, &output_cancel, deadline)
                                    })
                                    .collect::<Result<Vec<_>, _>>()
                            })
                            .collect::<Result<Vec<_>, _>>()?,
                    )
                } else {
                    None
                };
                Ok::<_, ServeError>((embeddings, token_embeddings, output.prompt_tokens))
            })
            .await?;
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens,
            token_embeddings,
        })
    }
}

fn pool(
    rows: &[Vec<f32>],
    mode: EmbeddingPooling,
    cancel: &CancellationToken,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<f32>, ServeError> {
    check_lifecycle(cancel, deadline)?;
    let first = rows
        .first()
        .ok_or_else(|| ServeError::Device("empty hidden sequence".into()))?;
    if first.is_empty() || rows.iter().any(|row| row.len() != first.len()) {
        return Err(ServeError::Device(
            "hidden rows have inconsistent width".into(),
        ));
    }
    Ok(match mode {
        EmbeddingPooling::First => first.clone(),
        EmbeddingPooling::Last | EmbeddingPooling::All => {
            rows.last().expect("nonempty hidden rows").clone()
        }
        EmbeddingPooling::Mean => {
            let mut mean = vec![0.0; first.len()];
            for row in rows {
                check_lifecycle(cancel, deadline)?;
                for (sum, value) in mean.iter_mut().zip(row) {
                    *sum += *value;
                }
            }
            for sum in &mut mean {
                *sum /= rows.len() as f32;
            }
            mean
        }
    })
}
fn finish(
    mut values: Vec<f32>,
    dimensions: Option<usize>,
    normalize: bool,
    cancel: &CancellationToken,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<f32>, ServeError> {
    if let Some(dimensions) = dimensions {
        if dimensions == 0 || dimensions > values.len() {
            return Err(ServeError::InvalidRequest(
                "embedding dimensions exceed the model width".into(),
            ));
        }
        values.truncate(dimensions);
    }
    if values.is_empty() {
        return Err(ServeError::Device("embedding has invalid values".into()));
    }
    for chunk in values.chunks(4096) {
        check_lifecycle(cancel, deadline)?;
        if chunk.iter().any(|value| !value.is_finite()) {
            return Err(ServeError::Device("embedding has invalid values".into()));
        }
    }
    if normalize {
        let mut squared_norm = 0.0;
        for chunk in values.chunks(4096) {
            check_lifecycle(cancel, deadline)?;
            squared_norm += chunk
                .iter()
                .map(|value| f64::from(*value).powi(2))
                .sum::<f64>();
        }
        let norm = squared_norm.sqrt();
        if norm > 0.0 {
            for chunk in values.chunks_mut(4096) {
                check_lifecycle(cancel, deadline)?;
                for value in chunk {
                    *value = (f64::from(*value) / norm) as f32;
                }
            }
        }
    }
    Ok(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pools_first_last_and_mean_then_truncates_before_normalizing() {
        let rows = vec![vec![3.0, 4.0, 9.0], vec![5.0, 8.0, 1.0]];
        let cancel = CancellationToken::new();
        assert_eq!(
            pool(&rows, EmbeddingPooling::First, &cancel, None).unwrap(),
            rows[0]
        );
        assert_eq!(
            pool(&rows, EmbeddingPooling::Last, &cancel, None).unwrap(),
            rows[1]
        );
        assert_eq!(
            pool(&rows, EmbeddingPooling::Mean, &cancel, None).unwrap(),
            [4.0, 6.0, 5.0]
        );
        let result = finish(rows[0].clone(), Some(2), true, &cancel, None).unwrap();
        assert!((result[0] - 0.6).abs() < 1e-6 && (result[1] - 0.8).abs() < 1e-6);
        assert_eq!(
            finish(vec![0.0, 0.0], None, true, &cancel, None).unwrap(),
            [0.0, 0.0]
        );
    }
}
