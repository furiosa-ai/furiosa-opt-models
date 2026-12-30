//! Pool native hidden rows and format bounded sequence or token embeddings.
use super::EngineExecutor;
use crate::{
    ServeError,
    catalog::TaskCapabilities,
    lifecycle::check_lifecycle,
    ports::EmbeddingExecutor,
    profiles::EmbeddingPooling,
    request::{EmbeddingInput, EmbeddingResponse, RequestContext},
};
use async_trait::async_trait;
use tokio_util::sync::CancellationToken;

#[async_trait]
impl EmbeddingExecutor for EngineExecutor {
    fn capability(&self) -> TaskCapabilities {
        self.task_capability()
    }
    fn is_ready(&self) -> bool {
        EngineExecutor::is_ready(self)
    }
    async fn shutdown(&self) -> Result<(), ServeError> {
        EngineExecutor::shutdown(self).await
    }
    async fn embed(
        &self,
        input: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError> {
        check_lifecycle(&cancel, context.deadline())?;
        let processor = self.processor.clone();
        let limits = self.limits.input.clone();
        let texts = input.inputs().to_vec();
        let tokens = if let Some(tokens) = input.token_ids() {
            tokens.to_vec()
        } else {
            tokio::task::spawn_blocking(move || {
                texts
                    .iter()
                    .map(|text| processor.prepare_text(text, &limits))
                    .collect::<Result<Vec<_>, _>>()
            })
            .await
            .map_err(|error| {
                ServeError::Internal(format!("embedding preprocessing task: {error}"))
            })??
        };
        let all = input.pooling() != EmbeddingPooling::Last || input.return_token_embeddings();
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
        let mut embeddings = Vec::with_capacity(output.rows.len());
        for (last, rows) in output.rows.iter().zip(&output.token_rows) {
            let values = if all {
                pool(rows, input.pooling())?
            } else {
                last.clone()
            };
            embeddings.push(finish(values, input.dimensions(), input.normalize())?);
        }
        let token_embeddings = if input.return_token_embeddings() {
            Some(
                output
                    .token_rows
                    .into_iter()
                    .map(|rows| {
                        rows.into_iter()
                            .map(|row| finish(row, input.dimensions(), input.normalize()))
                            .collect()
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            )
        } else {
            None
        };
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens: output.prompt_tokens,
            token_embeddings,
        })
    }
}

fn pool(rows: &[Vec<f32>], mode: EmbeddingPooling) -> Result<Vec<f32>, ServeError> {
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
) -> Result<Vec<f32>, ServeError> {
    if let Some(dimensions) = dimensions {
        if dimensions == 0 || dimensions > values.len() {
            return Err(ServeError::InvalidRequest(
                "embedding dimensions exceed the model width".into(),
            ));
        }
        values.truncate(dimensions);
    }
    if values.is_empty() || values.iter().any(|value| !value.is_finite()) {
        return Err(ServeError::Device("embedding has invalid values".into()));
    }
    if normalize {
        let norm = values
            .iter()
            .map(|value| f64::from(*value).powi(2))
            .sum::<f64>()
            .sqrt();
        if norm > 0.0 {
            for value in &mut values {
                *value = (f64::from(*value) / norm) as f32;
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
        assert_eq!(pool(&rows, EmbeddingPooling::First).unwrap(), rows[0]);
        assert_eq!(pool(&rows, EmbeddingPooling::Last).unwrap(), rows[1]);
        assert_eq!(
            pool(&rows, EmbeddingPooling::Mean).unwrap(),
            [4.0, 6.0, 5.0]
        );
        let result = finish(rows[0].clone(), Some(2), true).unwrap();
        assert!((result[0] - 0.6).abs() < 1e-6 && (result[1] - 0.8).abs() < 1e-6);
        assert_eq!(finish(vec![0.0, 0.0], None, true).unwrap(), [0.0, 0.0]);
    }
}
