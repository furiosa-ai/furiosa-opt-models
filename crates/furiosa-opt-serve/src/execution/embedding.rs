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
                let estimated_work_bytes = super::text_work_bytes(texts.iter().map(String::as_str));
                if super::should_offload_tokenization(Some(estimated_work_bytes)) {
                    crate::lifecycle::spawn_blocking(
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
                } else {
                    texts
                        .iter()
                        .map(|text| {
                            check_lifecycle(&cancel, deadline)?;
                            processor.prepare_text(text, &limits)
                        })
                        .collect::<Result<Vec<_>, ServeError>>()?
                }
            }
        };
        let return_token_embeddings = return_token_embeddings || pooling == EmbeddingPooling::All;
        let width = self
            .output_width
            .ok_or_else(|| ServeError::Unsupported("hidden model has no declared width".into()))?;
        if return_token_embeddings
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
        let output = self
            .score_inputs(tokens, pooling, return_token_embeddings, &context, &cancel)
            .await?;
        let deadline = context.deadline();
        let output_cancel = cancel.clone();
        let (embeddings, token_embeddings, prompt_tokens) = crate::lifecycle::spawn_blocking(
            &cancel,
            deadline,
            "embedding output task",
            move || {
                let embeddings = output
                    .rows
                    .into_iter()
                    .map(|values| finish(values, dimensions, normalize, &output_cancel, deadline))
                    .collect::<Result<Vec<_>, ServeError>>()?;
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
            },
        )
        .await?;
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens,
            token_embeddings,
        })
    }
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
