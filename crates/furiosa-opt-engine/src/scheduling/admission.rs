use crate::request::{
    ClassificationInput, EmbeddingInput, EncodeInput, GenerateInput, RerankInput,
    VideoGenerationInput,
};
use crate::{
    EngineError,
    config::{InputLimits, RequestLimits},
};

pub(crate) fn preflight_generation(
    request: &GenerateInput,
    limits: &InputLimits,
) -> Result<(), EngineError> {
    limits.validate()?;
    if request.max_output_tokens() > limits.max_output_tokens {
        return Err(EngineError::InvalidRequest(format!(
            "max_output_tokens exceeds configured limit {}",
            limits.max_output_tokens
        )));
    }
    check_tokens(request.prompt_tokens(), limits)
}

fn check_tokens(tokens: &[u32], limits: &InputLimits) -> Result<(), EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::InvalidRequest(
            "token sequence must not be empty".into(),
        ));
    }
    if tokens.len() > limits.max_prompt_tokens {
        return Err(EngineError::InvalidRequest(format!(
            "prompt token count exceeds configured limit {}",
            limits.max_prompt_tokens
        )));
    }
    Ok(())
}

fn check_batch_bound(
    item_count: usize,
    limits: &RequestLimits,
    task: &str,
) -> Result<(), EngineError> {
    if item_count > limits.max_batch_items {
        return Err(EngineError::Capacity(format!(
            "{task} batch has {item_count} items; configured batch-item bound is {}",
            limits.max_batch_items
        )));
    }
    Ok(())
}

pub(crate) fn preflight_encode(
    request: &EncodeInput,
    limits: &RequestLimits,
) -> Result<(), EngineError> {
    check_batch_bound(request.items().len(), limits, "encode")?;
    Ok(())
}

pub(crate) fn preflight_embedding(
    request: &EmbeddingInput,
    limits: &RequestLimits,
) -> Result<(), EngineError> {
    check_batch_bound(request.count(), limits, "embedding")?;
    for tokens in request.token_ids() {
        check_tokens(tokens, &limits.input)?;
    }
    Ok(())
}

pub(crate) fn preflight_rerank(
    request: &RerankInput,
    limits: &RequestLimits,
) -> Result<(), EngineError> {
    check_batch_bound(request.pair_tokens().len(), limits, "rerank")?;
    for tokens in request.pair_tokens() {
        check_tokens(tokens, &limits.input)?;
    }
    Ok(())
}

pub(crate) fn preflight_classification(
    request: &ClassificationInput,
    limits: &RequestLimits,
) -> Result<(), EngineError> {
    check_batch_bound(request.token_ids().len(), limits, "classification")?;
    for tokens in request.token_ids() {
        check_tokens(tokens, &limits.input)?;
    }
    Ok(())
}

pub(crate) fn preflight_video_generation(
    request: &VideoGenerationInput,
    limits: &RequestLimits,
) -> Result<(), EngineError> {
    request.validate()?;
    check_tokens(request.prompt_tokens(), &limits.input)
}
