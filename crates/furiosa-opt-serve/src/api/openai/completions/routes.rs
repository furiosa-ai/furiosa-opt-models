//! OpenAI routes translate wire requests into typed service calls.

use super::*;
use std::sync::Arc;

pub(crate) async fn chat_completions(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    request: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = crate::api::http::parse_json(request)?;
    chat_completions_inner(engine, wire, None, None).await
}

/// Ray Serve without Ray Serve LLM forwards exact furiosa-opt-serve token IDs
/// and cache identity in this private Chat Completions envelope. This handler
/// strips the envelope and delegates to the same core as the public route, so
/// the OpenAI Chat Completions schema remains unchanged.
#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RayChatCompletionRequest {
    request: ChatCompletionRequest,
    prompt_token_ids: Vec<u32>,
    cache_salt: String,
    selection_id: String,
}

pub(crate) async fn ray_chat_completions(
    axum::extract::State(engine): axum::extract::State<ServingEngine>,
    request: Result<Json<RayChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let mut wire = crate::api::http::parse_json(request)?;
    if wire.selection_id.is_empty() {
        return Err(ServeError::InvalidRequest(
            "Ray selection_id must not be empty".into(),
        ));
    }
    if wire.request.stream != Some(true) {
        return Err(ServeError::InvalidRequest(
            "Ray KV-aware routing requires a streaming completion for token-load lifecycle tracking".into(),
        ));
    }
    wire.request.request_id = Some(wire.selection_id);
    chat_completions_inner(
        engine,
        wire.request,
        Some(wire.prompt_token_ids),
        Some(wire.cache_salt),
    )
    .await
}

#[derive(serde::Serialize)]
pub(crate) struct RayTokenizedPrompt {
    prompt_token_ids: Vec<u32>,
    cache_salt: String,
}

/// Render text chat with the loaded Rust tokenizer so Ray and furiosa-opt-serve
/// score exactly the same token and cache-namespace inputs.
pub(crate) async fn ray_tokenize_chat_completion(
    axum::extract::State(engine): axum::extract::State<ServingEngine>,
    request: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<RayTokenizedPrompt>, ServeError> {
    let body = crate::api::http::parse_json(request)?;
    let wire: ChatCompletionRequest = serde_json::from_value(body)?;
    if wire.adapter.is_some() || wire.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
        return Err(ServeError::Unsupported(
            "Ray cache-aware routing currently supports text chat without adapters or tools".into(),
        ));
    }
    let prompt = prompt(wire.messages, None)?;
    let sampling = SamplingConfig {
        chat_template_kwargs: wire.chat_template_kwargs.unwrap_or_default(),
        ..SamplingConfig::default()
    };
    let input = GenerateInput::new(prompt, 1, sampling)?;
    let prompt_token_ids = engine.prepare_prompt(&wire.model, input).await?;
    let cache_salt = engine.external_cache_salt(&wire.model, wire.user.as_deref(), None)?;
    Ok(Json(RayTokenizedPrompt {
        prompt_token_ids,
        cache_salt,
    }))
}

/// llm-d v1.1 sends request-side cache salt and exact rendered token IDs on this
/// private endpoint. Strip those integration fields before decoding the strict
/// public OpenAI request type; the executor validates the salt against its
/// resolved checkpoint and tenant before probing native cache state.
pub(crate) async fn llmd_chat_completions(
    axum::extract::State(engine): axum::extract::State<ServingEngine>,
    request: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let body = crate::api::http::parse_json(request)?;
    let (wire, token_ids, cache_salt) = parse_llmd_chat_completion(body)?;
    chat_completions_inner(engine, wire, Some(token_ids), Some(cache_salt)).await
}

fn parse_llmd_chat_completion(
    mut body: Value,
) -> Result<(ChatCompletionRequest, Vec<u32>, String), ServeError> {
    let object = body.as_object_mut().ok_or_else(|| {
        ServeError::InvalidRequest("llm-d chat request must be a JSON object".into())
    })?;
    let cache_salt = object
        .remove("cache_salt")
        .and_then(|value| value.as_str().map(str::to_owned))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ServeError::InvalidRequest("llm-d request requires a nonempty cache_salt".into())
        })?;
    let mut transfer = object
        .remove("kv_transfer_params")
        .and_then(|value| value.as_object().cloned())
        .ok_or_else(|| {
            ServeError::InvalidRequest(
                "llm-d request requires kv_transfer_params.prompt_token_ids".into(),
            )
        })?;
    if transfer.len() != 1 {
        return Err(ServeError::InvalidRequest(
            "furiosa-opt-serve accepts only prompt_token_ids in kv_transfer_params".into(),
        ));
    }
    let token_ids = transfer.remove("prompt_token_ids").ok_or_else(|| {
        ServeError::InvalidRequest(
            "llm-d request requires kv_transfer_params.prompt_token_ids".into(),
        )
    })?;
    let token_ids: Vec<u32> = serde_json::from_value(token_ids)?;
    if token_ids.is_empty() {
        return Err(ServeError::InvalidRequest(
            "llm-d prompt_token_ids must not be empty".into(),
        ));
    }
    let request: ChatCompletionRequest = serde_json::from_value(body)?;
    Ok((request, token_ids, cache_salt))
}

async fn chat_completions_inner(
    engine: ServingEngine,
    wire: ChatCompletionRequest,
    prompt_token_ids: Option<Vec<u32>>,
    llmd_cache_salt: Option<String>,
) -> Result<Response, ServeError> {
    if wire.logprobs.unwrap_or(false)
        || wire.top_logprobs.is_some_and(|value| value != 0)
        || wire.prompt_logprobs.is_some()
    {
        return Err(ServeError::Unsupported(
            "logprobs are unsupported by this greedy serving engine".into(),
        ));
    }
    let request_id = parse_request_id(wire.request_id)?;
    let echo_prefix = chat_echo_prefix(&wire.messages, wire.echo.unwrap_or(false))?;
    let tools = chat_tools(wire.tools.clone())?;
    let tool_choice = requested_tool_choice(wire.tool_choice.as_ref(), &tools)?;
    let reasoning = if wire
        .chat_template_kwargs
        .as_ref()
        .and_then(|args| args.get("enable_thinking"))
        .and_then(Value::as_bool)
        == Some(false)
    {
        None
    } else {
        engine.reasoning_parser(&wire.model)?
    };
    let tool_context = if !tools.is_empty() && tool_choice != RequestedToolChoice::None {
        let parser = engine.chat_tool_parser(&wire.model)?.ok_or_else(|| {
            ServeError::Unsupported(format!(
                "model {:?} has no configured chat tool parser",
                wire.model
            ))
        })?;
        let selected_tools = match &tool_choice {
            RequestedToolChoice::Named(name) => tools
                .iter()
                .filter(|tool| tool.function.name == *name)
                .cloned()
                .collect(),
            _ => tools.clone(),
        };
        Some(ToolResponseContext {
            parser,
            tools: selected_tools,
            choice: tool_choice,
            parallel: wire.parallel_tool_calls.unwrap_or(true),
            reasoning,
        })
    } else {
        reasoning.map(|reasoning| ToolResponseContext {
            parser: ChatToolParser::OpenAiJson,
            tools: Vec::new(),
            choice: RequestedToolChoice::None,
            parallel: false,
            reasoning: Some(reasoning),
        })
    };
    let mut output_constraint = chat_output_constraint(wire.response_format.as_ref())?;
    if tool_context
        .as_ref()
        .is_some_and(|context| !context.tools.is_empty())
    {
        if output_constraint.is_some() {
            return Err(ServeError::InvalidRequest(
                "response_format cannot be combined with active tools".into(),
            ));
        }
        if wire.echo.unwrap_or(false) {
            return Err(ServeError::InvalidRequest(
                "echo cannot be combined with active tools".into(),
            ));
        }
        if matches!(
            tool_context.as_ref().map(|context| &context.choice),
            Some(RequestedToolChoice::Required | RequestedToolChoice::Named(_))
        ) {
            let context = tool_context.as_ref().unwrap();
            output_constraint = Some(GenerationConstraint::JsonSchema(
                context
                    .parser
                    .constraint(&context.tools, context.parallel)?,
            ));
        }
    }
    let choice_count = requested_choices(wire.n)?;
    let mut sampling = OpenAiSamplingOptions {
        temperature: wire.temperature,
        top_p: wire.top_p,
        top_k: wire.top_k,
        min_p: wire.min_p,
        seed: wire.seed,
        stop: wire.stop,
        include_stop_str_in_output: wire.include_stop_str_in_output,
        stop_token_ids: wire.stop_token_ids,
        min_tokens: wire.min_tokens,
        repetition_penalty: wire.repetition_penalty,
        presence_penalty: wire.presence_penalty,
        frequency_penalty: wire.frequency_penalty,
        logit_bias: wire.logit_bias,
        allowed_token_ids: wire.allowed_token_ids,
        prompt_logprobs: wire.prompt_logprobs,
    }
    .into_engine_config()?;
    sampling.ignore_eos = wire.ignore_eos.unwrap_or(false);
    sampling.skip_special_tokens = wire.skip_special_tokens.unwrap_or(tool_context.is_none());
    sampling.chat_template_kwargs = wire.chat_template_kwargs.unwrap_or_default();

    if output_constraint.is_some() {
        return Err(ServeError::Unsupported(
            "structured generation is unsupported by this greedy serving engine".into(),
        ));
    }
    let prompt = match prompt_token_ids {
        Some(token_ids) => crate::request::Prompt::TokenIds(token_ids),
        None => prompt(
            wire.messages,
            tool_context
                .as_ref()
                .filter(|context| !context.tools.is_empty())
                .map(|context| context.tools.clone()),
        )?,
    };
    let max_output_tokens = match (wire.max_tokens, wire.max_completion_tokens) {
        (Some(old), Some(new)) if old != new => {
            return Err(ServeError::InvalidRequest(
                "max_tokens and max_completion_tokens must agree when both are set".into(),
            ));
        }
        (_, Some(new)) => new,
        (Some(old), None) => old,
        (None, None) => crate::api::http::default_max_tokens(),
    };
    let streaming = wire.stream.unwrap_or(false);
    validate_stream_options(wire.stream_options.as_ref(), streaming)?;
    let include_usage = wire
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let model = wire.model;
    let cancel = CancellationToken::new();
    let input = GenerateInput::new(prompt, max_output_tokens, sampling)?;
    let input = match output_constraint {
        Some(constraint) => input.with_constraint(constraint),
        None => input,
    };
    let mut metadata = RequestMetadata::default()
        .with_id(request_id)
        .with_tenant(wire.user)
        .with_adapter(wire.adapter);
    if let Some(cache_salt) = llmd_cache_salt {
        metadata = metadata.with_llmd_cache_salt(cache_salt);
    }
    let request = ServiceRequest::new(model.clone(), input)?.with_metadata(metadata);
    let created = unix_seconds();
    let cancel_on_drop = cancel.clone().drop_guard();
    let generation = engine
        .generate_choices(request, choice_count, cancel.clone())
        .await?;
    if streaming {
        Ok(stream_response(
            generation,
            cancel_on_drop.disarm(),
            ChatCompletionStream::new(
                model,
                created,
                choice_count,
                echo_prefix,
                tool_context.clone(),
            ),
            include_usage,
            choice_count,
        ))
    } else {
        let _cancel_on_drop = cancel_on_drop;
        let mut completion = collect_response(
            generation,
            model,
            created,
            choice_count,
            tool_context.as_ref(),
        )
        .await?;
        if let Some(prefix) = echo_prefix {
            for choice in &mut completion.choices {
                if let Some(content) = &mut choice.message.content {
                    content.insert_str(0, &prefix);
                }
            }
        }
        Ok(Json(completion).into_response())
    }
}

pub(crate) async fn completions(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    request: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = crate::api::http::parse_json(request)?;
    if wire.logprobs.is_some() || wire.prompt_logprobs.is_some() {
        return Err(ServeError::Unsupported(
            "logprobs are unsupported by this greedy serving engine".into(),
        ));
    }
    let request_id = parse_request_id(wire.request_id)?;
    let choice_count = requested_choices(wire.n)?;
    let echo = wire.echo.unwrap_or(false);
    let streaming = wire.stream.unwrap_or(false);
    validate_stream_options(wire.stream_options.as_ref(), streaming)?;
    let prompt_count = wire.prompt.count();
    let output_count = engine.validate_prompt_batch_bounds(prompt_count, choice_count)?;

    let mut sampling = OpenAiSamplingOptions {
        temperature: wire.temperature,
        top_p: wire.top_p,
        top_k: wire.top_k,
        min_p: wire.min_p,
        seed: wire.seed,
        stop: wire.stop,
        include_stop_str_in_output: wire.include_stop_str_in_output,
        stop_token_ids: wire.stop_token_ids,
        min_tokens: wire.min_tokens,
        repetition_penalty: wire.repetition_penalty,
        presence_penalty: wire.presence_penalty,
        frequency_penalty: wire.frequency_penalty,
        logit_bias: wire.logit_bias,
        allowed_token_ids: wire.allowed_token_ids,
        prompt_logprobs: wire.prompt_logprobs,
    }
    .into_engine_config()?;
    sampling.ignore_eos = wire.ignore_eos.unwrap_or(false);
    sampling.skip_special_tokens = wire.skip_special_tokens.unwrap_or(true);

    let prompts = completion_prompts(wire.prompt, echo)?;

    let include_usage = wire
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let model = wire.model;
    let max_output_tokens = wire
        .max_tokens
        .unwrap_or(VLLM_COMPLETION_DEFAULT_MAX_TOKENS);
    let echo_prefixes = prompts
        .iter()
        .map(|(_, prefix)| prefix.clone())
        .collect::<Vec<_>>();
    let prompts = prompts
        .into_iter()
        .map(|(prompt, _)| GenerateInput::new(prompt, max_output_tokens, sampling.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let metadata = RequestMetadata::default()
        .with_id(request_id)
        .with_tenant(wire.user)
        .with_adapter(wire.adapter);
    let created = unix_seconds();
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let generation = engine
        .generate_prompt_batch(
            model.clone(),
            prompts,
            metadata,
            choice_count,
            cancel.clone(),
        )
        .await?;
    if streaming {
        Ok(stream_response(
            generation,
            cancel_on_drop.disarm(),
            TextCompletionStream::new(model, created, choice_count, echo_prefixes),
            include_usage,
            output_count,
        ))
    } else {
        let _cancel_on_drop = cancel_on_drop;
        let mut completion =
            collect_text_completion(generation, model, created, output_count).await?;
        for choice in &mut completion.choices {
            if let Some(Some(prefix)) = echo_prefixes.get(choice.index / choice_count) {
                choice.text.insert_str(0, prefix);
            }
        }
        Ok(Json(completion).into_response())
    }
}
