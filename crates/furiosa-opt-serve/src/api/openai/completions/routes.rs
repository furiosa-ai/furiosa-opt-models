//! OpenAI routes translate wire requests into typed service calls.

use super::*;
use std::sync::Arc;
use axum::Json;

pub(crate) async fn chat_completions(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    request: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let body = crate::api::http::parse_json(request)?;
    let (wire, routing) = parse_chat_completion(body)?;
    chat_completions_inner(engine, wire, routing).await
}

struct ChatRoutingContext {
    prompt_token_ids: Vec<u32>,
    cache_salt: String,
}

fn parse_chat_completion(
    mut body: Value,
) -> Result<(ChatCompletionRequest, Option<ChatRoutingContext>), ServeError> {
    let object = body
        .as_object_mut()
        .ok_or_else(|| ServeError::InvalidRequest("chat request must be a JSON object".into()))?;
    let llmd_routing = parse_llmd_routing(object)?;
    let routing = llmd_routing.map(|(prompt_token_ids, cache_salt)| ChatRoutingContext {
        prompt_token_ids,
        cache_salt,
    });
    let request: ChatCompletionRequest = serde_json::from_value(body)?;
    Ok((request, routing))
}

#[derive(serde::Serialize)]
pub(crate) struct TokenizedChatPrompt {
    prompt_token_ids: Vec<u32>,
}

/// Render text chat before replica selection so routing and generation use the
/// same prompt token IDs.
pub(crate) async fn tokenize_chat_completion(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    request: Result<Json<Value>, axum::extract::rejection::JsonRejection>,
) -> Result<Json<TokenizedChatPrompt>, ServeError> {
    let body = crate::api::http::parse_json(request)?;
    let wire: ChatCompletionRequest = serde_json::from_value(body)?;
    if wire.adapter.is_some() || wire.tools.as_ref().is_some_and(|tools| !tools.is_empty()) {
        return Err(ServeError::Unsupported(
            "preselection tokenization currently supports text chat without adapters or tools"
                .into(),
        ));
    }
    let prompt = prompt(wire.messages, None)?;
    let sampling = SamplingConfig {
        chat_template_kwargs: wire.chat_template_kwargs.unwrap_or_default(),
        ..SamplingConfig::default()
    };
    let input = GenerateInput::new(prompt, 1, sampling)?;
    let prompt_token_ids = engine.prepare_prompt(&wire.model, input).await?;
    Ok(Json(TokenizedChatPrompt { prompt_token_ids }))
}

fn parse_llmd_routing(
    object: &mut serde_json::Map<String, Value>,
) -> Result<Option<(Vec<u32>, String)>, ServeError> {
    let cache_salt = object.remove("cache_salt");
    let transfer = object.remove("kv_transfer_params");
    if cache_salt.is_none() && transfer.is_none() {
        return Ok(None);
    }
    let cache_salt = cache_salt
        .and_then(|value| value.as_str().map(str::to_owned))
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            ServeError::InvalidRequest("llm-d cache_salt must be a nonempty string".into())
        })?;
    let mut transfer = transfer
        .and_then(|value| value.as_object().cloned())
        .ok_or_else(|| {
            ServeError::InvalidRequest(
                "llm-d routing requires kv_transfer_params.prompt_token_ids".into(),
            )
        })?;
    if transfer.len() != 1 {
        return Err(ServeError::InvalidRequest(
            "furiosa-opt-serve accepts only prompt_token_ids in kv_transfer_params".into(),
        ));
    }
    let token_ids: Vec<u32> =
        serde_json::from_value(transfer.remove("prompt_token_ids").ok_or_else(|| {
            ServeError::InvalidRequest(
                "llm-d routing requires kv_transfer_params.prompt_token_ids".into(),
            )
        })?)?;
    if token_ids.is_empty() {
        return Err(ServeError::InvalidRequest(
            "llm-d prompt_token_ids must not be empty".into(),
        ));
    }
    Ok(Some((token_ids, cache_salt)))
}

async fn chat_completions_inner(
    engine: Arc<ServingEngine>,
    wire: ChatCompletionRequest,
    routing: Option<ChatRoutingContext>,
) -> Result<Response, ServeError> {
    if routing
        .as_ref()
        .is_some_and(|routing| wire.user.as_deref().unwrap_or("default") != routing.cache_salt)
    {
        return Err(ServeError::InvalidRequest(
            "llm-d cache_salt must match the request user tenant".into(),
        ));
    }
    if wire.logprobs.unwrap_or(false)
        || wire.top_logprobs.is_some_and(|value| value != 0)
        || wire.prompt_logprobs.is_some()
    {
        return Err(ServeError::Unsupported(
            "logprobs are unsupported by this greedy frontend".into(),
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
            "structured generation is unsupported by this greedy frontend".into(),
        ));
    }
    let prompt = match routing
        .as_ref()
        .map(|routing| routing.prompt_token_ids.clone())
    {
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
    let llmd_cache_salt = routing.map(|routing| routing.cache_salt);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn chat_body() -> Value {
        serde_json::json!({
            "model": "model-alias",
            "messages": [{"role": "user", "content": "hello"}],
            "stream": true,
        })
    }

    #[test]
    fn ordinary_chat_body_uses_the_standard_request_without_routing_context() {
        let (request, routing) = parse_chat_completion(chat_body()).unwrap();
        assert_eq!(request.model, "model-alias");
        assert!(routing.is_none());
    }

    #[test]
    fn llmd_fields_are_optional_on_the_standard_chat_route() {
        let mut body = chat_body();
        body.as_object_mut().unwrap().extend([
            ("cache_salt".into(), Value::String("tenant-a".into())),
            (
                "kv_transfer_params".into(),
                serde_json::json!({"prompt_token_ids": [11, 12, 13]}),
            ),
        ]);
        let (request, routing) = parse_chat_completion(body).unwrap();
        let routing = routing.unwrap();
        assert_eq!(request.model, "model-alias");
        assert_eq!(routing.prompt_token_ids, [11, 12, 13]);
        assert_eq!(routing.cache_salt, "tenant-a");
    }

    #[test]
    fn chat_route_rejects_partial_llmd_routing_context() {
        let mut partial = chat_body();
        partial
            .as_object_mut()
            .unwrap()
            .insert("cache_salt".into(), Value::String("tenant-a".into()));
        assert!(parse_chat_completion(partial).is_err());
    }

    #[test]
    fn unrecognized_public_fields_remain_rejected() {
        let mut body = chat_body();
        body.as_object_mut()
            .unwrap()
            .insert("prompt_token_ids".into(), serde_json::json!([11, 12, 13]));
        assert!(parse_chat_completion(body).is_err());
    }

    #[test]
    fn tokenize_response_exposes_only_prompt_token_ids() {
        let response = TokenizedChatPrompt {
            prompt_token_ids: vec![11, 12, 13],
        };
        assert_eq!(
            serde_json::to_value(response).unwrap(),
            serde_json::json!({"prompt_token_ids": [11, 12, 13]})
        );
    }
}

pub(crate) async fn completions(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    request: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = crate::api::http::parse_json(request)?;
    if wire.logprobs.is_some() || wire.prompt_logprobs.is_some() {
        return Err(ServeError::Unsupported(
            "logprobs are unsupported by this greedy frontend".into(),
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
