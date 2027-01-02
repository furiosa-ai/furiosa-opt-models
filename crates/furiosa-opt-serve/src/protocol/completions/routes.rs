//! OpenAI routes translate wire requests into typed service calls.

use super::*;
use crate::http::HttpError;
use futures_util::StreamExt;
use std::sync::Arc;

fn owned_choice_stream(
    state: Arc<crate::http::HttpState>,
    request: ServiceRequest<GenerateInput>,
    choices: usize,
    cancel: CancellationToken,
) -> crate::GenerationStream {
    Box::pin(async_stream::stream! {
        let mut generation = match state.engine.generate_choices(request, choices, cancel).await {
            Ok(generation) => generation,
            Err(error) => {
                yield Err(error);
                return;
            }
        };
        while let Some(event) = generation.next().await {
            yield event;
        }
    })
}

fn owned_prompt_batch_stream(
    state: Arc<crate::http::HttpState>,
    model: String,
    prompts: Vec<GenerateInput>,
    metadata: RequestMetadata,
    choices_per_prompt: usize,
    cancel: CancellationToken,
) -> crate::GenerationStream {
    Box::pin(async_stream::stream! {
        let mut generation = match state.engine.generate_prompt_batch(
            model,
            prompts,
            metadata,
            choices_per_prompt,
            cancel,
        ).await {
            Ok(generation) => generation,
            Err(error) => {
                yield Err(error);
                return;
            }
        };
        while let Some(event) = generation.next().await {
            yield event;
        }
    })
}

pub(crate) async fn chat_completions(
    axum::extract::State(state): axum::extract::State<Arc<crate::http::HttpState>>,
    request: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = crate::http::parse_json(request)?;
    if wire.logprobs.unwrap_or(false)
        || wire.top_logprobs.is_some_and(|value| value != 0)
        || wire.prompt_logprobs.is_some()
    {
        return Err(HttpError::unsupported_operation(
            "logprobs are unsupported by this greedy serving engine",
        )
        .into());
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
        state.text_processors.get(&wire.model)?.reasoning_parser()
    };
    let tool_context = if !tools.is_empty() && tool_choice != RequestedToolChoice::None {
        let parser = state
            .text_processors
            .get(&wire.model)?
            .tool_parser()
            .ok_or_else(|| {
                HttpError::unsupported_operation(format!(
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
    let mut structured_output_requested = chat_output_constraint(wire.response_format.as_ref())?;
    if tool_context
        .as_ref()
        .is_some_and(|context| !context.tools.is_empty())
    {
        if structured_output_requested {
            return Err(HttpError::invalid_request(
                "response_format cannot be combined with active tools",
            )
            .into());
        }
        if wire.echo.unwrap_or(false) {
            return Err(
                HttpError::invalid_request("echo cannot be combined with active tools").into(),
            );
        }
        if matches!(
            tool_context.as_ref().map(|context| &context.choice),
            Some(RequestedToolChoice::Required | RequestedToolChoice::Named(_))
        ) {
            structured_output_requested = true;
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
    .into_generation_settings()?;
    sampling.ignore_eos = wire.ignore_eos.unwrap_or(false);
    sampling.skip_special_tokens = wire.skip_special_tokens.unwrap_or(tool_context.is_none());
    sampling.chat_template_kwargs = wire.chat_template_kwargs.unwrap_or_default();

    if structured_output_requested {
        return Err(HttpError::unsupported_operation(
            "structured generation is unsupported by this greedy serving engine",
        )
        .into());
    }
    let prompt = prompt(
        wire.messages,
        tool_context
            .as_ref()
            .filter(|context| !context.tools.is_empty())
            .map(|context| context.tools.clone()),
    )?;
    let max_output_tokens = match (wire.max_tokens, wire.max_completion_tokens) {
        (Some(old), Some(new)) if old != new => {
            return Err(HttpError::invalid_request(
                "max_tokens and max_completion_tokens must agree when both are set",
            )
            .into());
        }
        (_, Some(new)) => new,
        (Some(old), None) => old,
        (None, None) => state.engine.config().limits().input.max_output_tokens,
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
    let cancel_on_drop = cancel.clone().drop_guard();
    let prepared = state
        .text_processors
        .prepare_generation(&model, prompt, max_output_tokens, sampling, &cancel)
        .await?;
    let processor = prepared.processor.ok_or_else(|| {
        HttpError::unsupported_operation("chat completions require a configured text processor")
    })?;
    let skip_special_tokens = prepared.skip_special_tokens;
    let input = prepared.input;
    let request = ServiceRequest::new(model.clone(), input)?.with_metadata(
        RequestMetadata::default()
            .with_id(request_id)
            .with_tenant(wire.user)
            .with_adapter(wire.adapter),
    );
    let created = unix_seconds();
    let generation = owned_choice_stream(state, request, choice_count, cancel.clone());
    let generation = crate::http::relay_generation_stream(generation, cancel.clone(), choice_count);
    let generation = crate::text::detokenize_generation(generation, processor, skip_special_tokens);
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
    axum::extract::State(state): axum::extract::State<Arc<crate::http::HttpState>>,
    request: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = crate::http::parse_json(request)?;
    if wire.logprobs.is_some() || wire.prompt_logprobs.is_some() {
        return Err(HttpError::unsupported_operation(
            "logprobs are unsupported by this greedy serving engine",
        )
        .into());
    }
    let request_id = parse_request_id(wire.request_id)?;
    let choice_count = requested_choices(wire.n)?;
    let echo = wire.echo.unwrap_or(false);
    let streaming = wire.stream.unwrap_or(false);
    validate_stream_options(wire.stream_options.as_ref(), streaming)?;
    let prompt_count = wire.prompt.count();
    let output_count = state
        .engine
        .validate_prompt_batch_bounds(prompt_count, choice_count)?;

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
    .into_generation_settings()?;
    sampling.ignore_eos = wire.ignore_eos.unwrap_or(false);
    sampling.skip_special_tokens = wire.skip_special_tokens.unwrap_or(true);

    let prompts = completion_prompts(wire.prompt, echo)?;

    let include_usage = wire
        .stream_options
        .as_ref()
        .and_then(|options| options.include_usage)
        .unwrap_or(false);
    let model = wire.model;
    let max_output_tokens = wire.max_tokens.unwrap_or(COMPLETION_DEFAULT_MAX_TOKENS);
    let text_processor = state.text_processors.get(&model)?;
    let processor = text_processor.processor_handle();
    let skip_special_tokens = sampling.skip_special_tokens;
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let mut prepared_prompts = Vec::with_capacity(prompts.len());
    let mut echo_prefixes = Vec::with_capacity(prompts.len());
    for (prompt, requested_prefix) in prompts {
        let prepared = state
            .text_processors
            .prepare_generation(&model, prompt, max_output_tokens, sampling.clone(), &cancel)
            .await?;
        let echo_prefix = match requested_prefix {
            Some(prefix) => Some(prefix),
            None if echo => Some(
                processor.detokenize_tokens(prepared.input.prompt_tokens(), skip_special_tokens)?,
            ),
            None => None,
        };
        echo_prefixes.push(echo_prefix);
        prepared_prompts.push(prepared);
    }
    let metadata = RequestMetadata::default()
        .with_id(request_id)
        .with_tenant(wire.user)
        .with_adapter(wire.adapter);
    let created = unix_seconds();
    let generation = owned_prompt_batch_stream(
        state,
        model.clone(),
        prepared_prompts
            .into_iter()
            .map(|prepared| prepared.input)
            .collect(),
        metadata,
        choice_count,
        cancel.clone(),
    );
    let generation = crate::http::relay_generation_stream(generation, cancel.clone(), output_count);
    let generation = crate::text::detokenize_generation(generation, processor, skip_special_tokens);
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
