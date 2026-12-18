//! OpenAI routes translate wire requests into typed service calls.

use super::*;

pub(crate) async fn chat_completions(
    axum::extract::State(engine): axum::extract::State<ServeEngine>,
    request: Result<Json<ChatCompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = crate::api::http::parse_json(request)?;
    let request_id = parse_request_id(wire.request_id)?;
    let echo_prefix = chat_echo_prefix(&wire.messages, wire.echo.unwrap_or(false))?;
    let tools = chat_tools(wire.tools.clone())?;
    let tool_choice = requested_tool_choice(wire.tool_choice.as_ref(), &tools)?;
    let tool_context = if !tools.is_empty() && tool_choice != RequestedToolChoice::None {
        let parser = engine.chat_tool_parser(&wire.model)?.ok_or_else(|| {
            ServeError::Unsupported(format!(
                "model {:?} has no configured chat tool parser",
                wire.model
            ))
        })?;
        if parser != ChatToolParser::OpenAiJson {
            return Err(ServeError::Unsupported(
                "configured chat tool parser is not supported by this adapter".into(),
            ));
        }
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
        })
    } else {
        None
    };
    let mut output_constraint = chat_output_constraint(wire.response_format.as_ref())?;
    if tool_context.is_some() {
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
        if wire.logprobs.unwrap_or(false) {
            return Err(ServeError::Unsupported(
                "logprobs are unavailable for buffered tool-call parsing".into(),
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
    let prompt_logprobs = wire.prompt_logprobs;
    let include_prompt_logprobs = prompt_logprobs.is_some();
    let logprobs = wire.logprobs.unwrap_or(false);
    let top_logprobs = wire.top_logprobs.unwrap_or(0);
    if top_logprobs < -1 {
        return Err(ServeError::InvalidRequest(
            "top_logprobs must be at least -1".into(),
        ));
    }
    if top_logprobs != 0 && !logprobs {
        return Err(ServeError::InvalidRequest(
            "nonzero top_logprobs requires logprobs=true".into(),
        ));
    }
    if top_logprobs == -1 {
        return Err(ServeError::Unsupported(format!(
            "unbounded top_logprobs exceeds the maximum of {}",
            crate::sampling::MAX_LOGPROB_COUNT
        )));
    }
    if top_logprobs > crate::sampling::MAX_LOGPROB_COUNT as i64 {
        return Err(ServeError::InvalidRequest(format!(
            "top_logprobs cannot exceed {}",
            crate::sampling::MAX_LOGPROB_COUNT
        )));
    }

    let media_url_fetcher = engine.media_url_fetcher(&wire.model)?;
    let prompt = prompt(
        wire.messages,
        tool_context.as_ref().map(|context| context.tools.clone()),
        engine.max_media_bytes(),
        media_url_fetcher.as_ref(),
    )
    .await?;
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
    let sampling = OpenAiSamplingOptions {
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
        prompt_logprobs,
    }
    .into_engine_config(logprobs.then_some(top_logprobs as usize))?;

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
    let request = ServiceRequest::new(model.clone(), input)?.with_metadata(
        RequestMetadata::default()
            .with_id(request_id)
            .with_tenant(wire.user),
    );
    let created = unix_seconds();
    let generation = engine
        .generate_choices(request, choice_count, cancel.clone())
        .await?;
    if streaming {
        Ok(stream_response(
            generation,
            cancel.clone(),
            ChatCompletionStream::new(
                model,
                created,
                logprobs,
                include_prompt_logprobs,
                choice_count,
                echo_prefix,
                tool_context.clone(),
            ),
            include_usage,
            choice_count,
        ))
    } else {
        let _cancel_on_drop = cancel.clone().drop_guard();
        let mut completion = collect_response(
            generation,
            model,
            created,
            logprobs,
            include_prompt_logprobs,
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
    axum::extract::State(engine): axum::extract::State<ServeEngine>,
    request: Result<Json<CompletionRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = crate::api::http::parse_json(request)?;
    let request_id = parse_request_id(wire.request_id)?;
    let choice_count = requested_choices(wire.n)?;
    let echo = wire.echo.unwrap_or(false);
    if echo && wire.logprobs.is_some() {
        return Err(ServeError::Unsupported(
            "completion echo with chosen-token logprobs requires prompt-logit output".into(),
        ));
    }
    let prompt_logprobs = wire.prompt_logprobs;
    let include_prompt_logprobs = prompt_logprobs.is_some();
    if let Some(logprobs) = wire.logprobs {
        if logprobs < -1 {
            return Err(ServeError::InvalidRequest(
                "logprobs must be non-negative or -1".into(),
            ));
        }
        if logprobs == -1 {
            return Err(ServeError::Unsupported(format!(
                "unbounded completion logprobs exceeds the maximum of {}",
                crate::sampling::MAX_LOGPROB_COUNT
            )));
        }
        if logprobs > crate::sampling::MAX_LOGPROB_COUNT as i64 {
            return Err(ServeError::InvalidRequest(format!(
                "completion logprobs cannot exceed {}",
                crate::sampling::MAX_LOGPROB_COUNT
            )));
        }
    }
    let streaming = wire.stream.unwrap_or(false);
    validate_stream_options(wire.stream_options.as_ref(), streaming)?;
    let prompt_count = wire.prompt.count();
    let output_count = engine.validate_prompt_batch_bounds(prompt_count, choice_count)?;

    let prompts = completion_prompts(wire.prompt, echo)?;
    let sampling = OpenAiSamplingOptions {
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
        prompt_logprobs,
    }
    .into_engine_config(
        wire.logprobs
            .map(|logprobs| usize::try_from(logprobs).expect("validated non-negative logprobs")),
    )?;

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
        .with_tenant(wire.user);
    let created = unix_seconds();
    let cancel = CancellationToken::new();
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
            cancel.clone(),
            TextCompletionStream::new(
                model,
                created,
                wire.logprobs.is_some(),
                include_prompt_logprobs,
                choice_count,
                echo_prefixes,
            ),
            include_usage,
            output_count,
        ))
    } else {
        let _cancel_on_drop = cancel.clone().drop_guard();
        let mut completion = collect_text_completion(
            generation,
            model,
            created,
            wire.logprobs.is_some(),
            include_prompt_logprobs,
            output_count,
        )
        .await?;
        for choice in &mut completion.choices {
            if let Some(Some(prefix)) = echo_prefixes.get(choice.index / choice_count) {
                choice.text.insert_str(0, prefix);
            }
        }
        Ok(Json(completion).into_response())
    }
}
