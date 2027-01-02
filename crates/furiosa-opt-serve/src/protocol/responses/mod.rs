//! Stateless text Responses protocol over the existing generation service and event collector.

use std::{collections::BTreeMap, sync::Arc};

use axum::{
    Json,
    extract::State,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use super::{
    collect::{CollectedGeneration, collect_generations},
    generation::{
        OpenAiSamplingOptions, RequestedToolChoice, StopParam, ToolResponseContext,
        parse_request_id, unix_seconds,
    },
};
use crate::protocol::ChatToolParser;
use crate::{
    http::HttpError,
    request::{GenerateInput, RequestMetadata, ServiceRequest},
    text::{TextProcessor, TextProcessors},
};
mod input;
mod stream;
#[cfg(test)]
mod tests;

#[derive(Deserialize)]
pub(crate) struct ResponsesRequest {
    model: String,
    input: Value,
    instructions: Option<String>,
    max_output_tokens: Option<usize>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<i64>,
    min_tokens: Option<usize>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<std::collections::HashMap<String, f32>>,
    allowed_token_ids: Option<Vec<u32>>,
    chat_template_kwargs: Option<BTreeMap<String, Value>>,
    store: Option<bool>,
    stream: Option<bool>,
    background: Option<bool>,
    tools: Option<Vec<Value>>,
    parallel_tool_calls: Option<bool>,
    tool_choice: Option<Value>,
    text: Option<Value>,
    truncation: Option<String>,
    include: Option<Vec<String>>,
    user: Option<String>,
    request_id: Option<String>,
    adapter: Option<String>,
    stop: Option<StopParam>,
    stop_token_ids: Option<Vec<u32>>,
    include_stop_str_in_output: Option<bool>,
    ignore_eos: Option<bool>,
    skip_special_tokens: Option<bool>,
    // Named refusal also covers future protocol fields instead of silently dropping them.
    #[serde(flatten)]
    unsupported: BTreeMap<String, Value>,
}

#[derive(Clone)]
struct ResponseSettings {
    id: crate::RequestId,
    model: String,
    instructions: Option<String>,
    max_output_tokens: usize,
    user: Option<String>,
    tool_choice: String,
    tools: Vec<Value>,
    parallel_tool_calls: bool,
    tool_context: Option<ToolResponseContext>,
    temperature: f64,
    top_p: f64,
}

impl ResponsesRequest {
    async fn into_generation(
        self,
        parser: Option<ChatToolParser>,
        default_max_output_tokens: usize,
        text_processors: &TextProcessors,
        cancel: &CancellationToken,
    ) -> Result<
        (
            ServiceRequest<GenerateInput>,
            ResponseSettings,
            Arc<TextProcessor>,
            bool,
        ),
        HttpError,
    > {
        if !self.unsupported.is_empty() {
            return Err(HttpError::unsupported_operation(format!(
                "Responses fields are unsupported: {}",
                self.unsupported
                    .keys()
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        // Both pinned vLLM and SGLang schemas default store to true. Require explicit opt-out.
        if self.store != Some(false) {
            return Err(HttpError::unsupported_operation(
                "Responses storage is unavailable; set store to false".into(),
            ));
        }
        if self.background.unwrap_or(false) {
            return Err(HttpError::unsupported_operation(
                "Responses background generation is unsupported".into(),
            ));
        }
        let tool_values = self.tools.unwrap_or_default();
        let tools = input::function_tools(&tool_values)?;
        let tool_choice = match self.tool_choice.as_ref() {
            None => "auto",
            Some(Value::String(choice)) if matches!(choice.as_str(), "none" | "auto") => choice,
            _ => {
                return Err(HttpError::unsupported_operation(
                    "Responses tool_choice supports none or auto; forced calls require constrained generation".into(),
                ));
            }
        }
        .to_owned();
        let choice = if tool_choice == "none" || tools.is_empty() {
            RequestedToolChoice::None
        } else {
            RequestedToolChoice::Auto
        };
        let parallel_tool_calls = self.parallel_tool_calls.unwrap_or(true);
        let tool_context = if !tools.is_empty() && choice != RequestedToolChoice::None {
            Some(ToolResponseContext {
                parser: parser.ok_or_else(|| {
                    HttpError::unsupported_operation(
                        "Responses function tools require a configured model tool parser".into(),
                    )
                })?,
                tools: tools.clone(),
                choice,
                parallel: parallel_tool_calls,
                reasoning: None,
            })
        } else {
            None
        };
        if self
            .text
            .as_ref()
            .is_some_and(|text| text != &json!({"format": {"type": "text"}}))
        {
            return Err(HttpError::unsupported_operation(
                "Responses supports only text.format.type=text".into(),
            ));
        }
        if self
            .truncation
            .as_deref()
            .is_some_and(|value| value != "disabled")
        {
            return Err(HttpError::unsupported_operation(
                "Responses automatic truncation is unsupported".into(),
            ));
        }
        if self
            .include
            .as_ref()
            .is_some_and(|include| !include.is_empty())
        {
            return Err(HttpError::unsupported_operation(
                "Responses include expansions are unsupported".into(),
            ));
        }
        let (temperature, top_p) = (self.temperature.unwrap_or(0.0), self.top_p.unwrap_or(1.0));
        if !temperature.is_finite()
            || temperature < 0.0
            || !top_p.is_finite()
            || !(0.0..=1.0).contains(&top_p)
        {
            return Err(HttpError::invalid_request(
                "invalid Responses sampling controls".into(),
            ));
        }
        if temperature != 0.0 && self.top_k != Some(1) {
            return Err(HttpError::unsupported_operation(
                "Responses uses greedy output; nonzero temperature requires top_k=1".into(),
            ));
        }
        let mut sampling = OpenAiSamplingOptions {
            temperature: self.temperature.map(|value| value as f32),
            top_p: self.top_p.map(|value| value as f32),
            top_k: self.top_k,
            min_p: self.min_p,
            seed: self.seed,
            stop: self.stop,
            include_stop_str_in_output: self.include_stop_str_in_output,
            stop_token_ids: self.stop_token_ids,
            min_tokens: self.min_tokens,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            logit_bias: self.logit_bias,
            allowed_token_ids: self.allowed_token_ids,
            prompt_logprobs: None,
        }
        .into_generation_settings()?;
        sampling.ignore_eos = self.ignore_eos.unwrap_or(false);
        sampling.skip_special_tokens = self.skip_special_tokens.unwrap_or(tool_context.is_none());
        sampling.chat_template_kwargs = self.chat_template_kwargs.unwrap_or_default();
        sampling.validate()?;
        let messages = input::messages(self.input, self.instructions.as_deref())?;
        let prompt = super::input::conversation_prompt(
            messages,
            tool_context.as_ref().map(|context| context.tools.clone()),
        )?;
        let max_output_tokens = self.max_output_tokens.unwrap_or(default_max_output_tokens);
        let prepared = text_processors
            .prepare_generation(&self.model, prompt, max_output_tokens, sampling, cancel)
            .await?;
        let processor = prepared.processor.ok_or_else(|| {
            HttpError::unsupported_operation(
                "Responses requires a configured text processor".into(),
            )
        })?;
        let skip_special_tokens = prepared.skip_special_tokens;
        let input = prepared.input;
        let id = parse_request_id(self.request_id)?;
        let request = ServiceRequest::new(self.model.clone(), input)?.with_metadata(
            RequestMetadata::default()
                .with_id(id.clone())
                .with_tenant(self.user.clone())
                .with_adapter(self.adapter),
        );
        Ok((
            request,
            ResponseSettings {
                id,
                model: self.model,
                instructions: self.instructions,
                max_output_tokens,
                user: self.user,
                tool_choice,
                tools: tool_values,
                parallel_tool_calls,
                tool_context,
                temperature,
                top_p,
            },
            processor,
            skip_special_tokens,
        ))
    }
}

pub(crate) async fn responses(
    State(engine): State<Arc<crate::ServeState>>,
    request: Result<Json<ResponsesRequest>, axum::extract::rejection::JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = crate::http::parse_json(request)?;
    let streaming = wire.stream.unwrap_or(false);
    let parser = engine.text_processors.get(&wire.model)?.tool_parser();
    let thinking_disabled = wire
        .chat_template_kwargs
        .as_ref()
        .and_then(|args| args.get("enable_thinking"))
        .and_then(Value::as_bool)
        == Some(false);
    if !thinking_disabled
        && engine
            .text_processors
            .get(&wire.model)?
            .reasoning_parser()
            .is_some()
    {
        return Err(HttpError::unsupported_operation(
            "Responses reasoning profiles require reasoning-token usage that the generation API does not expose; use Chat Completions",
        ));
    }
    let cancel = CancellationToken::new();
    let (request, settings, processor, skip_special_tokens) = wire
        .into_generation(
            parser,
            engine.config().limits().input.max_output_tokens,
            &engine.text_processors,
            &cancel,
        )
        .await?;
    let created = unix_seconds();
    // Cancellation also covers an interrupted admission future, before a stream is returned.
    let cancel_on_drop = cancel.clone().drop_guard();
    let generation = engine.generate(request, cancel.clone()).await?;
    let generation = crate::http::relay_generation_stream(generation, cancel.clone(), 1);
    let generation = crate::text::detokenize_generation(generation, processor, skip_special_tokens);
    if streaming {
        return Ok(stream::response(
            generation,
            cancel_on_drop,
            settings,
            created,
        ));
    }
    let generated = collect_generations(generation, 1).await?;
    let _cancel_on_drop = cancel_on_drop;
    Ok(Json(settings.finish(generated, created)?).into_response())
}

#[derive(Serialize)]
struct TextResponse {
    id: String,
    object: &'static str,
    created_at: u64,
    model: String,
    status: &'static str,
    error: Option<Value>,
    incomplete_details: Option<Value>,
    output: Vec<Value>,
    usage: Option<Value>,
    instructions: Option<String>,
    max_output_tokens: usize,
    store: bool,
    background: bool,
    previous_response_id: Option<()>,
    reasoning: Option<()>,
    metadata: BTreeMap<String, String>,
    parallel_tool_calls: bool,
    tool_choice: String,
    tools: Vec<Value>,
    temperature: f64,
    top_p: f64,
    text: Value,
    truncation: &'static str,
    service_tier: &'static str,
    user: Option<String>,
}

#[derive(Serialize)]
struct OutputMessage {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    role: &'static str,
    status: &'static str,
    content: Vec<Value>,
}

impl ResponseSettings {
    fn initial(&self, created: u64) -> TextResponse {
        TextResponse {
            id: format!("resp_{}", self.id.as_str()),
            object: "response",
            created_at: created,
            model: self.model.clone(),
            status: "in_progress",
            error: None,
            incomplete_details: None,
            output: Vec::new(),
            usage: None,
            instructions: self.instructions.clone(),
            max_output_tokens: self.max_output_tokens,
            store: false,
            background: false,
            previous_response_id: None,
            reasoning: None,
            metadata: BTreeMap::new(),
            parallel_tool_calls: self.parallel_tool_calls,
            tool_choice: self.tool_choice.clone(),
            tools: self.tools.clone(),
            temperature: self.temperature,
            top_p: self.top_p,
            text: json!({"format": {"type": "text"}}),
            truncation: "disabled",
            service_tier: "default",
            user: self.user.clone(),
        }
    }

    fn finish(
        &self,
        generated: CollectedGeneration,
        created: u64,
    ) -> Result<TextResponse, HttpError> {
        if generated.id != self.id {
            return Err(HttpError::server_error(
                "Responses generation returned a different request ID".into(),
            ));
        }
        let mut choices = generated.choices.into_iter();
        let choice = choices.next().ok_or_else(|| {
            HttpError::server_error("Responses generation returned no choice".into())
        })?;
        let status = match choice.finish_reason {
            "stop" => "completed",
            "length" => "incomplete",
            "tool_calls" if self.tool_context.is_some() => "completed",
            _ => {
                return Err(HttpError::server_error(
                    "Responses requires text output without tool calls".into(),
                ));
            }
        };
        let mut response = self.initial(created);
        response.status = status;
        response.incomplete_details =
            (status == "incomplete").then(|| json!({"reason": "max_output_tokens"}));
        let choice = super::collect::parse_assistant(choice, self.tool_context.as_ref())?;
        if let Some(text) = choice.content {
            response.output.push(json!(OutputMessage {
                id: format!("msg_{}", generated.id.as_str()),
                kind: "message",
                role: "assistant",
                status,
                content: vec![json!({"type": "output_text", "text": text, "annotations": []})],
            }));
        }
        for call in choice.tool_calls {
            response.output.push(
                json!({"id":format!("fc_{}",call.id),"type":"function_call","status":status,
                "call_id":call.id,"name":call.function.name,"arguments":call.function.arguments}),
            );
        }
        response.usage = Some(json!({"input_tokens": generated.usage.prompt_tokens,
                "input_tokens_details": {"cached_tokens": generated.cached_tokens, "cache_write_tokens": 0},
                "output_tokens": generated.usage.completion_tokens,
                "output_tokens_details": {"reasoning_tokens": 0}, "total_tokens": generated.usage.total_tokens}));
        Ok(response)
    }
}
