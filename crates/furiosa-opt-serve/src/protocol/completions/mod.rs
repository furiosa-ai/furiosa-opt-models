//! Chat and text Completions protocols over the generation service.

use std::collections::HashMap;

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    http::HttpError,
    protocol::ChatToolParser,
    request::{GenerateInput, RequestMetadata, ServiceRequest},
    text::TextGenerationStream,
};

use super::{
    collect::{collect_generations, parse_assistant},
    generation::*,
};
use input::{
    chat_echo_prefix, chat_output_constraint, chat_tools, completion_prompts, prompt,
    requested_tool_choice, validate_stream_options,
};
use stream::{ChatCompletionStream, TextCompletionStream, stream_response};

mod input;
mod routes;
mod stream;
pub(crate) use routes::{chat_completions, completions};
// Both pinned Completions schemas default max_tokens to 16.
const COMPLETION_DEFAULT_MAX_TOKENS: usize = 16;

async fn collect_response(
    stream: TextGenerationStream,
    model: String,
    created: u64,
    choice_count: usize,
    tool_context: Option<&ToolResponseContext>,
) -> Result<ChatCompletion, HttpError> {
    let generated = collect_generations(stream, choice_count)
        .await
        .map_err(HttpError::from)?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| {
            let index = choice.index;
            let assistant = parse_assistant(choice, tool_context)?;
            Ok(ChatCompletionChoice {
                index,
                message: AssistantMessage {
                    role: "assistant",
                    reasoning_content: assistant.reasoning_content,
                    content: assistant.content,
                    tool_calls: assistant.tool_calls,
                },
                logprobs: None,
                finish_reason: assistant.finish_reason,
            })
        })
        .collect::<Result<Vec<_>, HttpError>>()?;
    Ok(ChatCompletion {
        id: chat_id(&generated.id),
        object: "chat.completion",
        created,
        model,
        usage: generated.usage,
        choices,
    })
}

async fn collect_text_completion(
    stream: TextGenerationStream,
    model: String,
    created: u64,
    choice_count: usize,
) -> Result<TextCompletion, HttpError> {
    let generated = collect_generations(stream, choice_count)
        .await
        .map_err(HttpError::from)?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| TextCompletionChoice {
            index: choice.index,
            text: choice.text,
            logprobs: None,
            finish_reason: choice.finish_reason,
        })
        .collect();
    Ok(TextCompletion {
        id: completion_id(&generated.id),
        object: "text_completion",
        created,
        model,
        usage: generated.usage,
        choices,
    })
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChatCompletionRequest {
    request_id: Option<String>,
    model: String,
    #[serde(default)]
    adapter: Option<String>,
    messages: Vec<ChatCompletionMessage>,
    chat_template_kwargs: Option<std::collections::BTreeMap<String, Value>>,
    echo: Option<bool>,
    max_tokens: Option<usize>,
    max_completion_tokens: Option<usize>,
    n: Option<usize>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<i64>,
    ignore_eos: Option<bool>,
    skip_special_tokens: Option<bool>,
    stop: Option<StopParam>,
    include_stop_str_in_output: Option<bool>,
    stop_token_ids: Option<Vec<u32>>,
    min_tokens: Option<usize>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<HashMap<String, f32>>,
    allowed_token_ids: Option<Vec<u32>>,
    logprobs: Option<bool>,
    top_logprobs: Option<i64>,
    prompt_logprobs: Option<usize>,
    user: Option<String>,
    response_format: Option<Value>,
    tools: Option<Vec<Value>>,
    tool_choice: Option<Value>,
    #[serde(rename = "parallel_tool_calls")]
    parallel_tool_calls: Option<bool>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ChatResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: ChatJsonSchema },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatJsonSchema {
    name: String,
    description: Option<String>,
    schema: Value,
    strict: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiFunctionTool {
    #[serde(rename = "type")]
    kind: String,
    function: OpenAiFunctionDefinition,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiFunctionDefinition {
    name: String,
    description: Option<String>,
    #[serde(default = "default_tool_parameters")]
    parameters: Value,
    strict: Option<bool>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedToolChoice {
    #[serde(rename = "type")]
    kind: String,
    function: NamedToolFunction,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NamedToolFunction {
    name: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompletionRequest {
    request_id: Option<String>,
    model: String,
    #[serde(default)]
    adapter: Option<String>,
    prompt: CompletionPrompt,
    echo: Option<bool>,
    max_tokens: Option<usize>,
    n: Option<usize>,
    stream: Option<bool>,
    stream_options: Option<StreamOptions>,
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<i64>,
    ignore_eos: Option<bool>,
    skip_special_tokens: Option<bool>,
    stop: Option<StopParam>,
    include_stop_str_in_output: Option<bool>,
    stop_token_ids: Option<Vec<u32>>,
    min_tokens: Option<usize>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<HashMap<String, f32>>,
    allowed_token_ids: Option<Vec<u32>>,
    logprobs: Option<i64>,
    prompt_logprobs: Option<usize>,
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum CompletionPrompt {
    Text(String),
    TokenIds(Vec<u32>),
    TextBatch(Vec<String>),
    TokenIdBatch(Vec<Vec<u32>>),
}

impl CompletionPrompt {
    fn count(&self) -> usize {
        match self {
            Self::Text(_) | Self::TokenIds(_) => 1,
            Self::TextBatch(prompts) => prompts.len(),
            Self::TokenIdBatch(prompts) => prompts.len(),
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatCompletionMessage {
    role: String,
    content: Option<MessageContent>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    tool_call_id: Option<String>,
    #[serde(default)]
    tool_calls: Vec<AssistantToolCallInput>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssistantToolCallInput {
    id: String,
    #[serde(rename = "type")]
    kind: String,
    function: AssistantFunctionCallInput,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AssistantFunctionCallInput {
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<Value>),
}

fn requested_choices(n: Option<usize>) -> Result<usize, crate::http::HttpError> {
    match n.unwrap_or(1) {
        0 => Err(crate::http::HttpError::invalid_request(
            "n must be greater than zero",
        )),
        choices => Ok(choices),
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    include_usage: Option<bool>,
}

#[derive(Serialize)]
struct ChatCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<ChatCompletionChoice>,
    usage: CompletionUsage,
}

#[derive(Serialize)]
struct ChatCompletionChoice {
    index: usize,
    message: AssistantMessage,
    logprobs: Option<()>,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning_content: Option<String>,
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<AssistantToolCall>,
}

#[derive(Serialize)]
struct TextCompletion {
    id: String,
    object: &'static str,
    created: u64,
    model: String,
    choices: Vec<TextCompletionChoice>,
    usage: CompletionUsage,
}

#[derive(Serialize)]
struct TextCompletionChoice {
    index: usize,
    text: String,
    logprobs: Option<()>,
    finish_reason: &'static str,
}

fn chat_id(id: &RequestId) -> String {
    format!("chatcmpl-{}", id.as_str())
}

fn completion_id(id: &RequestId) -> String {
    format!("cmpl-{}", id.as_str())
}

#[cfg(test)]
mod tests;
