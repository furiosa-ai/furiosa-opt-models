//! OpenAI wire DTOs and shared helpers for the Rust generation API.

use std::{
    collections::HashMap,
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{
    Json,
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    config::ChatToolParser,
    error::ServeError,
    service::ServeEngine,
    types::{
        ChatToolDefinition, FinishReason, GenerateInput, GenerationConstraint, ImageDetail,
        LogitsSamplerConfig, RequestMetadata, SamplingConfig, ServiceRequest,
    },
};

const VLLM_COMPLETION_DEFAULT_MAX_TOKENS: usize = 16;

mod collect;
mod input;
mod routes;
mod stream;

pub(crate) use routes::{chat_completions, completions};

use collect::{collect_response, collect_text_completion};
use input::{
    chat_echo_prefix, chat_output_constraint, chat_tools, completion_prompts, prompt,
    requested_tool_choice, validate_stream_options,
};
use stream::{ChatCompletionStream, TextCompletionStream, stream_response};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ChatCompletionRequest {
    request_id: Option<String>,
    model: String,
    messages: Vec<ChatCompletionMessage>,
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

#[derive(Clone, Debug, Eq, PartialEq)]
enum RequestedToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

#[derive(Clone)]
struct ToolResponseContext {
    parser: ChatToolParser,
    tools: Vec<ChatToolDefinition>,
    choice: RequestedToolChoice,
    parallel: bool,
}

#[derive(Serialize)]
struct AssistantToolCall {
    id: String,
    #[serde(rename = "type")]
    kind: &'static str,
    function: AssistantToolFunction,
}

#[derive(Serialize)]
struct AssistantToolFunction {
    name: String,
    arguments: String,
}

fn default_tool_parameters() -> Value {
    json!({"type": "object"})
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct CompletionRequest {
    request_id: Option<String>,
    model: String,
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

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum ChatContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        image_url: ChatImageUrl,
    },
    AudioUrl {
        audio_url: ChatAudioUrl,
    },
    VideoUrl {
        video_url: ChatVideoUrl,
    },
    InputAudio {
        input_audio: ChatInputAudio,
    },
    /// Timestamped frame extension for native Furiosa video-conditioned models.
    Video {
        frames: Vec<ChatVideoFrame>,
        #[serde(default)]
        audio: Option<ChatAudioPayload>,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatImageUrl {
    url: String,
    #[serde(default)]
    detail: Option<ImageDetail>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatInputAudio {
    data: String,
    format: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatAudioUrl {
    url: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatVideoUrl {
    url: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatAudioPayload {
    data: String,
    mime_type: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ChatVideoFrame {
    timestamp_ms: u64,
    data: String,
    mime_type: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum StopParam {
    One(String),
    Many(Vec<String>),
}

struct OpenAiSamplingOptions {
    temperature: Option<f32>,
    top_p: Option<f32>,
    top_k: Option<usize>,
    min_p: Option<f32>,
    seed: Option<i64>,
    stop: Option<StopParam>,
    include_stop_str_in_output: Option<bool>,
    stop_token_ids: Option<Vec<u32>>,
    min_tokens: Option<usize>,
    repetition_penalty: Option<f32>,
    presence_penalty: Option<f32>,
    frequency_penalty: Option<f32>,
    logit_bias: Option<HashMap<String, f32>>,
    allowed_token_ids: Option<Vec<u32>>,
    prompt_logprobs: Option<usize>,
}

impl OpenAiSamplingOptions {
    fn into_engine_config(self, logprobs: Option<usize>) -> Result<SamplingConfig, ServeError> {
        // vLLM v0.31.0 defaults to temperature=1, top_p=1, no top-k/min-p filter, and zero penalties.
        // Its signed int64 seed keeps the same two's-complement bits in the engine's u64 RNG.
        let mut logit_bias = HashMap::new();
        for (token, bias) in self.logit_bias.unwrap_or_default() {
            let token = token.parse::<u32>().map_err(|_| {
                ServeError::InvalidRequest(format!("logit_bias key {token:?} is not a token ID"))
            })?;
            logit_bias.insert(token, bias);
        }
        let stop = match self.stop {
            Some(StopParam::One(stop)) => vec![stop],
            Some(StopParam::Many(stops)) => stops,
            None => Vec::new(),
        };
        let sampling = SamplingConfig {
            sampler: LogitsSamplerConfig {
                seed: self.seed.map(|seed| seed as u64),
                min_tokens: self.min_tokens.unwrap_or(0),
                temperature: self.temperature.unwrap_or(1.0),
                top_p: self.top_p.unwrap_or(1.0),
                top_k: self.top_k.filter(|top_k| *top_k > 0),
                min_p: self.min_p.filter(|min_p| *min_p > 0.0),
                stop_token_ids: self.stop_token_ids.unwrap_or_default(),
                repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
                presence_penalty: self.presence_penalty.unwrap_or(0.0),
                frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
                logit_bias,
                allowed_token_ids: self.allowed_token_ids,
                logprobs,
            },
            stop,
            include_stop_str_in_output: self.include_stop_str_in_output.unwrap_or(false),
            prompt_logprobs: self.prompt_logprobs,
        };
        Ok(sampling)
    }
}

fn requested_choices(n: Option<usize>) -> Result<usize, ServeError> {
    match n.unwrap_or(1) {
        0 => Err(ServeError::InvalidRequest(
            "n must be greater than zero".into(),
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
    logprobs: Option<ChatCompletionLogprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_logprobs: Option<Vec<Option<TokenLogprob>>>,
    finish_reason: &'static str,
}

#[derive(Serialize)]
struct AssistantMessage {
    role: &'static str,
    content: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tool_calls: Vec<AssistantToolCall>,
}

#[derive(Serialize)]
struct ChatCompletionLogprobs {
    content: Vec<TokenLogprob>,
}

#[derive(Serialize)]
struct TokenLogprob {
    token: String,
    logprob: f32,
    bytes: Vec<u8>,
    top_logprobs: Vec<Value>,
}

#[derive(Serialize)]
struct CompletionUsage {
    prompt_tokens: usize,
    completion_tokens: usize,
    total_tokens: usize,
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
    logprobs: Option<TextCompletionLogprobs>,
    #[serde(skip_serializing_if = "Option::is_none")]
    prompt_logprobs: Option<Vec<Option<TokenLogprob>>>,
    finish_reason: &'static str,
}

#[derive(Clone, Serialize)]
struct TextCompletionLogprobs {
    text_offset: Vec<usize>,
    token_logprobs: Vec<Option<f32>>,
    tokens: Vec<String>,
    top_logprobs: Vec<HashMap<String, f32>>,
}

fn chat_id(id: &RequestId) -> String {
    format!("chatcmpl-{}", id.as_str())
}

fn completion_id(id: &RequestId) -> String {
    format!("cmpl-{}", id.as_str())
}

fn parse_request_id(value: Option<String>) -> Result<RequestId, ServeError> {
    match value {
        Some(value) => {
            RequestId::parse(value).map_err(|error| ServeError::InvalidRequest(error.to_string()))
        }
        None => Ok(RequestId::new()),
    }
}

fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

fn finish_reason_name(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
    }
}

#[cfg(test)]
mod wire_conformance_fixtures {
    use super::input::{MediaByteBudget, chat_content_part};
    use super::*;
    use crate::RequestId;
    use crate::{
        service::GenerationStream,
        types::{AudioInputTask, ContentPart, GenerationEvent, MediaInput, Prompt},
    };
    use axum::http::header;
    use serde_json::Value;
    use std::time::Duration;

    const CHAT_REQUEST: &str = include_str!("../../../fixtures/http/chat-completions.request.json");
    const CHAT_RESPONSE: &str =
        include_str!("../../../fixtures/http/chat-completions.response.json");
    const CHAT_STREAM: &str = include_str!("../../../fixtures/http/chat-completions.sse.json");
    const COMPLETION_REQUEST: &str =
        include_str!("../../../fixtures/http/completions.request.json");
    const COMPLETION_RESPONSE: &str =
        include_str!("../../../fixtures/http/completions.response.json");
    const COMPLETION_STREAM: &str = include_str!("../../../fixtures/http/completions.sse.json");

    async fn unbounded_chat_content_part(part: Value) -> Result<ContentPart, ServeError> {
        let mut media_budget = MediaByteBudget::new(usize::MAX);
        chat_content_part(part, &mut media_budget, None).await
    }

    #[tokio::test]
    async fn chat_media_parts_map_to_ordered_native_prompt_values() {
        let image = unbounded_chat_content_part(json!({
            "type": "image_url",
            "image_url": {
                "url": "data:image/png;base64,AQI=",
                "detail": "auto"
            }
        }))
        .await
        .unwrap();
        assert!(matches!(image, ContentPart::ImageWithDetail {
                input: MediaInput { bytes, mime_type },
                detail: ImageDetail::Auto,
            }
            if bytes == [1, 2] && mime_type == "image/png"));

        let audio = unbounded_chat_content_part(json!({
            "type": "input_audio",
            "input_audio": { "data": "AwQ=", "format": "wav" }
        }))
        .await
        .unwrap();
        assert!(matches!(audio, ContentPart::Audio {
            input: MediaInput { bytes, mime_type },
            task: AudioInputTask::Perception,
        } if bytes == [3, 4] && mime_type == "audio/wav"));

        let video_url = unbounded_chat_content_part(json!({
            "type": "video_url",
            "video_url": { "url": "data:video/mp4;base64,Cwg=" }
        }))
        .await
        .unwrap();
        assert!(matches!(video_url, ContentPart::VideoContainer(
            MediaInput { bytes, mime_type }
        ) if bytes == [11, 8] && mime_type == "video/mp4"));

        let video = unbounded_chat_content_part(json!({
            "type": "video",
            "frames": [
                { "timestamp_ms": 250, "data": "BQY=", "mime_type": "image/jpeg" },
                { "timestamp_ms": 500, "data": "Bwg=", "mime_type": "image/jpeg" }
            ],
            "audio": { "data": "CQo=", "mime_type": "audio/wav" }
        }))
        .await
        .unwrap();
        let ContentPart::Video { frames, audio } = video else {
            panic!("typed video input did not map to native video content");
        };
        assert_eq!(frames.len(), 2);
        assert_eq!(frames[0].timestamp, Duration::from_millis(250));
        assert_eq!(frames[1].timestamp, Duration::from_millis(500));
        assert!(audio.is_some_and(|audio| audio.bytes == [9, 10]));
    }

    #[tokio::test]
    async fn chat_media_parts_require_model_allowlists_for_remote_urls() {
        assert!(matches!(
            unbounded_chat_content_part(json!({
                "type": "image_url",
                "image_url": { "url": "https://example.com/image.png" }
            }))
            .await,
            Err(ServeError::Unsupported(_))
        ));
        assert!(matches!(
            unbounded_chat_content_part(json!({
                "type": "video_url",
                "video_url": { "url": "https://example.com/video.mp4" }
            }))
            .await,
            Err(ServeError::Unsupported(_))
        ));
        let mut media_budget = MediaByteBudget::new(1);
        assert!(matches!(
            chat_content_part(
                json!({
                    "type": "video_url",
                    "video_url": { "url": "data:video/mp4;base64,Cwg=" }
                }),
                &mut media_budget,
                None,
            )
            .await,
            Err(ServeError::RequestTooLarge(_))
        ));
        assert_eq!(media_budget.remaining(), 1);
        assert!(matches!(
            unbounded_chat_content_part(json!({
                "type": "video",
                "frames": [
                    { "timestamp_ms": 500, "data": "AQ==", "mime_type": "image/png" },
                    { "timestamp_ms": 250, "data": "Ag==", "mime_type": "image/png" }
                ]
            }))
            .await,
            Err(ServeError::InvalidRequest(_))
        ));
    }

    #[tokio::test]
    async fn pinned_chat_request_fixture_maps_wire_fields_to_shared_generation_input() {
        let fixture: Value = serde_json::from_str(CHAT_REQUEST).unwrap();
        let request: ChatCompletionRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let expected = &fixture["expected"];

        assert_eq!(request.model, expected["model"].as_str().unwrap());
        assert_eq!(requested_choices(request.n).unwrap(), 2);
        assert_eq!(request.max_tokens, Some(8));
        assert_eq!(request.max_completion_tokens, Some(8));
        assert_eq!(request.stream, Some(true));
        assert_eq!(
            request.stream_options.as_ref().unwrap().include_usage,
            Some(true)
        );
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
        assert!(request.tools.as_ref().unwrap().is_empty());
        assert_eq!(request.tool_choice, Some(json!("none")));

        let prompt = prompt(request.messages, None, usize::MAX, None)
            .await
            .unwrap();
        let Prompt::Chat(messages) = prompt else {
            panic!("chat request did not produce chat prompt");
        };
        assert_eq!(messages.len(), 2);
        assert_eq!(messages[0].role, "system");
        assert_eq!(messages[1].role, "user");
        assert!(
            matches!(&messages[0].content[0], ContentPart::Text(text) if text == "Be concise.")
        );
        assert!(matches!(&messages[1].content[0], ContentPart::Text(text) if text == "Hello."));

        let sampling = OpenAiSamplingOptions {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            min_p: request.min_p,
            seed: request.seed,
            stop: request.stop,
            include_stop_str_in_output: request.include_stop_str_in_output,
            stop_token_ids: request.stop_token_ids,
            min_tokens: request.min_tokens,
            repetition_penalty: request.repetition_penalty,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            logit_bias: request.logit_bias,
            allowed_token_ids: request.allowed_token_ids,
            prompt_logprobs: request.prompt_logprobs,
        }
        .into_engine_config(
            request
                .logprobs
                .unwrap_or(false)
                .then_some(request.top_logprobs.unwrap_or(0) as usize),
        )
        .unwrap();
        assert_eq!(sampling.sampler.seed, Some((-7_i64) as u64));
        assert_eq!(sampling.sampler.min_tokens, 2);
        assert_eq!(sampling.sampler.temperature, 0.7);
        assert_eq!(sampling.sampler.top_p, 0.9);
        assert_eq!(sampling.sampler.top_k, Some(40));
        assert_eq!(sampling.sampler.min_p, Some(0.05));
        assert_eq!(sampling.stop, ["<stop>"]);
        assert_eq!(sampling.sampler.stop_token_ids, [2]);
        assert_eq!(sampling.sampler.repetition_penalty, 1.1);
        assert_eq!(sampling.sampler.presence_penalty, 0.2);
        assert_eq!(sampling.sampler.frequency_penalty, 0.3);
        assert_eq!(sampling.sampler.logit_bias.get(&42), Some(&-1.5));
        assert_eq!(sampling.sampler.logprobs, Some(3));
        assert_eq!(sampling.prompt_logprobs, Some(2));

        let expected_sampling = serde_json::to_value(sampling).unwrap();
        assert_eq!(expected_sampling, expected["sampling"]);
    }

    #[test]
    fn chat_request_fixture_rejects_unknown_fields() {
        let fixture: Value = serde_json::from_str(CHAT_REQUEST).unwrap();
        let mut request = fixture["request"].clone();
        request["future_field"] = json!(true);
        assert!(serde_json::from_value::<ChatCompletionRequest>(request).is_err());
    }

    #[test]
    fn pinned_completion_request_fixture_maps_fields_to_shared_generation_input() {
        let fixture: Value = serde_json::from_str(COMPLETION_REQUEST).unwrap();
        let request: CompletionRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let expected = &fixture["expected"];

        assert_eq!(request.model, expected["model"].as_str().unwrap());
        assert_eq!(request.max_tokens, Some(4));
        assert_eq!(requested_choices(request.n).unwrap(), 2);
        assert_eq!(request.stream, Some(true));
        assert_eq!(
            request.stream_options.as_ref().unwrap().include_usage,
            Some(true)
        );
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
        assert!(matches!(request.prompt, CompletionPrompt::TokenIds(ref ids) if ids == &[11, 12]));

        let sampling = OpenAiSamplingOptions {
            temperature: request.temperature,
            top_p: request.top_p,
            top_k: request.top_k,
            min_p: request.min_p,
            seed: request.seed,
            stop: request.stop,
            include_stop_str_in_output: request.include_stop_str_in_output,
            stop_token_ids: request.stop_token_ids,
            min_tokens: request.min_tokens,
            repetition_penalty: request.repetition_penalty,
            presence_penalty: request.presence_penalty,
            frequency_penalty: request.frequency_penalty,
            logit_bias: request.logit_bias,
            allowed_token_ids: request.allowed_token_ids,
            prompt_logprobs: request.prompt_logprobs,
        }
        .into_engine_config(
            request
                .logprobs
                .map(|logprobs| usize::try_from(logprobs).unwrap()),
        )
        .unwrap();
        assert_eq!(sampling.sampler.seed, Some((-7_i64) as u64));
        assert_eq!(sampling.sampler.temperature, 0.7);
        assert_eq!(sampling.sampler.top_p, 0.9);
        assert_eq!(sampling.sampler.top_k, Some(20));
        assert_eq!(sampling.stop, ["STOP"]);
        assert_eq!(sampling.sampler.logprobs, None);
        assert_eq!(expected["prompt_token_ids"], json!([11, 12]));
        assert_eq!(expected["max_output_tokens"], 4);
        assert_eq!(expected["choices"], 2);
        assert_eq!(expected["include_usage"], true);
        assert_eq!(expected["tenant"], "tenant-a");
        assert_eq!(expected["sampling"]["seed"], 18446744073709551609_u64);
    }

    #[test]
    fn completion_request_fixture_rejects_unknown_fields() {
        let fixture: Value = serde_json::from_str(COMPLETION_REQUEST).unwrap();
        let mut request = fixture["request"].clone();
        request["future_field"] = json!(true);
        assert!(serde_json::from_value::<CompletionRequest>(request).is_err());
    }

    #[tokio::test]
    async fn pinned_chat_response_fixture_matches_non_streaming_response() {
        let fixture: Value = serde_json::from_str(CHAT_RESPONSE).unwrap();
        let request_id = RequestId::new();
        let events = vec![
            Ok(GenerationEvent::Started { id: request_id }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![17],
                text: "Hello".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 3,
                cached_tokens: 0,
                completion_tokens: 1,
            }),
        ];
        let stream: GenerationStream = Box::pin(futures_util::stream::iter(events));
        let response = collect_response(stream, "fixture-model".into(), 1, false, false, 1, None)
            .await
            .unwrap();
        let mut actual = serde_json::to_value(response).unwrap();
        assert!(actual["id"].as_str().unwrap().starts_with("chatcmpl-"));
        actual["id"] = Value::String("chatcmpl-<request-id>".into());
        assert_eq!(actual, fixture["response"]);
    }

    #[tokio::test]
    async fn pinned_chat_sse_fixture_matches_chunks_usage_and_terminal_frame() {
        let fixture: Value = serde_json::from_str(CHAT_STREAM).unwrap();
        let events = vec![
            Ok(GenerationEvent::Started {
                id: RequestId::new(),
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![17],
                text: "Hello".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 3,
                cached_tokens: 0,
                completion_tokens: 1,
            }),
        ];
        let stream: GenerationStream = Box::pin(futures_util::stream::iter(events));
        let response = stream_response(
            stream,
            CancellationToken::new(),
            ChatCompletionStream::new("fixture-model".into(), 1, false, false, 1, None, None),
            true,
            1,
        );
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        let mut actual = Vec::new();
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim_start();
            if data == "[DONE]" {
                actual.push(Value::String(data.to_owned()));
            } else {
                let mut value: Value = serde_json::from_str(data).unwrap();
                if let Some(id) = value.get("id").and_then(Value::as_str) {
                    assert!(id.starts_with("chatcmpl-"));
                    value["id"] = Value::String("<request-id>".into());
                }
                actual.push(value);
            }
        }
        assert_eq!(
            actual.as_slice(),
            fixture["events"].as_array().unwrap().as_slice()
        );
    }

    #[tokio::test]
    async fn pinned_completion_response_fixture_matches_non_streaming_choices() {
        let fixture: Value = serde_json::from_str(COMPLETION_RESPONSE).unwrap();
        let events = vec![
            Ok(GenerationEvent::Started {
                id: RequestId::new(),
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![17],
                text: "Hello".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Delta {
                choice: 1,
                token_ids: vec![18],
                text: "Hi".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Finished {
                choice: 1,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 3,
                cached_tokens: 0,
                completion_tokens: 2,
            }),
        ];
        let stream: GenerationStream = Box::pin(futures_util::stream::iter(events));
        let response = collect_text_completion(stream, "fixture-model".into(), 1, false, false, 2)
            .await
            .unwrap();
        let mut actual = serde_json::to_value(response).unwrap();
        assert!(actual["id"].as_str().unwrap().starts_with("cmpl-"));
        actual["id"] = Value::String("cmpl-<request-id>".into());
        assert_eq!(actual, fixture["response"]);
    }

    #[tokio::test]
    async fn pinned_completion_sse_fixture_matches_choice_order_and_usage() {
        let fixture: Value = serde_json::from_str(COMPLETION_STREAM).unwrap();
        let events = vec![
            Ok(GenerationEvent::Started {
                id: RequestId::new(),
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![17],
                text: "Hello".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Delta {
                choice: 1,
                token_ids: vec![18],
                text: "Hi".into(),
                sample: None,
            }),
            Ok(GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Finished {
                choice: 1,
                reason: FinishReason::Stop,
            }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 3,
                cached_tokens: 0,
                completion_tokens: 2,
            }),
        ];
        let stream: GenerationStream = Box::pin(futures_util::stream::iter(events));
        let response = stream_response(
            stream,
            CancellationToken::new(),
            TextCompletionStream::new("fixture-model".into(), 1, false, false, 1, vec![None]),
            true,
            2,
        );
        assert_eq!(response.headers()[header::CACHE_CONTROL], "no-cache");
        assert_eq!(
            response.headers()[header::CONTENT_TYPE],
            "text/event-stream"
        );

        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body = String::from_utf8(body.to_vec()).unwrap();
        let mut actual = Vec::new();
        for line in body.lines() {
            let Some(data) = line.strip_prefix("data:") else {
                continue;
            };
            let data = data.trim_start();
            if data == "[DONE]" {
                actual.push(Value::String(data.to_owned()));
            } else {
                let mut value: Value = serde_json::from_str(data).unwrap();
                if let Some(id) = value.get("id").and_then(Value::as_str) {
                    assert!(id.starts_with("cmpl-"));
                    value["id"] = Value::String("cmpl-<request-id>".into());
                }
                actual.push(value);
            }
        }
        assert_eq!(
            actual.as_slice(),
            fixture["events"].as_array().unwrap().as_slice()
        );
    }
}
