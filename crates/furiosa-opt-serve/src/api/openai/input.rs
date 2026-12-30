//! Convert OpenAI prompts and media parts into alias-free engine inputs.

use std::time::Duration;

use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use serde_json::{Value, json};

use crate::{
    RequestId,
    error::ServeError,
    media::MediaUrlFetcher,
    request::{
        AudioInputTask, ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition,
        ChatMessage, ChatToolCall, ChatToolDefinition, ContentPart, GenerationConstraint,
        ImageDetail, JsonSchemaConstraint, MediaInput, Prompt, VideoFrame,
    },
};

use super::{
    AssistantToolCall, AssistantToolFunction, ChatCompletionMessage, ChatContentPart,
    ChatResponseFormat, CompletionPrompt, MessageContent, NamedToolChoice, OpenAiFunctionTool,
    RequestedToolChoice, StreamOptions, ToolResponseContext,
};

pub(super) struct MediaByteBudget {
    limit: usize,
    remaining: usize,
}

impl MediaByteBudget {
    pub(super) fn new(limit: usize) -> Self {
        Self {
            limit,
            remaining: limit,
        }
    }

    fn decode(&mut self, data: &str, mime_type: &str) -> Result<MediaInput, ServeError> {
        let estimated_size = base64::decoded_len_estimate(data.len());
        let padding = data
            .as_bytes()
            .iter()
            .rev()
            .take_while(|byte| **byte == b'=')
            .count();
        let decoded_size = estimated_size.checked_sub(padding).ok_or_else(|| {
            ServeError::InvalidRequest("media payload has invalid base64 padding".into())
        })?;
        self.ensure_available(decoded_size)?;
        let bytes = BASE64_STANDARD.decode(data).map_err(|error| {
            ServeError::InvalidRequest(format!("media payload is not valid base64: {error}"))
        })?;
        self.consume(bytes.len())?;
        Ok(MediaInput {
            bytes,
            mime_type: mime_type.to_owned(),
        })
    }

    pub(super) const fn remaining(&self) -> usize {
        self.remaining
    }

    fn consume(&mut self, bytes: usize) -> Result<(), ServeError> {
        self.ensure_available(bytes)?;
        self.remaining -= bytes;
        Ok(())
    }

    fn ensure_available(&self, bytes: usize) -> Result<(), ServeError> {
        if bytes > self.remaining {
            return Err(ServeError::RequestTooLarge(format!(
                "summed raw media payload exceeds configured max_media_bytes {}",
                self.limit
            )));
        }
        Ok(())
    }
}

pub(super) fn completion_prompts(
    prompt: CompletionPrompt,
    echo: bool,
) -> Result<Vec<(Prompt, Option<String>)>, ServeError> {
    match prompt {
        CompletionPrompt::Text(text) => {
            let prefix = echo.then(|| text.clone());
            Ok(vec![(Prompt::Text(text), prefix)])
        }
        CompletionPrompt::TokenIds(token_ids) => {
            if echo {
                return Err(ServeError::Unsupported(
                    "completion echo for token-ID prompts requires tokenizer decoding".into(),
                ));
            }
            Ok(vec![(Prompt::TokenIds(token_ids), None)])
        }
        CompletionPrompt::TextBatch(texts) => {
            if texts.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "prompt batch must contain at least one prompt".into(),
                ));
            }
            Ok(texts
                .into_iter()
                .map(|text| {
                    let prefix = echo.then(|| text.clone());
                    (Prompt::Text(text), prefix)
                })
                .collect())
        }
        CompletionPrompt::TokenIdBatch(token_ids) => {
            if token_ids.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "prompt batch must contain at least one prompt".into(),
                ));
            }
            if echo {
                return Err(ServeError::Unsupported(
                    "completion echo for token-ID prompts requires tokenizer decoding".into(),
                ));
            }
            Ok(token_ids
                .into_iter()
                .map(|ids| (Prompt::TokenIds(ids), None))
                .collect())
        }
    }
}

pub(super) fn chat_output_constraint(
    value: Option<&Value>,
) -> Result<Option<GenerationConstraint>, ServeError> {
    let Some(value) = value else {
        return Ok(None);
    };
    let format = serde_json::from_value::<ChatResponseFormat>(value.clone())
        .map_err(|error| ServeError::InvalidRequest(format!("invalid response_format: {error}")))?;
    let schema = match format {
        ChatResponseFormat::Text => return Ok(None),
        ChatResponseFormat::JsonObject => json!({"type": "object"}),
        ChatResponseFormat::JsonSchema { json_schema } => {
            if json_schema.name.trim().is_empty() {
                return Err(ServeError::InvalidRequest(
                    "response_format.json_schema.name must not be empty".into(),
                ));
            }
            let _ = (json_schema.description, json_schema.strict);
            json_schema.schema
        }
    };
    let schema = JsonSchemaConstraint::new(schema)?;
    Ok(Some(GenerationConstraint::JsonSchema(schema)))
}

pub(super) fn chat_tools(
    values: Option<Vec<Value>>,
) -> Result<Vec<ChatToolDefinition>, ServeError> {
    let mut tools = Vec::new();
    let mut names = std::collections::HashSet::new();
    for value in values.unwrap_or_default() {
        let tool: OpenAiFunctionTool = serde_json::from_value(value)
            .map_err(|error| ServeError::InvalidRequest(format!("invalid tools entry: {error}")))?;
        if tool.kind != "function" {
            return Err(ServeError::InvalidRequest(
                "tools entries must have type=function".into(),
            ));
        }
        if tool.function.strict == Some(true) {
            return Err(ServeError::Unsupported("strict function schemas require constrained generation, which this greedy frontend does not support".into()));
        }
        let name = tool.function.name.trim();
        if name != tool.function.name
            || name.is_empty()
            || name.len() > 64
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            return Err(ServeError::InvalidRequest(
                "function names must contain 1 to 64 ASCII letters, digits, underscores, or hyphens"
                    .into(),
            ));
        }
        if !names.insert(name.to_owned()) {
            return Err(ServeError::InvalidRequest(format!(
                "duplicate function name {name:?}"
            )));
        }
        if !tool.function.parameters.is_object() && !tool.function.parameters.is_boolean() {
            return Err(ServeError::InvalidRequest(format!(
                "function {name:?} parameters must be an object or boolean JSON Schema"
            )));
        }
        if tool.function.parameters == false
            || tool
                .function
                .parameters
                .get("type")
                .is_some_and(|kind| match kind {
                    Value::String(kind) => kind != "object",
                    Value::Array(kinds) => !kinds.iter().any(|kind| kind == "object"),
                    _ => true,
                })
        {
            return Err(ServeError::InvalidRequest(format!(
                "function {name:?} parameters schema must admit object arguments"
            )));
        }
        tools.push(ChatToolDefinition {
            function: ChatFunctionDefinition {
                name: name.into(),
                description: tool.function.description,
                parameters: tool.function.parameters,
                strict: tool.function.strict,
            },
        });
    }
    Ok(tools)
}

pub(super) fn requested_tool_choice(
    value: Option<&Value>,
    tools: &[ChatToolDefinition],
) -> Result<RequestedToolChoice, ServeError> {
    let choice = match value {
        None if tools.is_empty() => RequestedToolChoice::None,
        None => RequestedToolChoice::Auto,
        Some(Value::String(mode)) => match mode.as_str() {
            "none" => RequestedToolChoice::None,
            "auto" => RequestedToolChoice::Auto,
            "required" => RequestedToolChoice::Required,
            _ => {
                return Err(ServeError::InvalidRequest(format!(
                    "unsupported tool_choice {mode:?}"
                )));
            }
        },
        Some(value @ Value::Object(_)) => {
            let named: NamedToolChoice =
                serde_json::from_value(value.clone()).map_err(|error| {
                    ServeError::InvalidRequest(format!("invalid named tool_choice: {error}"))
                })?;
            if named.kind != "function" || named.function.name.trim().is_empty() {
                return Err(ServeError::InvalidRequest(
                    "named tool_choice requires type=function and a nonempty function name".into(),
                ));
            }
            RequestedToolChoice::Named(named.function.name)
        }
        Some(_) => {
            return Err(ServeError::InvalidRequest(
                "tool_choice must be none, auto, required, or a named function".into(),
            ));
        }
    };
    match &choice {
        RequestedToolChoice::Required if tools.is_empty() => Err(ServeError::InvalidRequest(
            "tool_choice=required needs at least one function tool".into(),
        )),
        RequestedToolChoice::Named(name)
            if !tools.iter().any(|tool| tool.function.name == *name) =>
        {
            Err(ServeError::InvalidRequest(format!(
                "tool_choice names unknown function {name:?}"
            )))
        }
        _ => Ok(choice),
    }
}

pub(super) async fn prompt(
    messages: Vec<ChatCompletionMessage>,
    tools: Option<Vec<ChatToolDefinition>>,
    max_media_bytes: usize,
    media_url_fetcher: Option<&MediaUrlFetcher>,
) -> Result<Prompt, ServeError> {
    if messages.is_empty() {
        return Err(ServeError::InvalidRequest(
            "messages must contain at least one item".into(),
        ));
    }
    let mut media_budget = MediaByteBudget::new(max_media_bytes);
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        if !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err(ServeError::InvalidRequest(format!(
                "unsupported chat role {:?}",
                message.role
            )));
        }
        let has_tool_calls = !message.tool_calls.is_empty();
        if has_tool_calls && message.role != "assistant" {
            return Err(ServeError::InvalidRequest(
                "tool_calls are valid only on assistant messages".into(),
            ));
        }
        if message.role == "tool"
            && (message
                .tool_call_id
                .as_deref()
                .unwrap_or_default()
                .is_empty()
                || message.content.is_none())
        {
            return Err(ServeError::InvalidRequest(
                "tool messages require tool_call_id and content".into(),
            ));
        }
        if message.role != "tool" && message.tool_call_id.is_some() {
            return Err(ServeError::InvalidRequest(
                "tool_call_id is valid only on tool messages".into(),
            ));
        }
        if message.content.is_none() && !(message.role == "assistant" && has_tool_calls) {
            return Err(ServeError::InvalidRequest(
                "message content may be null only when assistant supplies tool_calls".into(),
            ));
        }
        let content = match message.content {
            None => Vec::new(),
            Some(MessageContent::Text(text)) => vec![ContentPart::Text(text)],
            Some(MessageContent::Parts(parts)) => {
                let mut content = Vec::with_capacity(parts.len());
                for part in parts {
                    content
                        .push(chat_content_part(part, &mut media_budget, media_url_fetcher).await?);
                }
                content
            }
        };
        let tool_calls = message
            .tool_calls
            .into_iter()
            .map(|call| {
                if call.id.trim().is_empty() || call.kind != "function" || call.function.name.trim().is_empty() {
                    return Err(ServeError::InvalidRequest(
                        "assistant tool calls require a nonempty ID, type=function, and function name".into(),
                    ));
                }
                let arguments = serde_json::from_str::<Value>(&call.function.arguments).map_err(|error| {
                    ServeError::InvalidRequest(format!("tool call arguments must be valid JSON: {error}"))
                })?;
                if !arguments.is_object() {
                    return Err(ServeError::InvalidRequest(
                        "tool call arguments must decode to a JSON object".into(),
                    ));
                }
                Ok(ChatToolCall {
                    id: call.id,
                    function: ChatFunctionCall {
                        name: call.function.name,
                        arguments,
                    },
                })
            })
            .collect::<Result<Vec<_>, ServeError>>()?;
        normalized.push(ChatConversationMessage {
            role: message.role,
            content,
            name: message.name,
            tool_call_id: message.tool_call_id,
            tool_calls,
        });
    }
    let requires_template_context = tools.as_ref().is_some_and(|tools| !tools.is_empty())
        || normalized.iter().any(|message| {
            message.name.is_some()
                || message.tool_call_id.is_some()
                || !message.tool_calls.is_empty()
        });
    Ok(match (requires_template_context, tools) {
        (true, tools) => Prompt::ChatWithTools {
            messages: normalized,
            tools: tools.unwrap_or_default(),
        },
        (false, _) => Prompt::Chat(
            normalized
                .into_iter()
                .map(|message| ChatMessage {
                    role: message.role,
                    content: message.content,
                })
                .collect(),
        ),
    })
}

pub(super) async fn chat_content_part(
    part: Value,
    media_budget: &mut MediaByteBudget,
    media_url_fetcher: Option<&MediaUrlFetcher>,
) -> Result<ContentPart, ServeError> {
    let kind = part
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| ServeError::InvalidRequest("chat content part requires a type".into()))?
        .to_owned();
    if !matches!(
        kind.as_str(),
        "text" | "image_url" | "audio_url" | "video_url" | "input_audio" | "video"
    ) {
        return Err(ServeError::Unsupported(format!(
            "chat content type {kind:?} is not supported by the configured executor"
        )));
    }
    let part = serde_json::from_value::<ChatContentPart>(part).map_err(|error| {
        ServeError::InvalidRequest(format!("invalid {kind} chat content part: {error}"))
    })?;
    match part {
        ChatContentPart::Text { text } => Ok(ContentPart::Text(text)),
        ChatContentPart::ImageUrl { image_url } => {
            let input =
                data_url_media(&image_url.url, "image", media_budget, media_url_fetcher).await?;
            Ok(ContentPart::ImageWithDetail {
                input,
                detail: image_url.detail.unwrap_or(ImageDetail::Auto),
            })
        }
        ChatContentPart::AudioUrl { audio_url } => {
            audio_data_url(&audio_url.url, media_budget, media_url_fetcher).await
        }
        ChatContentPart::VideoUrl { video_url } => {
            let input =
                data_url_media(&video_url.url, "video", media_budget, media_url_fetcher).await?;
            if input.mime_type != "video/mp4" {
                return Err(ServeError::Unsupported(format!(
                    "video_url MIME type {:?} is unsupported; expected video/mp4",
                    input.mime_type
                )));
            }
            Ok(ContentPart::VideoContainer(input))
        }
        ChatContentPart::InputAudio { input_audio } => {
            let mime_type = match input_audio.format.as_str() {
                "wav" => "audio/wav",
                "mp3" => "audio/mpeg",
                format => {
                    return Err(ServeError::Unsupported(format!(
                        "input_audio format {format:?} is unsupported; expected wav or mp3"
                    )));
                }
            };
            audio_content_part(media_budget.decode(&input_audio.data, mime_type)?)
        }
        ChatContentPart::Video { frames, audio } => {
            if frames.is_empty() && audio.is_none() {
                return Err(ServeError::InvalidRequest(
                    "video content requires at least one timestamped frame or an audio track"
                        .into(),
                ));
            }
            let mut video_frames: Vec<VideoFrame> = Vec::with_capacity(frames.len());
            for frame in frames {
                if let Some(previous) = video_frames.last()
                    && previous.timestamp >= Duration::from_millis(frame.timestamp_ms)
                {
                    return Err(ServeError::InvalidRequest(
                        "video frame timestamps must be strictly increasing".into(),
                    ));
                }
                let image = media_budget.decode(&frame.data, &frame.mime_type)?;
                if !image.mime_type.starts_with("image/") {
                    return Err(ServeError::InvalidRequest(
                        "video frames require an image MIME type".into(),
                    ));
                }
                video_frames.push(VideoFrame {
                    timestamp: Duration::from_millis(frame.timestamp_ms),
                    image,
                });
            }
            let audio = audio
                .map(|audio| media_budget.decode(&audio.data, &audio.mime_type))
                .transpose()?;
            if audio
                .as_ref()
                .is_some_and(|media| !media.mime_type.starts_with("audio/"))
            {
                return Err(ServeError::InvalidRequest(
                    "video audio track requires an audio MIME type".into(),
                ));
            }
            Ok(ContentPart::Video {
                frames: video_frames,
                audio,
            })
        }
    }
}

pub(super) async fn audio_data_url(
    url: &str,
    media_budget: &mut MediaByteBudget,
    media_url_fetcher: Option<&MediaUrlFetcher>,
) -> Result<ContentPart, ServeError> {
    audio_content_part(data_url_media(url, "audio", media_budget, media_url_fetcher).await?)
}

pub(super) fn audio_content_part(input: MediaInput) -> Result<ContentPart, ServeError> {
    if !matches!(input.mime_type.as_str(), "audio/wav" | "audio/mpeg") {
        return Err(ServeError::Unsupported(format!(
            "audio MIME type {:?} is unsupported; expected audio/wav or audio/mpeg",
            input.mime_type
        )));
    }
    Ok(ContentPart::Audio {
        input,
        task: AudioInputTask::Perception,
    })
}

pub(super) async fn data_url_media(
    url: &str,
    expected_mime_prefix: &str,
    media_budget: &mut MediaByteBudget,
    media_url_fetcher: Option<&MediaUrlFetcher>,
) -> Result<MediaInput, ServeError> {
    let Some(encoded) = url.strip_prefix("data:") else {
        let fetcher = media_url_fetcher.ok_or_else(|| {
            ServeError::Unsupported(
                "remote media URLs require media_url_origins in the model configuration".into(),
            )
        })?;
        let media = fetcher
            .fetch(url, expected_mime_prefix, media_budget.remaining())
            .await?;
        media_budget.consume(media.bytes.len())?;
        return Ok(media);
    };
    let (metadata, data) = encoded.split_once(',').ok_or_else(|| {
        ServeError::InvalidRequest("media data URL must contain a comma separator".into())
    })?;
    let mut parameters = metadata.split(';');
    let mime_type = parameters.next().unwrap_or_default();
    let valid_modality = mime_type
        .split_once('/')
        .is_some_and(|(modality, subtype)| modality == expected_mime_prefix && !subtype.is_empty());
    if !valid_modality {
        return Err(ServeError::InvalidRequest(format!(
            "media data URL requires a {expected_mime_prefix} MIME type"
        )));
    }
    if parameters.next() != Some("base64") || parameters.next().is_some() {
        return Err(ServeError::InvalidRequest(
            "media data URL accepts only base64 encoding without extra parameters".into(),
        ));
    }
    media_budget.decode(data, mime_type)
}

pub(super) fn chat_text_content_part(part: &Value) -> Result<&str, ServeError> {
    let object = part.as_object().ok_or_else(|| {
        ServeError::InvalidRequest("each chat content part must be an object".into())
    })?;
    match object.get("type").and_then(Value::as_str) {
        Some("text") => {
            if object.len() != 2 {
                return Err(ServeError::InvalidRequest(
                    "text content parts accept only type and text".into(),
                ));
            }
            object.get("text").and_then(Value::as_str).ok_or_else(|| {
                ServeError::InvalidRequest("text content part requires a string text".into())
            })
        }
        Some(kind) => Err(ServeError::Unsupported(format!(
            "echo does not support {kind:?} chat content parts"
        ))),
        None => Err(ServeError::InvalidRequest(
            "chat content part requires a type".into(),
        )),
    }
}

pub(super) fn chat_echo_prefix(
    messages: &[ChatCompletionMessage],
    echo: bool,
) -> Result<Option<String>, ServeError> {
    if !echo {
        return Ok(None);
    }
    let Some(message) = messages
        .last()
        .filter(|message| message.role == "assistant")
    else {
        return Ok(None);
    };
    let Some(content) = &message.content else {
        return Ok(None);
    };
    let text = match content {
        MessageContent::Text(text) => text.clone(),
        MessageContent::Parts(parts) => {
            parts
                .iter()
                .try_fold(String::new(), |mut text, part| -> Result<_, ServeError> {
                    text.push_str(chat_text_content_part(part)?);
                    Ok(text)
                })?
        }
    };
    Ok(Some(text))
}

pub(super) fn validate_stream_options(
    options: Option<&StreamOptions>,
    streaming: bool,
) -> Result<(), ServeError> {
    if !streaming && options.is_some_and(|options| options.include_usage.is_some()) {
        return Err(ServeError::InvalidRequest(
            "stream_options requires stream=true".into(),
        ));
    }
    Ok(())
}

pub(super) fn parse_tool_output(
    text: &str,
    context: Option<&ToolResponseContext>,
) -> Result<Option<Vec<AssistantToolCall>>, ServeError> {
    let Some(context) = context else {
        return Ok(None);
    };
    if context.tools.is_empty() {
        return Ok(None);
    }
    let parsed = context
        .parser
        .parse(text, &context.tools, context.parallel)
        .map_err(|error| ServeError::Internal(format!("parse model tool calls: {error}")))?;
    let Some(parsed) = parsed else {
        if matches!(
            context.choice,
            RequestedToolChoice::Required | RequestedToolChoice::Named(_)
        ) {
            return Err(ServeError::Internal(
                "model returned no tool calls for a required tool_choice".into(),
            ));
        }
        return Ok(None);
    };
    let mut calls = Vec::with_capacity(parsed.len());
    for call in parsed {
        if let RequestedToolChoice::Named(expected) = &context.choice
            && call.name != *expected
        {
            return Err(ServeError::Internal(format!(
                "model returned function {:?} for named tool_choice {expected:?}",
                call.name
            )));
        }
        calls.push(AssistantToolCall {
            id: format!("call_{}", RequestId::new()),
            kind: "function",
            function: AssistantToolFunction {
                name: call.name,
                arguments: serde_json::to_string(&call.arguments).map_err(|error| {
                    ServeError::Internal(format!("serialize model tool arguments: {error}"))
                })?,
            },
        });
    }
    Ok(Some(calls))
}
