use std::time::Duration;

use crate::request::{
    ChatConversationMessage, ChatMessage, ClassificationInput, ContentPart, EmbeddingInput,
    EncodeInput, EncodeItem, GenerateInput, MediaInput, Prompt, RerankInput, VideoGenerationInput,
};
use crate::{
    ServeError,
    config::{InputLimits, RequestLimits},
};

#[derive(Default)]
struct InputUsage {
    text_bytes: usize,
    media_bytes: usize,
    video_frames: usize,
}

/// Bound generation inputs before preprocessing or device work.
/// Decoded pixels, audio duration, and expanded modality tokens need processor validation later.
pub(crate) fn preflight_generate(
    request: &GenerateInput,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    limits.validate()?;
    if request.max_output_tokens() > limits.max_output_tokens {
        return Err(ServeError::InvalidRequest(format!(
            "max_output_tokens exceeds configured limit {}",
            limits.max_output_tokens
        )));
    }
    let mut usage = InputUsage::default();
    match request.prompt() {
        Prompt::Text(text) => {
            add_text(text, limits, &mut usage)?;
        }
        Prompt::Chat(messages) => {
            preflight_chat_messages(messages, limits, &mut usage)?;
        }
        Prompt::ChatWithTools { messages, tools } => {
            preflight_chat_conversation(messages, limits, &mut usage)?;
            for tool in tools {
                if tool.function.name.trim().is_empty()
                    || (!tool.function.parameters.is_object()
                        && !tool.function.parameters.is_boolean())
                {
                    return Err(ServeError::InvalidRequest(
                        "chat function tools require a name and object or boolean parameters schema"
                            .into(),
                    ));
                }
                let encoded = serde_json::to_string(tool).map_err(|error| {
                    ServeError::InvalidRequest(format!("serialize chat tool: {error}"))
                })?;
                add_text(&encoded, limits, &mut usage)?;
            }
        }
        Prompt::TokenIds(tokens) => {
            if tokens.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "token prompt must not be empty".into(),
                ));
            }
            if tokens.len() > limits.max_prompt_tokens {
                return Err(ServeError::InvalidRequest(format!(
                    "prompt token count exceeds configured limit {}",
                    limits.max_prompt_tokens
                )));
            }
        }
        Prompt::Media(parts) => {
            if parts.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "media prompt must not be empty".into(),
                ));
            }
            for part in parts {
                count_part(part, limits, &mut usage)?;
            }
        }
    }
    for stop in &request.sampling().stop {
        add_text(stop, limits, &mut usage)?;
    }
    Ok(())
}

fn preflight_chat_messages(
    messages: &[ChatMessage],
    limits: &InputLimits,
    usage: &mut InputUsage,
) -> Result<(), ServeError> {
    preflight_chat_message_count(messages.len())?;
    for message in messages {
        preflight_chat_message(
            &message.role,
            &message.content,
            None,
            None,
            &[],
            limits,
            usage,
        )?;
    }
    Ok(())
}

fn preflight_chat_conversation(
    messages: &[ChatConversationMessage],
    limits: &InputLimits,
    usage: &mut InputUsage,
) -> Result<(), ServeError> {
    preflight_chat_message_count(messages.len())?;
    for message in messages {
        preflight_chat_message(
            &message.role,
            &message.content,
            message.name.as_deref(),
            message.tool_call_id.as_deref(),
            &message.tool_calls,
            limits,
            usage,
        )?;
    }
    Ok(())
}

fn preflight_chat_message_count(count: usize) -> Result<(), ServeError> {
    if count == 0 {
        return Err(ServeError::InvalidRequest(
            "chat prompt must contain a message".into(),
        ));
    }
    Ok(())
}

fn preflight_chat_message(
    role: &str,
    content: &[ContentPart],
    name: Option<&str>,
    tool_call_id: Option<&str>,
    tool_calls: &[crate::request::ChatToolCall],
    limits: &InputLimits,
    usage: &mut InputUsage,
) -> Result<(), ServeError> {
    if role.trim().is_empty() {
        return Err(ServeError::InvalidRequest(
            "chat message role must not be empty".into(),
        ));
    }
    add_text(role, limits, usage)?;
    if let Some(name) = name {
        add_text(name, limits, usage)?;
    }
    if let Some(tool_call_id) = tool_call_id {
        add_text(tool_call_id, limits, usage)?;
    }
    for tool_call in tool_calls {
        add_text(&tool_call.id, limits, usage)?;
        add_text(&tool_call.function.name, limits, usage)?;
        let encoded = serde_json::to_string(&tool_call.function.arguments).map_err(|error| {
            ServeError::InvalidRequest(format!("serialize prior tool arguments: {error}"))
        })?;
        add_text(&encoded, limits, usage)?;
    }
    for part in content {
        count_part(part, limits, usage)?;
    }
    Ok(())
}

/// Bound one typed text-embedding batch before tokenization.
fn preflight_embedding_input(
    request: &EmbeddingInput,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    if let Some(tokens) = request.token_ids() {
        if tokens
            .iter()
            .any(|tokens| tokens.is_empty() || tokens.len() > limits.max_prompt_tokens)
        {
            return Err(ServeError::InvalidRequest(
                "embedding tokens exceed the input limit".into(),
            ));
        }
        Ok(())
    } else {
        preflight_texts(request.inputs().iter().map(String::as_str), limits)
    }
}

/// Bound one query plus its reranking candidates before tokenization.
fn preflight_rerank_input(request: &RerankInput, limits: &InputLimits) -> Result<(), ServeError> {
    preflight_texts(
        std::iter::once(request.query()).chain(request.documents().iter().map(String::as_str)),
        limits,
    )
}

/// Bound one fixed-label classification batch before tokenization.
fn preflight_classification_input(
    request: &ClassificationInput,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    preflight_texts(request.inputs().iter().map(String::as_str), limits)
}

/// Bound one typed video-generation prompt before pipeline work.
fn preflight_video_generation_input(
    request: &VideoGenerationInput,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    preflight_texts([request.prompt()], limits)
}

/// Validate and bound text before any tokenizer or processor allocation.
pub(crate) fn preflight_texts<'a>(
    texts: impl IntoIterator<Item = &'a str>,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    limits.validate()?;
    let mut usage = InputUsage::default();
    for text in texts {
        add_text(text, limits, &mut usage)?;
    }
    Ok(())
}

pub(crate) fn preflight_encode_input(
    request: &EncodeInput,
    limits: &InputLimits,
) -> Result<(), ServeError> {
    limits.validate()?;
    let mut usage = InputUsage::default();
    for item in request.items() {
        match item {
            EncodeItem::Image { input } | EncodeItem::Audio { input } => {
                add_media(input, limits, &mut usage)?;
            }
            EncodeItem::Video { frames } => {
                let total_frames =
                    usage
                        .video_frames
                        .checked_add(frames.len())
                        .ok_or_else(|| {
                            ServeError::InvalidRequest("video frame count overflow".into())
                        })?;
                if total_frames > limits.max_video_frames {
                    return Err(ServeError::InvalidRequest(format!(
                        "video frame count exceeds configured limit {}",
                        limits.max_video_frames
                    )));
                }
                for frame in frames {
                    if frame.timestamp > Duration::from_secs(u64::from(limits.max_video_seconds)) {
                        return Err(ServeError::InvalidRequest(format!(
                            "video timestamp exceeds configured limit {} seconds",
                            limits.max_video_seconds
                        )));
                    }
                    add_media(&frame.image, limits, &mut usage)?;
                }
                usage.video_frames = total_frames;
            }
        }
    }
    Ok(())
}

fn count_part(
    part: &ContentPart,
    limits: &InputLimits,
    usage: &mut InputUsage,
) -> Result<(), ServeError> {
    match part {
        ContentPart::Text(text) => add_text(text, limits, usage)?,
        ContentPart::Image(input)
        | ContentPart::ImageWithDetail { input, .. }
        | ContentPart::Audio { input, .. } => add_media(input, limits, usage)?,
        ContentPart::Video { frames, audio } => {
            if frames.is_empty() {
                return Err(ServeError::InvalidRequest(
                    "video must contain at least one frame".into(),
                ));
            }
            let total_frames = usage
                .video_frames
                .checked_add(frames.len())
                .ok_or_else(|| ServeError::InvalidRequest("video frame count overflow".into()))?;
            if total_frames > limits.max_video_frames {
                return Err(ServeError::InvalidRequest(format!(
                    "video frame count exceeds configured limit {}",
                    limits.max_video_frames
                )));
            }
            let mut previous = None;
            for frame in frames {
                if frame.timestamp > Duration::from_secs(u64::from(limits.max_video_seconds)) {
                    return Err(ServeError::InvalidRequest(format!(
                        "video timestamp exceeds configured limit {} seconds",
                        limits.max_video_seconds
                    )));
                }
                if previous.is_some_and(|timestamp| frame.timestamp <= timestamp) {
                    return Err(ServeError::InvalidRequest(
                        "video frame timestamps must be strictly increasing".into(),
                    ));
                }
                previous = Some(frame.timestamp);
                add_media(&frame.image, limits, usage)?;
            }
            usage.video_frames = total_frames;
            if let Some(audio) = audio {
                add_media(audio, limits, usage)?;
            }
        }
        ContentPart::VideoContainer(input) => add_media(input, limits, usage)?,
    }
    Ok(())
}

fn add_media(
    input: &MediaInput,
    limits: &InputLimits,
    usage: &mut InputUsage,
) -> Result<(), ServeError> {
    input.validate()?;
    if input.bytes.len() > limits.max_media_bytes {
        return Err(ServeError::RequestTooLarge(format!(
            "media item exceeds configured byte limit {}",
            limits.max_media_bytes
        )));
    }
    usage.media_bytes = usage
        .media_bytes
        .checked_add(input.bytes.len())
        .ok_or_else(|| ServeError::RequestTooLarge("total media byte count overflow".into()))?;
    if usage.media_bytes > limits.max_media_bytes {
        return Err(ServeError::RequestTooLarge(format!(
            "total media bytes exceed configured limit {}",
            limits.max_media_bytes
        )));
    }
    Ok(())
}

fn add_text(text: &str, limits: &InputLimits, usage: &mut InputUsage) -> Result<(), ServeError> {
    if text.is_empty() {
        return Err(ServeError::InvalidRequest(
            "text input must not be empty".into(),
        ));
    }
    usage.text_bytes = usage
        .text_bytes
        .checked_add(text.len())
        .ok_or_else(|| ServeError::RequestTooLarge("total text byte count overflow".into()))?;
    if usage.text_bytes > limits.max_text_bytes {
        return Err(ServeError::RequestTooLarge(format!(
            "text input exceeds configured byte limit {}",
            limits.max_text_bytes
        )));
    }
    Ok(())
}

pub(crate) fn preflight_generation(
    request: &GenerateInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    preflight_generate(request, &limits.input)
}

pub(crate) fn preflight_encode(
    request: &EncodeInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    check_batch_bound(request.items().len(), limits, "encode")?;
    preflight_encode_input(request, &limits.input)
}

pub(crate) fn preflight_embedding(
    request: &EmbeddingInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    check_batch_bound(request.count(), limits, "embedding")?;
    preflight_embedding_input(request, &limits.input)
}

pub(crate) fn preflight_rerank(
    request: &RerankInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    check_batch_bound(request.documents().len(), limits, "rerank")?;
    preflight_rerank_input(request, &limits.input)
}

pub(crate) fn preflight_classification(
    request: &ClassificationInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    check_batch_bound(request.inputs().len(), limits, "classification")?;
    preflight_classification_input(request, &limits.input)
}

pub(crate) fn preflight_video_generation(
    request: &VideoGenerationInput,
    limits: &RequestLimits,
) -> Result<(), ServeError> {
    preflight_video_generation_input(request, &limits.input)
}

fn check_batch_bound(
    item_count: usize,
    limits: &RequestLimits,
    task: &str,
) -> Result<(), ServeError> {
    if item_count > limits.max_batch_items {
        return Err(ServeError::Capacity(format!(
            "{task} batch has {item_count} items; configured batch-item bound is {}",
            limits.max_batch_items
        )));
    }
    Ok(())
}
