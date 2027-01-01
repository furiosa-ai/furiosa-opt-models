//! Completions wire normalization into shared generation inputs.

use super::*;
use crate::protocol::input::{chat_text_content_part, conversation_prompt, function_tools};
use crate::text::{
    ChatConversationMessage, ChatFunctionCall, ChatFunctionDefinition, ChatToolCall,
    ChatToolDefinition, ContentPart, Prompt,
};
use serde_json::json;

pub(super) fn completion_prompts(
    prompt: CompletionPrompt,
    echo: bool,
) -> Result<Vec<(Prompt, Option<String>)>, EngineError> {
    match prompt {
        CompletionPrompt::Text(text) => {
            let prefix = echo.then(|| text.clone());
            Ok(vec![(Prompt::Text(text), prefix)])
        }
        CompletionPrompt::TokenIds(token_ids) => {
            if echo {
                return Err(EngineError::Unsupported(
                    "completion echo for token-ID prompts requires tokenizer decoding".into(),
                ));
            }
            Ok(vec![(Prompt::TokenIds(token_ids), None)])
        }
        CompletionPrompt::TextBatch(texts) => {
            if texts.is_empty() {
                return Err(EngineError::InvalidRequest(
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
                return Err(EngineError::InvalidRequest(
                    "prompt batch must contain at least one prompt".into(),
                ));
            }
            if echo {
                return Err(EngineError::Unsupported(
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

pub(super) fn chat_output_constraint(value: Option<&Value>) -> Result<bool, EngineError> {
    let Some(value) = value else {
        return Ok(false);
    };
    let format = serde_json::from_value::<ChatResponseFormat>(value.clone()).map_err(|error| {
        EngineError::InvalidRequest(format!("invalid response_format: {error}"))
    })?;
    let schema = match format {
        ChatResponseFormat::Text => return Ok(false),
        ChatResponseFormat::JsonObject => json!({"type": "object"}),
        ChatResponseFormat::JsonSchema { json_schema } => {
            if json_schema.name.trim().is_empty() {
                return Err(EngineError::InvalidRequest(
                    "response_format.json_schema.name must not be empty".into(),
                ));
            }
            let _ = (json_schema.description, json_schema.strict);
            json_schema.schema
        }
    };
    if !schema.is_object() && !schema.is_boolean() {
        return Err(EngineError::InvalidRequest(
            "JSON Schema must be an object or boolean".into(),
        ));
    }
    Ok(true)
}

pub(super) fn chat_tools(
    values: Option<Vec<Value>>,
) -> Result<Vec<ChatToolDefinition>, EngineError> {
    let functions = values
        .unwrap_or_default()
        .into_iter()
        .map(|value| {
            let tool: OpenAiFunctionTool = serde_json::from_value(value).map_err(|error| {
                EngineError::InvalidRequest(format!("invalid tools entry: {error}"))
            })?;
            if tool.kind != "function" {
                return Err(EngineError::InvalidRequest(
                    "tools entries must have type=function".into(),
                ));
            }
            Ok(ChatFunctionDefinition {
                name: tool.function.name,
                description: tool.function.description,
                parameters: tool.function.parameters,
                strict: tool.function.strict,
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
    function_tools(functions)
}

pub(super) fn requested_tool_choice(
    value: Option<&Value>,
    tools: &[ChatToolDefinition],
) -> Result<RequestedToolChoice, EngineError> {
    let choice = match value {
        None if tools.is_empty() => RequestedToolChoice::None,
        None => RequestedToolChoice::Auto,
        Some(Value::String(mode)) => match mode.as_str() {
            "none" => RequestedToolChoice::None,
            "auto" => RequestedToolChoice::Auto,
            "required" => RequestedToolChoice::Required,
            _ => {
                return Err(EngineError::InvalidRequest(format!(
                    "unsupported tool_choice {mode:?}"
                )));
            }
        },
        Some(value @ Value::Object(_)) => {
            let named: NamedToolChoice =
                serde_json::from_value(value.clone()).map_err(|error| {
                    EngineError::InvalidRequest(format!("invalid named tool_choice: {error}"))
                })?;
            if named.kind != "function" || named.function.name.trim().is_empty() {
                return Err(EngineError::InvalidRequest(
                    "named tool_choice requires type=function and a nonempty function name".into(),
                ));
            }
            RequestedToolChoice::Named(named.function.name)
        }
        Some(_) => {
            return Err(EngineError::InvalidRequest(
                "tool_choice must be none, auto, required, or a named function".into(),
            ));
        }
    };
    match &choice {
        RequestedToolChoice::Required if tools.is_empty() => Err(EngineError::InvalidRequest(
            "tool_choice=required needs at least one function tool".into(),
        )),
        RequestedToolChoice::Named(name)
            if !tools.iter().any(|tool| tool.function.name == *name) =>
        {
            Err(EngineError::InvalidRequest(format!(
                "tool_choice names unknown function {name:?}"
            )))
        }
        _ => Ok(choice),
    }
}

pub(super) fn prompt(
    messages: Vec<ChatCompletionMessage>,
    tools: Option<Vec<ChatToolDefinition>>,
) -> Result<Prompt, EngineError> {
    if messages.is_empty() {
        return Err(EngineError::InvalidRequest(
            "messages must contain at least one item".into(),
        ));
    }
    let mut normalized = Vec::with_capacity(messages.len());
    for message in messages {
        let has_tool_calls = !message.tool_calls.is_empty();
        if message.content.is_none() && !(message.role == "assistant" && has_tool_calls) {
            return Err(EngineError::InvalidRequest(
                "message content may be null only when assistant supplies tool_calls".into(),
            ));
        }
        let content = match message.content {
            None => Vec::new(),
            Some(MessageContent::Text(text)) => vec![ContentPart::Text(text)],
            Some(MessageContent::Parts(parts)) => {
                let mut content = Vec::with_capacity(parts.len());
                for part in parts {
                    content.push(ContentPart::Text(chat_text_content_part(&part)?.to_owned()));
                }
                content
            }
        };
        let tool_calls = message
            .tool_calls
            .into_iter()
            .map(|call| {
                if call.id.trim().is_empty() || call.kind != "function" || call.function.name.trim().is_empty() {
                    return Err(EngineError::InvalidRequest(
                        "assistant tool calls require a nonempty ID, type=function, and function name".into(),
                    ));
                }
                let arguments = serde_json::from_str::<Value>(&call.function.arguments).map_err(|error| {
                    EngineError::InvalidRequest(format!("tool call arguments must be valid JSON: {error}"))
                })?;
                if !arguments.is_object() {
                    return Err(EngineError::InvalidRequest(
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
            .collect::<Result<Vec<_>, EngineError>>()?;
        normalized.push(ChatConversationMessage {
            role: message.role,
            content,
            name: message.name,
            tool_call_id: message.tool_call_id,
            tool_calls,
        });
    }
    conversation_prompt(normalized, tools)
}

pub(super) fn chat_echo_prefix(
    messages: &[ChatCompletionMessage],
    echo: bool,
) -> Result<Option<String>, EngineError> {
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
                .try_fold(String::new(), |mut text, part| -> Result<_, EngineError> {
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
) -> Result<(), EngineError> {
    if !streaming && options.is_some_and(|options| options.include_usage.is_some()) {
        return Err(EngineError::InvalidRequest(
            "stream_options requires stream=true".into(),
        ));
    }
    Ok(())
}
