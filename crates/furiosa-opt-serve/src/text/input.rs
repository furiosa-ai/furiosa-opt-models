//! Raw text/chat request shapes consumed by the serving text processor.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;

use crate::codec::{MediaInput, VideoFrame};
use furiosa_opt_engine::EngineError;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Prompt {
    Text(String),
    Chat(Vec<ChatMessage>),
    ChatWithTools {
        messages: Vec<ChatConversationMessage>,
        tools: Vec<ChatToolDefinition>,
    },
    TokenIds(Vec<u32>),
    Media(Vec<ContentPart>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatMessage {
    #[serde(deserialize_with = "deserialize_nonempty_role")]
    pub role: String,
    pub content: Vec<ContentPart>,
}

impl ChatMessage {
    pub fn new(role: String, content: Vec<ContentPart>) -> Result<Self, EngineError> {
        if role.trim().is_empty() {
            return Err(EngineError::InvalidRequest(
                "chat message role must not be empty".into(),
            ));
        }
        Ok(Self { role, content })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatConversationMessage {
    #[serde(deserialize_with = "deserialize_nonempty_role")]
    pub role: String,
    pub content: Vec<ContentPart>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ChatToolCall>,
}

fn deserialize_nonempty_role<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let role = String::deserialize(deserializer)?;
    if role.trim().is_empty() {
        return Err(serde::de::Error::custom(
            "chat message role must not be empty",
        ));
    }
    Ok(role)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolDefinition {
    pub function: ChatFunctionDefinition,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatFunctionDefinition {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub parameters: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatToolCall {
    pub id: String,
    pub function: ChatFunctionCall,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ChatFunctionCall {
    pub name: String,
    pub arguments: Value,
}

pub(crate) fn validate_chat_conversation(
    messages: &[ChatConversationMessage],
    tools: &[ChatToolDefinition],
) -> Result<(), EngineError> {
    validate_chat_conversation_with(
        messages,
        tools,
        EngineError::InvalidRequest,
        EngineError::Unsupported,
    )
}

pub(crate) fn validate_chat_conversation_with<E>(
    messages: &[ChatConversationMessage],
    tools: &[ChatToolDefinition],
    mut invalid_request: impl FnMut(String) -> E,
    mut unsupported: impl FnMut(String) -> E,
) -> Result<(), E> {
    if messages.is_empty() {
        return Err(invalid_request(
            "messages must contain at least one item".into(),
        ));
    }
    validate_chat_tool_definitions_with(tools, &mut invalid_request, &mut unsupported)?;
    for message in messages {
        if message.role.trim().is_empty() {
            return Err(invalid_request(
                "chat message role must not be empty".into(),
            ));
        }
        if !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err(invalid_request(format!(
                "unsupported chat role {:?}",
                message.role
            )));
        }
        if !message.tool_calls.is_empty() && message.role != "assistant" {
            return Err(invalid_request(
                "tool_calls are valid only on assistant messages".into(),
            ));
        }
        if message.role == "tool"
            && message
                .tool_call_id
                .as_deref()
                .unwrap_or_default()
                .trim()
                .is_empty()
        {
            return Err(invalid_request(
                "tool messages require tool_call_id and content".into(),
            ));
        }
        if message.role != "tool" && message.tool_call_id.is_some() {
            return Err(invalid_request(
                "tool_call_id is valid only on tool messages".into(),
            ));
        }
        for call in &message.tool_calls {
            if call.id.trim().is_empty()
                || !valid_chat_tool_name(&call.function.name)
                || !call.function.arguments.is_object()
            {
                return Err(invalid_request("assistant tool calls require a nonempty ID, valid function name and JSON object arguments".into()));
            }
        }
    }
    Ok(())
}

pub(crate) fn validate_chat_tool_definitions_with<E>(
    tools: &[ChatToolDefinition],
    mut invalid_request: impl FnMut(String) -> E,
    mut unsupported: impl FnMut(String) -> E,
) -> Result<(), E> {
    if tools.iter().any(|tool| tool.function.strict == Some(true)) {
        return Err(unsupported(
            "strict constrained tool generation is not supported".into(),
        ));
    }
    let mut names = HashSet::with_capacity(tools.len());
    for tool in tools {
        let name = &tool.function.name;
        if !valid_chat_tool_name(name) {
            return Err(invalid_request(
                "function names must contain 1 to 64 ASCII letters, digits, underscores, or hyphens"
                    .into(),
            ));
        }
        if !names.insert(name.as_str()) {
            return Err(invalid_request(format!("duplicate function name {name:?}")));
        }
        let schema = &tool.function.parameters;
        if !schema.is_object() && !schema.is_boolean() {
            return Err(invalid_request(format!(
                "function {name:?} parameters must be an object or boolean JSON Schema"
            )));
        }
        if schema == false
            || schema.get("type").is_some_and(|kind| match kind {
                Value::String(kind) => kind != "object",
                Value::Array(kinds) => !kinds.iter().any(|kind| kind == "object"),
                _ => true,
            })
        {
            return Err(invalid_request(format!(
                "function {name:?} parameters schema must admit object arguments"
            )));
        }
    }
    Ok(())
}

fn valid_chat_tool_name(name: &str) -> bool {
    (1..=64).contains(&name.len())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum ContentPart {
    Text(String),
    Image(MediaInput),
    ImageWithDetail {
        input: MediaInput,
        detail: ImageDetail,
    },
    Audio {
        input: MediaInput,
        task: AudioInputTask,
    },
    Video {
        frames: Vec<VideoFrame>,
        audio: Option<MediaInput>,
    },
    VideoContainer(MediaInput),
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageDetail {
    Low,
    Auto,
    High,
}

#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum AudioInputTask {
    Perception,
    Transcription,
    Translation,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn message(role: &str) -> ChatConversationMessage {
        ChatConversationMessage {
            role: role.into(),
            content: Vec::new(),
            name: None,
            tool_call_id: None,
            tool_calls: Vec::new(),
        }
    }

    fn tool(name: &str, parameters: Value, strict: Option<bool>) -> ChatToolDefinition {
        ChatToolDefinition {
            function: ChatFunctionDefinition {
                name: name.into(),
                description: None,
                parameters,
                strict,
            },
        }
    }

    #[test]
    fn chat_with_tools_validates_names_schemas_and_strict_mode() {
        let messages = [message("user")];
        let object_schema = serde_json::json!({"type":"object"});
        assert!(
            validate_chat_conversation(&messages, &[tool("lookup", object_schema.clone(), None)])
                .is_ok()
        );
        assert!(
            validate_chat_conversation(
                &messages,
                &[tool("has space", object_schema.clone(), None)]
            )
            .is_err()
        );
        assert!(
            validate_chat_conversation(
                &messages,
                &[
                    tool("lookup", object_schema.clone(), None),
                    tool("lookup", object_schema.clone(), None)
                ]
            )
            .is_err()
        );
        assert!(
            validate_chat_conversation(
                &messages,
                &[tool("lookup", serde_json::json!(false), None)]
            )
            .is_err()
        );
        assert!(
            validate_chat_conversation(
                &messages,
                &[tool("lookup", serde_json::json!({"type":"string"}), None)]
            )
            .is_err()
        );
        assert!(matches!(
            validate_chat_conversation(
                &messages,
                &[tool(
                    "lookup",
                    serde_json::json!({"type":"object"}),
                    Some(true)
                )]
            ),
            Err(EngineError::Unsupported(_))
        ));
    }

    #[test]
    fn direct_chat_with_tools_rejects_whitespace_only_roles() {
        assert!(matches!(
            validate_chat_conversation(&[message(" \t")], &[]),
            Err(EngineError::InvalidRequest(_))
        ));
    }
}
