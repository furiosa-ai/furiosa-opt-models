//! Raw text/chat request shapes consumed by the serving text processor.

use serde::{Deserialize, Serialize};
use serde_json::Value;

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
    if messages.is_empty() {
        return Err(EngineError::InvalidRequest(
            "messages must contain at least one item".into(),
        ));
    }
    for message in messages {
        if !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err(EngineError::InvalidRequest(format!(
                "unsupported chat role {:?}",
                message.role
            )));
        }
        if !message.tool_calls.is_empty() && message.role != "assistant" {
            return Err(EngineError::InvalidRequest(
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
            return Err(EngineError::InvalidRequest(
                "tool messages require tool_call_id and content".into(),
            ));
        }
        if message.role != "tool" && message.tool_call_id.is_some() {
            return Err(EngineError::InvalidRequest(
                "tool_call_id is valid only on tool messages".into(),
            ));
        }
        for call in &message.tool_calls {
            if call.id.trim().is_empty()
                || call.function.name.trim().is_empty()
                || !call.function.arguments.is_object()
            {
                return Err(EngineError::InvalidRequest("assistant tool calls require a nonempty ID, function name and JSON object arguments".into()));
            }
        }
    }
    for tool in tools {
        if tool.function.name.trim().is_empty()
            || (!tool.function.parameters.is_object() && !tool.function.parameters.is_boolean())
        {
            return Err(EngineError::InvalidRequest(
                "chat function tools require a name and object or boolean parameters schema".into(),
            ));
        }
        if tool.function.strict == Some(true) {
            return Err(EngineError::Unsupported(
                "strict constrained tool generation is not supported".into(),
            ));
        }
    }
    Ok(())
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
