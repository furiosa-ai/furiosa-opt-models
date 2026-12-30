//! Translate text-only Responses input into the shared chat prompt adapter.

use std::collections::{BTreeMap, HashSet};

use serde::Deserialize;
use serde_json::Value;

use super::super::{
    AssistantFunctionCallInput, AssistantToolCallInput, ChatCompletionMessage, MessageContent,
};
use crate::ServeError;

#[derive(Deserialize)]
struct InputMessage {
    #[serde(rename = "type")]
    kind: Option<String>,
    role: String,
    content: Value,
    id: Option<String>,
    status: Option<String>,
    #[serde(flatten)]
    unsupported: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
struct TextPart {
    #[serde(rename = "type")]
    kind: String,
    text: String,
    annotations: Option<Vec<Value>>,
    logprobs: Option<Vec<Value>>,
    #[serde(flatten)]
    unsupported: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionTool {
    #[serde(rename = "type")]
    kind: String,
    name: String,
    description: Option<String>,
    #[serde(default = "super::super::default_tool_parameters")]
    parameters: Value,
    strict: Option<bool>,
}

pub(super) fn function_tools(values: &[Value]) -> Result<Vec<Value>, ServeError> {
    values.iter().map(|value| {
        let kind = value.get("type").and_then(Value::as_str).ok_or_else(||ServeError::InvalidRequest("Responses tools require a string type".into()))?;
        if kind != "function" { return Err(ServeError::Unsupported("Responses supports only function tools".into())); }
        let tool: FunctionTool = serde_json::from_value(value.clone()).map_err(|error|ServeError::InvalidRequest(format!("invalid Responses function tool: {error}")))?;
        Ok(serde_json::json!({"type":tool.kind,"function":{"name":tool.name,"description":tool.description,
            "parameters":tool.parameters,"strict":tool.strict}}))
    }).collect()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionCall {
    #[serde(rename = "type")]
    _kind: String,
    id: Option<String>,
    status: Option<String>,
    call_id: String,
    name: String,
    arguments: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct FunctionOutput {
    #[serde(rename = "type")]
    _kind: String,
    id: Option<String>,
    call_id: String,
    output: Value,
}

fn item_metadata(id: Option<&str>, status: Option<&str>) -> Result<(), ServeError> {
    if id.is_some_and(|id| id.trim().is_empty()) {
        return Err(ServeError::InvalidRequest(
            "Responses item id must be nonempty".into(),
        ));
    }
    if status.is_some_and(|status| !matches!(status, "completed" | "incomplete")) {
        return Err(ServeError::Unsupported(
            "Responses input items must be completed or incomplete text history".into(),
        ));
    }
    Ok(())
}

pub(super) fn messages(
    input: Value,
    instructions: Option<&str>,
) -> Result<Vec<ChatCompletionMessage>, ServeError> {
    let mut messages = Vec::new();
    let mut calls = HashSet::new();
    let mut outputs = HashSet::new();
    if let Some(instructions) = instructions {
        messages.push(message("system".into(), instructions.to_owned()));
    }
    match input {
        Value::String(text) => messages.push(message("user".into(), text)),
        Value::Array(items) if !items.is_empty() => {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("function_call") => {
                        let call: FunctionCall = serde_json::from_value(item).map_err(|error| {
                            ServeError::InvalidRequest(format!(
                                "invalid Responses function_call: {error}"
                            ))
                        })?;
                        item_metadata(call.id.as_deref(), call.status.as_deref())?;
                        if call.call_id.trim().is_empty() {
                            return Err(ServeError::InvalidRequest(
                                "Responses function_call requires call_id".into(),
                            ));
                        }
                        if !calls.insert(call.call_id.clone()) {
                            return Err(ServeError::InvalidRequest(
                                "Responses function call IDs must be unique within input history"
                                    .into(),
                            ));
                        }
                        let call = AssistantToolCallInput {
                            id: call.call_id,
                            kind: "function".into(),
                            function: AssistantFunctionCallInput {
                                name: call.name,
                                arguments: call.arguments,
                            },
                        };
                        if let Some(last) = messages
                            .last_mut()
                            .filter(|message| message.role == "assistant")
                        {
                            last.tool_calls.push(call);
                        } else {
                            messages.push(ChatCompletionMessage {
                                role: "assistant".into(),
                                content: None,
                                name: None,
                                tool_call_id: None,
                                tool_calls: vec![call],
                            });
                        }
                        continue;
                    }
                    Some("function_call_output") => {
                        let output: FunctionOutput =
                            serde_json::from_value(item).map_err(|error| {
                                ServeError::InvalidRequest(format!(
                                    "invalid Responses function_call_output: {error}"
                                ))
                            })?;
                        item_metadata(output.id.as_deref(), None)?;
                        if output.call_id.trim().is_empty() {
                            return Err(ServeError::InvalidRequest(
                                "Responses function_call_output requires call_id".into(),
                            ));
                        }
                        if !calls.contains(&output.call_id)
                            || !outputs.insert(output.call_id.clone())
                        {
                            return Err(ServeError::InvalidRequest("Responses function outputs require one preceding call with the same call_id in input history".into()));
                        }
                        let content = text_content(output.output)?;
                        messages.push(ChatCompletionMessage {
                            role: "tool".into(),
                            content: Some(content),
                            name: None,
                            tool_call_id: Some(output.call_id),
                            tool_calls: Vec::new(),
                        });
                        continue;
                    }
                    _ => {}
                }
                if item
                    .get("type")
                    .and_then(Value::as_str)
                    .is_some_and(|kind| kind != "message")
                {
                    return Err(ServeError::Unsupported(
                        "Responses input supports only text message items".into(),
                    ));
                }
                let item: InputMessage = serde_json::from_value(item).map_err(|error| {
                    ServeError::InvalidRequest(format!("invalid Responses message: {error}"))
                })?;
                item_metadata(item.id.as_deref(), item.status.as_deref())?;
                if !item.unsupported.is_empty()
                    || item.kind.as_deref().is_some_and(|kind| kind != "message")
                    || item.role == "tool"
                {
                    return Err(ServeError::Unsupported("Responses input message fields, tool messages, and item references are unsupported".into()));
                }
                let content = text_content(item.content)?;
                messages.push(ChatCompletionMessage {
                    role: item.role,
                    content: Some(content),
                    name: None,
                    tool_call_id: None,
                    tool_calls: Vec::new(),
                });
            }
        }
        _ => {
            return Err(ServeError::InvalidRequest(
                "Responses input must be a string or nonempty message array".into(),
            ));
        }
    }
    Ok(messages)
}

fn message(role: String, text: String) -> ChatCompletionMessage {
    ChatCompletionMessage {
        role,
        content: Some(MessageContent::Text(text)),
        name: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }
}

fn text_content(content: Value) -> Result<MessageContent, ServeError> {
    Ok(match content {
        Value::String(text) => MessageContent::Text(text),
        Value::Array(parts) if !parts.is_empty() => {
            let mut text_parts = Vec::with_capacity(parts.len());
            for part in parts {
                let kind = part.get("type").and_then(Value::as_str).ok_or_else(|| {
                    ServeError::InvalidRequest(
                        "Responses content parts require a string type".into(),
                    )
                })?;
                if !matches!(kind, "input_text" | "output_text") {
                    return Err(ServeError::Unsupported(
                        "Responses input supports only input_text or output_text content".into(),
                    ));
                }
                let part: TextPart = serde_json::from_value(part).map_err(|error| {
                    ServeError::InvalidRequest(format!("invalid Responses text part: {error}"))
                })?;
                if !part.unsupported.is_empty()
                    || !matches!(part.kind.as_str(), "input_text" | "output_text")
                    || part
                        .annotations
                        .as_ref()
                        .is_some_and(|values| !values.is_empty())
                    || part
                        .logprobs
                        .as_ref()
                        .is_some_and(|values| !values.is_empty())
                {
                    return Err(ServeError::Unsupported(
                        "Responses text-part extensions are unsupported".into(),
                    ));
                }
                text_parts.push(serde_json::json!({"type": "text", "text": part.text}));
            }
            MessageContent::Parts(text_parts)
        }
        _ => {
            return Err(ServeError::InvalidRequest(
                "Responses message content must be text or nonempty text parts".into(),
            ));
        }
    })
}
