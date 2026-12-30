//! Protocol-neutral conversation, function validation, and assistant parsing.

use super::generation::{
    AssistantToolCall, AssistantToolFunction, RequestedToolChoice, ToolResponseContext,
};
use crate::{
    RequestId, ServeError,
    request::{
        ChatConversationMessage, ChatFunctionDefinition, ChatMessage, ChatToolDefinition,
        ContentPart, Prompt,
    },
};
use serde_json::Value;

pub(super) fn function_tools(
    functions: Vec<ChatFunctionDefinition>,
) -> Result<Vec<ChatToolDefinition>, ServeError> {
    let mut tools = Vec::with_capacity(functions.len());
    let mut names = std::collections::HashSet::new();
    for function in functions {
        if function.strict == Some(true) {
            return Err(ServeError::Unsupported("strict function schemas require constrained generation, which this greedy frontend does not support".into()));
        }
        let name = function.name.trim();
        if name != function.name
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
        if !function.parameters.is_object() && !function.parameters.is_boolean() {
            return Err(ServeError::InvalidRequest(format!(
                "function {name:?} parameters must be an object or boolean JSON Schema"
            )));
        }
        if function.parameters == false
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
        tools.push(ChatToolDefinition { function });
    }
    Ok(tools)
}

pub(super) fn conversation_prompt(
    normalized: Vec<ChatConversationMessage>,
    tools: Option<Vec<ChatToolDefinition>>,
) -> Result<Prompt, ServeError> {
    if normalized.is_empty() {
        return Err(ServeError::InvalidRequest(
            "messages must contain at least one item".into(),
        ));
    }
    for message in &normalized {
        if !matches!(
            message.role.as_str(),
            "system" | "developer" | "user" | "assistant" | "tool"
        ) {
            return Err(ServeError::InvalidRequest(format!(
                "unsupported chat role {:?}",
                message.role
            )));
        }
        if !message.tool_calls.is_empty() && message.role != "assistant" {
            return Err(ServeError::InvalidRequest(
                "tool_calls are valid only on assistant messages".into(),
            ));
        }
        if message.role == "tool"
            && message
                .tool_call_id
                .as_deref()
                .unwrap_or_default()
                .is_empty()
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
        for call in &message.tool_calls {
            if call.id.trim().is_empty()
                || call.function.name.trim().is_empty()
                || !call.function.arguments.is_object()
            {
                return Err(ServeError::InvalidRequest("assistant tool calls require a nonempty ID, function name and JSON object arguments".into()));
            }
        }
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
            "decoder generation does not support {kind:?} chat content parts"
        ))),
        None => Err(ServeError::InvalidRequest(
            "chat content part requires a type".into(),
        )),
    }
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
