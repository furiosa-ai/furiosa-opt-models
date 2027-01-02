//! Shared text-protocol input and assistant-call parsing.

use super::generation::{
    AssistantToolCall, AssistantToolFunction, RequestedToolChoice, ToolResponseContext,
};
use crate::http::HttpError;
use crate::{
    RequestId,
    text::{
        ChatConversationMessage, ChatFunctionDefinition, ChatMessage, ChatToolDefinition, Prompt,
        validate_chat_conversation,
    },
};
use serde_json::Value;

pub(super) fn function_tools(
    functions: Vec<ChatFunctionDefinition>,
) -> Result<Vec<ChatToolDefinition>, HttpError> {
    let mut tools = Vec::with_capacity(functions.len());
    let mut names = std::collections::HashSet::new();
    for function in functions {
        if function.strict == Some(true) {
            return Err(HttpError::unsupported_operation("strict function schemas require constrained generation, which this greedy serving engine does not support".into()));
        }
        let name = function.name.trim();
        if name != function.name
            || name.is_empty()
            || name.len() > 64
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
        {
            return Err(HttpError::invalid_request(
                "function names must contain 1 to 64 ASCII letters, digits, underscores, or hyphens"
                    .into(),
            ));
        }
        if !names.insert(name.to_owned()) {
            return Err(HttpError::invalid_request(format!(
                "duplicate function name {name:?}"
            )));
        }
        if !function.parameters.is_object() && !function.parameters.is_boolean() {
            return Err(HttpError::invalid_request(format!(
                "function {name:?} parameters must be an object or boolean JSON Schema"
            )));
        }
        if function.parameters == false
            || function
                .parameters
                .get("type")
                .is_some_and(|kind| match kind {
                    Value::String(kind) => kind != "object",
                    Value::Array(kinds) => !kinds.iter().any(|kind| kind == "object"),
                    _ => true,
                })
        {
            return Err(HttpError::invalid_request(format!(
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
) -> Result<Prompt, HttpError> {
    validate_chat_conversation(&normalized, tools.as_deref().unwrap_or_default())
        .map_err(HttpError::from)?;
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

pub(super) fn chat_text_content_part(part: &Value) -> Result<&str, HttpError> {
    let object = part.as_object().ok_or_else(|| {
        HttpError::invalid_request("each chat content part must be an object".into())
    })?;
    match object.get("type").and_then(Value::as_str) {
        Some("text") => {
            if object.len() != 2 {
                return Err(HttpError::invalid_request(
                    "text content parts accept only type and text".into(),
                ));
            }
            object.get("text").and_then(Value::as_str).ok_or_else(|| {
                HttpError::invalid_request("text content part requires a string text".into())
            })
        }
        Some(kind) => Err(HttpError::unsupported_operation(format!(
            "decoder generation does not support {kind:?} chat content parts"
        ))),
        None => Err(HttpError::invalid_request(
            "chat content part requires a type".into(),
        )),
    }
}

pub(super) fn parse_tool_output(
    text: &str,
    context: Option<&ToolResponseContext>,
) -> Result<Option<Vec<AssistantToolCall>>, HttpError> {
    let Some(context) = context else {
        return Ok(None);
    };
    if context.tools.is_empty() {
        return Ok(None);
    }
    let parsed = super::tool_call::parse(context.parser, text, &context.tools, context.parallel)
        .map_err(|error| HttpError::server_error(format!("parse model tool calls: {error}")))?;
    let Some(parsed) = parsed else {
        if matches!(
            context.choice,
            RequestedToolChoice::Required | RequestedToolChoice::Named(_)
        ) {
            return Err(HttpError::server_error(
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
            return Err(HttpError::server_error(format!(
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
                    HttpError::server_error(format!("serialize model tool arguments: {error}"))
                })?,
            },
        });
    }
    Ok(Some(calls))
}
