//! Shared text-protocol input and assistant-call parsing.

use super::generation::{
    AssistantToolCall, AssistantToolFunction, RequestedToolChoice, ToolResponseContext,
};
use crate::http::HttpError;
use crate::{
    RequestId,
    text::{
        ChatConversationMessage, ChatFunctionDefinition, ChatMessage, ChatToolDefinition, Prompt,
        validate_chat_conversation_with, validate_chat_tool_definitions_with,
    },
};
use serde_json::Value;

pub(super) fn function_tools(
    functions: Vec<ChatFunctionDefinition>,
) -> Result<Vec<ChatToolDefinition>, HttpError> {
    let tools = functions
        .into_iter()
        .map(|function| ChatToolDefinition { function })
        .collect::<Vec<_>>();
    validate_chat_tool_definitions_with(
        &tools,
        |message| HttpError::invalid_request(message),
        |message| HttpError::unsupported_operation(message),
    )?;
    Ok(tools)
}

pub(super) fn conversation_prompt(
    normalized: Vec<ChatConversationMessage>,
    tools: Option<Vec<ChatToolDefinition>>,
) -> Result<Prompt, HttpError> {
    validate_chat_conversation_with(
        &normalized,
        tools.as_deref().unwrap_or_default(),
        |message| HttpError::invalid_request(message),
        |message| HttpError::unsupported_operation(message),
    )?;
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
    let object = part
        .as_object()
        .ok_or_else(|| HttpError::invalid_request("each chat content part must be an object"))?;
    match object.get("type").and_then(Value::as_str) {
        Some("text") => {
            if object.len() != 2 {
                return Err(HttpError::invalid_request(
                    "text content parts accept only type and text",
                ));
            }
            object.get("text").and_then(Value::as_str).ok_or_else(|| {
                HttpError::invalid_request("text content part requires a string text")
            })
        }
        Some(kind) => Err(HttpError::unsupported_operation(format!(
            "decoder generation does not support {kind:?} chat content parts"
        ))),
        None => Err(HttpError::invalid_request(
            "chat content part requires a type",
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
                "model returned no tool calls for a required tool_choice",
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
