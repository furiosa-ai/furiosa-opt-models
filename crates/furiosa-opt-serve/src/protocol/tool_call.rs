use std::collections::HashSet;

use serde_json::Value;

use crate::{EngineError, text::ChatToolDefinition};

use serde::{Deserialize, Serialize};

/// Server-side format used to parse model-generated tool-call text.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatToolParser {
    /// Parse an OpenAI `tool_calls` JSON envelope.
    #[serde(rename = "openai_json")]
    OpenAiJson,
    /// Parse Qwen JSON between `<tool_call>` tags.
    Qwen25,
    Qwen3,
    /// Parse a direct function object or list.
    Json,
}

/// One parsed model function call before HTTP response IDs and wire fields are attached.
#[derive(Clone, Debug, PartialEq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolCallEnvelope {
    tool_calls: Vec<ToolCallValue>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ToolCallValue {
    name: String,
    arguments: Value,
}

pub(crate) fn content(parser: ChatToolParser, output: &str) -> Option<String> {
    if !matches!(parser, ChatToolParser::Qwen25 | ChatToolParser::Qwen3) {
        return None;
    }
    let mut content = String::new();
    let mut remaining = output;
    while let Some((before, after)) = remaining.split_once("<tool_call>") {
        content.push_str(before);
        let (_, rest) = after.split_once("</tool_call>")?;
        remaining = rest;
    }
    content.push_str(remaining);
    let content = content.trim().to_owned();
    (!content.is_empty()).then_some(content)
}

pub(crate) fn parse(
    parser: ChatToolParser,
    output: &str,
    tools: &[ChatToolDefinition],
    parallel: bool,
) -> Result<Option<Vec<ParsedToolCall>>, EngineError> {
    let envelope = match parser {
        ChatToolParser::OpenAiJson => {
            let value = match serde_json::from_str::<Value>(output) {
                Ok(value) => value,
                Err(_) => return Ok(None),
            };
            if value.get("tool_calls").is_none() {
                return Ok(None);
            }
            serde_json::from_value::<ToolCallEnvelope>(value).map_err(|error| {
                EngineError::InvalidRequest(format!(
                    "model returned invalid tool-call JSON: {error}"
                ))
            })?
        }
        ChatToolParser::Qwen25 | ChatToolParser::Qwen3 => {
            let mut calls = Vec::new();
            let mut remaining = output;
            while let Some((_, after)) = remaining.split_once("<tool_call>") {
                let (call, rest) = after.split_once("</tool_call>").ok_or_else(|| {
                    EngineError::InvalidRequest("model returned unterminated tool_call".into())
                })?;
                calls.push(
                    serde_json::from_str::<ToolCallValue>(call.trim()).map_err(|e| {
                        EngineError::InvalidRequest(format!(
                            "model returned invalid tool_call: {e}"
                        ))
                    })?,
                );
                remaining = rest;
            }
            if calls.is_empty() {
                return Ok(None);
            }
            ToolCallEnvelope { tool_calls: calls }
        }
        ChatToolParser::Json => {
            let output = output
                .trim()
                .strip_prefix("[TOOL_CALLS]")
                .unwrap_or(output.trim())
                .trim();
            let value = match serde_json::from_str::<Value>(output) {
                Ok(value) => value,
                Err(_) => return Ok(None),
            };
            let values = if value.is_array() {
                value.as_array().expect("array").clone()
            } else if value.get("name").is_some() {
                vec![value]
            } else {
                return Ok(None);
            };
            let calls = values
                .into_iter()
                .map(|mut value| {
                    if let Some(arguments) =
                        value.as_object_mut().and_then(|o| o.remove("parameters"))
                    {
                        value["arguments"] = arguments;
                    }
                    serde_json::from_value::<ToolCallValue>(value).map_err(|e| {
                        EngineError::InvalidRequest(format!(
                            "model returned invalid function object: {e}"
                        ))
                    })
                })
                .collect::<Result<Vec<_>, _>>()?;
            ToolCallEnvelope { tool_calls: calls }
        }
    };
    if envelope.tool_calls.is_empty() {
        return Err(EngineError::InvalidRequest(
            "model returned an empty tool_calls array".into(),
        ));
    }
    if !parallel && envelope.tool_calls.len() > 1 {
        return Err(EngineError::InvalidRequest(
            "model returned multiple calls while parallel_tool_calls=false".into(),
        ));
    }
    let allowed_names = tools
        .iter()
        .map(|tool| tool.function.name.as_str())
        .collect::<HashSet<_>>();
    envelope
        .tool_calls
        .into_iter()
        .map(|call| {
            if !allowed_names.contains(call.name.as_str()) || !call.arguments.is_object() {
                return Err(EngineError::InvalidRequest(format!(
                    "model returned invalid arguments or undeclared function {:?}",
                    call.name
                )));
            }
            Ok(ParsedToolCall {
                name: call.name,
                arguments: call.arguments,
            })
        })
        .collect::<Result<Vec<_>, _>>()
        .map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    #[test]
    fn automatic_qwen_calls_preserve_text_and_validate_declared_functions() {
        let tools: Vec<ChatToolDefinition> = serde_json::from_value(
            json!([{"function":{"name":"weather","parameters":{"type":"object"}}}]),
        )
        .unwrap();
        let output = "Checking. <tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>";
        let calls = parse(ChatToolParser::Qwen25, output, &tools, true)
            .unwrap()
            .unwrap();
        assert_eq!(calls[0].name, "weather");
        assert_eq!(calls[0].arguments["city"], "Seoul");
        assert_eq!(
            content(ChatToolParser::Qwen25, output).as_deref(),
            Some("Checking.")
        );
        assert!(
            parse(
                ChatToolParser::Qwen25,
                &output.replace("weather", "unknown"),
                &tools,
                true
            )
            .is_err()
        );
        assert!(
            parse(
                ChatToolParser::Qwen25,
                &format!("{output}{output}"),
                &tools,
                false
            )
            .is_err()
        );
    }
}
