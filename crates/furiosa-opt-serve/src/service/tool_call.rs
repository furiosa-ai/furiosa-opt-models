use std::collections::HashSet;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    error::ServeError,
    request::{ChatToolDefinition, JsonSchemaConstraint},
};

use crate::profiles::ChatToolParser;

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

impl ChatToolParser {
    pub(crate) fn content(self, output: &str) -> Option<String> {
        if !matches!(self, Self::Qwen25 | Self::Qwen3) {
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
    /// Build one JSON Schema constraint for forced calls and named-tool selection.
    pub fn constraint(
        self,
        tools: &[ChatToolDefinition],
        parallel: bool,
    ) -> Result<JsonSchemaConstraint, ServeError> {
        let alternatives = tools
            .iter()
            .map(|tool| {
                let arguments = if tool.function.strict.unwrap_or(false) {
                    json!({
                        "allOf": [
                            {"type": "object"},
                            tool.function.parameters,
                        ]
                    })
                } else {
                    json!({"type": "object"})
                };
                json!({
                    "type": "object",
                    "properties": {
                        "name": {"enum": [tool.function.name]},
                        "arguments": arguments,
                    },
                    "required": ["name", "arguments"],
                    "additionalProperties": false,
                })
            })
            .collect::<Vec<_>>();
        let mut calls = json!({
            "type": "array",
            "minItems": 1,
            "items": {"anyOf": alternatives},
        });
        if !parallel {
            calls["maxItems"] = json!(1);
        }
        JsonSchemaConstraint::new(json!({
            "type": "object",
            "properties": {"tool_calls": calls},
            "required": ["tool_calls"],
            "additionalProperties": false,
        }))
    }

    /// Parse the declared JSON envelope and verify calls against the request's tools.
    pub fn parse(
        self,
        output: &str,
        tools: &[ChatToolDefinition],
        parallel: bool,
    ) -> Result<Option<Vec<ParsedToolCall>>, ServeError> {
        let envelope = match self {
            Self::OpenAiJson => {
                let value = match serde_json::from_str::<Value>(output) {
                    Ok(value) => value,
                    Err(_) => return Ok(None),
                };
                if value.get("tool_calls").is_none() {
                    return Ok(None);
                }
                serde_json::from_value::<ToolCallEnvelope>(value).map_err(|error| {
                    ServeError::InvalidRequest(format!(
                        "model returned invalid tool-call JSON: {error}"
                    ))
                })?
            }
            Self::Qwen25 | Self::Qwen3 => {
                let mut calls = Vec::new();
                let mut remaining = output;
                while let Some((_, after)) = remaining.split_once("<tool_call>") {
                    let (call, rest) = after.split_once("</tool_call>").ok_or_else(|| {
                        ServeError::InvalidRequest("model returned unterminated tool_call".into())
                    })?;
                    calls.push(serde_json::from_str::<ToolCallValue>(call.trim()).map_err(
                        |e| {
                            ServeError::InvalidRequest(format!(
                                "model returned invalid tool_call: {e}"
                            ))
                        },
                    )?);
                    remaining = rest;
                }
                if calls.is_empty() {
                    return Ok(None);
                }
                ToolCallEnvelope { tool_calls: calls }
            }
            Self::Json => {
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
                            ServeError::InvalidRequest(format!(
                                "model returned invalid function object: {e}"
                            ))
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                ToolCallEnvelope { tool_calls: calls }
            }
        };
        if envelope.tool_calls.is_empty() {
            return Err(ServeError::InvalidRequest(
                "model returned an empty tool_calls array".into(),
            ));
        }
        if !parallel && envelope.tool_calls.len() > 1 {
            return Err(ServeError::InvalidRequest(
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
                    return Err(ServeError::InvalidRequest(format!(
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
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn automatic_qwen_calls_preserve_text_and_validate_declared_functions() {
        let tools: Vec<ChatToolDefinition> = serde_json::from_value(
            json!([{"function":{"name":"weather","parameters":{"type":"object"}}}]),
        )
        .unwrap();
        let output = "Checking. <tool_call>{\"name\":\"weather\",\"arguments\":{\"city\":\"Seoul\"}}</tool_call>";
        let calls = ChatToolParser::Qwen25
            .parse(output, &tools, true)
            .unwrap()
            .unwrap();
        assert_eq!(calls[0].name, "weather");
        assert_eq!(calls[0].arguments["city"], "Seoul");
        assert_eq!(
            ChatToolParser::Qwen25.content(output).as_deref(),
            Some("Checking.")
        );
        assert!(
            ChatToolParser::Qwen25
                .parse(&output.replace("weather", "unknown"), &tools, true)
                .is_err()
        );
        assert!(
            ChatToolParser::Qwen25
                .parse(&format!("{output}{output}"), &tools, false)
                .is_err()
        );
    }
}
