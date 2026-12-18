use std::collections::HashSet;

use serde::Deserialize;
use serde_json::{Value, json};

use crate::{
    error::ServeError,
    request::{ChatToolDefinition, JsonSchemaConstraint},
};

/// Model-output parser declared by a chat-serving profile.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatToolParser {
    /// Parse `{"tool_calls":[{"name":"...","arguments":{...}}]}` output.
    #[serde(rename = "openai_json")]
    OpenAiJson,
}

/// One parsed model function call before frontend IDs and wire fields are attached.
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
        let value = match serde_json::from_str::<Value>(output) {
            Ok(value) => value,
            Err(_) => return Ok(None),
        };
        if value.get("tool_calls").is_none() {
            return Ok(None);
        }
        let envelope: ToolCallEnvelope = serde_json::from_value(value).map_err(|error| {
            ServeError::InvalidRequest(format!("model returned invalid tool-call JSON: {error}"))
        })?;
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
