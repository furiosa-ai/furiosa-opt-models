//! Shared generation controls, tool output contracts, and protocol metadata.

use crate::{
    RequestId, ServeError,
    config::ChatToolParser,
    request::{ChatToolDefinition, FinishReason, SamplingConfig, SamplingOptions},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::HashMap,
    time::{SystemTime, UNIX_EPOCH},
};

#[derive(Clone, Debug, Eq, PartialEq)]
pub(super) enum RequestedToolChoice {
    None,
    Auto,
    Required,
    Named(String),
}

#[derive(Clone)]
pub(super) struct ToolResponseContext {
    pub(super) parser: ChatToolParser,
    pub(super) tools: Vec<ChatToolDefinition>,
    pub(super) choice: RequestedToolChoice,
    pub(super) parallel: bool,
    pub(super) reasoning: Option<crate::profiles::ReasoningParser>,
}

#[derive(Serialize)]
pub(super) struct AssistantToolCall {
    pub(super) id: String,
    #[serde(rename = "type")]
    pub(super) kind: &'static str,
    pub(super) function: AssistantToolFunction,
}

#[derive(Serialize)]
pub(super) struct AssistantToolFunction {
    pub(super) name: String,
    pub(super) arguments: String,
}

pub(super) fn default_tool_parameters() -> Value {
    json!({"type": "object"})
}

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum StopParam {
    One(String),
    Many(Vec<String>),
}

pub(super) struct OpenAiSamplingOptions {
    pub(super) temperature: Option<f32>,
    pub(super) top_p: Option<f32>,
    pub(super) top_k: Option<usize>,
    pub(super) min_p: Option<f32>,
    pub(super) seed: Option<i64>,
    pub(super) stop: Option<StopParam>,
    pub(super) include_stop_str_in_output: Option<bool>,
    pub(super) stop_token_ids: Option<Vec<u32>>,
    pub(super) min_tokens: Option<usize>,
    pub(super) repetition_penalty: Option<f32>,
    pub(super) presence_penalty: Option<f32>,
    pub(super) frequency_penalty: Option<f32>,
    pub(super) logit_bias: Option<HashMap<String, f32>>,
    pub(super) allowed_token_ids: Option<Vec<u32>>,
    pub(super) prompt_logprobs: Option<usize>,
}

impl OpenAiSamplingOptions {
    pub(super) fn into_engine_config(self) -> Result<SamplingConfig, ServeError> {
        let mut logit_bias = HashMap::new();
        for (token, bias) in self.logit_bias.unwrap_or_default() {
            let token = token.parse::<u32>().map_err(|_| {
                ServeError::InvalidRequest(format!("logit_bias key {token:?} is not a token ID"))
            })?;
            logit_bias.insert(token, bias);
        }
        let stop = match self.stop {
            Some(StopParam::One(stop)) => vec![stop],
            Some(StopParam::Many(stops)) => stops,
            None => Vec::new(),
        };
        let seed = self
            .seed
            .map(u64::try_from)
            .transpose()
            .map_err(|_| ServeError::InvalidRequest("seed must be non-negative".into()))?;
        let sampling = SamplingConfig {
            sampler: SamplingOptions {
                seed,
                min_tokens: self.min_tokens.unwrap_or(0),
                temperature: self.temperature.unwrap_or(0.0),
                top_p: self.top_p.unwrap_or(1.0),
                top_k: self.top_k.filter(|top_k| *top_k > 0),
                min_p: self.min_p,
                stop_token_ids: self.stop_token_ids.unwrap_or_default(),
                repetition_penalty: self.repetition_penalty.unwrap_or(1.0),
                presence_penalty: self.presence_penalty.unwrap_or(0.0),
                frequency_penalty: self.frequency_penalty.unwrap_or(0.0),
                logit_bias,
                allowed_token_ids: self.allowed_token_ids,
                logprobs: None,
            },
            stop,
            include_stop_str_in_output: self.include_stop_str_in_output.unwrap_or(false),
            prompt_logprobs: self.prompt_logprobs,
            ignore_eos: false,
            skip_special_tokens: true,
            chat_template_kwargs: Default::default(),
        };
        sampling.validate()?;
        Ok(sampling)
    }
}

#[derive(Serialize)]
pub(super) struct CompletionUsage {
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) total_tokens: usize,
}

pub(super) fn parse_request_id(value: Option<String>) -> Result<RequestId, ServeError> {
    match value {
        Some(value) => {
            RequestId::parse(value).map_err(|error| ServeError::InvalidRequest(error.to_string()))
        }
        None => Ok(RequestId::new()),
    }
}

pub(super) fn unix_seconds() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_secs())
}

pub(super) fn finish_reason_name(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolCalls => "tool_calls",
    }
}
