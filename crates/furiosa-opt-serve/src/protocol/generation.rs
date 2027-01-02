//! Shared generation controls, tool output contracts, and protocol metadata.

use crate::http::HttpError;
use crate::{
    RequestId,
    protocol::ChatToolParser,
    request::FinishReason,
    text::{ChatToolDefinition, GenerationSettings, ReasoningParser},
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
    pub(super) reasoning: Option<ReasoningParser>,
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
    pub(super) fn into_generation_settings(self) -> Result<GenerationSettings, HttpError> {
        let mut logit_bias = HashMap::new();
        for (token, bias) in self.logit_bias.unwrap_or_default() {
            let token = token.parse::<u32>().map_err(|_| {
                HttpError::invalid_request(format!("logit_bias key {token:?} is not a token ID"))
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
            .map_err(|_| HttpError::invalid_request("seed must be non-negative".into()))?;
        let mut settings = GenerationSettings::default();
        settings.sampler.seed = seed;
        if let Some(value) = self.min_tokens {
            settings.sampler.min_tokens = value;
        }
        if let Some(value) = self.temperature {
            settings.sampler.temperature = value;
        }
        if let Some(value) = self.top_p {
            settings.sampler.top_p = value;
        }
        settings.sampler.top_k = self.top_k.filter(|top_k| *top_k > 0);
        settings.sampler.min_p = self.min_p;
        settings.sampler.stop_token_ids = self.stop_token_ids.unwrap_or_default();
        if let Some(value) = self.repetition_penalty {
            settings.sampler.repetition_penalty = value;
        }
        if let Some(value) = self.presence_penalty {
            settings.sampler.presence_penalty = value;
        }
        if let Some(value) = self.frequency_penalty {
            settings.sampler.frequency_penalty = value;
        }
        settings.sampler.logit_bias = logit_bias;
        settings.sampler.allowed_token_ids = self.allowed_token_ids;
        settings.stop = stop;
        if let Some(include) = self.include_stop_str_in_output {
            settings.include_stop_str_in_output = include;
        }
        settings.prompt_logprobs = self.prompt_logprobs;
        settings.validate()?;
        Ok(settings)
    }
}

#[derive(Serialize)]
pub(super) struct CompletionUsage {
    pub(super) prompt_tokens: usize,
    pub(super) completion_tokens: usize,
    pub(super) total_tokens: usize,
}

pub(super) fn parse_request_id(value: Option<String>) -> Result<RequestId, HttpError> {
    match value {
        Some(value) => {
            RequestId::parse(value).map_err(|error| HttpError::invalid_request(error.to_string()))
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
    }
}
