//! Declarative model task and output-format profiles.

use crate::ServeError;
use serde::{Deserialize, Serialize};

/// Host activation declared by a fixed-label classification profile.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassificationActivation {
    Sigmoid,
    Softmax,
}

/// Immutable score-task contract selected before an executor opens a device.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "task", rename_all = "snake_case", deny_unknown_fields)]
pub enum ScoringTaskProfile {
    Rerank {
        pair_template: RerankPairTemplate,
    },
    Classification {
        labels: Vec<String>,
        activation: ClassificationActivation,
    },
}

/// Checkpoint prompt template used to turn a query/document pair into score-head tokens.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RerankPairTemplate {
    Qwen3,
}

/// Model-output parser declared by a chat-serving profile.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatToolParser {
    /// Parse `{"tool_calls":[{"name":"...","arguments":{...}}]}` output.
    #[serde(rename = "openai_json")]
    OpenAiJson,
    /// Qwen's JSON objects between <tool_call> tags, without constrained generation.
    Qwen25,
    Qwen3,
    /// A direct JSON function object or list, as used by Llama/Mistral parsers.
    Json,
}

impl ScoringTaskProfile {
    /// Validate the profile before checkpoint inspection or device allocation.
    pub fn validate(&self) -> Result<(), ServeError> {
        if let Self::Classification { labels, .. } = self {
            if labels.is_empty() || labels.iter().any(|label| label.trim().is_empty()) {
                return Err(ServeError::Config(
                    "classification profile labels must be non-empty".into(),
                ));
            }
            if labels
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != labels.len()
            {
                return Err(ServeError::Config(
                    "classification profile labels must be unique".into(),
                ));
            }
        }
        Ok(())
    }
}

/// Load-time conversions the native model API implements for BF16 checkpoints.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoadQuantization {
    Fp8PerTensor,
}
impl LoadQuantization {
    pub(crate) fn model_quantization(self) -> furiosa_opt_models::Quantization {
        match self {
            Self::Fp8PerTensor => furiosa_opt_models::Quantization::Fp8Tensor,
        }
    }
}

/// How hidden rows become a sequence embedding.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingPooling {
    First,
    #[default]
    Last,
    Mean,
    All,
}

/// Namespaced PEFT adapter available to requests of one model.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AdapterConfig {
    pub name: String,
    pub checkpoint: String,
    #[serde(default)]
    pub revision: Option<String>,
    #[serde(default)]
    pub pinned: bool,
}

/// A bounded speculative proposal; target verification always decides emitted tokens.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
pub enum SpeculationConfig {
    Ngram {
        #[serde(default = "draft_width")]
        max_tokens: usize,
        #[serde(default = "ngram_min")]
        min_ngram: usize,
        #[serde(default = "ngram_max")]
        max_ngram: usize,
    },
    Suffix {
        #[serde(default = "draft_width")]
        max_tokens: usize,
        #[serde(default = "corpus_limit")]
        max_corpus_tokens: usize,
    },
    DraftModel {
        checkpoint: String,
        #[serde(default)]
        revision: Option<String>,
        #[serde(default)]
        chips: Vec<usize>,
        #[serde(default = "draft_width")]
        max_tokens: usize,
        #[serde(default)]
        mask_token_id: Option<u32>,
        #[serde(default)]
        parallel_drafting: bool,
    },
}
fn draft_width() -> usize {
    4
}
fn ngram_min() -> usize {
    1
}
fn ngram_max() -> usize {
    8
}
fn corpus_limit() -> usize {
    1_048_576
}
impl SpeculationConfig {
    pub fn max_tokens(&self) -> usize {
        match self {
            Self::Ngram { max_tokens, .. }
            | Self::Suffix { max_tokens, .. }
            | Self::DraftModel { max_tokens, .. } => *max_tokens,
        }
    }
    pub(crate) fn validate(&self) -> Result<(), ServeError> {
        if self.max_tokens() == 0 {
            return Err(ServeError::Config(
                "speculative max_tokens must be positive".into(),
            ));
        }
        match self {
            Self::Ngram {
                min_ngram,
                max_ngram,
                ..
            } if *min_ngram == 0 || min_ngram > max_ngram => Err(ServeError::Config(
                "ngram bounds must satisfy 1 <= min_ngram <= max_ngram".into(),
            )),
            Self::Suffix {
                max_corpus_tokens, ..
            } if *max_corpus_tokens == 0 => Err(ServeError::Config(
                "suffix corpus must hold at least one token".into(),
            )),
            Self::DraftModel { checkpoint, .. } if checkpoint.trim().is_empty() => Err(
                ServeError::Config("draft model checkpoint must not be empty".into()),
            ),
            Self::DraftModel {
                mask_token_id: Some(_),
                parallel_drafting: false,
                ..
            } => Err(ServeError::Config(
                "mask_token_id requires parallel_drafting=true".into(),
            )),
            _ => Ok(()),
        }
    }
}

/// H3 TeaCache's stock threshold and polynomial, applied to the first block's probe.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct TeaCacheConfig {
    pub rel_l1_thresh: f64,
    pub coefficients: [f64; 5],
}
impl Default for TeaCacheConfig {
    fn default() -> Self {
        Self {
            rel_l1_thresh: 0.17,
            coefficients: [
                2.283704065852778e3,
                -7.775977277886368e2,
                9.40841474135949e1,
                -4.232669906169421,
                2.173782527946167e-1,
            ],
        }
    }
}
impl TeaCacheConfig {
    pub(crate) fn validate(&self) -> Result<(), ServeError> {
        if !self.rel_l1_thresh.is_finite()
            || self.rel_l1_thresh <= 0.0
            || self.coefficients.iter().any(|v| !v.is_finite())
        {
            return Err(ServeError::Config(
                "TeaCache requires positive finite threshold and finite coefficients".into(),
            ));
        }
        Ok(())
    }
}

/// The reasoning delimiters served by Qwen-family checkpoints.
#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningParser {
    Qwen3,
}
impl ReasoningParser {
    pub(crate) fn stream(self) -> ReasoningStream {
        match self {
            Self::Qwen3 => ReasoningStream::default(),
        }
    }

    pub(crate) fn split(self, text: &str, finished: bool) -> (String, String) {
        let text = text.strip_prefix("<think>").unwrap_or(text);
        if let Some((reasoning, content)) = text.split_once("</think>") {
            return (
                reasoning.trim_start_matches('\n').to_owned(),
                content.trim_start_matches('\n').to_owned(),
            );
        }
        let mut end = text.len();
        if !finished {
            for tag in ["<think>", "</think>"] {
                for len in 1..tag.len() {
                    if text.ends_with(&tag[..len]) {
                        end = end.min(text.len() - len);
                    }
                }
            }
        }
        (
            text[..end].trim_start_matches('\n').to_owned(),
            String::new(),
        )
    }
}

/// Incrementally split Qwen3 reasoning while retaining only an ambiguous delimiter suffix.
pub(crate) struct ReasoningStream {
    prefix: String,
    pending: String,
    started: bool,
    closed: bool,
    trim_reasoning_newlines: bool,
    trim_content_newlines: bool,
}

impl Default for ReasoningStream {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            pending: String::new(),
            started: false,
            closed: false,
            trim_reasoning_newlines: true,
            trim_content_newlines: true,
        }
    }
}

impl ReasoningStream {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        self.push_owned(text.to_owned())
    }

    pub(crate) fn push_owned(&mut self, text: String) -> (String, String) {
        if !self.started {
            if self.prefix.is_empty() {
                if text.starts_with(Self::OPEN) {
                    self.started = true;
                    let mut body = text;
                    body.drain(..Self::OPEN.len());
                    return self.push_body(body);
                }
                if Self::OPEN.starts_with(&text) {
                    self.prefix = text;
                    return (String::new(), String::new());
                }
                self.started = true;
                return self.push_body(text);
            }
            self.prefix.push_str(&text);
            if self.prefix.starts_with(Self::OPEN) {
                self.started = true;
                let mut body = std::mem::take(&mut self.prefix);
                body.drain(..Self::OPEN.len());
                return self.push_body(body);
            }
            if Self::OPEN.starts_with(&self.prefix) {
                return (String::new(), String::new());
            }
            self.started = true;
            let prefix = std::mem::take(&mut self.prefix);
            return self.push_body(prefix);
        }
        self.push_body(text)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        if !self.started {
            self.started = true;
            let prefix = std::mem::take(&mut self.prefix);
            return (self.reasoning(prefix), String::new());
        }
        if self.closed {
            return (String::new(), String::new());
        }
        let pending = std::mem::take(&mut self.pending);
        (self.reasoning(pending), String::new())
    }

    fn push_body(&mut self, text: String) -> (String, String) {
        if self.closed {
            return (String::new(), self.content(text));
        }
        if self.pending.is_empty() {
            self.pending = text;
        } else {
            self.pending.push_str(&text);
        }
        if let Some(index) = self.pending.find(Self::CLOSE) {
            let content = self.pending.split_off(index + Self::CLOSE.len());
            self.pending.truncate(index);
            let reasoning = std::mem::take(&mut self.pending);
            self.closed = true;
            return (self.reasoning(reasoning), self.content(content));
        }
        let retained = (1..Self::CLOSE.len())
            .rev()
            .find(|length| self.pending.ends_with(&Self::CLOSE[..*length]))
            .unwrap_or(0);
        let split = self.pending.len() - retained;
        let suffix = self.pending.split_off(split);
        let safe = std::mem::replace(&mut self.pending, suffix);
        (self.reasoning(safe), String::new())
    }

    fn reasoning(&mut self, text: String) -> String {
        trim_leading_newlines(&mut self.trim_reasoning_newlines, text)
    }

    fn content(&mut self, text: String) -> String {
        trim_leading_newlines(&mut self.trim_content_newlines, text)
    }
}

fn trim_leading_newlines(trim: &mut bool, text: String) -> String {
    if !*trim {
        return text;
    }
    let leading = text.bytes().take_while(|byte| *byte == b'\n').count();
    if leading == text.len() {
        return String::new();
    }
    if leading == 0 {
        *trim = false;
        return text;
    }
    let mut text = text;
    text.drain(..leading);
    if !text.is_empty() {
        *trim = false;
    }
    text
}

#[cfg(test)]
mod union_tests {
    use super::*;
    #[test]
    fn reasoning_keeps_thinking_apart_from_content_and_partial_delimiters() {
        assert_eq!(
            ReasoningParser::Qwen3.split("<think>reason</think>answer", true),
            ("reason".into(), "answer".into())
        );
        assert_eq!(
            ReasoningParser::Qwen3.split("reason</thi", false),
            ("reason".into(), String::new())
        );
        assert_eq!(
            ReasoningParser::Qwen3
                .split("reason</think><tool_call>{}</tool_call>", true)
                .1,
            "<tool_call>{}</tool_call>"
        );
    }

    #[test]
    fn incremental_reasoning_matches_complete_split_at_every_character_boundary() {
        for text in [
            "<think>\nreason\n</think>\nanswer",
            "reason</think>answer",
            "<think>reason without a closing marker",
            "plain output",
            "<think>",
            "<thi",
            "<think>reason</thi",
        ] {
            let expected = ReasoningParser::Qwen3.split(text, true);
            let mut boundaries = text
                .char_indices()
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            boundaries.push(text.len());
            for boundary in boundaries {
                let mut parser = ReasoningParser::Qwen3.stream();
                let (first_reasoning, first_content) = parser.push(&text[..boundary]);
                let (second_reasoning, second_content) = parser.push(&text[boundary..]);
                let (last_reasoning, last_content) = parser.finish();
                assert_eq!(
                    (
                        first_reasoning + &second_reasoning + &last_reasoning,
                        first_content + &second_content + &last_content,
                    ),
                    expected,
                    "text={text:?}, boundary={boundary}"
                );
            }

            let mut parser = ReasoningParser::Qwen3.stream();
            let mut reasoning = String::new();
            let mut content = String::new();
            for character in text.chars() {
                let (next_reasoning, next_content) = parser.push(&character.to_string());
                reasoning.push_str(&next_reasoning);
                content.push_str(&next_content);
            }
            let (last_reasoning, last_content) = parser.finish();
            reasoning.push_str(&last_reasoning);
            content.push_str(&last_content);
            assert_eq!(
                (reasoning, content),
                expected,
                "text={text:?}, one-char chunks"
            );
        }
    }
    #[test]
    fn invalid_speculation_and_teacache_options_are_refused() {
        assert!(
            SpeculationConfig::Ngram {
                max_tokens: 4,
                min_ngram: 0,
                max_ngram: 8
            }
            .validate()
            .is_err()
        );
        assert!(
            SpeculationConfig::Suffix {
                max_tokens: 0,
                max_corpus_tokens: 1024
            }
            .validate()
            .is_err()
        );
        assert!(
            TeaCacheConfig {
                rel_l1_thresh: f64::NAN,
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn draft_mask_requires_parallel_mode_without_changing_serde_defaults() {
        let config: SpeculationConfig = serde_json::from_value(serde_json::json!({
            "method": "draft_model",
            "checkpoint": "draft",
            "mask_token_id": 7
        }))
        .unwrap();
        assert!(matches!(
            &config,
            SpeculationConfig::DraftModel {
                mask_token_id: Some(7),
                parallel_drafting: false,
                ..
            }
        ));
        assert!(matches!(config.validate(), Err(ServeError::Config(_))));

        let parallel: SpeculationConfig = serde_json::from_value(serde_json::json!({
            "method": "draft_model",
            "checkpoint": "draft",
            "mask_token_id": 7,
            "parallel_drafting": true
        }))
        .unwrap();
        assert!(parallel.validate().is_ok());
    }
}
