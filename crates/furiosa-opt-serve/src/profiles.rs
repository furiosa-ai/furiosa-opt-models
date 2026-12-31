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
}
