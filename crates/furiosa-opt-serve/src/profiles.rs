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
