use serde::{Deserialize, Serialize};
use std::num::NonZeroUsize;

use crate::{
    catalog::TaskKind,
    error::ServeError,
    request::{
        ClassificationResponse, ClassificationResult, LabelScore, RerankPairTemplate,
        RerankResponse, RerankResult,
    },
};
use furiosa_opt_engine::Checkpoint;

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

impl ScoringTaskProfile {
    /// Return the serving task declared by this score profile.
    pub const fn task(&self) -> TaskKind {
        match self {
            Self::Rerank { .. } => TaskKind::Rerank,
            Self::Classification { .. } => TaskKind::Classify,
        }
    }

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

    /// Match declared result width to checkpoint metadata before loading model weights.
    pub fn validate_checkpoint(&self, checkpoint: &Checkpoint) -> Result<(), ServeError> {
        self.validate()?;
        let width = checkpoint_score_width(checkpoint)?;
        let expected = match self {
            Self::Rerank { .. } => 1,
            Self::Classification { labels, .. } => labels.len(),
        };
        if width != expected {
            return Err(ServeError::Unsupported(format!(
                "score task profile expects {expected} output labels; checkpoint declares {width}"
            )));
        }
        Ok(())
    }
}

/// Logical label width declared by a score checkpoint, excluding the compiled head's padding.
pub(crate) fn checkpoint_score_width(checkpoint: &Checkpoint) -> Result<usize, ServeError> {
    let config = checkpoint.config();
    let token_count = config
        .get("classifier_from_token")
        .and_then(serde_json::Value::as_array)
        .map(Vec::len);
    let method = config.get("method").and_then(serde_json::Value::as_str);
    let from_two_way = method == Some("from_2_way_softmax")
        || (config
            .get("is_original_qwen3_reranker")
            .and_then(serde_json::Value::as_bool)
            == Some(true));
    let width = token_count
        .map(|count| if from_two_way && count == 2 { 1 } else { count })
        .or_else(|| {
            config
                .get("num_labels")
                .and_then(serde_json::Value::as_u64)
                .and_then(|count| usize::try_from(count).ok())
        })
        .or_else(|| {
            config
                .get("id2label")
                .and_then(serde_json::Value::as_object)
                .map(|labels| labels.len())
        })
        .ok_or_else(|| {
            ServeError::Unsupported(
                "score checkpoint does not declare its output label width".into(),
            )
        })?;
    if width == 0 {
        return Err(ServeError::Unsupported(
            "score checkpoint declares no output labels".into(),
        ));
    }
    Ok(width)
}

/// Build a stably ordered reranking response from one scalar score per candidate.
pub fn finalize_rerank_scores(
    scores: &[f32],
    prompt_tokens: usize,
    top_n: Option<NonZeroUsize>,
) -> Result<RerankResponse, ServeError> {
    if scores.is_empty() || prompt_tokens == 0 || scores.iter().any(|score| !score.is_finite()) {
        return Err(ServeError::Device(
            "reranker scores or token usage are invalid".into(),
        ));
    }
    let mut results = scores
        .iter()
        .enumerate()
        .map(|(index, score)| (index, sigmoid(*score)))
        .collect::<Vec<_>>();
    results.sort_by(|left, right| {
        right
            .1
            .total_cmp(&left.1)
            .then_with(|| left.0.cmp(&right.0))
    });
    results.truncate(
        top_n
            .map_or(results.len(), NonZeroUsize::get)
            .min(results.len()),
    );
    let response = RerankResponse {
        prompt_tokens,
        results: results
            .into_iter()
            .map(|(index, score)| RerankResult { index, score })
            .collect(),
    };
    response
        .validate_for(scores.len(), top_n)
        .map_err(|error| {
            ServeError::Device(format!(
                "reranker finalization produced invalid output: {error}"
            ))
        })?;
    Ok(response)
}

/// Build a fixed-label classification response while preserving input and label order.
pub fn finalize_classification_scores(
    rows: &[Vec<f32>],
    prompt_tokens: usize,
    profile: &ScoringTaskProfile,
    use_activation: bool,
) -> Result<ClassificationResponse, ServeError> {
    let (labels, activation) = match profile {
        ScoringTaskProfile::Classification { labels, activation } => (labels, *activation),
        ScoringTaskProfile::Rerank { .. } => {
            return Err(ServeError::Config(
                "classification finalizer requires a classification profile".into(),
            ));
        }
    };
    profile.validate()?;
    if rows.is_empty() || prompt_tokens == 0 {
        return Err(ServeError::Device(
            "classifier scores or token usage are empty".into(),
        ));
    }
    let mut results = Vec::with_capacity(rows.len());
    for (index, row) in rows.iter().enumerate() {
        if row.len() != labels.len() || row.iter().any(|score| !score.is_finite()) {
            return Err(ServeError::Device(format!(
                "classifier score row {index} has invalid values or width"
            )));
        }
        let values = if use_activation {
            activate(row, activation)
        } else {
            row.clone()
        };
        results.push(ClassificationResult {
            index,
            labels: labels
                .iter()
                .zip(values)
                .map(|(label, score)| LabelScore {
                    label: label.clone(),
                    score,
                })
                .collect(),
        });
    }
    let response = ClassificationResponse {
        prompt_tokens,
        results,
    };
    response.validate_for(rows.len(), labels, use_activation)?;
    Ok(response)
}

fn activate(scores: &[f32], activation: ClassificationActivation) -> Vec<f32> {
    match activation {
        ClassificationActivation::Sigmoid => scores.iter().copied().map(sigmoid).collect(),
        ClassificationActivation::Softmax => {
            let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let mut values = scores
                .iter()
                .map(|score| (*score - maximum).exp())
                .collect::<Vec<_>>();
            let total = values.iter().sum::<f32>();
            values.iter_mut().for_each(|value| *value /= total);
            values
        }
    }
}

fn sigmoid(score: f32) -> f32 {
    if score >= 0.0 {
        1.0 / (1.0 + (-score).exp())
    } else {
        let exp = score.exp();
        exp / (1.0 + exp)
    }
}

#[cfg(test)]
mod tests {
    use super::{ClassificationActivation, ScoringTaskProfile, finalize_classification_scores};

    #[test]
    fn classification_applies_profile_activation_and_preserves_label() {
        let profile = ScoringTaskProfile::Classification {
            labels: vec!["relevant".into()],
            activation: ClassificationActivation::Sigmoid,
        };
        let output = finalize_classification_scores(&[vec![7.65625]], 26, &profile, true).unwrap();
        let label = &output.results[0].labels[0];

        assert_eq!(label.label, "relevant");
        assert!((label.score - 0.9995271).abs() < 2e-4);
    }
}
