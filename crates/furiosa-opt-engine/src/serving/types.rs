use serde::{Deserialize, Serialize};

use super::error::ServingError;

/// Logit transforms shared by native and framework sampling frontends.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct LogitsSamplerConfig {
    pub seed: Option<u64>,
    pub min_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: Option<usize>,
    pub min_p: Option<f32>,
    pub stop_token_ids: Vec<u32>,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub logit_bias: std::collections::HashMap<u32, f32>,
    /// Optional hard mask of vocabulary token IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allowed_token_ids: Option<Vec<u32>>,
    pub logprobs: Option<usize>,
}

impl Default for LogitsSamplerConfig {
    fn default() -> Self {
        Self {
            seed: None,
            min_tokens: 0,
            temperature: 0.0,
            top_p: 1.0,
            top_k: None,
            min_p: None,
            stop_token_ids: Vec::new(),
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            logit_bias: Default::default(),
            allowed_token_ids: None,
            logprobs: None,
        }
    }
}

impl LogitsSamplerConfig {
    /// Maximum number of token alternatives returned by serving logprob fields.
    pub const MAX_LOGPROB_COUNT: usize = 20;

    pub fn validate(&self) -> Result<(), ServingError> {
        let finite = [
            self.temperature,
            self.top_p,
            self.repetition_penalty,
            self.presence_penalty,
            self.frequency_penalty,
        ]
        .into_iter()
        .all(f32::is_finite);
        if !finite
            || self.temperature < 0.0
            || self.top_p <= 0.0
            || self.top_p > 1.0
            || self.repetition_penalty <= 0.0
        {
            return Err(ServingError::InvalidRequest(
                "sampling parameters are out of range".into(),
            ));
        }
        if self.top_k == Some(0)
            || self
                .min_p
                .is_some_and(|p| !p.is_finite() || !(0.0..=1.0).contains(&p))
        {
            return Err(ServingError::InvalidRequest(
                "top_k must be positive and min_p must be in [0, 1]".into(),
            ));
        }
        if self
            .logprobs
            .is_some_and(|count| count > Self::MAX_LOGPROB_COUNT)
        {
            return Err(ServingError::InvalidRequest(format!(
                "logprob count exceeds the maximum of {}",
                Self::MAX_LOGPROB_COUNT
            )));
        }
        if self.logit_bias.values().any(|bias| !bias.is_finite()) {
            return Err(ServingError::InvalidRequest(
                "logit_bias values must be finite".into(),
            ));
        }
        if self.allowed_token_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(ServingError::InvalidRequest(
                "allowed_token_ids must not be empty".into(),
            ));
        }
        Ok(())
    }
}
