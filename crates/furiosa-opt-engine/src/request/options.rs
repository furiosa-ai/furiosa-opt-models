use serde::{Deserialize, Serialize};

/// Parsed sampling options; only greedy defaults are supported by this serving engine.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct SamplingOptions {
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

impl Default for SamplingOptions {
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

impl SamplingOptions {
    pub fn validate(&self) -> Result<(), crate::EngineError> {
        if !self.temperature.is_finite()
            || self.temperature < 0.0
            || !self.top_p.is_finite()
            || !(0.0..=1.0).contains(&self.top_p)
            || self.top_k == Some(0)
            || self
                .min_p
                .is_some_and(|value| !value.is_finite() || !(0.0..=1.0).contains(&value))
        {
            return Err(crate::EngineError::InvalidRequest(
                "invalid sampling controls".into(),
            ));
        }
        if (self.temperature != 0.0 && self.top_k != Some(1))
            || self.min_tokens != 0
            || self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || !self.logit_bias.is_empty()
            || self.allowed_token_ids.is_some()
            || self.logprobs.is_some()
        {
            return Err(crate::EngineError::Unsupported(
                "this serving engine uses opt-models's greedy token output; sampling controls, constraints and logprobs are unsupported".into(),
            ));
        }
        Ok(())
    }
}
