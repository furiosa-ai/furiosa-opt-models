/// Maximum number of reported top logprobs per token.
pub const MAX_LOGPROB_COUNT: usize = 20;

use serde::{Deserialize, Serialize};

/// Parsed sampling options; only greedy defaults are supported by this frontend.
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
    pub fn validate(&self) -> Result<(), crate::ServeError> {
        if self.temperature != 0.0
            || self.top_p != 1.0
            || self.top_k.is_some()
            || self.min_p.is_some()
            || self.seed.is_some()
            || self.min_tokens != 0
            || self.repetition_penalty != 1.0
            || self.presence_penalty != 0.0
            || self.frequency_penalty != 0.0
            || !self.logit_bias.is_empty()
            || self.allowed_token_ids.is_some()
            || self.logprobs.is_some()
        {
            return Err(crate::ServeError::Unsupported(
                "this frontend uses opt-engine's greedy token output; sampling controls, constraints and logprobs are unsupported".into(),
            ));
        }
        Ok(())
    }
}

/// Optional logprob metadata reserved by the response schema; greedy requests do not produce it.
#[derive(Clone, Debug, Serialize)]
pub struct SampleResult {
    pub token_id: u32,
    pub logprob: Option<f32>,
    pub top_logprobs: Vec<(u32, f32)>,
    pub raw_logprob: Option<f32>,
}
