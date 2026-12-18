use std::{
    cmp::Ordering,
    collections::{HashMap, HashSet},
    sync::Arc,
};

use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use serde::Serialize;

use super::{error::SamplingError, ids::RequestId, types::LogitsSamplerConfig};

const GREEDY_TEMPERATURE_THRESHOLD: f32 = 1e-5;

#[derive(Clone, Debug, Default)]
pub struct SamplerContext<'a> {
    /// A grammar or model constraint. `None` means every vocabulary item is allowed.
    pub token_constraint: Option<TokenConstraint<'a>>,
}

#[derive(Clone, Copy, Debug)]
pub enum TokenConstraint<'a> {
    Ids(&'a [u32]),
    /// LSB-first bitset; bit `i` controls vocabulary token `i`.
    PackedMask(&'a [u8]),
}

#[derive(Clone, Debug, Serialize)]
pub struct SampleResult {
    pub token_id: u32,
    pub logprob: Option<f32>,
    /// Top-k raw-model logprobs, before request processors and sampling filters.
    pub top_logprobs: Vec<(u32, f32)>,
    /// Probability under raw model logits, before request processors.
    pub raw_logprob: Option<f32>,
}

/// One independent RNG stream per `(request, choice)`, so batch ordering cannot perturb output.
#[derive(Clone)]
pub struct HostLogitsSampler {
    rng: ChaCha20Rng,
    config: Arc<LogitsSamplerConfig>,
    history: SamplingHistory,
}

/// Compact checkpoint for restoring RNG state after a frontend rolls back request output.
#[derive(Clone)]
pub struct HostLogitsSamplerSnapshot {
    rng: ChaCha20Rng,
    config: Arc<LogitsSamplerConfig>,
    prompt_tokens: Arc<HashSet<u32>>,
    generated_len: usize,
}

#[derive(Clone, Debug, Default)]
struct SamplingHistory {
    prompt_tokens: Arc<HashSet<u32>>,
    generated_counts: HashMap<u32, usize>,
    generated_len: usize,
}

impl HostLogitsSampler {
    /// A provided seed gives the same per-choice stream across request IDs; both histories seed penalties.
    pub fn new(
        config: LogitsSamplerConfig,
        request: &RequestId,
        choice: usize,
        prompt_tokens: &[u32],
        generated_tokens: &[u32],
    ) -> Result<Self, SamplingError> {
        config.validate()?;
        let track_penalties = penalties_enabled(&config);
        let explicit_seed = config.seed.is_some();
        let seed = config.seed.unwrap_or_else(rand::random);
        let mut mixed = seed ^ 0x9e3779b97f4a7c15;
        if !explicit_seed {
            for byte in request.as_str().bytes() {
                mixed ^= u64::from(byte);
                mixed = mixed.wrapping_mul(0x100000001b3);
            }
        }
        mixed ^= (choice as u64).wrapping_mul(0xd6e8feb86659fd93);
        Ok(Self {
            rng: ChaCha20Rng::seed_from_u64(mixed),
            config: Arc::new(config),
            history: SamplingHistory::from_tokens(prompt_tokens, generated_tokens, track_penalties),
        })
    }

    /// Capture RNG and shared prompt state; generated counts rebuild only if a rollback restores it.
    pub fn snapshot(&self) -> HostLogitsSamplerSnapshot {
        HostLogitsSamplerSnapshot {
            rng: self.rng.clone(),
            config: Arc::clone(&self.config),
            prompt_tokens: Arc::clone(&self.history.prompt_tokens),
            generated_len: self.history.generated_len,
        }
    }

    pub fn sample(
        &mut self,
        logits: &[f32],
        context: SamplerContext<'_>,
    ) -> Result<SampleResult, SamplingError> {
        let result = self.sample_inner(logits, context);
        if let Ok(sample) = &result {
            self.history
                .record_generated(sample.token_id, penalties_enabled(&self.config));
        }
        result
    }

    /// Observe a token selected by a frontend while advancing this request's native RNG stream.
    /// The next native sample follows one draw per externally emitted token and its actual history.
    pub fn observe(&mut self, token_id: u32) {
        if self.config.temperature >= GREEDY_TEMPERATURE_THRESHOLD {
            let _ = self.rng.random::<f64>();
        }
        self.history
            .record_generated(token_id, penalties_enabled(&self.config));
    }

    fn sample_inner(
        &mut self,
        logits: &[f32],
        context: SamplerContext<'_>,
    ) -> Result<SampleResult, SamplingError> {
        let config = &self.config;
        validate_logits(logits)?;
        let greedy = config.temperature < GREEDY_TEMPERATURE_THRESHOLD;
        let scores_unchanged = config.allowed_token_ids.is_none()
            && config.logit_bias.is_empty()
            && (self.history.generated_len >= config.min_tokens
                || config.stop_token_ids.is_empty())
            && !penalties_enabled(config)
            && context.token_constraint.is_none()
            && config.min_p.is_none_or(|value| value <= 0.0)
            && config.top_k.is_none_or(|value| value == 0)
            && config.top_p >= 1.0;
        if greedy && scores_unchanged {
            let raw = config.logprobs.map(|_| log_softmax(logits)).transpose()?;
            let chosen = argmax(logits).ok_or_else(|| {
                SamplingError::InvalidRequest("sampling filters removed every token".into())
            })?;
            let requested = config.logprobs.unwrap_or(0);
            let top_logprobs = if requested > 0 {
                collect_top_logprobs(
                    raw.as_deref()
                        .expect("requested log probabilities have raw scores"),
                    requested,
                    None,
                )
            } else {
                Vec::new()
            };
            let logprob = raw.as_ref().map(|values| values[chosen]);
            return Ok(SampleResult {
                token_id: chosen as u32,
                logprob,
                top_logprobs,
                raw_logprob: logprob,
            });
        }
        let raw = config.logprobs.map(|_| log_softmax(logits)).transpose()?;
        let mut scores = logits.to_vec();

        if let Some(allowed) = config.allowed_token_ids.as_deref() {
            apply_allowed_ids(&mut scores, allowed)?;
        }
        if let Some(constraint) = context.token_constraint {
            match constraint {
                TokenConstraint::Ids(allowed) => apply_allowed_ids(&mut scores, allowed)?,
                TokenConstraint::PackedMask(mask) => apply_packed_mask(&mut scores, mask)?,
            }
        }

        for (&token, &bias) in &config.logit_bias {
            let score = scores.get_mut(token as usize).ok_or_else(|| {
                SamplingError::InvalidRequest(format!(
                    "logit_bias token ID {token} exceeds vocabulary"
                ))
            })?;
            *score += bias;
        }

        if self.history.generated_len < config.min_tokens {
            for &token in &config.stop_token_ids {
                if let Some(score) = scores.get_mut(token as usize) {
                    *score = f32::NEG_INFINITY;
                }
            }
        }

        if penalties_enabled(config) {
            apply_penalties(
                &mut scores,
                &self.history.prompt_tokens,
                &self.history.generated_counts,
                config.repetition_penalty,
                config.presence_penalty,
                config.frequency_penalty,
            );
        }
        ensure_candidate(&scores)?;

        if !greedy {
            for score in &mut scores {
                if score.is_finite() {
                    *score /= config.temperature;
                }
            }
        }

        if let Some(min_p) = config.min_p.filter(|value| *value > 0.0) {
            let probabilities = probabilities(&scores)?;
            let max_probability = probabilities.iter().copied().fold(0.0f64, f64::max);
            let cutoff = max_probability * f64::from(min_p);
            for (score, probability) in scores.iter_mut().zip(probabilities) {
                if probability < cutoff {
                    *score = f32::NEG_INFINITY;
                }
            }
        }

        if let Some(top_k) = config.top_k {
            if top_k > 0 {
                let mut order: Vec<usize> = (0..scores.len())
                    .filter(|&id| scores[id].is_finite())
                    .collect();
                let compare = |&left: &usize, &right: &usize| {
                    scores[right]
                        .total_cmp(&scores[left])
                        .then_with(|| left.cmp(&right))
                };
                if top_k <= order.len() {
                    order.select_nth_unstable_by(top_k - 1, compare);
                    let threshold = scores[order[top_k - 1]];
                    for score in &mut scores {
                        if *score < threshold {
                            *score = f32::NEG_INFINITY;
                        }
                    }
                }
            }
        }

        if config.top_p < 1.0 {
            let probs = probabilities(&scores)?;
            let mut order: Vec<usize> = (0..scores.len())
                .filter(|&id| scores[id].is_finite())
                .collect();
            order.sort_by(|&left, &right| {
                probs[right]
                    .total_cmp(&probs[left])
                    .then_with(|| left.cmp(&right))
            });
            let mut cumulative = 0.0;
            let mut keep_through = 0;
            for (rank, &id) in order.iter().enumerate() {
                cumulative += probs[id];
                keep_through = rank + 1;
                if cumulative >= f64::from(config.top_p) {
                    break;
                }
            }
            for &id in order.iter().skip(keep_through) {
                scores[id] = f32::NEG_INFINITY;
            }
        }

        let filtered_logprobs = (!greedy || config.logprobs.is_some())
            .then(|| log_softmax(&scores))
            .transpose()?;
        let chosen = if greedy {
            argmax(&scores).ok_or_else(|| {
                SamplingError::InvalidRequest("sampling filters removed every token".into())
            })?
        } else {
            Self::categorical(
                &mut self.rng,
                filtered_logprobs
                    .as_deref()
                    .expect("random sampling has filtered log probabilities"),
            )?
        };
        let requested = config.logprobs.unwrap_or(0);
        let top_logprobs = if requested > 0 {
            let raw = raw
                .as_deref()
                .expect("requested log probabilities have raw scores");
            collect_top_logprobs(raw, requested, None)
        } else {
            Vec::new()
        };

        Ok(SampleResult {
            token_id: chosen as u32,
            logprob: filtered_logprobs.as_ref().map(|values| values[chosen]),
            top_logprobs,
            raw_logprob: raw.as_ref().map(|values| values[chosen]),
        })
    }

    /// Score one known token against raw model logits, retaining top alternatives plus that token.
    pub fn score_token(
        logits: &[f32],
        token_id: u32,
        top_count: usize,
    ) -> Result<SampleResult, SamplingError> {
        let result = Self::score_token_inner(logits, token_id, top_count);
        result
    }

    fn score_token_inner(
        logits: &[f32],
        token_id: u32,
        top_count: usize,
    ) -> Result<SampleResult, SamplingError> {
        if top_count > super::types::MAX_LOGPROB_COUNT {
            return Err(SamplingError::InvalidRequest(
                "logprob count exceeds the configured maximum".into(),
            ));
        }
        validate_logits(logits)?;
        let raw = log_softmax(logits)?;
        let target = usize::try_from(token_id).expect("u32 fits usize");
        let target_logprob = *raw.get(target).ok_or_else(|| {
            SamplingError::Device(format!(
                "prompt token ID {token_id} exceeds decoder vocabulary"
            ))
        })?;
        let top_logprobs = collect_top_logprobs(&raw, top_count, Some((token_id, target_logprob)));
        Ok(SampleResult {
            token_id,
            logprob: Some(target_logprob),
            top_logprobs,
            raw_logprob: Some(target_logprob),
        })
    }

    fn categorical(rng: &mut ChaCha20Rng, logprobs: &[f32]) -> Result<usize, SamplingError> {
        let draw = rng.random::<f64>();
        let mut cumulative = 0.0;
        let mut last = None;
        for (id, logprob) in logprobs.iter().enumerate() {
            if logprob.is_finite() {
                last = Some(id);
                cumulative += f64::from(*logprob).exp();
                if draw < cumulative {
                    return Ok(id);
                }
            }
        }
        last.ok_or_else(|| {
            SamplingError::InvalidRequest("sampling filters removed every token".into())
        })
    }
}

fn collect_top_logprobs(
    raw: &[f32],
    limit: usize,
    required: Option<(u32, f32)>,
) -> Vec<(u32, f32)> {
    let mut top = raw
        .iter()
        .enumerate()
        .filter(|(_, logprob)| logprob.is_finite())
        .map(|(id, logprob)| (id as u32, *logprob))
        .collect::<Vec<_>>();
    let keep = limit.min(top.len());
    if keep < top.len() {
        top.select_nth_unstable_by(keep, compare_logprobs);
        top.truncate(keep);
    }
    if let Some((token_id, logprob)) = required {
        if !top.iter().any(|(id, _)| *id == token_id) {
            top.push((token_id, logprob));
        }
    }
    top.sort_unstable_by(compare_logprobs);
    top
}

fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    if logits.is_empty() || logits.len() > u32::MAX as usize {
        return Err(SamplingError::Device(
            "engine returned empty or oversized vocabulary logits".into(),
        ));
    }
    if logits
        .iter()
        .any(|value| value.is_nan() || *value == f32::INFINITY)
    {
        return Err(SamplingError::Device(
            "engine returned invalid logits".into(),
        ));
    }
    Ok(())
}

fn compare_logprobs(left: &(u32, f32), right: &(u32, f32)) -> Ordering {
    right
        .1
        .total_cmp(&left.1)
        .then_with(|| left.0.cmp(&right.0))
}

impl HostLogitsSamplerSnapshot {
    /// Restore one saved RNG point with the generated tokens retained by the frontend.
    pub fn restore(&self, generated_tokens: &[u32]) -> Result<HostLogitsSampler, SamplingError> {
        if generated_tokens.len() != self.generated_len {
            return Err(SamplingError::InvalidRequest(format!(
                "sampler snapshot expects {} generated tokens, got {}",
                self.generated_len,
                generated_tokens.len()
            )));
        }
        let track_penalties = penalties_enabled(&self.config);
        Ok(HostLogitsSampler {
            rng: self.rng.clone(),
            config: Arc::clone(&self.config),
            history: SamplingHistory {
                prompt_tokens: Arc::clone(&self.prompt_tokens),
                generated_counts: token_counts(generated_tokens, track_penalties),
                generated_len: self.generated_len,
            },
        })
    }
}

impl SamplingHistory {
    fn from_tokens(prompt: &[u32], generated: &[u32], track_penalties: bool) -> Self {
        Self {
            prompt_tokens: Arc::new(if track_penalties {
                prompt.iter().copied().collect()
            } else {
                HashSet::new()
            }),
            generated_counts: token_counts(generated, track_penalties),
            generated_len: generated.len(),
        }
    }

    fn record_generated(&mut self, token: u32, track_penalties: bool) {
        self.generated_len = self.generated_len.saturating_add(1);
        if track_penalties {
            increment_token_count(&mut self.generated_counts, token);
        }
    }
}

fn token_counts(tokens: &[u32], enabled: bool) -> HashMap<u32, usize> {
    if enabled {
        let mut counts = HashMap::new();
        for &token in tokens {
            increment_token_count(&mut counts, token);
        }
        counts
    } else {
        HashMap::new()
    }
}

fn increment_token_count(counts: &mut HashMap<u32, usize>, token: u32) {
    counts
        .entry(token)
        .and_modify(|count| *count = count.saturating_add(1))
        .or_insert(1);
}

fn apply_allowed_ids(scores: &mut [f32], allowed: &[u32]) -> Result<(), SamplingError> {
    if allowed.is_empty() {
        return Err(SamplingError::InvalidRequest(
            "constraint allows no token IDs".into(),
        ));
    }
    let mut mask = vec![false; scores.len()];
    for &token in allowed {
        let slot = mask.get_mut(token as usize).ok_or_else(|| {
            SamplingError::InvalidRequest(format!("allowed token ID {token} exceeds vocabulary"))
        })?;
        *slot = true;
    }
    for (score, allowed) in scores.iter_mut().zip(mask) {
        if !allowed {
            *score = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

fn apply_packed_mask(scores: &mut [f32], mask: &[u8]) -> Result<(), SamplingError> {
    let expected_bytes = scores.len().div_ceil(8);
    if mask.len() != expected_bytes {
        return Err(SamplingError::InvalidRequest(format!(
            "constraint mask has {} bytes; expected {expected_bytes}",
            mask.len()
        )));
    }
    for (token, score) in scores.iter_mut().enumerate() {
        if mask[token / 8] & (1 << (token % 8)) == 0 {
            *score = f32::NEG_INFINITY;
        }
    }
    Ok(())
}

fn apply_penalties(
    scores: &mut [f32],
    prompt_tokens: &HashSet<u32>,
    generated_counts: &HashMap<u32, usize>,
    repetition: f32,
    presence: f32,
    frequency: f32,
) {
    for (&token, &count) in generated_counts {
        apply_token_penalty(scores, token, count, repetition, presence, frequency);
    }
    for &token in prompt_tokens {
        if !generated_counts.contains_key(&token) {
            apply_token_penalty(scores, token, 0, repetition, presence, frequency);
        }
    }
}

fn apply_token_penalty(
    scores: &mut [f32],
    token: u32,
    generated_count: usize,
    repetition: f32,
    presence: f32,
    frequency: f32,
) {
    let Some(score) = scores.get_mut(token as usize) else {
        return;
    };
    if !score.is_finite() {
        return;
    }
    if repetition != 1.0 {
        *score = if *score < 0.0 {
            *score * repetition
        } else {
            *score / repetition
        };
    }
    if generated_count > 0 {
        *score -= presence;
    }
    *score -= frequency * generated_count as f32;
}

fn penalties_enabled(config: &LogitsSamplerConfig) -> bool {
    config.repetition_penalty != 1.0
        || config.presence_penalty != 0.0
        || config.frequency_penalty != 0.0
}

fn log_softmax(scores: &[f32]) -> Result<Vec<f32>, SamplingError> {
    ensure_candidate(scores)?;
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let normalizer = scores
        .iter()
        .filter(|score| score.is_finite())
        .map(|score| f64::from(*score - maximum).exp())
        .sum::<f64>();
    if !normalizer.is_finite() || normalizer == 0.0 {
        return Err(SamplingError::InvalidRequest(
            "sampling distribution has no finite mass".into(),
        ));
    }
    let log_normalizer = normalizer.ln() as f32 + maximum;
    Ok(scores
        .iter()
        .map(|score| {
            if score.is_finite() {
                *score - log_normalizer
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect())
}

fn probabilities(scores: &[f32]) -> Result<Vec<f64>, SamplingError> {
    let logprobs = log_softmax(scores)?;
    Ok(logprobs
        .iter()
        .map(|value| f64::from(*value).exp())
        .collect())
}

fn ensure_candidate(scores: &[f32]) -> Result<(), SamplingError> {
    if scores.iter().any(|score| score.is_finite()) {
        Ok(())
    } else {
        Err(SamplingError::InvalidRequest(
            "sampling filters removed every token".into(),
        ))
    }
}

fn argmax(scores: &[f32]) -> Option<usize> {
    scores
        .iter()
        .enumerate()
        .filter(|(_, score)| score.is_finite())
        .max_by(|(left_id, left), (right_id, right)| {
            left.total_cmp(right).then_with(|| right_id.cmp(left_id))
        })
        .map(|(id, _)| id)
}
