//! Token-level stop matching used after the serving layer tokenizes stop strings.

use crate::{EngineError, request::TokenStopSequence};

#[derive(Clone, Debug, Default)]
pub struct StopConditions {
    pub sequences: Vec<TokenStopSequence>,
    pub token_ids: Vec<u32>,
    pub min_tokens: usize,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    StopTokenId,
    StopSequence,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StopDecision {
    pub released_tokens: Vec<u32>,
    pub stop_reason: Option<StopReason>,
    pub pending_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct GenerationStopMatcher {
    conditions: StopConditions,
    pending: Vec<u32>,
    observed_tokens: usize,
    stopped: Option<StopReason>,
}

impl GenerationStopMatcher {
    pub fn new(conditions: StopConditions) -> Result<Self, EngineError> {
        if conditions
            .sequences
            .iter()
            .any(|sequence| sequence.token_ids.is_empty())
        {
            return Err(EngineError::InvalidRequest(
                "tokenized stop sequences must not be empty".into(),
            ));
        }
        Ok(Self {
            conditions,
            pending: Vec::new(),
            observed_tokens: 0,
            stopped: None,
        })
    }

    pub fn observe(&mut self, token_id: u32) -> StopDecision {
        if self.stopped.is_some() {
            return self.decision(Vec::new());
        }
        let eligible = self.observed_tokens >= self.conditions.min_tokens;
        if eligible && self.conditions.token_ids.contains(&token_id) {
            self.stopped = Some(StopReason::StopTokenId);
            let released = std::mem::take(&mut self.pending);
            return self.decision(released);
        }
        self.observed_tokens = self.observed_tokens.saturating_add(1);
        self.pending.push(token_id);

        if eligible {
            if let Some((start, end, include)) = self.matching_sequence() {
                let mut released = self.pending.drain(..start).collect::<Vec<_>>();
                if include {
                    released.extend(self.pending.drain(..end - start));
                }
                self.pending.clear();
                self.stopped = Some(StopReason::StopSequence);
                return self.decision(released);
            }
        }
        let retain = self.longest_possible_suffix();
        let split = self.pending.len().saturating_sub(retain);
        let released = self.pending.drain(..split).collect();
        self.decision(released)
    }

    pub fn finish(&mut self) -> Vec<u32> {
        std::mem::take(&mut self.pending)
    }

    fn matching_sequence(&self) -> Option<(usize, usize, bool)> {
        self.conditions
            .sequences
            .iter()
            .filter_map(|sequence| {
                self.pending
                    .windows(sequence.token_ids.len())
                    .position(|window| window == sequence.token_ids)
                    .map(|start| {
                        (
                            start,
                            start + sequence.token_ids.len(),
                            sequence.include_in_output,
                        )
                    })
            })
            .min_by_key(|(start, end, _)| (*start, *end))
    }

    fn longest_possible_suffix(&self) -> usize {
        self.conditions
            .sequences
            .iter()
            .map(|sequence| {
                let max = self
                    .pending
                    .len()
                    .min(sequence.token_ids.len().saturating_sub(1));
                (1..=max)
                    .rev()
                    .find(|&length| self.pending.ends_with(&sequence.token_ids[..length]))
                    .unwrap_or(0)
            })
            .max()
            .unwrap_or(0)
    }

    fn decision(&self, released_tokens: Vec<u32>) -> StopDecision {
        StopDecision {
            released_tokens,
            stop_reason: self.stopped,
            pending_tokens: self.pending.len(),
        }
    }
}
