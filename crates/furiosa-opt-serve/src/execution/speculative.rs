//! Host proposals and greedy rejection. Only the target's accepted prefix advances KV.

use crate::profiles::SpeculationConfig;
use std::collections::VecDeque;

pub(super) struct Speculation {
    config: Option<SpeculationConfig>,
    corpus: VecDeque<Vec<u32>>,
    corpus_tokens: usize,
}

impl Speculation {
    pub(super) fn new(config: Option<SpeculationConfig>) -> Self {
        Self {
            config,
            corpus: VecDeque::new(),
            corpus_tokens: 0,
        }
    }
    pub(super) fn width(&self) -> usize {
        self.config
            .as_ref()
            .map_or(0, SpeculationConfig::max_tokens)
    }
    pub(super) fn is_model(&self) -> bool {
        matches!(self.config, Some(SpeculationConfig::DraftModel { .. }))
    }
    pub(super) fn propose(&self, history: &[u32], count: usize) -> Vec<u32> {
        match self.config {
            Some(SpeculationConfig::Ngram {
                min_ngram,
                max_ngram,
                ..
            }) => continuation(history, history, min_ngram, max_ngram, count),
            Some(SpeculationConfig::Suffix { .. }) => {
                for width in (1..=history.len()).rev() {
                    for corpus in
                        std::iter::once(history).chain(self.corpus.iter().rev().map(Vec::as_slice))
                    {
                        let candidate = continuation(history, corpus, width, width, count);
                        if !candidate.is_empty() {
                            return candidate;
                        }
                    }
                }
                Vec::new()
            }
            _ => Vec::new(),
        }
    }
    pub(super) fn remember(&mut self, history: Vec<u32>) {
        let Some(SpeculationConfig::Suffix {
            max_corpus_tokens, ..
        }) = self.config
        else {
            return;
        };
        if history.len() > max_corpus_tokens {
            return;
        }
        while self.corpus_tokens + history.len() > max_corpus_tokens {
            self.corpus_tokens -= self
                .corpus
                .pop_front()
                .expect("nonempty bounded corpus")
                .len();
        }
        self.corpus_tokens += history.len();
        self.corpus.push_back(history);
    }
}

fn continuation(history: &[u32], corpus: &[u32], min: usize, max: usize, count: usize) -> Vec<u32> {
    if count == 0 || min > history.len() {
        return Vec::new();
    }
    for width in (min..=max.min(history.len()).min(corpus.len())).rev() {
        let suffix = &history[history.len() - width..];
        for start in 0..corpus.len().saturating_sub(width) {
            if &corpus[start..start + width] == suffix {
                let end = (start + width + count).min(corpus.len());
                return corpus[start + width..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// One token per matching draft, followed by the first mismatch or final bonus token.
pub(crate) fn accepted(targets: &[i32], drafts: &[u32]) -> usize {
    debug_assert_eq!(targets.len(), drafts.len() + 1);
    targets
        .iter()
        .zip(drafts)
        .take_while(|(target, draft)| i64::from(**target) == i64::from(**draft))
        .count()
        + 1
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejection_keeps_only_verified_prefix_and_bonus() {
        assert_eq!(accepted(&[4, 5, 6], &[4, 5]), 3);
        assert_eq!(accepted(&[4, 9, 6], &[4, 5]), 2);
        assert_eq!(accepted(&[9, 5, 6], &[4, 5]), 1);
    }
    #[test]
    fn ngram_and_completed_suffix_propose_known_continuations() {
        let ngram = Speculation::new(Some(SpeculationConfig::Ngram {
            max_tokens: 3,
            min_ngram: 1,
            max_ngram: 3,
        }));
        assert_eq!(ngram.propose(&[1, 2, 3, 1, 2], 2), vec![3, 1]);
        let mut suffix = Speculation::new(Some(SpeculationConfig::Suffix {
            max_tokens: 3,
            max_corpus_tokens: 5,
        }));
        suffix.remember(vec![1, 2, 3, 4]);
        assert_eq!(suffix.propose(&[8, 1, 2], 2), vec![3, 4]);
        suffix.remember(vec![5, 6, 7]);
        assert!(suffix.propose(&[8, 1, 2], 2).is_empty());
    }
}
