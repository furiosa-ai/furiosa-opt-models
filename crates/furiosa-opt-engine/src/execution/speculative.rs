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
        self.propose_parts(history, &[], count)
    }

    pub(super) fn propose_parts(
        &self,
        initial: &[u32],
        generated: &[u32],
        count: usize,
    ) -> Vec<u32> {
        let mut work_budget = 65_536usize;
        self.propose_parts_with_budget(initial, generated, count, &mut work_budget)
    }

    fn propose_parts_with_budget(
        &self,
        initial: &[u32],
        generated: &[u32],
        count: usize,
        work_budget: &mut usize,
    ) -> Vec<u32> {
        if count == 0 {
            return Vec::new();
        }
        let history = TokenHistory::two(initial, generated);
        match self.config {
            Some(SpeculationConfig::Ngram {
                min_ngram,
                max_ngram,
                ..
            }) => continuation(history, history, min_ngram, max_ngram, count, work_budget),
            Some(SpeculationConfig::Suffix { .. }) => {
                for width in (1..=history.len()).rev() {
                    for corpus in std::iter::once(history).chain(
                        self.corpus
                            .iter()
                            .rev()
                            .map(|corpus| TokenHistory::one(corpus)),
                    ) {
                        let candidate =
                            continuation(history, corpus, width, width, count, work_budget);
                        if *work_budget == 0 {
                            return Vec::new();
                        }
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
    pub(super) fn remembers_history(&self) -> bool {
        matches!(self.config, Some(SpeculationConfig::Suffix { .. }))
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
        let retained_limit = max_corpus_tokens - history.len();
        while self.corpus_tokens > retained_limit {
            let Some(old) = self.corpus.pop_front() else {
                // Repair inconsistent accounting instead of panicking in request execution.
                self.corpus_tokens = 0;
                break;
            };
            self.corpus_tokens = self.corpus_tokens.saturating_sub(old.len());
        }
        self.corpus_tokens += history.len();
        self.corpus.push_back(history);
    }
}

fn continuation(
    history: TokenHistory<'_>,
    corpus: TokenHistory<'_>,
    min: usize,
    max: usize,
    count: usize,
    work_budget: &mut usize,
) -> Vec<u32> {
    if count == 0 || min > history.len() {
        return Vec::new();
    }
    // A corpus entry with no candidate start positions still costs one scan in the outer loop.
    if *work_budget == 0 {
        return Vec::new();
    }
    *work_budget -= 1;
    for width in (min..=max.min(history.len()).min(corpus.len())).rev() {
        for start in 0..corpus.len().saturating_sub(width) {
            if *work_budget < width {
                *work_budget = 0;
                return Vec::new();
            }
            *work_budget -= width;
            if history.range_equals(history.len() - width, corpus, start, width) {
                let end = (start + width + count).min(corpus.len());
                return corpus.to_vec(start + width, end);
            }
        }
    }
    Vec::new()
}

#[derive(Clone, Copy)]
struct TokenHistory<'a> {
    initial: &'a [u32],
    generated: &'a [u32],
}

impl<'a> TokenHistory<'a> {
    const fn two(initial: &'a [u32], generated: &'a [u32]) -> Self {
        Self { initial, generated }
    }

    const fn one(tokens: &'a [u32]) -> Self {
        Self {
            initial: tokens,
            generated: &[],
        }
    }

    fn len(self) -> usize {
        self.initial.len() + self.generated.len()
    }

    fn token(self, index: usize) -> u32 {
        if index < self.initial.len() {
            self.initial[index]
        } else {
            self.generated[index - self.initial.len()]
        }
    }

    fn range_equals(self, start: usize, other: Self, other_start: usize, count: usize) -> bool {
        (0..count).all(|offset| self.token(start + offset) == other.token(other_start + offset))
    }

    fn to_vec(self, start: usize, end: usize) -> Vec<u32> {
        (start..end).map(|index| self.token(index)).collect()
    }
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
    fn adversarial_suffix_search_has_a_bounded_fallback() {
        let suffix = Speculation::new(Some(SpeculationConfig::Suffix {
            max_tokens: 3,
            max_corpus_tokens: 4096,
        }));
        let mut history = vec![1; 4095];
        history.push(2);
        assert!(suffix.propose(&history, 3).is_empty());
        assert!(suffix.propose(&history, 0).is_empty());
    }

    #[test]
    fn public_suffix_search_falls_back_when_a_match_is_beyond_its_work_budget() {
        let mut suffix = Speculation::new(Some(SpeculationConfig::Suffix {
            max_tokens: 1,
            max_corpus_tokens: 65_539,
        }));
        let mut corpus = vec![1; 65_537];
        corpus.extend([7, 42]);
        suffix.remember(corpus);
        let history = [7];

        assert!(suffix.propose(&history, 1).is_empty());

        let mut reference_budget = usize::MAX;
        assert_eq!(
            suffix.propose_parts_with_budget(&history, &[], 1, &mut reference_budget),
            vec![42]
        );
    }

    #[test]
    fn suffix_search_charges_short_corpus_scans_to_the_work_budget() {
        let mut suffix = Speculation::new(Some(SpeculationConfig::Suffix {
            max_tokens: 3,
            max_corpus_tokens: 1024,
        }));
        for _ in 0..512 {
            suffix.remember(vec![1]);
        }

        let history = vec![2; 64];
        let mut work_budget = 32;
        let proposal = suffix.propose_parts_with_budget(&history, &[], 1, &mut work_budget);

        assert!(proposal.is_empty());
        assert_eq!(work_budget, 0);
    }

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
