use crate::error::ServeError;

/// Token IDs and decoded strings that end one generated sequence.
#[derive(Clone, Debug, Default)]
pub struct StopConditions {
    pub stop_strings: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub min_tokens: usize,
}

/// Cause that ended generation at a stop condition.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StopReason {
    StopTokenId,
    StopString,
}

/// Safe text released by one observation, plus matcher state needed by the stream owner.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct StopDecision {
    pub released_text: String,
    pub stop_reason: Option<StopReason>,
    pub pending_text_bytes: usize,
}

/// Match token stops and cross-token text stops while withholding possible delimiters.
#[derive(Clone, Debug)]
pub struct GenerationStopMatcher {
    conditions: StopConditions,
    include_stop_str_in_output: bool,
    pending_text: String,
    stop_reason: Option<StopReason>,
    observed_tokens: usize,
}

impl GenerationStopMatcher {
    /// Build one matcher and reject empty text delimiters.
    #[cfg(test)]
    pub fn new(conditions: StopConditions) -> Result<Self, ServeError> {
        Self::new_with_stop_string_output(conditions, false)
    }

    /// Build one matcher that can retain a matched text delimiter in emitted output.
    pub fn new_with_stop_string_output(
        conditions: StopConditions,
        include_stop_str_in_output: bool,
    ) -> Result<Self, ServeError> {
        if conditions.stop_strings.iter().any(String::is_empty) {
            return Err(ServeError::InvalidRequest(
                "stop strings must not be empty".into(),
            ));
        }
        Ok(Self {
            conditions,
            include_stop_str_in_output,
            pending_text: String::new(),
            stop_reason: None,
            observed_tokens: 0,
        })
    }

    /// Observe one sampled token and its newly decoded text; release only text that cannot form a stop.
    pub fn observe(&mut self, token_id: u32, decoded_delta: &str) -> StopDecision {
        if let Some(stop_reason) = self.stop_reason {
            return StopDecision {
                released_text: String::new(),
                stop_reason: Some(stop_reason),
                pending_text_bytes: 0,
            };
        }

        let output_tokens = self.observed_tokens.saturating_add(1);
        if self.stops_on(token_id) {
            self.stop_reason = Some(StopReason::StopTokenId);
            return StopDecision {
                released_text: std::mem::take(&mut self.pending_text),
                stop_reason: self.stop_reason,
                pending_text_bytes: 0,
            };
        }

        self.observed_tokens = output_tokens;
        self.observe_text(decoded_delta)
    }

    pub(crate) fn stops_on(&self, token_id: u32) -> bool {
        self.observed_tokens.saturating_add(1) > self.conditions.min_tokens
            && self.conditions.stop_token_ids.contains(&token_id)
    }

    /// Observe decoder tail text without inventing another sampled token.
    pub(crate) fn observe_text(&mut self, decoded_delta: &str) -> StopDecision {
        if let Some(stop_reason) = self.stop_reason {
            return StopDecision {
                released_text: String::new(),
                stop_reason: Some(stop_reason),
                pending_text_bytes: 0,
            };
        }
        let stops_enabled = self.observed_tokens > self.conditions.min_tokens;
        self.pending_text.push_str(decoded_delta);
        if !stops_enabled {
            let release_end = self.pending_prefix_start();
            let released_text = self.pending_text[..release_end].to_owned();
            self.pending_text.drain(..release_end);
            return StopDecision {
                released_text,
                stop_reason: None,
                pending_text_bytes: self.pending_text.len(),
            };
        }

        if let Some((match_start, match_end)) = self.earliest_match() {
            let release_end = if self.include_stop_str_in_output {
                match_end
            } else {
                match_start
            };
            let released_text = self.pending_text[..release_end].to_owned();
            self.pending_text.clear();
            self.stop_reason = Some(StopReason::StopString);
            return StopDecision {
                released_text,
                stop_reason: self.stop_reason,
                pending_text_bytes: 0,
            };
        }

        let release_end = self.pending_prefix_start();
        let released_text = self.pending_text[..release_end].to_owned();
        self.pending_text.drain(..release_end);
        StopDecision {
            released_text,
            stop_reason: None,
            pending_text_bytes: self.pending_text.len(),
        }
    }

    /// Flush a partial stop prefix when generation ends for a reason other than a text match.
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.pending_text)
    }

    fn earliest_match(&self) -> Option<(usize, usize)> {
        self.conditions
            .stop_strings
            .iter()
            .enumerate()
            .filter_map(|(order, stop)| {
                self.pending_text
                    .find(stop)
                    .map(|start| (start + stop.len(), order, start))
            })
            .min_by_key(|(end, order, _)| (*end, *order))
            .map(|(end, _, start)| (start, end))
    }

    fn pending_prefix_start(&self) -> usize {
        self.pending_text
            .char_indices()
            .map(|(start, _)| start)
            .chain(std::iter::once(self.pending_text.len()))
            .filter(|&start| {
                let suffix = &self.pending_text[start..];
                !suffix.is_empty()
                    && self
                        .conditions
                        .stop_strings
                        .iter()
                        .any(|stop| suffix.len() < stop.len() && stop.starts_with(suffix))
            })
            .min()
            .unwrap_or(self.pending_text.len())
    }
}

#[cfg(test)]
mod tests {
    use super::{GenerationStopMatcher, StopConditions, StopReason};

    #[test]
    fn withholds_cross_token_delimiter_and_later_text() {
        let mut matcher = GenerationStopMatcher::new(StopConditions {
            stop_strings: vec!["<END>".into()],
            stop_token_ids: Vec::new(),
            min_tokens: 0,
        })
        .unwrap();

        let first = matcher.observe(1, "hello<EN");
        let second = matcher.observe(2, "D>ignored");

        assert_eq!(first.released_text, "hello");
        assert_eq!(first.pending_text_bytes, 3);
        assert_eq!(second.released_text, "");
        assert_eq!(second.stop_reason, Some(StopReason::StopString));
        assert_eq!(matcher.finish(), "");
    }

    #[test]
    fn chooses_earliest_completion_then_list_order() {
        let mut earliest = GenerationStopMatcher::new(StopConditions {
            stop_strings: vec!["END".into(), "STOP".into()],
            stop_token_ids: Vec::new(),
            min_tokens: 0,
        })
        .unwrap();
        let result = earliest.observe(1, "aSTOPxEND");
        assert_eq!(result.released_text, "a");
        assert_eq!(result.stop_reason, Some(StopReason::StopString));

        let mut listed_first = GenerationStopMatcher::new(StopConditions {
            stop_strings: vec!["END".into(), "ND".into()],
            stop_token_ids: Vec::new(),
            min_tokens: 0,
        })
        .unwrap();
        let result = listed_first.observe(1, "xEND");
        assert_eq!(result.released_text, "x");
        assert_eq!(result.stop_reason, Some(StopReason::StopString));
    }

    #[test]
    fn applies_min_tokens_and_preserves_utf8_at_finish() {
        let mut matcher = GenerationStopMatcher::new(StopConditions {
            stop_strings: vec!["STOP".into(), "雪END".into()],
            stop_token_ids: Vec::new(),
            min_tokens: 2,
        })
        .unwrap();

        assert_eq!(matcher.observe(1, "S").released_text, "");
        let early_match = matcher.observe(2, "TOP");
        assert_eq!(early_match.released_text, "STOP");
        assert_eq!(early_match.stop_reason, None);
        assert_eq!(matcher.observe(3, "hello雪").released_text, "hello");
        assert_eq!(matcher.finish(), "雪");
    }
}
