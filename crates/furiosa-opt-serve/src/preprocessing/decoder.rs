//! Rolling token decoding with complete UTF-8 chunks and a checked terminal tail.

use super::Processor;
use crate::ServeError;

#[derive(Default)]
pub(crate) struct IncrementalDecoder {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    emitted: String,
}

impl IncrementalDecoder {
    pub(crate) fn push(
        &mut self,
        processor: &Processor,
        token: u32,
        skip_special: bool,
    ) -> Result<String, ServeError> {
        self.push_with(token, |ids| processor.decode_tokens(ids, skip_special))
    }
    pub(crate) fn finish(
        &mut self,
        processor: &Processor,
        tokens: &[u32],
        skip_special: bool,
    ) -> Result<String, ServeError> {
        self.finish_with(tokens, |ids| processor.decode_tokens(ids, skip_special))
    }
    fn push_with(
        &mut self,
        token: u32,
        decode: impl Fn(&[u32]) -> Result<String, ServeError>,
    ) -> Result<String, ServeError> {
        self.ids.push(token);
        let decoded = decode(&self.ids)?;
        // Release stable text before a byte tail, so an earlier text stop remains immediate.
        let pending_utf8 = decoded.ends_with('�');
        let stable = if pending_utf8 {
            decoded.trim_end_matches('�')
        } else {
            decoded.as_str()
        };
        if stable.len() <= self.prefix.len() {
            return Ok(String::new());
        }
        let delta = stable
            .strip_prefix(&self.prefix)
            .ok_or_else(|| {
                ServeError::Device("tokenizer revised an already emitted prefix".into())
            })?
            .to_owned();
        if pending_utf8 {
            self.prefix = stable.to_owned();
            self.prefix_index = 0;
        } else {
            let retained = self.ids.len() - self.prefix_index;
            self.ids.drain(..self.prefix_index);
            self.prefix = decode(&self.ids)?;
            self.prefix_index = retained;
        }
        self.emitted.push_str(&delta);
        Ok(delta)
    }
    fn finish_with(
        &mut self,
        tokens: &[u32],
        decode: impl Fn(&[u32]) -> Result<String, ServeError>,
    ) -> Result<String, ServeError> {
        let full = decode(tokens)?;
        let tail = full
            .strip_prefix(&self.emitted)
            .ok_or_else(|| {
                ServeError::Device("terminal tokenizer output disagrees with emitted text".into())
            })?
            .to_owned();
        self.emitted = full;
        Ok(tail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokenizers::{
        AddedToken, Tokenizer, decoders::byte_fallback::ByteFallback, models::wordlevel::WordLevel,
    };
    fn tokenizer() -> Tokenizer {
        let vocab = ["Hello ", "<0xC3>", "<0xA9>", "!", "<eos>", "<unk>"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_owned(), id as u32))
            .collect();
        let mut tokenizer = Tokenizer::new(
            WordLevel::builder()
                .vocab(vocab)
                .unk_token("<unk>".into())
                .build()
                .unwrap(),
        );
        tokenizer.with_decoder(Some(ByteFallback::new()));
        tokenizer.add_special_tokens(&[AddedToken::from("<eos>", true)]);
        tokenizer
    }
    #[test]
    fn split_utf8_special_tokens_and_terminal_tail_match_independent_strings() {
        let tokenizer = tokenizer();
        for skip in [false, true] {
            let mut decoder = IncrementalDecoder::default();
            let mut text = String::new();
            let decode = |ids: &[u32]| {
                tokenizer
                    .decode(ids, skip)
                    .map_err(|error| ServeError::Device(error.to_string()))
            };
            for (token, expected) in [
                (0, "Hello "),
                (1, ""),
                (2, "é"),
                (3, "!"),
                (4, if skip { "" } else { "<eos>" }),
            ] {
                let delta = decoder.push_with(token, &decode).unwrap();
                assert_eq!(delta, expected);
                text.push_str(&delta);
            }
            text.push_str(&decoder.finish_with(&[0, 1, 2, 3, 4], &decode).unwrap());
            assert_eq!(text, if skip { "Hello é!" } else { "Hello é!<eos>" });
            assert_eq!(text, tokenizer.decode(&[0, 1, 2, 3, 4], skip).unwrap());
        }
        let mut decoder = IncrementalDecoder::default();
        let decode = |ids: &[u32]| {
            tokenizer
                .decode(ids, true)
                .map_err(|error| ServeError::Device(error.to_string()))
        };
        assert_eq!(decoder.push_with(0, &decode).unwrap(), "Hello ");
        assert_eq!(decoder.push_with(1, &decode).unwrap(), "");
        assert_eq!(decoder.finish_with(&[0, 1], &decode).unwrap(), "�");
        assert_eq!(decoder.finish_with(&[0, 1], &decode).unwrap(), "");
    }
    #[test]
    fn a_stable_stop_before_an_incomplete_byte_tail_is_visible_immediately() {
        use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
        let mut decoder = IncrementalDecoder::default();
        let decode = |tokens: &[u32]| {
            Ok::<_, ServeError>(if tokens.len() == 1 { "END�" } else { "ENDé" }.to_owned())
        };
        let delta = decoder.push_with(0, &decode).unwrap();
        assert_eq!(delta, "END");
        let mut matcher = GenerationStopMatcher::new(StopConditions {
            stop_strings: vec!["END".into()],
            ..Default::default()
        })
        .unwrap();
        assert_eq!(
            matcher.observe(0, &delta).stop_reason,
            Some(StopReason::StopString)
        );
        assert_eq!(decoder.push_with(1, &decode).unwrap(), "é");
        assert_eq!(decoder.finish_with(&[0, 1], &decode).unwrap(), "");
    }

    #[test]
    fn eos_flushes_prior_byte_text_without_counting_another_output_token() {
        use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
        let tokenizer = tokenizer();
        let mut decoder = IncrementalDecoder::default();
        let decode = |ids: &[u32]| {
            tokenizer
                .decode(ids, true)
                .map_err(|error| ServeError::Device(error.to_string()))
        };
        let mut matcher = GenerationStopMatcher::new(StopConditions {
            stop_token_ids: vec![4],
            ..Default::default()
        })
        .unwrap();
        let mut text = String::new();
        for token in [0, 1] {
            let delta = decoder.push_with(token, &decode).unwrap();
            text.push_str(&matcher.observe(token, &delta).released_text);
        }
        assert!(matcher.stops_on(4));
        text.push_str(
            &matcher
                .observe_text(&decoder.finish_with(&[0, 1], &decode).unwrap())
                .released_text,
        );
        let stopped = matcher.observe(4, "");
        text.push_str(&stopped.released_text);
        assert_eq!(text, "Hello �");
        assert_eq!(stopped.stop_reason, Some(StopReason::StopTokenId));
    }
    #[test]
    fn a_decoder_that_rewrites_emitted_text_fails_instead_of_succeeding_with_wrong_text() {
        let decode = |tokens: &[u32]| {
            Ok::<_, ServeError>(if tokens.len() == 1 { "Hello" } else { "Hi" }.to_owned())
        };
        let mut decoder = IncrementalDecoder::default();
        assert_eq!(decoder.push_with(0, &decode).unwrap(), "Hello");
        assert_eq!(decoder.push_with(1, &decode).unwrap(), "");
        assert!(matches!(
            decoder.finish_with(&[0, 1], &decode),
            Err(ServeError::Device(_))
        ));
    }

    #[test]
    fn completed_utf8_and_terminal_flush_feed_the_same_text_stop_matcher() {
        use crate::execution::{GenerationStopMatcher, StopConditions, StopReason};
        let tokenizer = tokenizer();
        for (tokens, stop, expected) in
            [(vec![0, 1, 2], "é", "Hello "), (vec![0, 1], "�", "Hello ")]
        {
            let mut decoder = IncrementalDecoder::default();
            let mut matcher = GenerationStopMatcher::new(StopConditions {
                stop_strings: vec![stop.into()],
                ..Default::default()
            })
            .unwrap();
            let decode = |ids: &[u32]| {
                tokenizer
                    .decode(ids, true)
                    .map_err(|error| ServeError::Device(error.to_string()))
            };
            let mut text = String::new();
            let mut reason = None;
            for (index, &token) in tokens.iter().enumerate() {
                let mut delta = decoder.push_with(token, &decode).unwrap();
                if index + 1 == tokens.len() {
                    delta.push_str(&decoder.finish_with(&tokens, &decode).unwrap());
                }
                let decision = matcher.observe(token, &delta);
                text.push_str(&decision.released_text);
                reason = decision.stop_reason;
            }
            text.push_str(&matcher.finish());
            assert_eq!(text, expected);
            assert_eq!(reason, Some(StopReason::StopString));
        }
    }
}
