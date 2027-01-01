//! Incremental token-to-text detokenization with complete UTF-8 chunks and a checked terminal tail.

use super::Processor;
use crate::EngineError;

#[derive(Default)]
pub(crate) struct IncrementalDetokenizer {
    ids: Vec<u32>,
    prefix: String,
    prefix_index: usize,
    emitted: String,
}

impl IncrementalDetokenizer {
    pub(crate) fn push(
        &mut self,
        processor: &Processor,
        token: u32,
        skip_special: bool,
    ) -> Result<String, EngineError> {
        self.push_with(token, |ids| processor.detokenize_tokens(ids, skip_special))
    }
    pub(crate) fn finish(
        &mut self,
        processor: &Processor,
        tokens: &[u32],
        skip_special: bool,
    ) -> Result<String, EngineError> {
        self.finish_with(tokens, |ids| processor.detokenize_tokens(ids, skip_special))
    }
    fn push_with(
        &mut self,
        token: u32,
        detokenize: impl Fn(&[u32]) -> Result<String, EngineError>,
    ) -> Result<String, EngineError> {
        self.ids.push(token);
        let decoded = detokenize(&self.ids)?;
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
                EngineError::Device("detokenizer revised an already emitted prefix".into())
            })?
            .to_owned();
        if pending_utf8 {
            self.prefix = stable.to_owned();
            self.prefix_index = 0;
        } else {
            let retained = self.ids.len() - self.prefix_index;
            self.ids.drain(..self.prefix_index);
            self.prefix = detokenize(&self.ids)?;
            self.prefix_index = retained;
        }
        self.emitted.push_str(&delta);
        Ok(delta)
    }
    fn finish_with(
        &mut self,
        tokens: &[u32],
        detokenize: impl Fn(&[u32]) -> Result<String, EngineError>,
    ) -> Result<String, EngineError> {
        let full = detokenize(tokens)?;
        let tail = full
            .strip_prefix(&self.emitted)
            .ok_or_else(|| {
                EngineError::Device(
                    "terminal detokenizer output disagrees with emitted text".into(),
                )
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
        AddedToken, Tokenizer, detokenizers::byte_fallback::ByteFallback,
        models::wordlevel::WordLevel,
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
        tokenizer.with_detokenizer(Some(ByteFallback::new()));
        tokenizer.add_special_tokens(&[AddedToken::from("<eos>", true)]);
        tokenizer
    }
    #[test]
    fn split_utf8_special_tokens_and_terminal_tail_match_independent_strings() {
        let tokenizer = tokenizer();
        for skip in [false, true] {
            let mut detokenizer = IncrementalDetokenizer::default();
            let mut text = String::new();
            let detokenize = |ids: &[u32]| {
                tokenizer
                    .decode(ids, skip)
                    .map_err(|error| EngineError::Device(error.to_string()))
            };
            for (token, expected) in [
                (0, "Hello "),
                (1, ""),
                (2, "é"),
                (3, "!"),
                (4, if skip { "" } else { "<eos>" }),
            ] {
                let delta = detokenizer.push_with(token, &detokenize).unwrap();
                assert_eq!(delta, expected);
                text.push_str(&delta);
            }
            text.push_str(
                &detokenizer
                    .finish_with(&[0, 1, 2, 3, 4], &detokenize)
                    .unwrap(),
            );
            assert_eq!(text, if skip { "Hello é!" } else { "Hello é!<eos>" });
            assert_eq!(text, tokenizer.decode(&[0, 1, 2, 3, 4], skip).unwrap());
        }
        let mut detokenizer = IncrementalDetokenizer::default();
        let detokenize = |ids: &[u32]| {
            tokenizer
                .decode(ids, true)
                .map_err(|error| EngineError::Device(error.to_string()))
        };
        assert_eq!(detokenizer.push_with(0, &detokenize).unwrap(), "Hello ");
        assert_eq!(detokenizer.push_with(1, &detokenize).unwrap(), "");
        assert_eq!(detokenizer.finish_with(&[0, 1], &detokenize).unwrap(), "�");
        assert_eq!(detokenizer.finish_with(&[0, 1], &detokenize).unwrap(), "");
    }
    #[test]
    fn a_detokenizer_that_rewrites_emitted_text_fails_instead_of_succeeding_with_wrong_text() {
        let detokenize = |tokens: &[u32]| {
            Ok::<_, EngineError>(if tokens.len() == 1 { "Hello" } else { "Hi" }.to_owned())
        };
        let mut detokenizer = IncrementalDetokenizer::default();
        assert_eq!(detokenizer.push_with(0, &detokenize).unwrap(), "Hello");
        assert_eq!(detokenizer.push_with(1, &detokenize).unwrap(), "");
        assert!(matches!(
            detokenizer.finish_with(&[0, 1], &detokenize),
            Err(EngineError::Device(_))
        ));
    }
}
