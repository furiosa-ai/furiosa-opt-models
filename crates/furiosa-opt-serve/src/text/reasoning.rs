//! Qwen reasoning-tag handling for decoded serving text.

use serde::{Deserialize, Serialize};

/// Server-side parser for model-generated reasoning delimiters.
#[derive(Clone, Copy, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ReasoningParser {
    Qwen3,
}

/// Incrementally split Qwen3 reasoning while retaining only an ambiguous delimiter suffix.
pub(crate) struct ReasoningStream {
    prefix: String,
    pending: String,
    started: bool,
    closed: bool,
    trim_reasoning_newlines: bool,
    trim_content_newlines: bool,
}

impl Default for ReasoningStream {
    fn default() -> Self {
        Self {
            prefix: String::new(),
            pending: String::new(),
            started: false,
            closed: false,
            trim_reasoning_newlines: true,
            trim_content_newlines: true,
        }
    }
}

impl ReasoningStream {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        self.push_owned(text.to_owned())
    }

    pub(crate) fn push_owned(&mut self, text: String) -> (String, String) {
        if !self.started {
            if self.prefix.is_empty() {
                if text.starts_with(Self::OPEN) {
                    self.started = true;
                    let mut body = text;
                    body.drain(..Self::OPEN.len());
                    return self.push_body(body);
                }
                if Self::OPEN.starts_with(&text) {
                    self.prefix = text;
                    return (String::new(), String::new());
                }
                self.started = true;
                return self.push_body(text);
            }
            self.prefix.push_str(&text);
            if self.prefix.starts_with(Self::OPEN) {
                self.started = true;
                let mut body = std::mem::take(&mut self.prefix);
                body.drain(..Self::OPEN.len());
                return self.push_body(body);
            }
            if Self::OPEN.starts_with(&self.prefix) {
                return (String::new(), String::new());
            }
            self.started = true;
            let prefix = std::mem::take(&mut self.prefix);
            return self.push_body(prefix);
        }
        self.push_body(text)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        if !self.started {
            self.started = true;
            let prefix = std::mem::take(&mut self.prefix);
            return (self.reasoning(prefix), String::new());
        }
        if self.closed {
            return (String::new(), String::new());
        }
        let pending = std::mem::take(&mut self.pending);
        (self.reasoning(pending), String::new())
    }

    fn push_body(&mut self, text: String) -> (String, String) {
        if self.closed {
            return (String::new(), self.content(text));
        }
        if self.pending.is_empty() {
            self.pending = text;
        } else {
            self.pending.push_str(&text);
        }
        if let Some(index) = self.pending.find(Self::CLOSE) {
            let content = self.pending.split_off(index + Self::CLOSE.len());
            self.pending.truncate(index);
            let reasoning = std::mem::take(&mut self.pending);
            self.closed = true;
            return (self.reasoning(reasoning), self.content(content));
        }
        let retained = (1..Self::CLOSE.len())
            .rev()
            .find(|length| self.pending.ends_with(&Self::CLOSE[..*length]))
            .unwrap_or(0);
        let split = self.pending.len() - retained;
        let suffix = self.pending.split_off(split);
        let safe = std::mem::replace(&mut self.pending, suffix);
        (self.reasoning(safe), String::new())
    }

    fn reasoning(&mut self, text: String) -> String {
        trim_leading_newlines(&mut self.trim_reasoning_newlines, text)
    }

    fn content(&mut self, text: String) -> String {
        trim_leading_newlines(&mut self.trim_content_newlines, text)
    }
}

fn trim_leading_newlines(trim: &mut bool, text: String) -> String {
    if !*trim {
        return text;
    }
    let leading = text.bytes().take_while(|byte| *byte == b'\n').count();
    if leading == text.len() {
        return String::new();
    }
    if leading == 0 {
        *trim = false;
        return text;
    }
    let mut text = text;
    text.drain(..leading);
    if !text.is_empty() {
        *trim = false;
    }
    text
}

pub(crate) fn split(parser: ReasoningParser, text: &str, finished: bool) -> (String, String) {
    match parser {
        ReasoningParser::Qwen3 => split_qwen3(text, finished),
    }
}

fn split_qwen3(text: &str, finished: bool) -> (String, String) {
    let text = text.strip_prefix("<think>").unwrap_or(text);
    if let Some((reasoning, content)) = text.split_once("</think>") {
        return (
            reasoning.trim_start_matches('\n').to_owned(),
            content.trim_start_matches('\n').to_owned(),
        );
    }
    let mut end = text.len();
    if !finished {
        for tag in ["<think>", "</think>"] {
            for len in 1..tag.len() {
                if text.ends_with(&tag[..len]) {
                    end = end.min(text.len() - len);
                }
            }
        }
    }
    (
        text[..end].trim_start_matches('\n').to_owned(),
        String::new(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reasoning_keeps_thinking_apart_from_content_and_partial_delimiters() {
        assert_eq!(
            split(ReasoningParser::Qwen3, "<think>reason</think>answer", true),
            ("reason".into(), "answer".into())
        );
        assert_eq!(
            split(ReasoningParser::Qwen3, "reason</thi", false),
            ("reason".into(), String::new())
        );
        assert_eq!(
            split(
                ReasoningParser::Qwen3,
                "reason</think><tool_call>{}</tool_call>",
                true
            )
            .1,
            "<tool_call>{}</tool_call>"
        );
    }

    #[test]
    fn incremental_reasoning_matches_complete_split_at_every_character_boundary() {
        for text in [
            "<think>\nreason\n</think>\nanswer",
            "reason</think>answer",
            "<think>reason without a closing marker",
            "plain output",
            "<think>",
            "<thi",
            "<think>reason</thi",
        ] {
            let expected = split(ReasoningParser::Qwen3, text, true);
            let mut boundaries = text
                .char_indices()
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            boundaries.push(text.len());
            for boundary in boundaries {
                let mut parser = ReasoningStream::default();
                let (first_reasoning, first_content) = parser.push(&text[..boundary]);
                let (second_reasoning, second_content) = parser.push(&text[boundary..]);
                let (last_reasoning, last_content) = parser.finish();
                assert_eq!(
                    (
                        first_reasoning + &second_reasoning + &last_reasoning,
                        first_content + &second_content + &last_content,
                    ),
                    expected,
                    "text={text:?}, boundary={boundary}"
                );
            }

            let mut parser = ReasoningStream::default();
            let mut reasoning = String::new();
            let mut content = String::new();
            for character in text.chars() {
                let (next_reasoning, next_content) = parser.push(&character.to_string());
                reasoning.push_str(&next_reasoning);
                content.push_str(&next_content);
            }
            let (last_reasoning, last_content) = parser.finish();
            reasoning.push_str(&last_reasoning);
            content.push_str(&last_content);
            assert_eq!(
                (reasoning, content),
                expected,
                "text={text:?}, one-char chunks"
            );
        }
    }
}
