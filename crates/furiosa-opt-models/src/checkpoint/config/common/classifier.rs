//! The tokens a sequence classifier scores with, where its config takes its labels from the head of a
//! causal model.

use crate::Error;
use serde_json::Value;

/// The rows of a vocabulary's head that a classifier's labels read.
pub(crate) enum Tokens<'a> {
    /// A label for each token.
    Each(Vec<&'a str>),
    /// One label: how far the second token scores above the first.
    Margin([&'a str; 2]),
}

impl<'a> Tokens<'a> {
    /// What names the tokens.
    pub(crate) const KEY: &'static str = "config.json:classifier_from_token";

    /// The tokens `config` names, if it takes its labels from any.
    pub(crate) fn read(config: &'a Value) -> Result<Option<Self>, Error> {
        let invalid = |reason: String| Error::InvalidData {
            name: Self::KEY.into(),
            reason,
        };
        let Some(tokens) = config.get("classifier_from_token") else {
            return Ok(None);
        };
        let tokens = (tokens.as_array())
            .ok_or_else(|| invalid(format!("{tokens} is no list of tokens")))?
            .iter()
            .map(|token| (token.as_str()).ok_or_else(|| invalid(format!("{token} is no token"))))
            .collect::<Result<Vec<_>, _>>()?;
        let original = config["is_original_qwen3_reranker"].as_bool() == Some(true);
        let method = match config["method"].as_str() {
            Some(method) => method,
            None if original => "from_2_way_softmax",
            None => "no_post_processing",
        };
        match (method, tokens.as_slice()) {
            ("no_post_processing", _) => Ok(Some(Self::Each(tokens))),
            ("from_2_way_softmax", &[no, yes]) => Ok(Some(Self::Margin([no, yes]))),
            (method, _) => Err(Error::Unsupported {
                name: "config.json:method".into(),
                reason: format!("{method} of {} tokens", tokens.len()),
            }),
        }
    }

    /// The labels they give.
    pub(crate) fn labels(&self) -> usize {
        match self {
            Self::Each(tokens) => tokens.len(),
            Self::Margin(_) => 1,
        }
    }
}
