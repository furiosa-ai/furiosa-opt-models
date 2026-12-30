//! Tasks exposed by the serving frontend. Model support comes from validated native roots.

use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Generate,
    Embed,
    Rerank,
    Classify,
    Encode,
    GenerateVideo,
}

impl TaskKind {
    pub(crate) const fn from_decoder_output(
        output: furiosa_opt_models::decoder::Kind,
    ) -> Option<Self> {
        match output {
            furiosa_opt_models::decoder::Kind::Tokens => Some(Self::Generate),
            furiosa_opt_models::decoder::Kind::Hidden => Some(Self::Embed),
            furiosa_opt_models::decoder::Kind::Scores => None,
        }
    }
}
