//! Serving-side tokenization helpers for tests that call the token-only Engine API.

use furiosa_opt_engine::{CheckpointRevision, CheckpointSnapshot};
use furiosa_opt_serve::{ProcessingInputLimits, text::TextProcessor};

pub(crate) async fn processor(checkpoint: &str, revision: Option<&str>) -> TextProcessor {
    let revision = revision.map(CheckpointRevision::parse).transpose().unwrap();
    let snapshot = CheckpointSnapshot::resolve(checkpoint, revision)
        .await
        .unwrap();
    tokio::task::spawn_blocking(move || TextProcessor::load(&snapshot).unwrap())
        .await
        .unwrap()
}

pub(crate) fn tokenize(
    processor: &TextProcessor,
    text: &str,
    max_prompt_tokens: usize,
) -> Vec<u32> {
    processor
        .prepare_text(text, &ProcessingInputLimits::default(), max_prompt_tokens)
        .unwrap()
}
