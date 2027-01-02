//! OpenAI request, response, and stream formats over typed serving tasks.

mod collect;
mod completions;
pub(crate) mod error;
mod generation;
mod input;
mod responses;
mod tasks;
mod tool_call;

pub use tool_call::ChatToolParser;

pub(crate) use completions::{chat_completions, completions};
pub(crate) use responses::responses;
pub(crate) use tasks::{classify, embeddings, models, rerank, videos_sync};
