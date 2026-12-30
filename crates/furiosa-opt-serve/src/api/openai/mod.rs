//! OpenAI protocol adapters over the shared generation and typed task service.

mod collect;
mod completions;
mod generation;
mod input;
mod responses;
mod tasks;

pub(crate) use completions::{chat_completions, completions};
pub(crate) use responses::responses;
pub(crate) use tasks::{classify, embeddings, models, rerank, videos_sync};
