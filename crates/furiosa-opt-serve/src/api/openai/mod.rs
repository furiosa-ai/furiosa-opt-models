//! OpenAI request, response, and stream formats over typed serving tasks.

mod collect;
mod completions;
mod generation;
mod input;
mod responses;
mod tasks;

pub(crate) use completions::{
    chat_completions, completions, llmd_chat_completions, ray_chat_completions,
    ray_tokenize_chat_completion,
};
pub(crate) use responses::responses;
pub(crate) use tasks::{classify, embeddings, models, rerank, videos_sync};
