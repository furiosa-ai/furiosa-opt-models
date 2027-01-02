//! Convert token-only Engine events into the serving layer's text stream.

use std::{collections::HashMap, pin::Pin, sync::Arc};

use futures_util::{Stream, StreamExt};

use furiosa_opt_engine::{EngineError, GenerationEvent};

use super::{IncrementalDetokenizer, TextProcessor};

pub type TextGenerationStream =
    Pin<Box<dyn Stream<Item = Result<TextGenerationEvent, EngineError>> + Send + 'static>>;

#[derive(Clone, Debug)]
pub enum TextGenerationEvent {
    Started {
        id: furiosa_opt_engine::RequestId,
    },
    Delta {
        choice: usize,
        text: String,
    },
    Usage {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
    },
    Finished {
        choice: usize,
        reason: furiosa_opt_engine::FinishReason,
    },
}

pub fn detokenize_generation(
    stream: furiosa_opt_engine::GenerationStream,
    processor: Arc<TextProcessor>,
    skip_special_tokens: bool,
) -> TextGenerationStream {
    Box::pin(async_stream::stream! {
        let mut choices: HashMap<usize, (IncrementalDetokenizer, Vec<u32>)> = HashMap::new();
        futures_util::pin_mut!(stream);
        while let Some(event) = stream.next().await {
            match event {
                Err(error) => yield Err(error),
                Ok(GenerationEvent::Started { id }) => yield Ok(TextGenerationEvent::Started { id }),
                Ok(GenerationEvent::Delta { choice, token_ids }) => {
                    let (detokenizer, all_tokens) = choices.entry(choice).or_default();
                    let mut text = String::new();
                    for token in token_ids {
                        all_tokens.push(token);
                        match detokenizer.push(&processor, token, skip_special_tokens) {
                            Ok(delta) => text.push_str(&delta),
                            Err(error) => {
                                yield Err(error);
                                break;
                            }
                        }
                    }
                    if !text.is_empty() {
                        yield Ok(TextGenerationEvent::Delta { choice, text });
                    }
                }
                Ok(GenerationEvent::Usage { prompt_tokens, cached_tokens, completion_tokens }) => {
                    yield Ok(TextGenerationEvent::Usage { prompt_tokens, cached_tokens, completion_tokens });
                }
                Ok(GenerationEvent::Finished { choice, reason }) => {
                    if let Some((detokenizer, all_tokens)) = choices.get_mut(&choice) {
                        match detokenizer.finish(&processor, all_tokens, skip_special_tokens) {
                            Ok(tail) if !tail.is_empty() => yield Ok(TextGenerationEvent::Delta { choice, text: tail }),
                            Ok(_) => {},
                            Err(error) => { yield Err(error); continue; }
                        }
                    }
                    yield Ok(TextGenerationEvent::Finished { choice, reason });
                }
            }
        }
    })
}
