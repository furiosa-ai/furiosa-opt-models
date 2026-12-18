//! Aggregate generation events into non-stream OpenAI response objects.

use futures_util::StreamExt;

use crate::{
    RequestId,
    error::ServeError,
    service::GenerationStream,
    types::{DecodedSample, GenerationEvent},
};

use super::{
    AssistantMessage, ChatCompletion, ChatCompletionChoice, ChatCompletionLogprobs,
    CompletionUsage, TextCompletion, TextCompletionChoice, TextCompletionLogprobs,
    ToolResponseContext, chat_id, completion_id, finish_reason_name, input::parse_tool_output,
    stream::token_logprob,
};

struct CollectedGeneration {
    id: RequestId,
    choices: Vec<CollectedChoice>,
    usage: CompletionUsage,
}

struct CollectedChoice {
    index: usize,
    text: String,
    samples: Vec<(String, DecodedSample)>,
    prompt_logprobs: Option<Vec<Option<(String, DecodedSample)>>>,
    finish_reason: &'static str,
}

#[derive(Default)]
struct ChoiceAccumulator {
    text: String,
    samples: Vec<(String, DecodedSample)>,
    prompt_logprobs: Option<Vec<Option<(String, DecodedSample)>>>,
    finish_reason: Option<&'static str>,
}

pub(super) async fn collect_response(
    stream: GenerationStream,
    model: String,
    created: u64,
    include_logprobs: bool,
    include_prompt_logprobs: bool,
    choice_count: usize,
    tool_context: Option<&ToolResponseContext>,
) -> Result<ChatCompletion, ServeError> {
    let generated = collect_generations(
        stream,
        include_logprobs,
        include_prompt_logprobs,
        choice_count,
    )
    .await?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| {
            let tool_calls = parse_tool_output(&choice.text, tool_context)?;
            let prompt_logprobs = choice.prompt_logprobs.map(|entries| {
                entries
                    .into_iter()
                    .map(|entry| entry.map(|(token, sample)| token_logprob(token, &sample)))
                    .collect()
            });
            let logprobs = include_logprobs.then(|| ChatCompletionLogprobs {
                content: choice
                    .samples
                    .into_iter()
                    .map(|(text, sample)| token_logprob(text, &sample))
                    .collect(),
            });
            let (content, tool_calls, finish_reason) = match tool_calls {
                Some(tool_calls) => (None, tool_calls, "tool_calls"),
                None => (Some(choice.text), Vec::new(), choice.finish_reason),
            };
            Ok(ChatCompletionChoice {
                index: choice.index,
                message: AssistantMessage {
                    role: "assistant",
                    content,
                    tool_calls,
                },
                logprobs,
                prompt_logprobs,
                finish_reason,
            })
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    Ok(ChatCompletion {
        id: chat_id(&generated.id),
        object: "chat.completion",
        created,
        model,
        usage: generated.usage,
        choices,
    })
}

pub(super) async fn collect_text_completion(
    stream: GenerationStream,
    model: String,
    created: u64,
    include_logprobs: bool,
    include_prompt_logprobs: bool,
    choice_count: usize,
) -> Result<TextCompletion, ServeError> {
    let generated = collect_generations(
        stream,
        include_logprobs,
        include_prompt_logprobs,
        choice_count,
    )
    .await?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| TextCompletionChoice {
            index: choice.index,
            text: choice.text,
            logprobs: include_logprobs
                .then(|| TextCompletionLogprobs::from_samples(choice.samples)),
            prompt_logprobs: choice.prompt_logprobs.map(|entries| {
                entries
                    .into_iter()
                    .map(|entry| entry.map(|(token, sample)| token_logprob(token, &sample)))
                    .collect()
            }),
            finish_reason: choice.finish_reason,
        })
        .collect();
    Ok(TextCompletion {
        id: completion_id(&generated.id),
        object: "text_completion",
        created,
        model,
        usage: generated.usage,
        choices,
    })
}

async fn collect_generations(
    mut stream: GenerationStream,
    include_logprobs: bool,
    include_prompt_logprobs: bool,
    choice_count: usize,
) -> Result<CollectedGeneration, ServeError> {
    let mut id = RequestId::new();
    let mut started = false;
    let mut choices = (0..choice_count)
        .map(|_| ChoiceAccumulator::default())
        .collect::<Vec<_>>();
    let mut usage = None;
    while let Some(item) = stream.next().await {
        match item? {
            GenerationEvent::Started { id: request_id } => {
                if std::mem::replace(&mut started, true) {
                    return Err(ServeError::Internal(
                        "generation emitted started more than once".into(),
                    ));
                }
                id = request_id;
            }
            GenerationEvent::Delta {
                choice: index,
                text: delta,
                sample,
                ..
            } => {
                if usage.is_some() {
                    return Err(ServeError::Internal(
                        "generation emitted a delta after usage".into(),
                    ));
                }
                let choice = choices.get_mut(index).ok_or_else(|| {
                    ServeError::Internal(format!("generation returned unknown choice {index}"))
                })?;
                if choice.finish_reason.is_some() {
                    return Err(ServeError::Internal(format!(
                        "generation emitted choice {index} after it finished"
                    )));
                }
                if include_logprobs {
                    let sample = sample.ok_or_else(|| {
                        ServeError::Unsupported(
                            "the selected executor does not return chosen-token logprobs".into(),
                        )
                    })?;
                    choice.samples.push((delta.clone(), sample));
                }
                choice.text.push_str(&delta);
            }
            GenerationEvent::Usage {
                prompt_tokens,
                completion_tokens,
                ..
            } => {
                if usage
                    .replace(CompletionUsage {
                        prompt_tokens,
                        completion_tokens,
                        total_tokens: prompt_tokens.saturating_add(completion_tokens),
                    })
                    .is_some()
                {
                    return Err(ServeError::Internal(
                        "generation emitted usage more than once".into(),
                    ));
                }
            }
            GenerationEvent::PromptLogprobs {
                choice: index,
                prompt_tokens,
                entries,
            } => {
                if usage.is_some() || !include_prompt_logprobs {
                    return Err(ServeError::Internal(
                        "generation emitted unrequested or out-of-order prompt logprobs".into(),
                    ));
                }
                let choice = choices.get_mut(index).ok_or_else(|| {
                    ServeError::Internal(format!(
                        "generation returned prompt logprobs for unknown choice {index}"
                    ))
                })?;
                if choice.finish_reason.is_some() {
                    return Err(ServeError::Internal(format!(
                        "generation emitted prompt logprobs for finished choice {index}"
                    )));
                }
                let scores = choice
                    .prompt_logprobs
                    .get_or_insert_with(|| vec![None; prompt_tokens]);
                if scores.len() != prompt_tokens {
                    return Err(ServeError::Internal(format!(
                        "choice {index} changed prompt length while returning prompt logprobs"
                    )));
                }
                for entry in entries {
                    let slot = scores.get_mut(entry.token_index).ok_or_else(|| {
                        ServeError::Internal(format!(
                            "choice {index} returned out-of-range prompt token index {}",
                            entry.token_index
                        ))
                    })?;
                    if slot.is_some() {
                        return Err(ServeError::Internal(format!(
                            "choice {index} returned duplicate prompt token index {}",
                            entry.token_index
                        )));
                    }
                    *slot = Some((entry.token, entry.sample));
                }
            }
            GenerationEvent::Finished {
                choice: index,
                reason,
            } => {
                if usage.is_some() {
                    return Err(ServeError::Internal(
                        "generation emitted a finish after usage".into(),
                    ));
                }
                let choice = choices.get_mut(index).ok_or_else(|| {
                    ServeError::Internal(format!("generation finished unknown choice {index}"))
                })?;
                if include_prompt_logprobs && choice.prompt_logprobs.is_none() {
                    return Err(ServeError::Internal(format!(
                        "choice {index} finished without prompt logprobs metadata"
                    )));
                }
                if choice
                    .finish_reason
                    .replace(finish_reason_name(reason))
                    .is_some()
                {
                    return Err(ServeError::Internal(format!(
                        "generation finished choice {index} more than once"
                    )));
                }
            }
            GenerationEvent::MediaDelta { .. } => {
                return Err(ServeError::Unsupported(
                    "OpenAI media output requires a profile-specific response adapter".into(),
                ));
            }
        }
    }
    if !started {
        return Err(ServeError::Internal(
            "generation stream ended without a started event".into(),
        ));
    }
    let usage = usage
        .ok_or_else(|| ServeError::Internal("generation stream ended without usage".into()))?;
    let choices = choices
        .into_iter()
        .enumerate()
        .map(|(index, choice)| {
            Ok(CollectedChoice {
                index,
                text: choice.text,
                samples: choice.samples,
                prompt_logprobs: choice.prompt_logprobs,
                finish_reason: choice.finish_reason.ok_or_else(|| {
                    ServeError::Internal(format!(
                        "generation stream ended before choice {index} finished"
                    ))
                })?,
            })
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    Ok(CollectedGeneration { id, choices, usage })
}
