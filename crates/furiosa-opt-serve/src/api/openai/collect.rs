//! Aggregate generation events into non-stream OpenAI response objects.

use futures_util::StreamExt;

use crate::{RequestId, error::ServeError, request::GenerationEvent, service::GenerationStream};

use super::{
    AssistantMessage, ChatCompletion, ChatCompletionChoice, CompletionUsage, TextCompletion,
    TextCompletionChoice, ToolResponseContext, chat_id, completion_id, finish_reason_name,
    input::parse_tool_output,
};

pub(super) struct CollectedGeneration {
    pub(super) id: RequestId,
    pub(super) choices: Vec<CollectedChoice>,
    pub(super) usage: CompletionUsage,
    pub(super) cached_tokens: usize,
}

pub(super) struct CollectedChoice {
    pub(super) index: usize,
    pub(super) text: String,
    pub(super) finish_reason: &'static str,
}

#[derive(Default)]
struct ChoiceAccumulator {
    text: String,
    finish_reason: Option<&'static str>,
}

pub(super) async fn collect_response(
    stream: GenerationStream,
    model: String,
    created: u64,
    choice_count: usize,
    tool_context: Option<&ToolResponseContext>,
) -> Result<ChatCompletion, ServeError> {
    let generated = collect_generations(stream, choice_count).await?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| assistant_choice(choice, tool_context))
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

pub(super) fn assistant_choice(
    choice: CollectedChoice,
    tool_context: Option<&ToolResponseContext>,
) -> Result<ChatCompletionChoice, ServeError> {
    let (reasoning_content, text) = match tool_context.and_then(|context| context.reasoning) {
        Some(parser) => {
            let (reasoning, content) = parser.split(&choice.text, true);
            (Some(reasoning), content)
        }
        None => (None, choice.text),
    };
    let tool_calls = parse_tool_output(&text, tool_context)?;
    let (content, tool_calls, finish_reason) = match tool_calls {
        Some(tool_calls) => (
            tool_context.and_then(|context| context.parser.content(&text)),
            tool_calls,
            "tool_calls",
        ),
        None => (Some(text), Vec::new(), choice.finish_reason),
    };
    Ok(ChatCompletionChoice {
        index: choice.index,
        message: AssistantMessage {
            role: "assistant",
            reasoning_content,
            content,
            tool_calls,
        },
        logprobs: None,
        finish_reason,
    })
}

pub(super) async fn collect_text_completion(
    stream: GenerationStream,
    model: String,
    created: u64,
    choice_count: usize,
) -> Result<TextCompletion, ServeError> {
    let generated = collect_generations(stream, choice_count).await?;
    let choices = generated
        .choices
        .into_iter()
        .map(|choice| TextCompletionChoice {
            index: choice.index,
            text: choice.text,
            logprobs: None,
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

pub(super) async fn collect_generations(
    mut stream: GenerationStream,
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
                ..
            } => {
                if !started || usage.is_some() {
                    return Err(ServeError::Internal(
                        "generation emitted a delta before start or after usage".into(),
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

                choice.text.push_str(&delta);
            }
            GenerationEvent::Usage {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                if !started || choices.iter().any(|choice| choice.finish_reason.is_none()) {
                    return Err(ServeError::Internal(
                        "generation emitted usage before every choice finished".into(),
                    ));
                }
                if usage
                    .replace((
                        CompletionUsage {
                            prompt_tokens,
                            completion_tokens,
                            total_tokens: prompt_tokens.saturating_add(completion_tokens),
                        },
                        cached_tokens,
                    ))
                    .is_some()
                {
                    return Err(ServeError::Internal(
                        "generation emitted usage more than once".into(),
                    ));
                }
            }

            GenerationEvent::Finished {
                choice: index,
                reason,
            } => {
                if !started || usage.is_some() {
                    return Err(ServeError::Internal(
                        "generation emitted a finish before start or after usage".into(),
                    ));
                }
                let choice = choices.get_mut(index).ok_or_else(|| {
                    ServeError::Internal(format!("generation finished unknown choice {index}"))
                })?;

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
    let (usage, cached_tokens) = usage
        .ok_or_else(|| ServeError::Internal("generation stream ended without usage".into()))?;
    let choices = choices
        .into_iter()
        .enumerate()
        .map(|(index, choice)| {
            Ok(CollectedChoice {
                index,
                text: choice.text,
                finish_reason: choice.finish_reason.ok_or_else(|| {
                    ServeError::Internal(format!(
                        "generation stream ended before choice {index} finished"
                    ))
                })?,
            })
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    Ok(CollectedGeneration {
        id,
        choices,
        usage,
        cached_tokens,
    })
}
