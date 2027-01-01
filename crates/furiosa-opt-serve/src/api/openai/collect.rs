//! Aggregate generation events into non-stream OpenAI response objects.

use futures_util::StreamExt;

use crate::{RequestId, engine::GenerationStream, error::ServeError, request::GenerationEvent};

use super::{
    generation::{AssistantToolCall, CompletionUsage, ToolResponseContext, finish_reason_name},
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

pub(super) struct ParsedAssistant {
    pub(super) reasoning_content: Option<String>,
    pub(super) content: Option<String>,
    pub(super) tool_calls: Vec<AssistantToolCall>,
    pub(super) finish_reason: &'static str,
}

pub(super) fn parse_assistant(
    choice: CollectedChoice,
    tool_context: Option<&ToolResponseContext>,
) -> Result<ParsedAssistant, ServeError> {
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
    Ok(ParsedAssistant {
        reasoning_content,
        content,
        tool_calls,
        finish_reason,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::FinishReason;

    fn event_stream(events: Vec<GenerationEvent>) -> GenerationStream {
        Box::pin(futures_util::stream::iter(events.into_iter().map(Ok)))
    }

    fn completed_choice() -> Vec<GenerationEvent> {
        vec![
            GenerationEvent::Started {
                id: RequestId::new(),
            },
            GenerationEvent::Finished {
                choice: 0,
                reason: FinishReason::Stop,
            },
        ]
    }

    #[tokio::test]
    async fn malformed_generation_histories_are_rejected_at_collection() {
        let missing_started = collect_generations(event_stream(Vec::new()), 1).await;
        assert!(
            matches!(missing_started, Err(ServeError::Internal(message)) if message.contains("without a started"))
        );

        let missing_usage = collect_generations(event_stream(completed_choice()), 1).await;
        assert!(
            matches!(missing_usage, Err(ServeError::Internal(message)) if message.contains("without usage"))
        );

        let mut duplicate_usage = completed_choice();
        duplicate_usage.extend([
            GenerationEvent::Usage {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 1,
            },
            GenerationEvent::Usage {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 1,
            },
        ]);
        let duplicate_usage = collect_generations(event_stream(duplicate_usage), 1).await;
        assert!(
            matches!(duplicate_usage, Err(ServeError::Internal(message)) if message.contains("more than once"))
        );

        let mut delta_after_finish = completed_choice();
        delta_after_finish.push(GenerationEvent::Delta {
            choice: 0,
            token_ids: vec![1],
            text: "late".into(),
        });
        let delta_after_finish = collect_generations(event_stream(delta_after_finish), 1).await;
        assert!(
            matches!(delta_after_finish, Err(ServeError::Internal(message)) if message.contains("after it finished"))
        );
    }
}
