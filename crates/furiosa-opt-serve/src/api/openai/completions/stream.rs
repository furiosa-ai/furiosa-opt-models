//! Encode shared generation events as OpenAI server-sent events.

use axum::response::{
    IntoResponse, Response,
    sse::{Event, Sse},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    engine::GenerationStream,
    error::ServeError,
    request::{FinishReason, GenerationEvent},
};

use super::super::input::parse_tool_output;
use super::{ToolResponseContext, chat_id, completion_id, finish_reason_name};

pub(super) trait StreamFormat: Send + 'static {
    fn started(&mut self, id: &RequestId) -> Option<Value>;
    fn delta(&mut self, choice: usize, text: String) -> Result<Option<Value>, ServeError>;

    fn finished(&mut self, choice: usize, reason: FinishReason) -> Result<Vec<Value>, ServeError>;
    fn usage(&mut self, prompt_tokens: usize, completion_tokens: usize) -> Value;
}

pub(super) struct ChatCompletionStream {
    id: String,
    model: String,
    created: u64,
    choice_count: usize,
    echo_prefix: Option<String>,
    tool_context: Option<ToolResponseContext>,
    reasoning_streams: Vec<Option<crate::profiles::ReasoningStream>>,
    buffered_text: Vec<String>,
}

impl ChatCompletionStream {
    pub(super) fn new(
        model: String,
        created: u64,
        choice_count: usize,
        echo_prefix: Option<String>,
        tool_context: Option<ToolResponseContext>,
    ) -> Self {
        let reasoning = tool_context
            .as_ref()
            .filter(|context| context.tools.is_empty())
            .and_then(|context| context.reasoning);
        Self {
            id: chat_id(&RequestId::new()),
            model,
            created,
            choice_count,
            echo_prefix,
            tool_context,
            reasoning_streams: (0..choice_count)
                .map(|_| reasoning.map(crate::profiles::ReasoningParser::stream))
                .collect(),
            buffered_text: vec![String::new(); choice_count],
        }
    }
}

impl StreamFormat for ChatCompletionStream {
    fn started(&mut self, id: &RequestId) -> Option<Value> {
        self.id = chat_id(id);
        let choices = (0..self.choice_count)
            .map(|index| {
                let mut delta = json!({"role": "assistant"});
                if let Some(prefix) = &self.echo_prefix {
                    delta["content"] = json!(prefix);
                }
                json!({
                    "index": index,
                    "delta": delta,
                    "finish_reason": null
                })
            })
            .collect::<Vec<_>>();
        Some(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": choices
        }))
    }

    fn delta(&mut self, choice: usize, text: String) -> Result<Option<Value>, ServeError> {
        if let Some(reasoning) = self
            .reasoning_streams
            .get_mut(choice)
            .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?
            .as_mut()
        {
            let (reasoning, content) = reasoning.push_owned(text);
            if reasoning.is_empty() && content.is_empty() {
                return Ok(None);
            }
            let mut delta = serde_json::Map::new();
            if !reasoning.is_empty() {
                delta.insert("reasoning_content".into(), json!(reasoning));
            }
            if !content.is_empty() {
                delta.insert("content".into(), json!(content));
            }
            return Ok(Some(json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": choice, "delta": Value::Object(delta), "logprobs": null, "finish_reason": null}]
            })));
        }
        if self.tool_context.is_some() {
            self.buffered_text
                .get_mut(choice)
                .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?
                .push_str(&text);
            return Ok(None);
        }
        Ok(Some(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "delta": {"content": text}, "logprobs": null, "finish_reason": null}]
        })))
    }

    fn finished(&mut self, choice: usize, reason: FinishReason) -> Result<Vec<Value>, ServeError> {
        let Some(context) = &self.tool_context else {
            return Ok(vec![json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": choice, "delta": {}, "finish_reason": finish_reason_name(reason)}]
            })]);
        };
        let incremental = self
            .reasoning_streams
            .get_mut(choice)
            .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?
            .as_mut()
            .map(crate::profiles::ReasoningStream::finish);
        let (reasoning, content) = if let Some(split) = incremental {
            split
        } else {
            let text = self
                .buffered_text
                .get(choice)
                .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?;
            context
                .reasoning
                .map(|parser| parser.split(text, true))
                .unwrap_or_else(|| (String::new(), text.clone()))
        };
        let text = &content;
        if let Some(tool_calls) = parse_tool_output(text, Some(context))? {
            let calls = tool_calls
                .into_iter()
                .enumerate()
                .map(|(index, call)| {
                    json!({
                        "index": index,
                        "id": call.id,
                        "type": call.kind,
                        "function": {
                            "name": call.function.name,
                            "arguments": call.function.arguments,
                        }
                    })
                })
                .collect::<Vec<_>>();
            return Ok(vec![json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": choice, "delta": {"tool_calls": calls, "reasoning_content": reasoning, "content": context.parser.content(text)}, "finish_reason": "tool_calls"}]
            })]);
        }
        let mut events = Vec::with_capacity(3);
        if !reasoning.is_empty() {
            events.push(json!({ "id": self.id, "object": "chat.completion.chunk", "created": self.created, "model": self.model, "choices": [{"index": choice, "delta": {"reasoning_content": reasoning}, "finish_reason": null}] }));
        }
        if !text.is_empty() {
            events.push(json!({
                "id": self.id,
                "object": "chat.completion.chunk",
                "created": self.created,
                "model": self.model,
                "choices": [{"index": choice, "delta": {"content": text}, "finish_reason": null}]
            }));
        }
        events.push(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "delta": {}, "finish_reason": finish_reason_name(reason)}]
        }));
        Ok(events)
    }

    fn usage(&mut self, prompt_tokens: usize, completion_tokens: usize) -> Value {
        json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens.saturating_add(completion_tokens)
            }
        })
    }
}

pub(super) struct TextCompletionStream {
    id: String,
    model: String,
    created: u64,
    choices_per_prompt: usize,
    echo_prefixes: Vec<Option<String>>,
}

impl TextCompletionStream {
    pub(super) fn new(
        model: String,
        created: u64,
        choices_per_prompt: usize,
        echo_prefixes: Vec<Option<String>>,
    ) -> Self {
        Self {
            id: completion_id(&RequestId::new()),
            model,
            created,
            choices_per_prompt,
            echo_prefixes,
        }
    }
}

impl StreamFormat for TextCompletionStream {
    fn started(&mut self, id: &RequestId) -> Option<Value> {
        self.id = completion_id(id);
        let mut choices = Vec::new();
        for (prompt_index, prefix) in self.echo_prefixes.iter().enumerate() {
            if let Some(prefix) = prefix {
                for choice_index in 0..self.choices_per_prompt {
                    choices.push(json!({
                        "index": prompt_index * self.choices_per_prompt + choice_index,
                        "text": prefix,
                        "logprobs": null,
                        "finish_reason": null
                    }));
                }
            }
        }
        if choices.is_empty() {
            None
        } else {
            Some(json!({
                "id": self.id,
                "object": "text_completion",
                "created": self.created,
                "model": self.model,
                "choices": choices
            }))
        }
    }

    fn delta(&mut self, choice: usize, text: String) -> Result<Option<Value>, ServeError> {
        Ok(Some(json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "text": text, "logprobs": null, "finish_reason": null}]
        })))
    }

    fn finished(&mut self, choice: usize, reason: FinishReason) -> Result<Vec<Value>, ServeError> {
        Ok(vec![json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "text": "", "logprobs": null, "finish_reason": finish_reason_name(reason)}]
        })])
    }

    fn usage(&mut self, prompt_tokens: usize, completion_tokens: usize) -> Value {
        json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens.saturating_add(completion_tokens)
            }
        })
    }
}

pub(super) fn stream_response<F: StreamFormat>(
    mut stream: GenerationStream,
    cancel: CancellationToken,
    mut format: F,
    include_usage: bool,
    choice_count: usize,
) -> Response {
    let cancel_on_drop = cancel.clone().drop_guard();
    stream = crate::api::http::relay_generation_stream(stream, cancel, choice_count);
    let events = async_stream::stream! {
        let _cancel_on_drop = cancel_on_drop;
        let mut failed = false;
        let mut started = false;
        let mut finished = std::collections::HashSet::new();
        let mut usage = None;
        while let Some(item) = stream.next().await {
            let values = match item {
                Ok(GenerationEvent::Started { id }) => {
                    if std::mem::replace(&mut started, true) || !finished.is_empty() || usage.is_some() {
                        Err(ServeError::Internal("generation emitted an invalid started event".into()))
                    } else {
                        Ok(format.started(&id).into_iter().collect::<Vec<_>>())
                    }
                }
                Ok(GenerationEvent::Delta { choice, text, .. }) => {
                    if !started || usage.is_some() || choice >= choice_count || finished.contains(&choice) {
                        Err(ServeError::Internal(format!(
                            "generation returned invalid or finished choice {choice}"
                        )))
                    } else {
                        format.delta(choice, text)
                    }
                    .map(|value| value.into_iter().collect())
                }
                Ok(GenerationEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    if !started || finished.len() != choice_count || usage.replace((prompt_tokens, completion_tokens)).is_some() {
                        failed = true;
                        yield error_sse(&ServeError::Internal(
                            "generation emitted invalid or duplicate usage".into(),
                        ));
                        break;
                    }
                    continue;
                }
                Ok(GenerationEvent::Finished { choice, reason }) => {
                    if !started || usage.is_some() || choice >= choice_count || !finished.insert(choice) {
                        Err(ServeError::Internal(format!(
                            "generation finished invalid choice {choice} more than once"
                        )))
                    } else {
                        format.finished(choice, reason)
                    }
                }
                Ok(GenerationEvent::MediaDelta { .. }) => Err(ServeError::Unsupported(
                        "OpenAI media output requires a profile-specific response adapter".into()
                    )),
                Err(error) => Err(error),
            };
            let values = match values {
                Ok(values) => values,
                Err(error) => {
                    failed = true;
                    yield error_sse(&error);
                    break;
                }
            };
            for value in values {
                match sse_value(value) {
                    Ok(event) => yield Ok(event),
                    Err(error) => {
                        failed = true;
                        yield Err(error);
                        break;
                    }
                }
            }
            if failed {
                break;
            }
        }
        if !failed && started && finished.len() == choice_count && usage.is_some() {
            if include_usage {
                if let Some((prompt_tokens, completion_tokens)) = usage {
                    let value = format.usage(prompt_tokens, completion_tokens);
                    match sse_value(value) {
                        Ok(event) => yield Ok(event),
                        Err(error) => {
                            yield Err(error);
                            return;
                        }
                    }
                }
            }
            yield Ok(Event::default().data("[DONE]"));
        } else if !failed {
            let error = ServeError::Internal(format!(
                "generation stream ended without start/usage or after {} of {choice_count} choices finished",
                finished.len()
            ));
            yield error_sse(&error);
        }
    };
    crate::api::http::no_cache_response(Sse::new(events).into_response())
}

fn sse_value(value: Value) -> std::io::Result<Event> {
    let data = serde_json::to_string(&value).map_err(std::io::Error::other)?;
    Ok(Event::default().data(data))
}

fn error_sse(error: &ServeError) -> std::io::Result<Event> {
    let body = json!({
        "error": {
            "message": error.to_string(),
            "type": error.api_error_type()
        }
    });
    let data = serde_json::to_string(&body).map_err(std::io::Error::other)?;
    Ok(Event::default().data(data))
}

#[cfg(test)]
mod lifecycle_tests {
    use super::*;
    use axum::body::to_bytes;

    #[test]
    fn reasoning_only_chat_stream_emits_reasoning_before_completion() {
        let mut stream = ChatCompletionStream::new(
            "fixture".into(),
            0,
            1,
            None,
            Some(ToolResponseContext {
                parser: crate::config::ChatToolParser::OpenAiJson,
                tools: Vec::new(),
                choice: super::super::RequestedToolChoice::None,
                parallel: false,
                reasoning: Some(crate::profiles::ReasoningParser::Qwen3),
            }),
        );
        assert!(stream.delta(0, "<think>".into()).unwrap().is_none());
        let reasoning = stream.delta(0, "reason".into()).unwrap().unwrap();
        assert_eq!(
            reasoning["choices"][0]["delta"]["reasoning_content"],
            "reason"
        );
        assert!(reasoning["choices"][0]["delta"]["content"].is_null());

        let content = stream.delta(0, "</think>\nanswer".into()).unwrap().unwrap();
        assert_eq!(content["choices"][0]["delta"]["content"], "answer");
        assert!(content["choices"][0]["delta"]["reasoning_content"].is_null());
    }

    #[tokio::test]
    async fn chat_collect_and_stream_reject_missing_or_out_of_order_lifecycle_events() {
        let started = GenerationEvent::Started {
            id: RequestId::new(),
        };
        let delta = GenerationEvent::Delta {
            choice: 0,
            token_ids: vec![1],
            text: "hello".into(),
        };
        let finished = GenerationEvent::Finished {
            choice: 0,
            reason: FinishReason::Stop,
        };
        let usage = GenerationEvent::Usage {
            prompt_tokens: 1,
            cached_tokens: 0,
            completion_tokens: 1,
        };
        let cases = [
            vec![
                delta.clone(),
                started.clone(),
                finished.clone(),
                usage.clone(),
            ],
            vec![started.clone(), usage.clone(), finished.clone()],
            vec![started.clone(), finished.clone()],
            vec![
                started.clone(),
                started.clone(),
                finished.clone(),
                usage.clone(),
            ],
            vec![started.clone(), finished.clone(), delta, usage.clone()],
            vec![started, finished, usage.clone(), usage],
        ];
        for events in cases {
            let collected = super::super::collect_response(
                Box::pin(futures_util::stream::iter(
                    events.clone().into_iter().map(Ok),
                )),
                "fixture".into(),
                0,
                1,
                None,
            )
            .await;
            assert!(matches!(collected, Err(ServeError::Internal(_))));
            let response = stream_response(
                Box::pin(futures_util::stream::iter(events.into_iter().map(Ok))),
                CancellationToken::new(),
                ChatCompletionStream::new("fixture".into(), 0, 1, None, None),
                true,
                1,
            );
            let body = to_bytes(response.into_body(), 65536).await.unwrap();
            let text = String::from_utf8(body.to_vec()).unwrap();
            assert!(text.contains("server_error"));
            assert!(!text.contains("[DONE]"));
        }
    }

    #[tokio::test]
    async fn dropping_unpolled_chat_stream_cancels_generation() {
        let cancel = CancellationToken::new();
        let response = stream_response(
            Box::pin(futures_util::stream::empty()),
            cancel.clone(),
            ChatCompletionStream::new("fixture".into(), 0, 1, None, None),
            false,
            1,
        );
        assert!(!cancel.is_cancelled());
        drop(response);
        assert!(cancel.is_cancelled());
    }
}
