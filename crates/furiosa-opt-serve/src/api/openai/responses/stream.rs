//! Responses SSE lifecycle translates the existing single-choice generation event stream.

use std::convert::Infallible;

use axum::response::{
    IntoResponse, Response,
    sse::{Event, Sse},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_util::sync::{CancellationToken, DropGuard};

use super::super::{
    collect::{CollectedChoice, CollectedGeneration},
    generation::{CompletionUsage, finish_reason_name},
};
use super::{OutputMessage, ResponseSettings};
use crate::{
    ServeError,
    engine::GenerationStream,
    request::{FinishReason, GenerationEvent},
};

#[derive(Default)]
struct Lifecycle {
    started: bool,
    text: String,
    finish: Option<FinishReason>,
    usage: Option<(usize, usize, usize)>,
}

impl Lifecycle {
    fn accept(
        &mut self,
        event: GenerationEvent,
        settings: &ResponseSettings,
    ) -> Result<[Option<Value>; 2], ServeError> {
        let item_id = format!("msg_{}", settings.id.as_str());
        match event {
            GenerationEvent::Started { id } => {
                if self.started
                    || self.finish.is_some()
                    || self.usage.is_some()
                    || id != settings.id
                {
                    return Err(ServeError::Internal(
                        "Responses generation emitted an invalid started event".into(),
                    ));
                }
                self.started = true;
                if settings.tool_context.is_some() {
                    return Ok([None, None]);
                }
                Ok([
                    Some(
                        json!({"type":"response.output_item.added", "output_index":0,
                        "item":{"id":item_id,"type":"message","role":"assistant","status":"in_progress","content":[]}}),
                    ),
                    Some(
                        json!({"type":"response.content_part.added", "item_id":item_id,"output_index":0,"content_index":0,
                        "part":{"type":"output_text","text":"","annotations":[]}}),
                    ),
                ])
            }
            GenerationEvent::Delta { choice, text, .. } => {
                if !self.started || self.finish.is_some() || self.usage.is_some() || choice != 0 {
                    return Err(ServeError::Internal(
                        "Responses generation emitted an out-of-order text delta".into(),
                    ));
                }
                self.text.push_str(&text);
                if settings.tool_context.is_some() {
                    return Ok([None, None]);
                }
                Ok([
                    Some(
                        json!({"type":"response.output_text.delta","item_id":item_id,"output_index":0,"content_index":0,
                    "delta":text,"logprobs":[]}),
                    ),
                    None,
                ])
            }
            GenerationEvent::Finished { choice, reason } => {
                if !self.started || self.finish.is_some() || self.usage.is_some() || choice != 0 {
                    return Err(ServeError::Internal(
                        "Responses generation emitted an invalid finish event".into(),
                    ));
                }
                if reason == FinishReason::ToolCalls && settings.tool_context.is_none() {
                    return Err(ServeError::Unsupported(
                        "Responses requires text output without tool calls".into(),
                    ));
                }
                self.finish = Some(reason);
                Ok([None, None])
            }
            GenerationEvent::Usage {
                prompt_tokens,
                cached_tokens,
                completion_tokens,
            } => {
                if !self.started || self.finish.is_none() || self.usage.is_some() {
                    return Err(ServeError::Internal(
                        "Responses generation emitted invalid usage".into(),
                    ));
                }
                self.usage = Some((prompt_tokens, cached_tokens, completion_tokens));
                Ok([None, None])
            }
            GenerationEvent::MediaDelta { .. } => Err(ServeError::Unsupported(
                "Responses media output is unsupported".into(),
            )),
        }
    }

    fn complete(&mut self, settings: &ResponseSettings) -> Result<CollectedGeneration, ServeError> {
        let reason = self.finish.clone().ok_or_else(|| {
            ServeError::Internal("Responses generation ended before finishing".into())
        })?;
        let (prompt_tokens, cached_tokens, completion_tokens) = self.usage.ok_or_else(|| {
            ServeError::Internal("Responses generation ended without usage".into())
        })?;
        Ok(CollectedGeneration {
            id: settings.id.clone(),
            choices: vec![CollectedChoice {
                index: 0,
                text: std::mem::take(&mut self.text),
                finish_reason: finish_reason_name(reason),
            }],
            usage: CompletionUsage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens.saturating_add(completion_tokens),
            },
            cached_tokens,
        })
    }
}

pub(super) fn response(
    generation: GenerationStream,
    cancel: CancellationToken,
    cancel_on_drop: DropGuard,
    settings: ResponseSettings,
    created: u64,
) -> Response {
    let mut generation = crate::api::http::relay_generation_stream(generation, cancel, 1);
    let events = async_stream::stream! {
        // Capture an already-created guard so dropping an unpolled body also cancels work.
        let _cancel_on_drop = cancel_on_drop;
        let mut sequence = 0usize;
        let initial = settings.initial(created);
        for kind in ["response.created", "response.in_progress"] {
            yield Ok::<_, Infallible>(sse(json!({"type":kind, "response":initial}), &mut sequence));
        }
        let mut lifecycle = Lifecycle::default();
        let mut failure = None;
        while let Some(item) = generation.next().await {
            let values = match item {
                Ok(event) => lifecycle.accept(event, &settings),
                Err(error) => Err(error),
            };
            match values {
                Ok(values) => {
                    for value in values.into_iter().flatten() {
                        yield Ok(sse(value, &mut sequence));
                    }
                }
                Err(error) => { failure = Some(error); break; }
            }
        }
        let completed = match failure {
            Some(error) => Err(error),
            None => lifecycle.complete(&settings).and_then(|generated| settings.finish(generated, created)),
        };
        match completed {
            Ok(response) => {
                let buffered = settings.tool_context.is_some();
                for (index,item) in response.output.iter().enumerate() {
                    if buffered {
                        let mut added = item.clone(); added["status"] = json!("in_progress");
                        if item["type"] == "message" { added["content"] = json!([]); } else { added["arguments"] = json!(""); }
                        yield Ok(sse(json!({"type":"response.output_item.added","output_index":index,"item":added}),&mut sequence));
                    }
                    if item["type"] == "message" {
                        let part = &item["content"][0];
                        if buffered {
                            yield Ok(sse(json!({"type":"response.content_part.added","item_id":item["id"],"output_index":index,"content_index":0,
                                "part":{"type":"output_text","text":"","annotations":[]}}),&mut sequence));
                            yield Ok(sse(json!({"type":"response.output_text.delta","item_id":item["id"],"output_index":index,"content_index":0,
                                "delta":part["text"],"logprobs":[]}),&mut sequence));
                        }
                        yield Ok(sse(json!({"type":"response.output_text.done","item_id":item["id"],"output_index":index,"content_index":0,
                            "text":part["text"],"logprobs":[]}), &mut sequence));
                        yield Ok(sse(json!({"type":"response.content_part.done","item_id":item["id"],"output_index":index,"content_index":0,
                            "part":part}), &mut sequence));
                    } else {
                        yield Ok(sse(json!({"type":"response.function_call_arguments.delta","item_id":item["id"],"output_index":index,"delta":item["arguments"]}),&mut sequence));
                        yield Ok(sse(json!({"type":"response.function_call_arguments.done","item_id":item["id"],"output_index":index,
                            "arguments":item["arguments"],"name":item["name"]}),&mut sequence));
                    }
                    yield Ok(sse(json!({"type":"response.output_item.done","output_index":index,"item":item}), &mut sequence));
                }
                let kind = if response.status == "incomplete" { "response.incomplete" } else { "response.completed" };
                yield Ok(sse(json!({"type":kind,"response":response}), &mut sequence));
            }
            Err(error) => {
                let partial_text = std::mem::take(&mut lifecycle.text);
                yield Ok(sse(json!({"type":"error","code":error.api_error_type(),"message":error.to_string(),"param":null}), &mut sequence));
                let mut response = settings.initial(created);
                response.status = "failed";
                let code = match error {
                    ServeError::Capacity(_) => "rate_limit_exceeded",
                    ServeError::InvalidRequest(_) | ServeError::Unsupported(_) | ServeError::RequestTooLarge(_) => "invalid_prompt",
                    _ => "server_error",
                };
                response.error = Some(json!({"code":code,"message":error.to_string()}));
                if !partial_text.is_empty() && settings.tool_context.is_none() {
                    response.output.push(json!(OutputMessage {id:format!("msg_{}",settings.id.as_str()), kind:"message",role:"assistant",status:"incomplete",
                        content:vec![json!({"type":"output_text","text":partial_text,"annotations":[]})]}));
                }
                yield Ok(sse(json!({"type":"response.failed","response":response}), &mut sequence));
            }
        }
    };
    crate::api::http::no_cache_response(Sse::new(events).into_response())
}

fn sse(mut value: Value, sequence: &mut usize) -> Event {
    value["sequence_number"] = json!(*sequence);
    *sequence += 1;
    Event::default()
        .event(value["type"].as_str().unwrap_or("error"))
        .data(value.to_string())
}
