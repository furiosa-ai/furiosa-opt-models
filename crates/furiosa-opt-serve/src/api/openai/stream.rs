//! Encode shared generation events as OpenAI server-sent events.

use std::collections::HashMap;

use axum::response::{
    IntoResponse, Response,
    sse::{Event, Sse},
};
use futures_util::StreamExt;
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::{
    RequestId,
    error::ServeError,
    service::GenerationStream,
    types::{DecodedSample, FinishReason, GenerationEvent, PromptLogprobEntry},
};

use super::{
    TextCompletionLogprobs, TokenLogprob, ToolResponseContext, chat_id, completion_id,
    finish_reason_name, input::parse_tool_output,
};

pub(super) trait StreamFormat: Send + 'static {
    fn started(&mut self, id: &RequestId) -> Option<Value>;
    fn delta(
        &mut self,
        choice: usize,
        text: String,
        sample: Option<DecodedSample>,
    ) -> Result<Option<Value>, ServeError>;
    fn prompt_logprobs(
        &mut self,
        choice: usize,
        prompt_tokens: usize,
        entries: Vec<PromptLogprobEntry>,
    ) -> Result<Value, ServeError>;
    fn finished(&mut self, choice: usize, reason: FinishReason) -> Result<Vec<Value>, ServeError>;
    fn usage(&mut self, prompt_tokens: usize, completion_tokens: usize) -> Value;
}

pub(super) struct ChatCompletionStream {
    id: String,
    model: String,
    created: u64,
    include_logprobs: bool,
    include_prompt_logprobs: bool,
    choice_count: usize,
    echo_prefix: Option<String>,
    tool_context: Option<ToolResponseContext>,
    buffered_text: Vec<String>,
}

impl ChatCompletionStream {
    pub(super) fn new(
        model: String,
        created: u64,
        include_logprobs: bool,
        include_prompt_logprobs: bool,
        choice_count: usize,
        echo_prefix: Option<String>,
        tool_context: Option<ToolResponseContext>,
    ) -> Self {
        Self {
            id: chat_id(&RequestId::new()),
            model,
            created,
            include_logprobs,
            include_prompt_logprobs,
            choice_count,
            echo_prefix,
            tool_context,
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

    fn delta(
        &mut self,
        choice: usize,
        text: String,
        sample: Option<DecodedSample>,
    ) -> Result<Option<Value>, ServeError> {
        if self.tool_context.is_some() {
            self.buffered_text
                .get_mut(choice)
                .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?
                .push_str(&text);
            return Ok(None);
        }
        let logprobs = if self.include_logprobs {
            let sample = sample.ok_or_else(|| {
                ServeError::Unsupported(
                    "the selected executor does not return chosen-token logprobs".into(),
                )
            })?;
            Some(json!({"content": [token_logprob(text.clone(), &sample)]}))
        } else {
            None
        };
        Ok(Some(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "delta": {"content": text}, "logprobs": logprobs, "finish_reason": null}]
        })))
    }

    fn prompt_logprobs(
        &mut self,
        choice: usize,
        prompt_tokens: usize,
        entries: Vec<PromptLogprobEntry>,
    ) -> Result<Value, ServeError> {
        if !self.include_prompt_logprobs {
            return Err(ServeError::Internal(
                "received prompt logprobs when not requested".into(),
            ));
        }
        let entries = entries
            .into_iter()
            .map(|entry| {
                json!({
                    "index": entry.token_index,
                    "logprob": token_logprob(entry.token, &entry.sample),
                })
            })
            .collect::<Vec<_>>();
        Ok(json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": choice,
                "prompt_logprobs": {"prompt_tokens": prompt_tokens, "entries": entries},
                "finish_reason": null
            }]
        }))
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
        let text = self
            .buffered_text
            .get(choice)
            .ok_or_else(|| ServeError::Internal(format!("unknown tool choice {choice}")))?;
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
                "choices": [{"index": choice, "delta": {"tool_calls": calls}, "finish_reason": "tool_calls"}]
            })]);
        }
        let mut events = Vec::with_capacity(2);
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
    include_logprobs: bool,
    include_prompt_logprobs: bool,
    choices_per_prompt: usize,
    echo_prefixes: Vec<Option<String>>,
    text_offsets: HashMap<usize, usize>,
}

impl TextCompletionStream {
    pub(super) fn new(
        model: String,
        created: u64,
        include_logprobs: bool,
        include_prompt_logprobs: bool,
        choices_per_prompt: usize,
        echo_prefixes: Vec<Option<String>>,
    ) -> Self {
        Self {
            id: completion_id(&RequestId::new()),
            model,
            created,
            include_logprobs,
            include_prompt_logprobs,
            choices_per_prompt,
            echo_prefixes,
            text_offsets: HashMap::new(),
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

    fn delta(
        &mut self,
        choice: usize,
        text: String,
        sample: Option<DecodedSample>,
    ) -> Result<Option<Value>, ServeError> {
        let logprobs = if self.include_logprobs {
            let sample = sample.ok_or_else(|| {
                ServeError::Unsupported(
                    "the selected executor does not return chosen-token logprobs".into(),
                )
            })?;
            let offset = self.text_offsets.entry(choice).or_default();
            let value = TextCompletionLogprobs::one(*offset, &text, sample);
            *offset += text.chars().count();
            Some(value)
        } else {
            None
        };
        Ok(Some(json!({
            "id": self.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": choice, "text": text, "logprobs": logprobs, "finish_reason": null}]
        })))
    }

    fn prompt_logprobs(
        &mut self,
        choice: usize,
        prompt_tokens: usize,
        entries: Vec<PromptLogprobEntry>,
    ) -> Result<Value, ServeError> {
        if !self.include_prompt_logprobs {
            return Err(ServeError::Internal(
                "received prompt logprobs when not requested".into(),
            ));
        }
        let entries = entries
            .into_iter()
            .map(|entry| {
                json!({
                    "index": entry.token_index,
                    "logprob": token_logprob(entry.token, &entry.sample),
                })
            })
            .collect::<Vec<_>>();
        Ok(json!({
            "id": self.id,
            "object": "text_completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": choice,
                "prompt_logprobs": {"prompt_tokens": prompt_tokens, "entries": entries},
                "finish_reason": null
            }]
        }))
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
    stream = crate::api::http::relay_generation_stream(stream, cancel, choice_count);
    let events = async_stream::stream! {
        let mut failed = false;
        let mut finished = std::collections::HashSet::new();
        let mut usage = None;
        while let Some(item) = stream.next().await {
            let values = match item {
                Ok(GenerationEvent::Started { id }) => {
                    Ok(format.started(&id).into_iter().collect::<Vec<_>>())
                }
                Ok(GenerationEvent::Delta { choice, text, sample, .. }) => {
                    if choice >= choice_count || finished.contains(&choice) {
                        Err(ServeError::Internal(format!(
                            "generation returned invalid or finished choice {choice}"
                        )))
                    } else {
                        format.delta(choice, text, sample)
                    }
                    .map(|value| value.into_iter().collect())
                }
                Ok(GenerationEvent::PromptLogprobs { choice, prompt_tokens, entries }) => {
                    if choice >= choice_count || finished.contains(&choice) {
                        Err(ServeError::Internal(format!(
                            "generation returned prompt logprobs for invalid or finished choice {choice}"
                        )))
                    } else {
                        format.prompt_logprobs(choice, prompt_tokens, entries)
                    }
                    .map(|value| vec![value])
                }
                Ok(GenerationEvent::Usage {
                    prompt_tokens,
                    completion_tokens,
                    ..
                }) => {
                    if usage.replace((prompt_tokens, completion_tokens)).is_some() {
                        failed = true;
                        yield error_sse(&ServeError::Internal(
                            "generation emitted usage more than once".into(),
                        ));
                        break;
                    }
                    continue;
                }
                Ok(GenerationEvent::Finished { choice, reason }) => {
                    if choice >= choice_count || !finished.insert(choice) {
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
        if !failed && finished.len() == choice_count {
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
                "generation stream ended after {} of {choice_count} choices finished",
                finished.len()
            ));
            yield error_sse(&error);
        }
    };
    crate::api::http::no_cache_response(Sse::new(events).into_response())
}

pub(super) fn token_logprob(token: String, sample: &DecodedSample) -> TokenLogprob {
    TokenLogprob {
        bytes: token.as_bytes().to_vec(),
        token,
        logprob: sample
            .result()
            .raw_logprob
            .or(sample.result().logprob)
            .unwrap_or(-9999.0),
        top_logprobs: sample
            .decoded_top_logprobs()
            .map(|(token, logprob)| {
                json!({
                    "token": token,
                    "logprob": logprob,
                    "bytes": token.as_bytes(),
                })
            })
            .collect(),
    }
}

impl TextCompletionLogprobs {
    pub(super) fn from_samples(samples: Vec<(String, DecodedSample)>) -> Self {
        let mut offset = 0;
        let mut result = Self {
            text_offset: Vec::with_capacity(samples.len()),
            token_logprobs: Vec::with_capacity(samples.len()),
            tokens: Vec::with_capacity(samples.len()),
            top_logprobs: Vec::with_capacity(samples.len()),
        };
        for (text, sample) in samples {
            result.text_offset.push(offset);
            result
                .token_logprobs
                .push(sample.result().raw_logprob.or(sample.result().logprob));
            offset += text.chars().count();
            result.tokens.push(text);
            result.top_logprobs.push(
                sample
                    .decoded_top_logprobs()
                    .map(|(token, logprob)| (token.to_owned(), logprob))
                    .collect::<HashMap<_, _>>(),
            );
        }
        result
    }

    fn one(offset: usize, text: &str, sample: DecodedSample) -> Self {
        Self {
            text_offset: vec![offset],
            token_logprobs: vec![sample.result().raw_logprob.or(sample.result().logprob)],
            tokens: vec![text.to_owned()],
            top_logprobs: vec![
                sample
                    .decoded_top_logprobs()
                    .map(|(token, logprob)| (token.to_owned(), logprob))
                    .collect(),
            ],
        }
    }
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
