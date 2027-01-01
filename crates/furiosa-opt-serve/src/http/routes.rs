//! Native generation/encoding routes and shared HTTP transport behavior.

use std::{sync::Arc, time::Duration};

use axum::{
    Json,
    extract::{State, rejection::JsonRejection},
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, Sse},
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD as BASE64_STANDARD};
use futures_util::StreamExt;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::{
    EngineError,
    codec::{EncodeItem, MediaInput, VideoFrame},
    engine::{GenerationStream, ServingEngine},
    lifecycle::check_lifecycle,
    request::{
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, ServiceRequest,
        ServiceResponse,
    },
    text::{GenerationSettings, Prompt},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeGenerateRequest {
    model: String,
    #[serde(default)]
    adapter: Option<String>,
    prompt: Prompt,
    max_output_tokens: Option<usize>,
    #[serde(default)]
    sampling: GenerationSettings,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeEncodeRequest {
    model: String,
    items: Vec<NativeEncodeItem>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum NativeEncodeItem {
    Image { data: String, mime_type: String },
    Audio { data: String, mime_type: String },
    Video { frames: Vec<NativeVideoFrame> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct NativeVideoFrame {
    timestamp_ms: u64,
    data: String,
    mime_type: String,
}

#[derive(Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

impl IntoResponse for EngineError {
    fn into_response(self) -> Response {
        let status = crate::protocol::error::http_status(&self);
        (
            status,
            Json(ErrorBody {
                error: ErrorDetail {
                    message: self.to_string(),
                    kind: crate::protocol::error::error_type(&self),
                },
            }),
        )
            .into_response()
    }
}

pub(crate) fn parse_json<T: DeserializeOwned>(
    request: Result<Json<T>, JsonRejection>,
) -> Result<T, EngineError> {
    request.map(|Json(value)| value).map_err(|rejection| {
        let message = rejection.body_text();
        if rejection.into_response().status() == StatusCode::PAYLOAD_TOO_LARGE {
            EngineError::RequestTooLarge(message)
        } else {
            EngineError::InvalidRequest(message)
        }
    })
}

pub(super) async fn ready(State(engine): State<Arc<crate::ServeState>>) -> impl IntoResponse {
    if engine.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

pub(super) async fn native_generate(
    State(engine): State<Arc<crate::ServeState>>,
    request: Result<Json<NativeGenerateRequest>, JsonRejection>,
) -> Result<Response, EngineError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let max_output_tokens = wire
        .max_output_tokens
        .unwrap_or_else(|| engine.default_max_output_tokens());
    let input = engine
        .text_processors
        .prepare_generation(
            &wire.model,
            &wire.prompt,
            max_output_tokens,
            wire.sampling,
            &cancel,
        )
        .await?
        .input;
    let request = ServiceRequest::new(wire.model, input)?
        .with_metadata(crate::RequestMetadata::default().with_adapter(wire.adapter));
    let cancel_on_drop = cancel.clone().drop_guard();
    let stream = engine.engine.generate(request, cancel.clone()).await?;
    Ok(stream_response(stream, cancel_on_drop.disarm()))
}

pub(super) async fn encode(
    State(engine): State<Arc<crate::ServeState>>,
    request: Result<Json<NativeEncodeRequest>, JsonRejection>,
) -> Result<Json<ServiceResponse<EncodeResponse>>, EngineError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let decode_cancel = cancel.clone();
    let (model, items) =
        crate::lifecycle::spawn_blocking(&cancel, None, "media base64 decoding task", move || {
            let mut items = Vec::with_capacity(wire.items.len());
            for item in wire.items {
                check_lifecycle(&decode_cancel, None)?;
                items.push(match item {
                    NativeEncodeItem::Image { data, mime_type } => EncodeItem::Image {
                        input: MediaInput {
                            bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                                EngineError::InvalidRequest(format!(
                                    "image data is not valid base64: {error}"
                                ))
                            })?,
                            mime_type,
                        },
                    },
                    NativeEncodeItem::Audio { data, mime_type } => EncodeItem::Audio {
                        input: MediaInput {
                            bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                                EngineError::InvalidRequest(format!(
                                    "audio data is not valid base64: {error}"
                                ))
                            })?,
                            mime_type,
                        },
                    },
                    NativeEncodeItem::Video { frames } => {
                        let mut decoded = Vec::with_capacity(frames.len());
                        for frame in frames {
                            check_lifecycle(&decode_cancel, None)?;
                            decoded.push(VideoFrame {
                                timestamp: Duration::from_millis(frame.timestamp_ms),
                                image: MediaInput {
                                    bytes: BASE64_STANDARD.decode(frame.data).map_err(|error| {
                                        EngineError::InvalidRequest(format!(
                                            "video frame data is not valid base64: {error}"
                                        ))
                                    })?,
                                    mime_type: frame.mime_type,
                                },
                            });
                        }
                        EncodeItem::Video { frames: decoded }
                    }
                });
            }
            check_lifecycle(&decode_cancel, None)?;
            Ok::<_, EngineError>((wire.model, items))
        })
        .await?;
    let request_limits = engine.engine.config().limits();
    crate::codec::validate_batch(&items, &engine.input_limits)?;
    if items.len() > request_limits.max_batch_items {
        return Err(EngineError::Capacity(format!(
            "encode batch has {} items; configured batch-item bound is {}",
            items.len(),
            request_limits.max_batch_items
        )));
    }
    let processed = engine
        .media_processors
        .process(&model, items, &engine.input_limits, cancel.clone())
        .await?;
    let input = EncodeInput::new(processed)?;
    let request = ServiceRequest::new(model, input)?;
    let result = engine.encode(request, cancel).await?;
    Ok(Json(result))
}

pub(crate) fn no_cache_response(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

fn stream_response(stream: GenerationStream, cancel: CancellationToken) -> Response {
    let stream = relay_generation_stream(stream, cancel.clone(), 1);

    let events = async_stream::stream! {
        futures_util::pin_mut!(stream);
        while let Some(item) = stream.next().await {
            let event = match item {
                Ok(event) => serde_json::to_string(&event)
                    .map(|data| Event::default().data(data))
                    .map_err(|error| std::io::Error::other(error.to_string())),
                Err(error) => serde_json::to_string(&serde_json::json!({"error": error.to_string()}))
                    .map(|data| Event::default().event("error").data(data))
                    .map_err(|error| std::io::Error::other(error.to_string())),
            };
            yield event;
        }
    };
    no_cache_response(Sse::new(events).into_response())
}

pub(crate) fn relay_generation_stream(
    stream: GenerationStream,
    cancel: CancellationToken,
    choice_count: usize,
) -> GenerationStream {
    const BUFFERED_EVENTS: usize = 16;
    let terminal_slots = choice_count.saturating_add(1);
    let (event_sender, mut event_receiver) = mpsc::channel(BUFFERED_EVENTS + terminal_slots);
    let relay_cancel = cancel.clone();
    tokio::spawn(async move {
        futures_util::pin_mut!(stream);
        let mut started = false;
        let mut finished = std::collections::HashSet::new();
        let mut usage = false;
        loop {
            let item = tokio::select! {
                _ = event_sender.closed() => {
                    relay_cancel.cancel();
                    return;
                }
                item = stream.next() => item,
            };
            let event = match item {
                Some(Ok(event)) => event,
                Some(Err(error)) => {
                    let sent = tokio::select! {
                        _ = event_sender.closed() => false,
                        result = event_sender.send(Err(error)) => result.is_ok(),
                    };
                    if !sent {
                        relay_cancel.cancel();
                    }
                    return;
                }
                None => {
                    if started
                        && usage
                        && finished.len() == choice_count
                        && (0..choice_count).all(|choice| finished.contains(&choice))
                    {
                        return;
                    }
                    let error = EngineError::Internal(
                        "generation stream ended before all choices finished and usage arrived"
                            .into(),
                    );
                    tokio::select! {
                        _ = event_sender.closed() => relay_cancel.cancel(),
                        result = event_sender.send(Err(error)) => {
                            if result.is_err() {
                                relay_cancel.cancel();
                            }
                        }
                    }
                    return;
                }
            };
            match &event {
                GenerationEvent::Started { .. } => started = true,
                GenerationEvent::Finished { choice, .. } => {
                    finished.insert(*choice);
                }
                GenerationEvent::Usage { .. } => usage = true,
                GenerationEvent::Delta { .. } => {}
            }
            let terminal = matches!(
                &event,
                GenerationEvent::Usage { .. } | GenerationEvent::Finished { .. }
            );
            if !terminal && event_sender.capacity() <= terminal_slots {
                let _ = event_sender.try_send(Err(EngineError::Capacity(
                    "generation client is too slow to consume events".into(),
                )));
                relay_cancel.cancel();
                return;
            }
            if event_sender.try_send(Ok(event)).is_err() {
                relay_cancel.cancel();
                return;
            }
        }
    });

    let cancel_on_drop = cancel.drop_guard();
    let events = async_stream::stream! {
        let _cancel_on_drop = cancel_on_drop;
        while let Some(event) = event_receiver.recv().await {
            yield event;
        }
    };
    Box::pin(events)
}

pub(super) async fn model_control(
    axum::extract::State(engine): axum::extract::State<Arc<crate::ServeState>>,
    axum::extract::Path(model): axum::extract::Path<String>,
    request: Result<axum::Json<crate::ModelControl>, axum::extract::rejection::JsonRejection>,
) -> Result<axum::Json<crate::ServiceResponse<crate::ModelControlResponse>>, EngineError> {
    let operation = parse_json(request)?;
    let response = engine
        .control(
            crate::ServiceRequest::new(model, operation)?,
            CancellationToken::new(),
        )
        .await?;
    Ok(axum::Json(response))
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures_util::StreamExt;
    #[derive(Default)]
    struct PendingAdmission {
        started: tokio::sync::Notify,
        cancel: std::sync::Mutex<Option<CancellationToken>>,
        output_tokens: std::sync::Mutex<Option<usize>>,
    }
    #[async_trait::async_trait]
    impl crate::ports::Executor for PendingAdmission {
        fn is_ready(&self) -> bool {
            true
        }
        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }
    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for PendingAdmission {
        fn context_window(&self) -> usize {
            1024
        }
        async fn generate(
            &self,
            input: GenerateInput,
            _: crate::RequestContext,
            cancel: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            *self.output_tokens.lock().unwrap() = Some(input.max_output_tokens());
            *self.cancel.lock().unwrap() = Some(cancel);
            self.started.notify_one();
            std::future::pending().await
        }
    }
    #[tokio::test]
    async fn dropping_native_admission_cancels_the_accepted_request() {
        let probe = std::sync::Arc::new(PendingAdmission::default());
        let engine = std::sync::Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            probe.clone(),
        ));
        let state = crate::ServeState::with_test_text(engine.clone(), "transport-fixture");
        let task = tokio::spawn(native_generate(
            State(state),
            Ok(Json(NativeGenerateRequest {
                model: "transport-fixture".into(),
                adapter: None,
                prompt: Prompt::Text("hello".into()),
                max_output_tokens: None,
                sampling: SamplingConfig::default(),
            })),
        ));
        probe.started.notified().await;
        assert_eq!(
            *probe.output_tokens.lock().unwrap(),
            Some(crate::RequestLimits::default().input.max_output_tokens)
        );
        task.abort();
        assert!(task.await.unwrap_err().is_cancelled());
        assert!(
            probe
                .cancel
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .is_cancelled()
        );
        engine.shutdown().await.unwrap();
    }

    #[derive(Default)]
    struct BodyDropAdmission {
        cancel: std::sync::Mutex<Option<CancellationToken>>,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for BodyDropAdmission {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for BodyDropAdmission {
        fn context_window(&self) -> usize {
            1024
        }

        async fn generate(
            &self,
            _: GenerateInput,
            _: crate::RequestContext,
            cancel: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            *self.cancel.lock().unwrap() = Some(cancel);
            Ok(Box::pin(futures_util::stream::pending()))
        }
    }

    #[tokio::test]
    async fn dropping_streaming_http_response_body_cancels_admitted_generation() {
        let executor = std::sync::Arc::new(BodyDropAdmission::default());
        let engine = std::sync::Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let state = crate::ServeState::with_test_text(engine.clone(), "transport-fixture");
        let response = native_generate(
            State(state),
            Ok(Json(NativeGenerateRequest {
                model: "transport-fixture".into(),
                adapter: None,
                prompt: Prompt::Text("hello".into()),
                max_output_tokens: Some(1),
                sampling: SamplingConfig::default(),
            })),
        )
        .await
        .unwrap();

        drop(response.into_body());
        let cancel = executor.cancel.lock().unwrap().clone().unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while !cancel.is_cancelled() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("dropping the response body cancels the generation token");
        engine.shutdown().await.unwrap();
    }

    #[test]
    fn native_sampling_rejects_unknown_fields_and_preserves_flat_controls() {
        let request: NativeGenerateRequest = serde_json::from_value(serde_json::json!({
            "model": "fixture",
            "prompt": {"kind": "text", "value": "hello"}
        }))
        .unwrap();
        assert_eq!(request.max_output_tokens, None);

        let mut wire = serde_json::json!({"model":"fixture", "prompt":{"type":"text","value":"hello"}, "sampling":{"temperature_typo":1}});
        assert!(serde_json::from_value::<SamplingConfig>(wire["sampling"].clone()).is_err());
        wire["sampling"] = serde_json::json!({"temperature":0, "top_p":1, "stop":["end"], "skip_special_tokens":false, "chat_template_kwargs":{"enable_thinking":false}});
        let sampling: SamplingConfig = serde_json::from_value(wire["sampling"].clone()).unwrap();
        assert_eq!(sampling.stop, ["end"]);
        assert!(!sampling.skip_special_tokens);
        assert_eq!(sampling.sampler.temperature, 0.0);
    }

    #[tokio::test]
    async fn relay_delivers_terminal_error_when_request_token_is_already_cancelled() {
        let cancel = CancellationToken::new();
        cancel.cancel();
        let stream: GenerationStream = Box::pin(futures_util::stream::iter([Err(
            EngineError::Device("generation failed".into()),
        )]));
        let mut relayed = relay_generation_stream(stream, cancel, 1);
        assert!(matches!(
            relayed.next().await,
            Some(Err(EngineError::Device(message))) if message == "generation failed"
        ));
    }

    #[tokio::test]
    async fn relay_reports_incomplete_lifecycle_at_eof() {
        let stream: GenerationStream = Box::pin(futures_util::stream::iter([
            Ok(GenerationEvent::Started {
                id: crate::RequestId::new(),
            }),
            Ok(GenerationEvent::Delta {
                choice: 0,
                token_ids: vec![1],
                text: "partial".into(),
            }),
        ]));
        let mut relayed = relay_generation_stream(stream, CancellationToken::new(), 1);

        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Started { .. }))
        ));
        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Delta { .. }))
        ));
        assert!(matches!(
            relayed.next().await,
            Some(Err(EngineError::Internal(message)))
                if message.contains("ended before all choices finished")
        ));
    }

    #[tokio::test]
    async fn relay_rejects_finished_choices_outside_the_declared_range() {
        let stream: GenerationStream = Box::pin(futures_util::stream::iter([
            Ok(GenerationEvent::Started {
                id: crate::RequestId::new(),
            }),
            Ok(GenerationEvent::Finished {
                choice: 1,
                reason: crate::FinishReason::Stop,
            }),
            Ok(GenerationEvent::Usage {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 1,
            }),
        ]));
        let mut relayed = relay_generation_stream(stream, CancellationToken::new(), 1);

        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Started { .. }))
        ));
        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Finished { .. }))
        ));
        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Usage { .. }))
        ));
        assert!(matches!(
            relayed.next().await,
            Some(Err(EngineError::Internal(message)))
                if message.contains("ended before all choices finished")
        ));
    }
}
