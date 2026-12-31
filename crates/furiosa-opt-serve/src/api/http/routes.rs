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
    error::ServeError,
    lifecycle::check_lifecycle,
    request::{
        EncodeInput, EncodeItem, EncodeResponse, GenerateInput, GenerationEvent, MediaInput,
        Prompt, SamplingConfig, ServiceRequest, ServiceResponse, VideoFrame,
    },
    service::{GenerationStream, ServingEngine},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeGenerateRequest {
    model: String,
    #[serde(default)]
    adapter: Option<String>,
    prompt: Prompt,
    #[serde(default = "default_max_tokens")]
    max_output_tokens: usize,
    #[serde(default)]
    sampling: SamplingConfig,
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

impl IntoResponse for ServeError {
    fn into_response(self) -> Response {
        let status = self.http_status();
        (
            status,
            Json(ErrorBody {
                error: ErrorDetail {
                    message: self.to_string(),
                    kind: self.api_error_type(),
                },
            }),
        )
            .into_response()
    }
}

pub(crate) fn parse_json<T: DeserializeOwned>(
    request: Result<Json<T>, JsonRejection>,
) -> Result<T, ServeError> {
    request.map(|Json(value)| value).map_err(|rejection| {
        let message = rejection.body_text();
        if rejection.into_response().status() == StatusCode::PAYLOAD_TOO_LARGE {
            ServeError::RequestTooLarge(message)
        } else {
            ServeError::InvalidRequest(message)
        }
    })
}

pub(super) async fn health() -> &'static str {
    "ok"
}

pub(super) async fn ready(State(engine): State<Arc<ServingEngine>>) -> impl IntoResponse {
    if engine.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

pub(super) async fn native_generate(
    State(engine): State<Arc<ServingEngine>>,
    request: Result<Json<NativeGenerateRequest>, JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let input = GenerateInput::new(wire.prompt, wire.max_output_tokens, wire.sampling)?;
    let request = ServiceRequest::new(wire.model, input)?
        .with_metadata(crate::RequestMetadata::default().with_adapter(wire.adapter));
    let cancel_on_drop = cancel.clone().drop_guard();
    let stream = engine.generate(request, cancel.clone()).await?;
    Ok(stream_response(stream, cancel_on_drop.disarm()))
}

pub(super) async fn encode(
    State(engine): State<Arc<ServingEngine>>,
    request: Result<Json<NativeEncodeRequest>, JsonRejection>,
) -> Result<Json<ServiceResponse<EncodeResponse>>, ServeError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let decode_cancel = cancel.clone();
    let (model, items) = engine
        .cpu_workers()
        .spawn_blocking(&cancel, None, "media base64 decoding task", move || {
            let mut items = Vec::with_capacity(wire.items.len());
            for item in wire.items {
                check_lifecycle(&decode_cancel, None)?;
                items.push(match item {
                    NativeEncodeItem::Image { data, mime_type } => EncodeItem::Image {
                        input: MediaInput {
                            bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                                ServeError::InvalidRequest(format!(
                                    "image data is not valid base64: {error}"
                                ))
                            })?,
                            mime_type,
                        },
                    },
                    NativeEncodeItem::Audio { data, mime_type } => EncodeItem::Audio {
                        input: MediaInput {
                            bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                                ServeError::InvalidRequest(format!(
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
                                        ServeError::InvalidRequest(format!(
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
            Ok::<_, ServeError>((wire.model, items))
        })
        .await?;
    let input = EncodeInput::new(items)?;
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
                    let _ = event_sender.try_send(Err(error));
                    return;
                }
                None => return,
            };
            let terminal = matches!(
                &event,
                GenerationEvent::Usage { .. } | GenerationEvent::Finished { .. }
            );
            if !terminal && event_sender.capacity() <= terminal_slots {
                let _ = event_sender.try_send(Err(ServeError::Capacity(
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

pub(crate) fn default_max_tokens() -> usize {
    128
}

pub(super) async fn model_control(
    axum::extract::State(engine): axum::extract::State<Arc<ServingEngine>>,
    axum::extract::Path(model): axum::extract::Path<String>,
    request: Result<axum::Json<crate::ModelControl>, axum::extract::rejection::JsonRejection>,
) -> Result<axum::Json<crate::ServiceResponse<crate::ModelControlResponse>>, ServeError> {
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
    #[derive(Default)]
    struct PendingAdmission {
        started: tokio::sync::Notify,
        cancel: std::sync::Mutex<Option<CancellationToken>>,
    }
    #[async_trait::async_trait]
    impl crate::ports::Executor for PendingAdmission {
        fn is_ready(&self) -> bool {
            true
        }
        async fn shutdown(&self) -> Result<(), ServeError> {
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
            _: GenerateInput,
            _: crate::RequestContext,
            cancel: CancellationToken,
        ) -> Result<GenerationStream, ServeError> {
            *self.cancel.lock().unwrap() = Some(cancel);
            self.started.notify_one();
            std::future::pending().await
        }
    }
    #[tokio::test]
    async fn dropping_native_admission_cancels_the_accepted_request() {
        let probe = std::sync::Arc::new(PendingAdmission::default());
        let engine = crate::service::test_support::engine(
            crate::ServingEngineConfig::default(),
            probe.clone(),
        );
        let task = tokio::spawn(native_generate(
            State(std::sync::Arc::new(engine)),
            Ok(Json(NativeGenerateRequest {
                model: "transport-fixture".into(),
                adapter: None,
                prompt: Prompt::Text("hello".into()),
                max_output_tokens: 1,
                sampling: SamplingConfig::default(),
            })),
        ));
        probe.started.notified().await;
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
    }

    #[test]
    fn native_sampling_rejects_unknown_fields_and_preserves_flat_controls() {
        let mut wire = serde_json::json!({"model":"fixture", "prompt":{"type":"text","value":"hello"}, "sampling":{"temperature_typo":1}});
        assert!(serde_json::from_value::<SamplingConfig>(wire["sampling"].clone()).is_err());
        wire["sampling"] = serde_json::json!({"temperature":0, "top_p":1, "stop":["end"], "skip_special_tokens":false, "chat_template_kwargs":{"enable_thinking":false}});
        let sampling: SamplingConfig = serde_json::from_value(wire["sampling"].clone()).unwrap();
        assert_eq!(sampling.stop, ["end"]);
        assert!(!sampling.skip_special_tokens);
        assert_eq!(sampling.sampler.temperature, 0.0);
    }
}
