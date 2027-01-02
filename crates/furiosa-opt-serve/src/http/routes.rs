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
    engine::GenerationStream,
    lifecycle::check_lifecycle,
    request::{EncodeInput, EncodeResponse, GenerationEvent, ServiceRequest, ServiceResponse},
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

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: ErrorDetail,
}

#[derive(Debug, Serialize)]
struct ErrorDetail {
    message: String,
    #[serde(rename = "type")]
    kind: &'static str,
}

#[derive(Debug)]
pub struct HttpError {
    status: StatusCode,
    body: ErrorBody,
}

impl HttpError {
    pub(crate) fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self {
            status,
            body: ErrorBody {
                error: ErrorDetail {
                    message: message.into(),
                    kind,
                },
            },
        }
    }

    pub fn status(&self) -> StatusCode {
        self.status
    }

    pub(crate) fn error_type(&self) -> &'static str {
        self.body.error.kind
    }

    pub(crate) fn invalid_request(message: impl Into<String>) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }

    pub(crate) fn unsupported_operation(message: impl Into<String>) -> Self {
        Self::new(
            StatusCode::UNPROCESSABLE_ENTITY,
            "unsupported_operation",
            message,
        )
    }

    pub(crate) fn server_error(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "server_error", message)
    }
}

impl From<EngineError> for HttpError {
    fn from(error: EngineError) -> Self {
        Self::new(
            crate::protocol::error::http_status(&error),
            crate::protocol::error::error_type(&error),
            error.to_string(),
        )
    }
}

impl From<std::io::Error> for HttpError {
    fn from(error: std::io::Error) -> Self {
        Self::server_error(error.to_string())
    }
}

impl std::fmt::Display for HttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.body.error.message)
    }
}

impl std::error::Error for HttpError {}

impl IntoResponse for HttpError {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

pub(crate) fn parse_json<T: DeserializeOwned>(
    request: Result<Json<T>, JsonRejection>,
) -> Result<T, HttpError> {
    request.map(|Json(value)| value).map_err(|rejection| {
        let message = rejection.body_text();
        if rejection.into_response().status() == StatusCode::PAYLOAD_TOO_LARGE {
            HttpError::new(StatusCode::PAYLOAD_TOO_LARGE, "request_too_large", message)
        } else {
            HttpError::invalid_request(message)
        }
    })
}

async fn spawn_blocking_http<T, F>(
    cancel: &CancellationToken,
    operation: &'static str,
    work: F,
) -> Result<T, HttpError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, HttpError> + Send + 'static,
{
    let joined =
        crate::lifecycle::wait_with_lifecycle(tokio::task::spawn_blocking(work), cancel, None)
            .await
            .map_err(HttpError::from)?;
    let result =
        joined.map_err(|error| HttpError::server_error(format!("{operation}: {error}")))?;
    result
}

pub(super) async fn ready(State(state): State<Arc<crate::http::HttpState>>) -> impl IntoResponse {
    if state.engine.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

pub(super) async fn native_generate(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<NativeGenerateRequest>, JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let cancel_on_drop = cancel.clone().drop_guard();
    let max_output_tokens = wire
        .max_output_tokens
        .unwrap_or(state.engine.config().limits().input.max_output_tokens);
    let input = state
        .text_processors
        .prepare_generation(
            &wire.model,
            wire.prompt,
            max_output_tokens,
            wire.sampling,
            &cancel,
        )
        .await?
        .input;
    let request = ServiceRequest::new(wire.model, input)?
        .with_metadata(crate::RequestMetadata::default().with_adapter(wire.adapter));
    let stream = state.engine.generate(request, cancel.clone()).await?;
    let stream = keep_http_state_alive(state, stream);
    Ok(stream_response(stream, cancel_on_drop.disarm()))
}

pub(super) async fn encode(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<NativeEncodeRequest>, JsonRejection>,
) -> Result<Json<ServiceResponse<EncodeResponse>>, HttpError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let decode_cancel = cancel.clone();
    let (model, items) = spawn_blocking_http(&cancel, "media base64 decoding task", move || {
        let mut items = Vec::with_capacity(wire.items.len());
        for item in wire.items {
            check_lifecycle(&decode_cancel, None).map_err(HttpError::from)?;
            items.push(match item {
                NativeEncodeItem::Image { data, mime_type } => EncodeItem::Image {
                    input: MediaInput {
                        bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                            HttpError::invalid_request(format!(
                                "image data is not valid base64: {error}"
                            ))
                        })?,
                        mime_type,
                    },
                },
                NativeEncodeItem::Audio { data, mime_type } => EncodeItem::Audio {
                    input: MediaInput {
                        bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                            HttpError::invalid_request(format!(
                                "audio data is not valid base64: {error}"
                            ))
                        })?,
                        mime_type,
                    },
                },
                NativeEncodeItem::Video { frames } => {
                    let mut decoded = Vec::with_capacity(frames.len());
                    for frame in frames {
                        check_lifecycle(&decode_cancel, None).map_err(HttpError::from)?;
                        decoded.push(VideoFrame {
                            timestamp: Duration::from_millis(frame.timestamp_ms),
                            image: MediaInput {
                                bytes: BASE64_STANDARD.decode(frame.data).map_err(|error| {
                                    HttpError::invalid_request(format!(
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
        check_lifecycle(&decode_cancel, None).map_err(HttpError::from)?;
        Ok::<_, HttpError>((wire.model, items))
    })
    .await?;
    let request_limits = state.engine.config().limits();
    crate::codec::validate_batch(&items, &state.input_limits).map_err(HttpError::from)?;
    if items.len() > request_limits.max_batch_items {
        return Err(EngineError::Capacity(format!(
            "encode batch has {} items; configured batch-item bound is {}",
            items.len(),
            request_limits.max_batch_items
        ))
        .into());
    }
    let processed = state
        .media_processors
        .process(&model, items, &state.input_limits, cancel.clone())
        .await?;
    let input = EncodeInput::new(processed).map_err(HttpError::from)?;
    let request = ServiceRequest::new(model, input).map_err(HttpError::from)?;
    let result = state.engine.encode(request, cancel).await?;
    Ok(Json(result))
}

pub(crate) fn no_cache_response(mut response: Response) -> Response {
    response
        .headers_mut()
        .insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    response
}

/// Keep the shared HTTP processors and their Engine alive for the lifetime of a response stream.
pub(crate) fn keep_http_state_alive(
    state: Arc<crate::http::HttpState>,
    stream: GenerationStream,
) -> GenerationStream {
    Box::pin(async_stream::stream! {
        let _state = state;
        futures_util::pin_mut!(stream);
        while let Some(item) = stream.next().await {
            yield item;
        }
    })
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
    let relay_task = RelayTask(Some(tokio::spawn(async move {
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
            let invalid_choice = match &event {
                GenerationEvent::Delta { choice, .. }
                | GenerationEvent::Finished { choice, .. }
                    if *choice >= choice_count =>
                {
                    Some(*choice)
                }
                _ => None,
            };
            if let Some(choice) = invalid_choice {
                let error = EngineError::Internal(format!(
                    "generation stream reported choice {choice} outside declared range 0..{choice_count}"
                ));
                tokio::select! {
                    _ = event_sender.closed() => {},
                    _ = event_sender.send(Err(error)) => {},
                };
                relay_cancel.cancel();
                return;
            }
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
    })));

    let cancel_on_drop = cancel.drop_guard();
    let events = async_stream::stream! {
        let _cancel_on_drop = cancel_on_drop;
        while let Some(event) = event_receiver.recv().await {
            yield event;
        }
        if let Err(error) = relay_task.finish().await {
            yield Err(error);
        }
    };
    Box::pin(events)
}

/// Keep the relay producer owned by its response stream. A dropped response aborts the task;
/// normal channel closure awaits it so task failures cannot become silent EOF.
struct RelayTask(Option<tokio::task::JoinHandle<()>>);

impl RelayTask {
    async fn finish(mut self) -> Result<(), EngineError> {
        let Some(task) = self.0.take() else {
            return Ok(());
        };
        task.await
            .map_err(|error| EngineError::Internal(format!("generation relay task: {error}")))
    }
}

impl Drop for RelayTask {
    fn drop(&mut self) {
        if let Some(task) = &self.0 {
            task.abort();
        }
    }
}

pub(super) async fn model_control(
    axum::extract::State(state): axum::extract::State<Arc<crate::http::HttpState>>,
    axum::extract::Path(model): axum::extract::Path<String>,
    request: Result<axum::Json<crate::ModelControl>, axum::extract::rejection::JsonRejection>,
) -> Result<axum::Json<crate::ServiceResponse<crate::ModelControlResponse>>, HttpError> {
    let operation = parse_json(request)?;
    let response = state
        .engine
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
    use crate::request::GenerateInput;
    use futures_util::StreamExt;

    async fn assert_encode_rejected(
        state: &std::sync::Arc<crate::http::HttpState>,
        alias: &str,
        item: NativeEncodeItem,
        status: StatusCode,
        error_type: &str,
    ) {
        let error = match encode(
            State(state.clone()),
            Ok(Json(NativeEncodeRequest {
                model: alias.into(),
                items: vec![item],
            })),
        )
        .await
        {
            Err(error) => error,
            Ok(_) => panic!("encode request must be rejected by the configured input limit"),
        };
        assert_eq!(error.status(), status);
        assert_eq!(error.error_type(), error_type);
    }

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
        let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
        let task = tokio::spawn(native_generate(
            State(state),
            Ok(Json(NativeGenerateRequest {
                model: "transport-fixture".into(),
                adapter: None,
                prompt: Prompt::Text("hello".into()),
                max_output_tokens: None,
                sampling: GenerationSettings::default(),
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
        source_dropped: std::sync::Mutex<Option<tokio::sync::oneshot::Receiver<()>>>,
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
            let (source_dropped, dropped) = tokio::sync::oneshot::channel();
            *self.source_dropped.lock().unwrap() = Some(dropped);
            Ok(Box::pin(async_stream::stream! {
                let _drop_probe = DropProbe(Some(source_dropped));
                std::future::pending::<()>().await;
            }))
        }
    }

    #[tokio::test]
    async fn dropping_streaming_http_response_body_cancels_admitted_generation() {
        let executor = std::sync::Arc::new(BodyDropAdmission::default());
        let engine = std::sync::Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
        let response = native_generate(
            State(state),
            Ok(Json(NativeGenerateRequest {
                model: "transport-fixture".into(),
                adapter: None,
                prompt: Prompt::Text("hello".into()),
                max_output_tokens: Some(1),
                sampling: GenerationSettings::default(),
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
        let source_dropped = executor.source_dropped.lock().unwrap().take().unwrap();
        tokio::time::timeout(std::time::Duration::from_secs(1), source_dropped)
            .await
            .expect("dropping the response body aborts the relay and drops its source stream")
            .expect("source drop probe completes");
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn blocking_encode_worker_preserves_invalid_base64_status() {
        let engine = std::sync::Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            std::sync::Arc::new(PendingAdmission::default()),
        ));
        let state = crate::http::HttpState::without_text(engine.clone());
        assert_encode_rejected(
            &std::sync::Arc::new(state),
            "transport-fixture",
            NativeEncodeItem::Image {
                data: "!".into(),
                mime_type: "image/png".into(),
            },
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
        )
        .await;
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn encode_limits_apply_to_all_media_types_for_every_configured_alias() {
        let aliases = ["image-model", "audio-video-model"];
        let models: Vec<crate::ModelConfig> = aliases
            .iter()
            .map(|alias| {
                serde_json::from_value(serde_json::json!({
                    "alias": alias,
                    "checkpoint": "route-fixture",
                    "chips": [0]
                }))
                .unwrap()
            })
            .collect();
        let engine =
            std::sync::Arc::new(crate::engine::test_support::engine_with_generation_aliases(
                crate::EngineConfig::new(models).unwrap(),
                std::sync::Arc::new(PendingAdmission::default()),
            ));
        let mut input_limits = crate::ProcessingInputLimits::default();
        input_limits.max_media_bytes = 1;
        input_limits.max_video_frames = 1;
        input_limits.max_video_seconds = 1;
        let state = std::sync::Arc::new(crate::http::HttpState {
            engine: engine.clone(),
            text_processors: crate::TextProcessors::default(),
            media_processors: crate::processor::MediaProcessors::default(),
            input_limits,
        });

        for alias in aliases {
            for item in [
                NativeEncodeItem::Image {
                    data: "AQI=".into(),
                    mime_type: "image/png".into(),
                },
                NativeEncodeItem::Audio {
                    data: "AQI=".into(),
                    mime_type: "audio/wav".into(),
                },
                NativeEncodeItem::Video {
                    frames: vec![NativeVideoFrame {
                        timestamp_ms: 0,
                        data: "AQI=".into(),
                        mime_type: "image/png".into(),
                    }],
                },
            ] {
                assert_encode_rejected(
                    &state,
                    alias,
                    item,
                    StatusCode::PAYLOAD_TOO_LARGE,
                    "request_too_large",
                )
                .await;
            }

            assert_encode_rejected(
                &state,
                alias,
                NativeEncodeItem::Video {
                    frames: vec![
                        NativeVideoFrame {
                            timestamp_ms: 0,
                            data: "AQ==".into(),
                            mime_type: "image/png".into(),
                        },
                        NativeVideoFrame {
                            timestamp_ms: 1,
                            data: "AQ==".into(),
                            mime_type: "image/png".into(),
                        },
                    ],
                },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            )
            .await;

            assert_encode_rejected(
                &state,
                alias,
                NativeEncodeItem::Video {
                    frames: vec![NativeVideoFrame {
                        timestamp_ms: 1_001,
                        data: "AQ==".into(),
                        mime_type: "image/png".into(),
                    }],
                },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            )
            .await;
        }

        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn decoded_pixel_and_audio_duration_limits_apply_to_every_alias() {
        let aliases = ["image-model", "audio-video-model"];
        let models: Vec<crate::ModelConfig> = aliases
            .iter()
            .map(|alias| {
                serde_json::from_value(serde_json::json!({
                    "alias": alias,
                    "checkpoint": "route-fixture",
                    "chips": [0]
                }))
                .unwrap()
            })
            .collect();
        let engine =
            std::sync::Arc::new(crate::engine::test_support::engine_with_generation_aliases(
                crate::EngineConfig::new(models).unwrap(),
                std::sync::Arc::new(PendingAdmission::default()),
            ));
        let mut input_limits = crate::ProcessingInputLimits::default();
        input_limits.max_media_pixels = 200_000;
        input_limits.max_audio_seconds = 1;
        let state = std::sync::Arc::new(crate::http::HttpState {
            engine: engine.clone(),
            text_processors: crate::TextProcessors::default(),
            media_processors: crate::processor::MediaProcessors::with_test_gemma4_aliases(aliases),
            input_limits,
        });

        let image = encoded_png(512, 512);
        let audio = BASE64_STANDARD.encode(mono_pcm16_wav(16_000, 16_001));
        for alias in aliases {
            assert_encode_rejected(
                &state,
                alias,
                NativeEncodeItem::Image {
                    data: image.clone(),
                    mime_type: "image/png".into(),
                },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            )
            .await;
            assert_encode_rejected(
                &state,
                alias,
                NativeEncodeItem::Audio {
                    data: audio.clone(),
                    mime_type: "audio/wav".into(),
                },
                StatusCode::BAD_REQUEST,
                "invalid_request_error",
            )
            .await;
        }

        engine.shutdown().await.unwrap();
    }

    fn encoded_png(width: u32, height: u32) -> String {
        let pixels = ::image::RgbImage::from_pixel(width, height, ::image::Rgb([10, 20, 30]));
        let mut encoded = std::io::Cursor::new(Vec::new());
        ::image::DynamicImage::ImageRgb8(pixels)
            .write_to(&mut encoded, ::image::ImageFormat::Png)
            .unwrap();
        BASE64_STANDARD.encode(encoded.into_inner())
    }

    fn mono_pcm16_wav(sample_rate: u32, sample_frames: usize) -> Vec<u8> {
        let sample_bytes = u32::try_from(sample_frames * 2).unwrap();
        let mut wav = Vec::with_capacity(44 + sample_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + sample_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        wav.extend_from_slice(&(sample_rate * 2).to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&sample_bytes.to_le_bytes());
        wav.resize(44 + sample_bytes as usize, 0);
        wav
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
        assert!(serde_json::from_value::<GenerationSettings>(wire["sampling"].clone()).is_err());
        wire["sampling"] = serde_json::json!({"temperature":0, "top_p":1, "stop":["end"], "skip_special_tokens":false, "chat_template_kwargs":{"enable_thinking":false}});
        let sampling: GenerationSettings =
            serde_json::from_value(wire["sampling"].clone()).unwrap();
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
            Some(Err(EngineError::Internal(message)))
                if message.contains("choice 1 outside declared range 0..1")
        ));
        assert!(relayed.next().await.is_none());
    }

    struct DropProbe(Option<tokio::sync::oneshot::Sender<()>>);

    impl Drop for DropProbe {
        fn drop(&mut self) {
            if let Some(sender) = self.0.take() {
                let _ = sender.send(());
            }
        }
    }

    #[tokio::test]
    async fn relay_awaits_the_owned_producer_on_normal_completion() {
        let (source_dropped, dropped) = tokio::sync::oneshot::channel();
        let stream: GenerationStream = Box::pin(async_stream::stream! {
            let _drop_probe = DropProbe(Some(source_dropped));
            yield Ok(GenerationEvent::Started { id: crate::RequestId::new() });
            yield Ok(GenerationEvent::Finished {
                choice: 0,
                reason: crate::FinishReason::Stop,
            });
            yield Ok(GenerationEvent::Usage {
                prompt_tokens: 1,
                cached_tokens: 0,
                completion_tokens: 1,
            });
        });
        let mut relayed = relay_generation_stream(stream, CancellationToken::new(), 1);
        let mut events = Vec::new();
        while let Some(event) = relayed.next().await {
            events.push(event.unwrap());
        }

        assert_eq!(events.len(), 3);
        assert!(matches!(&events[0], GenerationEvent::Started { .. }));
        dropped.await.expect("normal EOF drops the source stream");
    }

    #[tokio::test]
    async fn dropping_relayed_stream_cancels_and_aborts_its_pending_producer() {
        let cancel = CancellationToken::new();
        let (source_dropped, dropped) = tokio::sync::oneshot::channel();
        let (pending_sender, pending_receiver) = tokio::sync::oneshot::channel();
        let stream: GenerationStream = Box::pin(async_stream::stream! {
            let _drop_probe = DropProbe(Some(source_dropped));
            yield Ok(GenerationEvent::Started { id: crate::RequestId::new() });
            let _ = pending_sender.send(());
            std::future::pending::<()>().await;
        });
        let mut relayed = relay_generation_stream(stream, cancel.clone(), 1);

        assert!(matches!(
            relayed.next().await,
            Some(Ok(GenerationEvent::Started { .. }))
        ));
        pending_receiver.await.unwrap();
        drop(relayed);

        assert!(cancel.is_cancelled());
        tokio::time::timeout(std::time::Duration::from_secs(1), dropped)
            .await
            .expect("dropping the relay must abort its producer and drop the source stream")
            .expect("source drop probe completes");
    }
}
