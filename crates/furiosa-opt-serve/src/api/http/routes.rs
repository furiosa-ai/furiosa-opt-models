//! HTTP routes convert wire DTOs into typed service requests and responses.

use std::{num::NonZeroUsize, sync::Arc, time::Duration};

use axum::{
    Json,
    body::Body,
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

use crate::RequestId;
use crate::{
    error::ServeError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeItem, EncodeResponse, GenerateInput, GenerationEvent, MediaInput,
        Prompt, RequestMetadata, RerankInput, RerankResponse, SamplingConfig, ServiceRequest,
        ServiceResponse, VideoFrame, VideoGenerationInput,
    },
    service::{GenerationStream, ServeEngine},
};

#[derive(Serialize)]
pub(super) struct ModelListResponse {
    object: &'static str,
    data: Vec<ModelListEntry>,
}

#[derive(Serialize)]
struct ModelListEntry {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct NativeGenerateRequest {
    model: String,
    prompt: Prompt,
    #[serde(default = "default_max_tokens")]
    max_output_tokens: usize,
    #[serde(default)]
    sampling: SamplingConfig,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OpenAiEmbeddingInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OpenAiEmbeddingRequest {
    model: String,
    input: OpenAiEmbeddingInput,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OpenAiRerankDocuments {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OpenAiRerankRequest {
    model: String,
    query: String,
    documents: OpenAiRerankDocuments,
    #[serde(default)]
    top_n: usize,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum OpenAiClassificationInput {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OpenAiClassificationRequest {
    model: String,
    input: OpenAiClassificationInput,
    #[serde(default = "default_classification_activation")]
    use_activation: bool,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OpenAiVideoGenerationRequest {
    model: String,
    prompt: String,
    #[serde(default)]
    size: Option<String>,
    #[serde(default)]
    seconds: Option<String>,
    #[serde(default)]
    fps: Option<f32>,
    #[serde(default)]
    num_frames: Option<usize>,
    #[serde(default)]
    num_inference_steps: Option<usize>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct OpenAiEncodeRequest {
    model: String,
    items: Vec<OpenAiEncodeItem>,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
enum OpenAiEncodeItem {
    Image { data: String, mime_type: String },
    Audio { data: String, mime_type: String },
    Video { frames: Vec<OpenAiVideoFrame> },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct OpenAiVideoFrame {
    timestamp_ms: u64,
    data: String,
    mime_type: String,
}

#[derive(Serialize)]
pub(super) struct OpenAiEmbeddingResponse {
    object: &'static str,
    data: Vec<OpenAiEmbeddingItem>,
    model: String,
    usage: OpenAiEmbeddingUsage,
}

#[derive(Serialize)]
struct OpenAiEmbeddingItem {
    object: &'static str,
    index: usize,
    embedding: OpenAiEmbeddingValue,
}

#[derive(Serialize)]
#[serde(untagged)]
enum OpenAiEmbeddingValue {
    Float(Vec<f32>),
    Base64(String),
}

#[derive(Serialize)]
struct OpenAiEmbeddingUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
pub(super) struct OpenAiRerankResponse {
    id: RequestId,
    model: String,
    usage: OpenAiUsage,
    results: Vec<OpenAiRerankResult>,
}

#[derive(Serialize)]
struct OpenAiRerankResult {
    index: usize,
    document: OpenAiRerankDocument,
    relevance_score: f32,
}

#[derive(Serialize)]
struct OpenAiRerankDocument {
    text: String,
}

#[derive(Serialize)]
pub(super) struct OpenAiClassificationResponse {
    id: RequestId,
    object: &'static str,
    created: u64,
    model: String,
    data: Vec<OpenAiClassificationResult>,
    usage: OpenAiUsage,
}

#[derive(Serialize)]
struct OpenAiClassificationResult {
    index: usize,
    label: Option<String>,
    probs: Vec<f32>,
    num_classes: usize,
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

pub(super) async fn ready(State(engine): State<ServeEngine>) -> impl IntoResponse {
    if engine.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready")
    }
}

pub(super) async fn models(State(engine): State<ServeEngine>) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: engine
            .model_aliases()
            .map(|id| ModelListEntry {
                id: id.to_owned(),
                object: "model",
                owned_by: "furiosa",
            })
            .collect(),
    })
}

pub(super) async fn native_generate(
    State(engine): State<ServeEngine>,
    request: Result<Json<NativeGenerateRequest>, JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = parse_json(request)?;
    let cancel = CancellationToken::new();
    let input = GenerateInput::new(wire.prompt, wire.max_output_tokens, wire.sampling)?;
    let request = ServiceRequest::new(wire.model, input)?;
    let stream = engine.generate(request, cancel.clone()).await?;
    Ok(stream_response(stream, cancel))
}

pub(super) async fn embeddings(
    State(engine): State<ServeEngine>,
    request: Result<Json<OpenAiEmbeddingRequest>, JsonRejection>,
) -> Result<Json<OpenAiEmbeddingResponse>, ServeError> {
    let wire = parse_json(request)?;
    let encoding_format = wire.encoding_format.as_deref().unwrap_or("float");
    if !matches!(encoding_format, "float" | "base64") {
        return Err(ServeError::Unsupported(format!(
            "unsupported encoding_format {encoding_format:?}; expected \"float\" or \"base64\""
        )));
    }
    let inputs = match wire.input {
        OpenAiEmbeddingInput::One(input) => vec![input],
        OpenAiEmbeddingInput::Many(inputs) => inputs,
    };
    let input = EmbeddingInput::new(inputs, wire.dimensions)?;
    let request = ServiceRequest::new(wire.model, input)?
        .with_metadata(RequestMetadata::default().with_tenant(wire.user));
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let (model, result) = engine.embed(request, cancel).await?.into_parts();
    Ok(Json(openai_embedding_response(
        model.as_str().to_owned(),
        result,
        encoding_format,
    )))
}

fn openai_embedding_response(
    model: String,
    result: EmbeddingResponse,
    encoding_format: &str,
) -> OpenAiEmbeddingResponse {
    let usage = OpenAiEmbeddingUsage {
        prompt_tokens: result.prompt_tokens,
        total_tokens: result.prompt_tokens,
    };
    OpenAiEmbeddingResponse {
        object: "list",
        data: result
            .embeddings
            .into_iter()
            .enumerate()
            .map(|(index, embedding)| OpenAiEmbeddingItem {
                object: "embedding",
                index,
                embedding: if encoding_format == "float" {
                    OpenAiEmbeddingValue::Float(embedding)
                } else {
                    let mut bytes =
                        Vec::with_capacity(embedding.len() * std::mem::size_of::<f32>());
                    for value in embedding {
                        bytes.extend_from_slice(&value.to_le_bytes());
                    }
                    OpenAiEmbeddingValue::Base64(BASE64_STANDARD.encode(bytes))
                },
            })
            .collect(),
        model,
        usage,
    }
}

pub(super) async fn rerank(
    State(engine): State<ServeEngine>,
    request: Result<Json<OpenAiRerankRequest>, JsonRejection>,
) -> Result<Json<OpenAiRerankResponse>, ServeError> {
    let wire = parse_json(request)?;
    let documents = match wire.documents {
        OpenAiRerankDocuments::One(document) => vec![document],
        OpenAiRerankDocuments::Many(documents) => documents,
    };
    let documents: Arc<[String]> = documents.into();
    let id = RequestId::new();
    let input = RerankInput::new(
        wire.query,
        Arc::clone(&documents),
        NonZeroUsize::new(wire.top_n),
    )?;
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let (model, response) = engine.rerank(request, cancel).await?.into_parts();
    Ok(Json(openai_rerank_response(
        id,
        model.as_str().to_owned(),
        documents,
        response,
    )?))
}

fn openai_rerank_response(
    id: RequestId,
    model: String,
    documents: Arc<[String]>,
    response: RerankResponse,
) -> Result<OpenAiRerankResponse, ServeError> {
    let results = response
        .results
        .into_iter()
        .map(|result| {
            let document = documents.get(result.index).ok_or_else(|| {
                ServeError::Internal("validated rerank result lost its source document".into())
            })?;
            Ok(OpenAiRerankResult {
                index: result.index,
                document: OpenAiRerankDocument {
                    text: document.to_owned(),
                },
                relevance_score: result.score,
            })
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    Ok(OpenAiRerankResponse {
        id,
        model,
        usage: OpenAiUsage {
            prompt_tokens: response.prompt_tokens,
            total_tokens: response.prompt_tokens,
        },
        results,
    })
}

pub(super) async fn classify(
    State(engine): State<ServeEngine>,
    request: Result<Json<OpenAiClassificationRequest>, JsonRejection>,
) -> Result<Json<OpenAiClassificationResponse>, ServeError> {
    let wire = parse_json(request)?;
    let inputs = match wire.input {
        OpenAiClassificationInput::One(input) => vec![input],
        OpenAiClassificationInput::Many(inputs) => inputs,
    };
    let id = RequestId::new();
    let input = ClassificationInput::new(inputs, wire.use_activation)?;
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let (model, response) = engine.classify(request, cancel).await?.into_parts();
    Ok(Json(openai_classification_response(
        id,
        model.as_str().to_owned(),
        unix_timestamp(),
        response,
    )?))
}

fn openai_classification_response(
    id: RequestId,
    model: String,
    created: u64,
    response: ClassificationResponse,
) -> Result<OpenAiClassificationResponse, ServeError> {
    let data = response
        .results
        .into_iter()
        .map(|result| {
            let mut best = None;
            for label in &result.labels {
                if best
                    .is_none_or(|current: &crate::request::LabelScore| label.score > current.score)
                {
                    best = Some(label);
                }
            }
            let label = best.ok_or_else(|| {
                ServeError::Internal("validated classification result has no labels".into())
            })?;
            Ok(OpenAiClassificationResult {
                index: result.index,
                label: Some(label.label.clone()),
                num_classes: result.labels.len(),
                probs: result.labels.into_iter().map(|label| label.score).collect(),
            })
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    Ok(OpenAiClassificationResponse {
        id,
        object: "list",
        created,
        model,
        data,
        usage: OpenAiUsage {
            prompt_tokens: response.prompt_tokens,
            total_tokens: response.prompt_tokens,
        },
    })
}

pub(super) async fn generate_video(
    State(engine): State<ServeEngine>,
    request: Result<Json<OpenAiVideoGenerationRequest>, JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = parse_json(request)?;
    if wire.size.as_deref().is_some_and(|size| size != "1344x768")
        || wire
            .seconds
            .as_deref()
            .is_some_and(|seconds| seconds != "5")
        || wire.fps.is_some_and(|fps| !fps.is_finite() || fps != 24.0)
        || wire.num_frames.is_some_and(|frames| frames != 124)
        || wire.num_inference_steps.is_some_and(|steps| steps != 50)
    {
        return Err(ServeError::Unsupported(
            "the H3 synchronous profile fixes size=1344x768, seconds=5, fps=24, num_frames=124, and num_inference_steps=50".into(),
        ));
    }
    let id = RequestId::new();
    let input = VideoGenerationInput::new(wire.prompt, wire.seed)?;
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let started = std::time::Instant::now();
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let (model, result) = engine.generate_video(request, cancel).await?.into_parts();
    let elapsed_seconds = format!("{:.3}", started.elapsed().as_secs_f64());
    let model = HeaderValue::try_from(model.as_str()).map_err(|error| {
        ServeError::Internal(format!("model alias is not a valid HTTP header: {error}"))
    })?;
    let request_id = HeaderValue::try_from(id.to_string()).map_err(|error| {
        ServeError::Internal(format!("request ID is not a valid HTTP header: {error}"))
    })?;
    let elapsed = HeaderValue::try_from(elapsed_seconds).map_err(|error| {
        ServeError::Internal(format!(
            "inference duration is not a valid HTTP header: {error}"
        ))
    })?;
    let mut response = Response::new(Body::from(result.mp4));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
    response.headers_mut().insert("x-request-id", request_id);
    response.headers_mut().insert("x-model", model);
    response.headers_mut().insert("x-inference-time-s", elapsed);
    Ok(response)
}

pub(super) async fn encode_media(
    State(engine): State<ServeEngine>,
    request: Result<Json<OpenAiEncodeRequest>, JsonRejection>,
) -> Result<Json<ServiceResponse<EncodeResponse>>, ServeError> {
    let wire = parse_json(request)?;
    let items = wire
        .items
        .into_iter()
        .map(|item| match item {
            OpenAiEncodeItem::Image { data, mime_type } => Ok(EncodeItem::Image {
                input: MediaInput {
                    bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                        ServeError::InvalidRequest(format!(
                            "image data is not valid base64: {error}"
                        ))
                    })?,
                    mime_type,
                },
            }),
            OpenAiEncodeItem::Audio { data, mime_type } => Ok(EncodeItem::Audio {
                input: MediaInput {
                    bytes: BASE64_STANDARD.decode(data).map_err(|error| {
                        ServeError::InvalidRequest(format!(
                            "audio data is not valid base64: {error}"
                        ))
                    })?,
                    mime_type,
                },
            }),
            OpenAiEncodeItem::Video { frames } => Ok(EncodeItem::Video {
                frames: frames
                    .into_iter()
                    .map(|frame| {
                        Ok(VideoFrame {
                            timestamp: Duration::from_millis(frame.timestamp_ms),
                            image: MediaInput {
                                bytes: BASE64_STANDARD.decode(frame.data).map_err(|error| {
                                    ServeError::InvalidRequest(format!(
                                        "video frame data is not valid base64: {error}"
                                    ))
                                })?,
                                mime_type: frame.mime_type,
                            },
                        })
                    })
                    .collect::<Result<Vec<_>, ServeError>>()?,
            }),
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let input = EncodeInput::new(items)?;
    let request = ServiceRequest::new(wire.model, input)?;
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

    let events = async_stream::stream! {
        let _cancel_on_drop = cancel.drop_guard();
        while let Some(event) = event_receiver.recv().await {
            yield event;
        }
    };
    Box::pin(events)
}

pub(crate) fn default_max_tokens() -> usize {
    128
}

const fn default_classification_activation() -> bool {
    true
}

fn unix_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

#[cfg(test)]
mod wire_conformance_fixtures {
    use super::*;
    use serde_json::Value;

    const EMBEDDING_REQUEST: &str = include_str!("../../../fixtures/http/embeddings.request.json");
    const EMBEDDING_RESPONSE: &str =
        include_str!("../../../fixtures/http/embeddings.response.json");
    const RERANK_REQUEST: &str = include_str!("../../../fixtures/http/rerank.request.json");
    const RERANK_RESPONSE: &str = include_str!("../../../fixtures/http/rerank.response.json");
    const CLASSIFY_REQUEST: &str = include_str!("../../../fixtures/http/classify.request.json");
    const CLASSIFY_RESPONSE: &str = include_str!("../../../fixtures/http/classify.response.json");

    #[tokio::test]
    async fn api_errors_serialize_openai_type_field() {
        let response = ServeError::Unsupported("unsupported input".into()).into_response();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "unsupported_operation");
        assert!(body["error"].get("kind").is_none());
    }

    #[test]
    fn pinned_embedding_request_maps_batch_dimensions_and_tenant() {
        let fixture: Value = serde_json::from_str(EMBEDDING_REQUEST).unwrap();
        let request: OpenAiEmbeddingRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let inputs = match request.input {
            OpenAiEmbeddingInput::One(input) => vec![input],
            OpenAiEmbeddingInput::Many(inputs) => inputs,
        };
        let input = EmbeddingInput::new(inputs, request.dimensions).unwrap();

        assert_eq!(request.model, fixture["expected"]["model"]);
        assert_eq!(input.inputs(), ["first", "second"]);
        assert_eq!(input.dimensions(), Some(2));
        assert_eq!(request.encoding_format.as_deref(), Some("base64"));
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
    }

    #[test]
    fn pinned_embedding_response_matches_base64_float_encoding() {
        let fixture: Value = serde_json::from_str(EMBEDDING_RESPONSE).unwrap();
        let response = openai_embedding_response(
            "fixture-embedder".into(),
            EmbeddingResponse {
                embeddings: vec![vec![1.0, 0.5], vec![-1.0, 2.0]],
                prompt_tokens: 5,
            },
            "base64",
        );

        assert_eq!(serde_json::to_value(response).unwrap(), fixture["response"]);
    }

    #[test]
    fn pinned_rerank_request_maps_documents_top_n_and_tenant() {
        let fixture: Value = serde_json::from_str(RERANK_REQUEST).unwrap();
        let request: OpenAiRerankRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let documents = match request.documents {
            OpenAiRerankDocuments::One(document) => vec![document],
            OpenAiRerankDocuments::Many(documents) => documents,
        };
        let input = RerankInput::new(
            request.query,
            Arc::<[String]>::from(documents),
            NonZeroUsize::new(request.top_n),
        )
        .unwrap();

        assert_eq!(request.model, fixture["expected"]["model"]);
        assert_eq!(input.query(), "which answer?");
        assert_eq!(input.documents(), ["first answer", "best answer"]);
        assert_eq!(input.top_n().unwrap().get(), 1);
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
    }

    #[test]
    fn pinned_rerank_response_preserves_source_document_and_score() {
        let fixture: Value = serde_json::from_str(RERANK_RESPONSE).unwrap();
        let documents: Arc<[String]> = ["first answer".into(), "best answer".into()].into();
        let response = openai_rerank_response(
            RequestId::parse("request-rerank").unwrap(),
            "fixture-reranker".into(),
            documents,
            RerankResponse {
                prompt_tokens: 9,
                results: vec![crate::request::RerankResult {
                    index: 1,
                    score: 0.91,
                }],
            },
        )
        .unwrap();

        assert_eq!(serde_json::to_value(response).unwrap(), fixture["response"]);
    }

    #[test]
    fn pinned_classify_request_maps_inputs_activation_and_tenant() {
        let fixture: Value = serde_json::from_str(CLASSIFY_REQUEST).unwrap();
        let request: OpenAiClassificationRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        let inputs = match request.input {
            OpenAiClassificationInput::One(input) => vec![input],
            OpenAiClassificationInput::Many(inputs) => inputs,
        };
        let input = ClassificationInput::new(inputs, request.use_activation).unwrap();

        assert_eq!(request.model, fixture["expected"]["model"]);
        assert_eq!(input.inputs(), ["first input", "second input"]);
        assert!(!input.use_activation());
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
    }

    #[test]
    fn pinned_classify_response_preserves_label_order_raw_scores_and_best_label() {
        let fixture: Value = serde_json::from_str(CLASSIFY_RESPONSE).unwrap();
        let response = openai_classification_response(
            RequestId::parse("request-classify").unwrap(),
            "fixture-classifier".into(),
            1,
            ClassificationResponse {
                prompt_tokens: 6,
                results: vec![
                    crate::request::ClassificationResult {
                        index: 0,
                        labels: vec![
                            crate::request::LabelScore {
                                label: "positive".into(),
                                score: 0.8,
                            },
                            crate::request::LabelScore {
                                label: "negative".into(),
                                score: 0.2,
                            },
                        ],
                    },
                    crate::request::ClassificationResult {
                        index: 1,
                        labels: vec![
                            crate::request::LabelScore {
                                label: "positive".into(),
                                score: 0.1,
                            },
                            crate::request::LabelScore {
                                label: "negative".into(),
                                score: 0.9,
                            },
                        ],
                    },
                ],
            },
        )
        .unwrap();

        assert_eq!(serde_json::to_value(response).unwrap(), fixture["response"]);
    }

    #[test]
    fn task_request_fixtures_reject_unknown_fields() {
        let mut embedding: Value = serde_json::from_str(EMBEDDING_REQUEST).unwrap();
        embedding["request"]["future_field"] = serde_json::json!(true);
        assert!(
            serde_json::from_value::<OpenAiEmbeddingRequest>(embedding["request"].clone()).is_err()
        );

        let mut rerank: Value = serde_json::from_str(RERANK_REQUEST).unwrap();
        rerank["request"]["future_field"] = serde_json::json!(true);
        assert!(serde_json::from_value::<OpenAiRerankRequest>(rerank["request"].clone()).is_err());

        let mut classify: Value = serde_json::from_str(CLASSIFY_REQUEST).unwrap();
        classify["request"]["future_field"] = serde_json::json!(true);
        assert!(
            serde_json::from_value::<OpenAiClassificationRequest>(classify["request"].clone())
                .is_err()
        );
    }
}
