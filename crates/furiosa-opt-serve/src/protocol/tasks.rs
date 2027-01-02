//! OpenAI task DTOs and handlers, including scoring and media extensions.

use crate::codec::H3_VIDEO_PROFILE;
use crate::http::HttpError;
use crate::http::parse_json;
use crate::{
    EngineError, RequestId,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        RequestMetadata, RerankInput, RerankResponse, ServiceRequest, SigmaShifts,
        VideoGenerationInput, VideoLatents,
    },
};
use axum::{
    Json,
    body::Body,
    extract::{State, rejection::JsonRejection},
    http::{HeaderValue, header},
    response::Response,
};
use serde::{Deserialize, Serialize};
use std::{
    io::{self, Write},
    num::NonZeroUsize,
    sync::Arc,
};
use tokio_util::sync::CancellationToken;

#[derive(Serialize)]
pub(crate) struct ModelListResponse {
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
#[serde(untagged)]
enum OpenAiEmbeddingInput {
    One(String),
    Many(Vec<String>),
    TokenIds(Vec<u32>),
    TokenBatch(Vec<Vec<u32>>),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenAiEmbeddingRequest {
    model: String,
    #[serde(default)]
    adapter: Option<String>,
    input: OpenAiEmbeddingInput,
    #[serde(default)]
    dimensions: Option<usize>,
    #[serde(default)]
    encoding_format: Option<String>,
    #[serde(default)]
    pooling: Option<crate::profiles::EmbeddingPooling>,
    #[serde(default)]
    normalize: Option<bool>,
    #[serde(default)]
    return_token_embeddings: bool,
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
pub(crate) struct OpenAiRerankRequest {
    model: String,
    query: String,
    documents: OpenAiRerankDocuments,
    #[serde(default)]
    top_n: Option<NonZeroUsize>,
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
pub(crate) struct OpenAiClassificationRequest {
    model: String,
    input: OpenAiClassificationInput,
    #[serde(default = "default_classification_activation")]
    use_activation: bool,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenAiVideoGenerationRequest {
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
    sigma_shift_scales: Option<[f32; 2]>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    user: Option<String>,
}

#[derive(Serialize)]
struct OpenAiUsage {
    prompt_tokens: usize,
    total_tokens: usize,
}

#[derive(Serialize)]
struct OpenAiEmbeddingResponse {
    object: &'static str,
    model: String,
    data: Vec<OpenAiEmbeddingDatum>,
    usage: OpenAiUsage,
    token_embeddings: Option<Vec<Vec<Vec<f32>>>>,
}

#[derive(Serialize)]
struct OpenAiEmbeddingDatum {
    object: &'static str,
    index: usize,
    embedding: OpenAiEmbeddingValues,
}

#[derive(Serialize)]
#[serde(untagged)]
enum OpenAiEmbeddingValues {
    Float(Vec<f32>),
    Base64(String),
}

struct CancelableJsonWriter {
    bytes: Vec<u8>,
    cancel: CancellationToken,
    deadline: Option<std::time::Instant>,
    bytes_since_check: usize,
}

impl CancelableJsonWriter {
    fn new(cancel: CancellationToken, deadline: Option<std::time::Instant>) -> Self {
        Self {
            bytes: Vec::new(),
            cancel,
            deadline,
            bytes_since_check: 0,
        }
    }

    fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    fn check(&self) -> Result<(), HttpError> {
        crate::lifecycle::check_lifecycle(&self.cancel, self.deadline).map_err(HttpError::from)
    }
}

impl Write for CancelableJsonWriter {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        const CHECK_INTERVAL: usize = 64 * 1024;
        if self.bytes_since_check == CHECK_INTERVAL {
            crate::lifecycle::check_lifecycle(&self.cancel, self.deadline)
                .map_err(io::Error::other)?;
            self.bytes_since_check = 0;
        }
        let count = bytes.len().min(CHECK_INTERVAL - self.bytes_since_check);
        self.bytes.try_reserve(count).map_err(io::Error::other)?;
        self.bytes.extend_from_slice(&bytes[..count]);
        self.bytes_since_check += count;
        Ok(count)
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[derive(Serialize)]
pub(crate) struct OpenAiRerankResponse {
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
pub(crate) struct OpenAiClassificationResponse {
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

pub(crate) async fn models(
    State(state): State<Arc<crate::http::HttpState>>,
) -> Json<ModelListResponse> {
    Json(ModelListResponse {
        object: "list",
        data: state
            .engine
            .model_aliases()
            .map(|id| ModelListEntry {
                id: id.to_owned(),
                object: "model",
                owned_by: "furiosa",
            })
            .collect(),
    })
}

pub(crate) async fn embeddings(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<OpenAiEmbeddingRequest>, JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = parse_json(request)?;
    let encoding_format = wire.encoding_format.as_deref().unwrap_or("float");
    if !matches!(encoding_format, "float" | "base64") {
        return Err(HttpError::unsupported_operation(format!(
            "unsupported encoding_format {encoding_format:?}; expected \"float\" or \"base64\""
        )));
    }
    let model_alias = wire.model;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let token_ids = match wire.input {
        OpenAiEmbeddingInput::One(text) => {
            state
                .text_processors
                .prepare_embedding_batch(&model_alias, vec![text], &cancel)
                .await?
        }
        OpenAiEmbeddingInput::Many(texts) => {
            state
                .text_processors
                .prepare_embedding_batch(&model_alias, texts, &cancel)
                .await?
        }
        OpenAiEmbeddingInput::TokenIds(tokens) => vec![tokens],
        OpenAiEmbeddingInput::TokenBatch(tokens) => tokens,
    };
    let input = EmbeddingInput::new(token_ids, wire.dimensions)?
        .with_pooling(wire.pooling.unwrap_or_default())
        .with_normalization(wire.normalize.unwrap_or(true))
        .with_token_embeddings(wire.return_token_embeddings);
    let request = ServiceRequest::new(model_alias, input)?.with_metadata(
        RequestMetadata::default()
            .with_tenant(wire.user)
            .with_adapter(wire.adapter),
    );
    let response = state.engine.embed(request, cancel.clone()).await?;
    let (model, output) = response.into_parts();
    let encoding_format = encoding_format.to_owned();
    let deadline = None;
    let serialization_cancel = cancel.clone();
    let serialization = tokio::task::spawn_blocking(move || {
        serialize_embedding_response(
            model.as_str().to_owned(),
            output,
            encoding_format == "base64",
            serialization_cancel,
            deadline,
        )
    });
    let bytes = crate::lifecycle::wait_with_lifecycle(serialization, &cancel, deadline)
        .await?
        .map_err(|error| {
            HttpError::server_error(format!("embedding JSON serialization task: {error}"))
        })??;
    let mut response = Response::new(Body::from(bytes));
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/json"),
    );
    Ok(response)
}

fn serialize_embedding_response(
    model: String,
    output: EmbeddingResponse,
    base64_format: bool,
    cancel: CancellationToken,
    deadline: Option<std::time::Instant>,
) -> Result<Vec<u8>, HttpError> {
    let data = output
        .embeddings
        .into_iter()
        .enumerate()
        .map(|(index, embedding)| {
            crate::lifecycle::check_lifecycle(&cancel, deadline)?;
            let embedding = if base64_format {
                let bytes = embedding
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                OpenAiEmbeddingValues::Base64(base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    bytes,
                ))
            } else {
                OpenAiEmbeddingValues::Float(embedding)
            };
            Ok(OpenAiEmbeddingDatum {
                object: "embedding",
                index,
                embedding,
            })
        })
        .collect::<Result<Vec<_>, HttpError>>()?;
    let response = OpenAiEmbeddingResponse {
        object: "list",
        model,
        data,
        usage: OpenAiUsage {
            prompt_tokens: output.prompt_tokens,
            total_tokens: output.prompt_tokens,
        },
        token_embeddings: output.token_embeddings,
    };
    let mut writer = CancelableJsonWriter::new(cancel, deadline);
    serde_json::to_writer(&mut writer, &response).map_err(|error| {
        HttpError::server_error(format!("serialize embedding response: {error}"))
    })?;
    writer.check()?;
    Ok(writer.into_bytes())
}

pub(crate) async fn rerank(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<OpenAiRerankRequest>, JsonRejection>,
) -> Result<Json<OpenAiRerankResponse>, HttpError> {
    let wire = parse_json(request)?;
    let documents = match wire.documents {
        OpenAiRerankDocuments::One(document) => vec![document],
        OpenAiRerankDocuments::Many(documents) => documents,
    };
    let documents: Arc<[String]> = documents.into();
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let pair_tokens = state
        .text_processors
        .prepare_rerank_batch(&wire.model, wire.query, Arc::clone(&documents), &cancel)
        .await?;
    let id = RequestId::new();
    let input = RerankInput::new(pair_tokens, wire.top_n)?;
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let (model, response) = state.engine.rerank(request, cancel).await?.into_parts();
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
) -> Result<OpenAiRerankResponse, EngineError> {
    let results = response
        .results
        .into_iter()
        .map(|result| {
            let document = documents.get(result.index).ok_or_else(|| {
                EngineError::Internal("validated rerank result lost its source document".into())
            })?;
            Ok(OpenAiRerankResult {
                index: result.index,
                document: OpenAiRerankDocument {
                    text: document.to_owned(),
                },
                relevance_score: result.score,
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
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

pub(crate) async fn classify(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<OpenAiClassificationRequest>, JsonRejection>,
) -> Result<Json<OpenAiClassificationResponse>, HttpError> {
    let wire = parse_json(request)?;
    let inputs = match wire.input {
        OpenAiClassificationInput::One(input) => vec![input],
        OpenAiClassificationInput::Many(inputs) => inputs,
    };
    let id = RequestId::new();
    let model_alias = wire.model;
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let token_ids = state
        .text_processors
        .prepare_classification_batch(&model_alias, inputs, &cancel)
        .await?;
    let input = ClassificationInput::new(token_ids, wire.use_activation)?;
    let request = ServiceRequest::new(model_alias, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let (model, response) = state.engine.classify(request, cancel).await?.into_parts();
    Ok(Json(openai_classification_response(
        id,
        model.as_str().to_owned(),
        super::generation::unix_seconds(),
        response,
    )?))
}

fn openai_classification_response(
    id: RequestId,
    model: String,
    created: u64,
    response: ClassificationResponse,
) -> Result<OpenAiClassificationResponse, EngineError> {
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
                EngineError::Internal("validated classification result has no labels".into())
            })?;
            Ok(OpenAiClassificationResult {
                index: result.index,
                label: Some(label.label.clone()),
                num_classes: result.labels.len(),
                probs: result.labels.into_iter().map(|label| label.score).collect(),
            })
        })
        .collect::<Result<Vec<_>, EngineError>>()?;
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

pub(crate) async fn videos_sync(
    State(state): State<Arc<crate::http::HttpState>>,
    request: Result<Json<OpenAiVideoGenerationRequest>, JsonRejection>,
) -> Result<Response, HttpError> {
    let wire = parse_json(request)?;
    let expected_size = format!("{}x{}", H3_VIDEO_PROFILE.width, H3_VIDEO_PROFILE.height);
    let expected_seconds = H3_VIDEO_PROFILE.seconds.to_string();
    if wire
        .size
        .as_deref()
        .is_some_and(|size| size != expected_size.as_str())
        || wire
            .seconds
            .as_deref()
            .is_some_and(|seconds| seconds != expected_seconds.as_str())
        || wire
            .fps
            .is_some_and(|fps| !fps.is_finite() || fps != H3_VIDEO_PROFILE.fps as f32)
        || wire
            .num_frames
            .is_some_and(|frames| frames != H3_VIDEO_PROFILE.frames)
    {
        return Err(HttpError::unsupported_operation(format!(
            "the H3 synchronous profile fixes size={expected_size}, seconds={}, fps={}, num_frames={}",
            H3_VIDEO_PROFILE.seconds, H3_VIDEO_PROFILE.fps, H3_VIDEO_PROFILE.frames
        )));
    }
    let id = RequestId::new();
    let shifts = wire
        .sigma_shift_scales
        .map(|[video, audio]| SigmaShifts { video, audio });
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let prompt_tokens = state
        .text_processors
        .prepare_video_prompt(&wire.model, wire.prompt, &cancel)
        .await?;
    let input = VideoGenerationInput::new(prompt_tokens, wire.seed)?
        .with_schedule(wire.num_inference_steps, shifts)?;
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_id(id.clone())
            .with_tenant(wire.user),
    );
    let started = std::time::Instant::now();
    let encode_cancel = cancel.clone();
    let (model, latents) = state
        .engine
        .generate_video(request, cancel.clone())
        .await?
        .into_parts();
    let mp4 = crate::lifecycle::spawn_blocking(&cancel, None, "H3 MP4 codec task", move || {
        crate::codec::encode_h3_video(latents.video, latents.audio, &encode_cancel, None)
    })
    .await?;
    let elapsed_seconds = format!("{:.3}", started.elapsed().as_secs_f64());
    let model = HeaderValue::try_from(model.as_str()).map_err(|error| {
        HttpError::server_error(format!("model alias is not a valid HTTP header: {error}"))
    })?;
    let request_id = HeaderValue::try_from(id.to_string()).map_err(|error| {
        HttpError::server_error(format!("request ID is not a valid HTTP header: {error}"))
    })?;
    let elapsed = HeaderValue::try_from(elapsed_seconds).map_err(|error| {
        HttpError::server_error(format!(
            "inference duration is not a valid HTTP header: {error}"
        ))
    })?;
    let mut response = Response::new(Body::from(mp4));
    response
        .headers_mut()
        .insert(header::CONTENT_TYPE, HeaderValue::from_static("video/mp4"));
    response.headers_mut().insert("x-request-id", request_id);
    response.headers_mut().insert("x-model", model);
    response.headers_mut().insert("x-inference-time-s", elapsed);
    Ok(response)
}

const fn default_classification_activation() -> bool {
    true
}

#[cfg(test)]
mod wire_conformance_fixtures {
    use super::*;
    use axum::http::StatusCode;
    use axum::response::IntoResponse;
    use serde_json::Value;

    struct PanicGenerationExecutor;

    #[async_trait::async_trait]
    impl crate::ports::Executor for PanicGenerationExecutor {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::GenerationExecutor for PanicGenerationExecutor {
        fn context_window(&self) -> usize {
            1
        }

        async fn generate(
            &self,
            _input: crate::request::GenerateInput,
            _context: crate::request::RequestContext,
            _cancel: CancellationToken,
        ) -> Result<crate::engine::GenerationStream, EngineError> {
            panic!("invalid video profiles must be rejected before executor dispatch")
        }
    }

    #[derive(Default)]
    struct ProbeVideoExecutor {
        captured: std::sync::Mutex<
            Option<(
                Vec<u32>,
                Option<u64>,
                usize,
                Option<SigmaShifts>,
                Option<String>,
            )>,
        >,
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for ProbeVideoExecutor {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::VideoGenerationExecutor for ProbeVideoExecutor {
        async fn generate_video(
            &self,
            input: VideoGenerationInput,
            context: crate::request::RequestContext,
            _cancel: CancellationToken,
        ) -> Result<VideoLatents, EngineError> {
            *self.captured.lock().unwrap() = Some((
                input.prompt_tokens().to_vec(),
                input.seed(),
                input.steps(),
                input.shifts(),
                context.tenant().map(str::to_owned),
            ));
            Ok(VideoLatents {
                video: vec![0.0],
                audio: vec![0.0],
            })
        }
    }

    #[derive(Default)]
    struct TaskCapture {
        embedding: Option<(EmbeddingInput, crate::RequestContext)>,
        rerank: Option<(RerankInput, crate::RequestContext)>,
        classification: Option<(ClassificationInput, crate::RequestContext)>,
    }

    struct ProbeTaskExecutor {
        capture: std::sync::Mutex<TaskCapture>,
        labels: Vec<String>,
    }

    impl ProbeTaskExecutor {
        fn new() -> Self {
            Self {
                capture: std::sync::Mutex::new(TaskCapture::default()),
                labels: vec!["positive".into(), "negative".into()],
            }
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::Executor for ProbeTaskExecutor {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::EmbeddingExecutor for ProbeTaskExecutor {
        async fn embed(
            &self,
            input: EmbeddingInput,
            context: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<EmbeddingResponse, EngineError> {
            let count = input.count();
            let return_token_embeddings = input.return_token_embeddings();
            self.capture.lock().unwrap().embedding = Some((input, context));
            Ok(EmbeddingResponse {
                embeddings: (0..count)
                    .map(|index| {
                        if index == 0 {
                            vec![0.25, 0.75]
                        } else {
                            vec![0.9, 0.1]
                        }
                    })
                    .collect(),
                prompt_tokens: 5,
                token_embeddings: return_token_embeddings.then(|| {
                    (0..count)
                        .map(|index| {
                            vec![if index == 0 {
                                vec![0.25, 0.75]
                            } else {
                                vec![0.9, 0.1]
                            }]
                        })
                        .collect()
                }),
            })
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::RerankExecutor for ProbeTaskExecutor {
        async fn rerank(
            &self,
            input: RerankInput,
            context: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<RerankResponse, EngineError> {
            let index = input.pair_tokens().len() - 1;
            self.capture.lock().unwrap().rerank = Some((input, context));
            Ok(RerankResponse {
                prompt_tokens: 4,
                results: vec![crate::request::RerankResult { index, score: 0.91 }],
            })
        }
    }

    #[async_trait::async_trait]
    impl crate::ports::ClassificationExecutor for ProbeTaskExecutor {
        fn labels(&self) -> &[String] {
            &self.labels
        }

        async fn classify(
            &self,
            input: ClassificationInput,
            context: crate::RequestContext,
            _: CancellationToken,
        ) -> Result<ClassificationResponse, EngineError> {
            let input_count = input.token_ids().len();
            self.capture.lock().unwrap().classification = Some((input, context));
            Ok(ClassificationResponse {
                prompt_tokens: 3,
                results: (0..input_count)
                    .map(|index| crate::request::ClassificationResult {
                        index,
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
                    })
                    .collect(),
            })
        }
    }

    const EMBEDDING_REQUEST: &str = include_str!("../../fixtures/http/embeddings.request.json");
    const RERANK_REQUEST: &str = include_str!("../../fixtures/http/rerank.request.json");
    const RERANK_RESPONSE: &str = include_str!("../../fixtures/http/rerank.response.json");
    const CLASSIFY_REQUEST: &str = include_str!("../../fixtures/http/classify.request.json");
    const CLASSIFY_RESPONSE: &str = include_str!("../../fixtures/http/classify.response.json");

    #[tokio::test]
    async fn api_errors_serialize_openai_type_field() {
        let response =
            HttpError::from(EngineError::Unsupported("unsupported input".into())).into_response();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .unwrap();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["type"], "unsupported_operation");
        assert!(body["error"].get("kind").is_none());
    }

    #[tokio::test]
    async fn videos_sync_rejects_non_profile_dimensions_before_executor_dispatch() {
        let engine = Arc::new(crate::engine::test_support::engine(
            crate::EngineConfig::default(),
            Arc::new(PanicGenerationExecutor),
        ));
        let request: OpenAiVideoGenerationRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "prompt": "make a short clip",
            "size": "1920x1080"
        }))
        .unwrap();
        let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
        let result = videos_sync(State(state), Ok(Json(request))).await;
        assert!(matches!(
            result,
            Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
                && error.to_string().contains("size=1344x768")
        ));
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn videos_sync_rejects_each_unsupported_fixed_profile_field() {
        for field in [
            serde_json::json!({"seconds": "4"}),
            serde_json::json!({"fps": 30}),
            serde_json::json!({"num_frames": 120}),
        ] {
            let engine = Arc::new(crate::engine::test_support::video_engine(
                crate::EngineConfig::default(),
                Arc::new(ProbeVideoExecutor::default()),
            ));
            let mut request = serde_json::json!({
                "model": "transport-fixture",
                "prompt": "make a short clip",
                "size": "1344x768"
            });
            for (key, value) in field.as_object().unwrap() {
                request[key] = value.clone();
            }
            let request: OpenAiVideoGenerationRequest = serde_json::from_value(request).unwrap();
            let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
            let result = videos_sync(State(state), Ok(Json(request))).await;
            assert!(matches!(
                result,
                Err(error) if error.status() == axum::http::StatusCode::UNPROCESSABLE_ENTITY
            ));
            engine.shutdown().await.unwrap();
        }
    }

    #[tokio::test]
    async fn videos_sync_rejects_excessive_steps_before_executor_dispatch() {
        let executor = Arc::new(ProbeVideoExecutor::default());
        let engine = Arc::new(crate::engine::test_support::video_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let request: OpenAiVideoGenerationRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "prompt": "make a short clip",
            "num_inference_steps": usize::MAX
        }))
        .unwrap();

        let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
        let result = videos_sync(State(state), Ok(Json(request))).await;
        assert!(matches!(
            result,
            Err(error) if error.status() == axum::http::StatusCode::BAD_REQUEST
        ));
        assert!(executor.captured.lock().unwrap().is_none());
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn videos_sync_forwards_supported_controls_to_the_engine_before_codec_validation() {
        let executor = Arc::new(ProbeVideoExecutor::default());
        let engine = Arc::new(crate::engine::test_support::video_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let request: OpenAiVideoGenerationRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "prompt": "make a short clip",
            "size": "1344x768",
            "seconds": "5",
            "fps": 24,
            "num_frames": 124,
            "num_inference_steps": 17,
            "sigma_shift_scales": [2.5, 3.5],
            "seed": 991,
            "user": "tenant-video"
        }))
        .unwrap();

        let state = crate::http::HttpState::with_test_text(engine.clone(), "transport-fixture");
        let result = videos_sync(State(state), Ok(Json(request))).await;
        assert!(matches!(
            result,
            Err(error) if error.status() == axum::http::StatusCode::INTERNAL_SERVER_ERROR
                && error.to_string().contains("unexpected video/audio profile")
        ));
        let captured = executor.captured.lock().unwrap().clone().unwrap();
        assert_eq!(captured.0, [0, 0, 0, 0]);
        assert_eq!(captured.1, Some(991));
        assert_eq!(captured.2, 17);
        assert_eq!(
            captured.3,
            Some(SigmaShifts {
                video: 2.5,
                audio: 3.5
            })
        );
        assert_eq!(captured.4.as_deref(), Some("tenant-video"));
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn embeddings_handler_forwards_typed_input_and_serializes_executor_output() {
        let executor = Arc::new(ProbeTaskExecutor::new());
        let engine = crate::engine::test_support::embedding_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        );
        let engine = Arc::new(engine);
        let request: OpenAiEmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "input": ["first", "second"],
            "dimensions": 2,
            "encoding_format": "float",
            "pooling": "mean",
            "normalize": false,
            "return_token_embeddings": true,
            "user": "tenant-a",
            "adapter": "adapter-a"
        }))
        .unwrap();

        let state =
            crate::http::HttpState::with_test_text(Arc::clone(&engine), "transport-fixture");
        let response = embeddings(State(state), Ok(Json(request))).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert_eq!(body["data"][1]["embedding"], serde_json::json!([0.9, 0.1]));
        assert_eq!(body["usage"]["prompt_tokens"], 5);
        assert_eq!(
            body["token_embeddings"][0][0],
            serde_json::json!([0.25, 0.75])
        );

        let capture = executor.capture.lock().unwrap();
        let (input, context) = capture.embedding.as_ref().unwrap();
        assert_eq!(input.token_ids().len(), 2);
        assert!(input.token_ids().iter().all(|tokens| !tokens.is_empty()));
        assert_eq!(input.dimensions(), Some(2));
        assert_eq!(input.pooling(), crate::profiles::EmbeddingPooling::Mean);
        assert!(!input.normalize());
        assert!(input.return_token_embeddings());
        assert_eq!(context.tenant(), Some("tenant-a"));
        assert_eq!(context.adapter(), Some("adapter-a"));
        drop(capture);
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn embeddings_handler_forwards_token_batches_and_base64_encodes_f32_values() {
        let executor = Arc::new(ProbeTaskExecutor::new());
        let engine = crate::engine::test_support::embedding_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        );
        let engine = Arc::new(engine);
        let request: OpenAiEmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "input": [[11, 12], [13]],
            "dimensions": 2,
            "encoding_format": "base64",
            "user": "tenant-token-batch"
        }))
        .unwrap();

        let state =
            crate::http::HttpState::with_test_text(Arc::clone(&engine), "transport-fixture");
        let response = embeddings(State(state), Ok(Json(request))).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        let encoded = body["data"][0]["embedding"].as_str().unwrap();
        assert_eq!(
            base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded).unwrap(),
            [0.25f32.to_le_bytes(), 0.75f32.to_le_bytes()].concat()
        );
        let capture = executor.capture.lock().unwrap();
        let (input, context) = capture.embedding.as_ref().unwrap();
        assert_eq!(input.token_ids(), [vec![11, 12], vec![13]]);
        assert_eq!(input.dimensions(), Some(2));
        assert_eq!(context.tenant(), Some("tenant-token-batch"));
        drop(capture);
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn rerank_handler_forwards_query_documents_and_tenant() {
        let executor = Arc::new(ProbeTaskExecutor::new());
        let engine = crate::engine::test_support::rerank_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        );
        let engine = Arc::new(engine);
        let request: OpenAiRerankRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "query": "which answer?",
            "documents": ["first answer", "best answer"],
            "top_n": 1,
            "user": "tenant-a"
        }))
        .unwrap();

        let state =
            crate::http::HttpState::with_test_text(Arc::clone(&engine), "transport-fixture");
        let Json(response) = rerank(State(state), Ok(Json(request))).await.unwrap();
        assert_eq!(response.results[0].index, 1);
        assert_eq!(response.results[0].document.text, "best answer");
        assert_eq!(response.results[0].relevance_score, 0.91);

        let capture = executor.capture.lock().unwrap();
        let (input, context) = capture.rerank.as_ref().unwrap();
        assert_eq!(input.pair_tokens().len(), 2);
        assert!(input.pair_tokens().iter().all(|tokens| !tokens.is_empty()));
        assert_eq!(input.top_n().unwrap().get(), 1);
        assert_eq!(context.tenant(), Some("tenant-a"));
        drop(capture);
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn classify_handler_forwards_inputs_activation_and_tenant() {
        let executor = Arc::new(ProbeTaskExecutor::new());
        let engine = crate::engine::test_support::classify_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        );
        let engine = Arc::new(engine);
        let request: OpenAiClassificationRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "input": ["a", "b"],
            "use_activation": false,
            "user": "tenant-a"
        }))
        .unwrap();

        let state =
            crate::http::HttpState::with_test_text(Arc::clone(&engine), "transport-fixture");
        let Json(response) = classify(State(state), Ok(Json(request))).await.unwrap();
        assert_eq!(response.model, "transport-fixture");
        assert_eq!(response.data.len(), 2);
        assert_eq!(response.data[0].label.as_deref(), Some("positive"));
        assert_eq!(response.data[0].probs, [0.8, 0.2]);
        assert_eq!(response.data[0].num_classes, 2);

        let capture = executor.capture.lock().unwrap();
        let (input, context) = capture.classification.as_ref().unwrap();
        assert_eq!(input.token_ids().len(), 2);
        assert!(input.token_ids().iter().all(|tokens| !tokens.is_empty()));
        assert!(!input.use_activation());
        assert_eq!(context.tenant(), Some("tenant-a"));
        drop(capture);
        engine.shutdown().await.unwrap();
    }

    #[test]
    fn pinned_embedding_request_maps_batch_dimensions_and_tenant() {
        let fixture: Value = serde_json::from_str(EMBEDDING_REQUEST).unwrap();
        let request: OpenAiEmbeddingRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        assert_eq!(request.model, fixture["expected"]["model"]);
        assert!(
            matches!(&request.input, OpenAiEmbeddingInput::Many(inputs) if inputs == &["first", "second"])
        );
        assert_eq!(request.dimensions, Some(2));
        assert_eq!(request.encoding_format.as_deref(), Some("base64"));
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
    }

    #[tokio::test]
    async fn scalar_task_inputs_and_omitted_defaults_reach_handlers() {
        let executor = Arc::new(ProbeTaskExecutor::new());

        let embedding_engine = Arc::new(crate::engine::test_support::embedding_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let embedding: OpenAiEmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "input": "one embedding"
        }))
        .unwrap();
        assert_eq!(embedding.encoding_format, None);
        let state =
            crate::http::HttpState::with_test_text(embedding_engine.clone(), "transport-fixture");
        let response = embeddings(State(state), Ok(Json(embedding))).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let body: Value = serde_json::from_slice(
            &axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap(),
        )
        .unwrap();
        assert!(body["data"][0]["embedding"].is_array());
        let capture = executor.capture.lock().unwrap();
        let (input, _) = capture.embedding.as_ref().unwrap();
        assert_eq!(input.count(), 1);
        assert_eq!(input.pooling(), crate::profiles::EmbeddingPooling::Last);
        assert!(input.normalize());
        assert!(!input.return_token_embeddings());
        assert_eq!(input.token_ids().len(), 1);
        drop(capture);
        embedding_engine.shutdown().await.unwrap();

        let rerank_engine = Arc::new(crate::engine::test_support::rerank_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let rerank_request: OpenAiRerankRequest = serde_json::from_value(serde_json::json!({
            "model": "transport-fixture",
            "query": "query",
            "documents": "single document"
        }))
        .unwrap();
        assert_eq!(rerank_request.top_n, None);
        let state =
            crate::http::HttpState::with_test_text(rerank_engine.clone(), "transport-fixture");
        let Json(response) = rerank(State(state), Ok(Json(rerank_request)))
            .await
            .unwrap();
        assert_eq!(response.results.len(), 1);
        assert_eq!(response.results[0].index, 0);
        assert_eq!(response.results[0].document.text, "single document");
        let capture = executor.capture.lock().unwrap();
        let (input, _) = capture.rerank.as_ref().unwrap();
        assert_eq!(input.pair_tokens().len(), 1);
        drop(capture);
        rerank_engine.shutdown().await.unwrap();

        let classify_engine = Arc::new(crate::engine::test_support::classify_engine(
            crate::EngineConfig::default(),
            executor.clone(),
        ));
        let classify_request: OpenAiClassificationRequest =
            serde_json::from_value(serde_json::json!({
                "model": "transport-fixture",
                "input": "single classification"
            }))
            .unwrap();
        assert!(classify_request.use_activation);
        let state =
            crate::http::HttpState::with_test_text(classify_engine.clone(), "transport-fixture");
        let Json(response) = classify(State(state), Ok(Json(classify_request)))
            .await
            .unwrap();
        assert_eq!(response.data.len(), 1);
        let capture = executor.capture.lock().unwrap();
        let (input, _) = capture.classification.as_ref().unwrap();
        assert_eq!(input.token_ids().len(), 1);
        assert!(input.use_activation());
        drop(capture);
        classify_engine.shutdown().await.unwrap();
    }

    #[test]
    fn embedding_wire_preserves_token_ids_and_token_batch_boundaries() {
        let request: OpenAiEmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "fixture", "input": [1, 2, 3], "dimensions": 2,
        }))
        .unwrap();
        assert!(
            matches!(request.input, OpenAiEmbeddingInput::TokenIds(tokens) if tokens == [1, 2, 3])
        );
        let request: OpenAiEmbeddingRequest = serde_json::from_value(serde_json::json!({
            "model": "fixture", "input": [[1, 2], [3]], "dimensions": 2,
        }))
        .unwrap();
        assert!(
            matches!(request.input, OpenAiEmbeddingInput::TokenBatch(tokens) if tokens == [vec![1, 2], vec![3]])
        );
    }

    #[test]
    fn embedding_base64_response_encodes_little_endian_f32_values() {
        let bytes = serialize_embedding_response(
            "fixture".into(),
            EmbeddingResponse {
                embeddings: vec![vec![1.0, -2.5]],
                prompt_tokens: 7,
                token_embeddings: None,
            },
            true,
            CancellationToken::new(),
            None,
        )
        .unwrap();
        let response: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(response["object"], "list");
        assert_eq!(response["model"], "fixture");
        assert_eq!(response["data"][0]["object"], "embedding");
        assert_eq!(response["data"][0]["index"], 0);
        assert_eq!(response["usage"]["prompt_tokens"], 7);
        assert_eq!(response["usage"]["total_tokens"], 7);
        let encoded = response["data"][0]["embedding"].as_str().unwrap();
        assert_eq!(
            base64::Engine::decode(&base64::engine::general_purpose::STANDARD, encoded).unwrap(),
            [1.0_f32.to_le_bytes(), (-2.5_f32).to_le_bytes()].concat()
        );
    }

    #[test]
    fn pinned_rerank_request_maps_documents_top_n_and_tenant() {
        let fixture: Value = serde_json::from_str(RERANK_REQUEST).unwrap();
        let request: OpenAiRerankRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        assert_eq!(request.model, fixture["expected"]["model"]);
        assert_eq!(request.query, "which answer?");
        assert!(
            matches!(&request.documents, OpenAiRerankDocuments::Many(documents) if documents == &["first answer", "best answer"])
        );
        assert_eq!(request.top_n.unwrap().get(), 1);
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
    }

    #[test]
    fn rerank_top_n_omission_is_unbounded_and_zero_is_rejected() {
        let request: OpenAiRerankRequest = serde_json::from_value(serde_json::json!({
            "model": "fixture",
            "query": "query",
            "documents": ["document"]
        }))
        .unwrap();
        assert_eq!(request.top_n, None);

        let zero = serde_json::from_value::<OpenAiRerankRequest>(serde_json::json!({
            "model": "fixture",
            "query": "query",
            "documents": ["document"],
            "top_n": 0
        }));
        assert!(zero.is_err());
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

        assert_eq!(
            serde_json::from_slice::<Value>(&serde_json::to_vec(&response).unwrap()).unwrap(),
            fixture["response"]
        );
    }

    #[test]
    fn pinned_classify_request_maps_inputs_activation_and_tenant() {
        let fixture: Value = serde_json::from_str(CLASSIFY_REQUEST).unwrap();
        let request: OpenAiClassificationRequest =
            serde_json::from_value(fixture["request"].clone()).unwrap();
        assert_eq!(request.model, fixture["expected"]["model"]);
        assert!(
            matches!(&request.input, OpenAiClassificationInput::Many(inputs) if inputs == &["first input", "second input"])
        );
        assert!(!request.use_activation);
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

        assert_eq!(
            serde_json::from_slice::<Value>(&serde_json::to_vec(&response).unwrap()).unwrap(),
            fixture["response"]
        );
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
