//! OpenAI task DTOs and handlers, including scoring and media extensions.

use crate::api::http::parse_json;
use crate::{
    RequestId, ServeError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, RequestMetadata, RerankInput,
        RerankResponse, ServiceRequest, VideoGenerationInput,
    },
    service::ServingEngine,
};
use axum::{
    Json,
    body::Body,
    extract::{State, rejection::JsonRejection},
    http::{HeaderValue, header},
    response::{IntoResponse, Response},
};
use serde::{Deserialize, Serialize};
use std::{num::NonZeroUsize, sync::Arc};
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

pub(crate) async fn models(State(engine): State<ServingEngine>) -> Json<ModelListResponse> {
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

pub(crate) async fn embeddings(
    State(engine): State<ServingEngine>,
    request: Result<Json<OpenAiEmbeddingRequest>, JsonRejection>,
) -> Result<Response, ServeError> {
    let wire = parse_json(request)?;
    let encoding_format = wire.encoding_format.as_deref().unwrap_or("float");
    if !matches!(encoding_format, "float" | "base64") {
        return Err(ServeError::Unsupported(format!(
            "unsupported encoding_format {encoding_format:?}; expected \"float\" or \"base64\""
        )));
    }
    let input = match wire.input {
        OpenAiEmbeddingInput::One(input) => EmbeddingInput::new(vec![input], wire.dimensions)?,
        OpenAiEmbeddingInput::Many(inputs) => EmbeddingInput::new(inputs, wire.dimensions)?,
        OpenAiEmbeddingInput::TokenIds(tokens) => {
            EmbeddingInput::from_token_ids(vec![tokens], wire.dimensions)?
        }
        OpenAiEmbeddingInput::TokenBatch(tokens) => {
            EmbeddingInput::from_token_ids(tokens, wire.dimensions)?
        }
    }
    .with_pooling(wire.pooling.unwrap_or_default())
    .with_normalization(wire.normalize.unwrap_or(true))
    .with_token_embeddings(wire.return_token_embeddings);
    let request = ServiceRequest::new(wire.model, input)?.with_metadata(
        RequestMetadata::default()
            .with_tenant(wire.user)
            .with_adapter(wire.adapter),
    );
    let cancel = CancellationToken::new();
    let _cancel_on_drop = cancel.clone().drop_guard();
    let response = engine.embed(request, cancel).await?;
    let output = response.output();
    let data = output
        .embeddings
        .iter()
        .enumerate()
        .map(|(index, embedding)| {
            let values = if encoding_format == "base64" {
                let bytes = embedding
                    .iter()
                    .flat_map(|value| value.to_le_bytes())
                    .collect::<Vec<_>>();
                serde_json::json!(base64::Engine::encode(
                    &base64::engine::general_purpose::STANDARD,
                    bytes
                ))
            } else {
                serde_json::json!(embedding)
            };
            serde_json::json!({"object":"embedding","index":index,"embedding":values})
        })
        .collect::<Vec<_>>();
    Ok(Json(serde_json::json!({"object":"list","model":response.model().as_str(),"data":data,"usage":{"prompt_tokens":output.prompt_tokens,"total_tokens":output.prompt_tokens},"token_embeddings":output.token_embeddings})).into_response())
}

pub(crate) async fn rerank(
    State(engine): State<ServingEngine>,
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

pub(crate) async fn classify(
    State(engine): State<ServingEngine>,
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
        super::generation::unix_seconds(),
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

pub(crate) async fn videos_sync(
    State(engine): State<ServingEngine>,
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
    {
        return Err(ServeError::Unsupported(
            "the H3 synchronous profile fixes size=1344x768, seconds=5, fps=24, num_frames=124"
                .into(),
        ));
    }
    let id = RequestId::new();
    let input = VideoGenerationInput::new(wire.prompt, wire.seed)?
        .with_schedule(wire.num_inference_steps, wire.sigma_shift_scales)?;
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

const fn default_classification_activation() -> bool {
    true
}

#[cfg(test)]
mod wire_conformance_fixtures {
    use super::*;
    use axum::http::StatusCode;
    use serde_json::Value;

    const EMBEDDING_REQUEST: &str = include_str!("../../../fixtures/http/embeddings.request.json");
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
        let input = match request.input {
            OpenAiEmbeddingInput::One(input) => {
                EmbeddingInput::new(vec![input], request.dimensions)
            }
            OpenAiEmbeddingInput::Many(inputs) => EmbeddingInput::new(inputs, request.dimensions),
            OpenAiEmbeddingInput::TokenIds(tokens) => {
                EmbeddingInput::from_token_ids(vec![tokens], request.dimensions)
            }
            OpenAiEmbeddingInput::TokenBatch(tokens) => {
                EmbeddingInput::from_token_ids(tokens, request.dimensions)
            }
        };
        let input = input.unwrap();

        assert_eq!(request.model, fixture["expected"]["model"]);
        assert_eq!(input.inputs(), ["first", "second"]);
        assert_eq!(input.dimensions(), Some(2));
        assert_eq!(request.encoding_format.as_deref(), Some("base64"));
        assert_eq!(request.user.as_deref(), Some("tenant-a"));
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
