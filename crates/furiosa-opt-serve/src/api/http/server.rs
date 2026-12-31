//! The HTTP server binds the listener, authenticates requests, and records transport metrics.

use std::{
    future::{Future, IntoFuture},
    sync::Arc,
    time::{Duration, Instant},
};

use axum::{
    Json, Router,
    body::Body,
    extract::{DefaultBodyLimit, Extension},
    http::{HeaderMap, HeaderValue, Request, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use futures_util::StreamExt;
use metrics_exporter_prometheus::PrometheusHandle;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tower_http::trace::TraceLayer;

use crate::{error::ServeError, metrics::prometheus_handle, service::ServingEngine};

use super::config::read_api_key;
use super::{HttpServerConfig, encode, health, native_generate, ready};
use crate::api::openai::{classify, embeddings, models, rerank, videos_sync};

/// Start the bundled HTTP server and drain its engine when it stops.
pub struct HttpServer;

#[derive(Clone, Copy)]
pub(super) struct AuthState {
    pub(super) api_key_hash: Option<[u8; 32]>,
    pub(super) ray_routing_auth: RayRoutingAuth,
}

#[derive(Clone, Copy)]
pub(crate) struct RayRoutingAuth {
    pub(crate) key_hash: Option<[u8; 32]>,
}

struct HttpResponseTiming {
    started: Instant,
    route: &'static str,
}

impl Drop for HttpResponseTiming {
    fn drop(&mut self) {
        metrics::histogram!("opt_serve_http_response_duration_seconds", "route" => self.route)
            .record(self.started.elapsed().as_secs_f64());
    }
}

impl HttpServer {
    /// Run until the listener exits or the process receives a shutdown signal.
    pub async fn start(engine: ServingEngine, config: HttpServerConfig) -> Result<(), ServeError> {
        let result = async {
            let (listener, app, metrics) = Self::bind(&engine, config).await?;
            run_http(listener, app, metrics, shutdown_signal()).await
        }
        .await;
        let shutdown = engine.shutdown().await;
        match (result, shutdown) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(error), Ok(())) => Err(error),
            (Ok(()), Err(error)) => Err(error),
            (Err(server_error), Err(shutdown_error)) => Err(ServeError::Internal(format!(
                "HTTP server failed: {server_error}; engine shutdown failed: {shutdown_error}"
            ))),
        }
    }

    async fn bind(
        engine: &ServingEngine,
        config: HttpServerConfig,
    ) -> Result<(TcpListener, Router, PrometheusHandle), ServeError> {
        config.validate()?;
        let auth = auth_state(&config)?;
        let listener = TcpListener::bind(config.bind).await?;
        let metrics = prometheus_handle()?;
        let app = Router::new()
            .route("/health", get(health))
            .route("/ready", get(ready))
            .route("/metrics", get(metrics_endpoint))
            .route("/v1/models", get(models))
            .route("/v1/models/{model}/control", post(super::model_control))
            .route(
                "/v1/chat/completions",
                post(crate::api::openai::chat_completions),
            )
            .route(
                "/internal/ray/v1/tokenize",
                post(crate::api::openai::ray_tokenize_chat_completion),
            )
            .route(
                "/internal/llm-d/v1/chat/completions",
                post(crate::api::openai::llmd_chat_completions),
            )
            .route("/v1/completions", post(crate::api::openai::completions))
            .route("/v1/responses", post(crate::api::openai::responses))
            .route("/v1/native/generate", post(native_generate))
            .route("/v1/embeddings", post(embeddings))
            .route("/v1/rerank", post(rerank))
            .route("/classify", post(classify))
            .route("/v1/videos/sync", post(videos_sync))
            .route("/v1/encode", post(encode))
            .layer(DefaultBodyLimit::max(config.max_request_bytes))
            .layer(TraceLayer::new_for_http())
            .layer(middleware::from_fn_with_state(auth, authenticate))
            .layer(middleware::from_fn(record_http_metrics))
            .layer(Extension(metrics.clone()))
            .with_state(Arc::new(engine.shared()));
        Ok((listener, app, metrics))
    }
}

async fn run_http(
    listener: TcpListener,
    app: Router,
    metrics: PrometheusHandle,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> Result<(), ServeError> {
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown)
        .into_future();
    tokio::pin!(server);
    let mut upkeep = tokio::time::interval(Duration::from_secs(10));
    loop {
        tokio::select! {
            result = &mut server => {
                return result.map_err(|error| ServeError::Transport(error.to_string()));
            }
            _ = upkeep.tick() => metrics.run_upkeep(),
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            let _ = signal.recv().await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    #[cfg(unix)]
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
    #[cfg(not(unix))]
    ctrl_c.await;
}

pub(super) fn auth_state(config: &HttpServerConfig) -> Result<AuthState, ServeError> {
    let key = config.validate_and_read_api_key()?;
    let ray_key = config
        .ray_routing_api_key_env
        .as_deref()
        .map(read_api_key)
        .transpose()?;
    if key
        .as_deref()
        .is_some_and(|key| ray_key.as_deref() == Some(key))
    {
        return Err(ServeError::Config(
            "Ray routing API key must differ from the public API key".into(),
        ));
    }
    Ok(AuthState {
        api_key_hash: key.map(|key| Sha256::digest(key.as_bytes()).into()),
        ray_routing_auth: RayRoutingAuth {
            key_hash: ray_key.map(|key| Sha256::digest(key.as_bytes()).into()),
        },
    })
}

async fn authenticate(
    axum::extract::State(auth): axum::extract::State<AuthState>,
    mut request: Request<Body>,
    next: Next,
) -> Response {
    if matches!(request.uri().path(), "/health" | "/ready")
        || auth.api_key_hash.is_none_or(|expected| {
            bearer_token(request.headers()).is_some_and(|token| token_matches(token, &expected))
        })
    {
        request.extensions_mut().insert(auth.ray_routing_auth);
        return next.run(request).await;
    }

    let mut response = (
        StatusCode::UNAUTHORIZED,
        Json(serde_json::json!({
            "error": {
                "message": "missing or invalid Bearer token",
                "type": "authentication_error"
            }
        })),
    )
        .into_response();
    response
        .headers_mut()
        .insert(header::WWW_AUTHENTICATE, HeaderValue::from_static("Bearer"));
    response
}

pub(crate) fn authorize_ray_routing(
    auth: RayRoutingAuth,
    headers: &HeaderMap,
) -> Result<(), ServeError> {
    let Some(expected) = auth.key_hash else {
        return Err(ServeError::Unauthorized(
            "trusted Ray routing is disabled".into(),
        ));
    };
    let mut values = headers.get_all("x-furiosa-opt-serve-routing-key").iter();
    let authorized = values
        .next()
        .and_then(|value| value.to_str().ok())
        .is_some_and(|key| token_matches(key, &expected))
        && values.next().is_none();
    if authorized {
        Ok(())
    } else {
        Err(ServeError::Unauthorized(
            "trusted Ray routing credentials are required".into(),
        ))
    }
}

pub(super) fn bearer_token(headers: &HeaderMap) -> Option<&str> {
    let mut authorization_values = headers.get_all(header::AUTHORIZATION).iter();
    let value = authorization_values.next()?.to_str().ok()?;
    if authorization_values.next().is_some() {
        return None;
    }
    let (scheme, token) = value.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer")
        || token.is_empty()
        || token.bytes().any(|byte| byte.is_ascii_whitespace())
    {
        return None;
    }
    Some(token)
}

pub(super) fn token_matches(token: &str, expected_hash: &[u8; 32]) -> bool {
    let actual_hash: [u8; 32] = Sha256::digest(token.as_bytes()).into();
    bool::from(expected_hash.ct_eq(&actual_hash))
}

async fn metrics_endpoint(Extension(handle): Extension<PrometheusHandle>) -> Response {
    crate::execution::cache::record_kv_cache_occupancy();
    crate::metrics::refresh_replica_load_metrics();
    let mut response = handle.render().into_response();
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("text/plain; version=0.0.4; charset=utf-8"),
    );
    response
}

async fn record_http_metrics(request: Request<Body>, next: Next) -> Response {
    let route = metrics_route(request.uri().path());
    let method = match request.method().as_str() {
        "GET" => "GET",
        "POST" => "POST",
        _ => "OTHER",
    };
    let start = Instant::now();
    let response = next.run(request).await;
    metrics::counter!(
        "opt_serve_http_requests_total",
        "route" => route,
        "method" => method,
        "status_class" => status_class(response.status())
    )
    .increment(1);
    metrics::histogram!("opt_serve_http_request_duration_seconds", "route" => route)
        .record(start.elapsed().as_secs_f64());

    let (parts, body) = response.into_parts();
    let mut body = body.into_data_stream();
    let response_timing = HttpResponseTiming {
        started: start,
        route,
    };
    let body = async_stream::stream! {
        let _response_timing = response_timing;
        while let Some(chunk) = body.next().await {
            yield chunk;
        }
    };
    Response::from_parts(parts, Body::from_stream(body))
}

fn metrics_route(path: &str) -> &'static str {
    match path {
        "/health" => "health",
        "/ready" => "ready",
        "/metrics" => "metrics",
        "/v1/models" => "models",
        "/v1/chat/completions" => "chat_completions",
        "/internal/ray/v1/tokenize" => "chat_completions",
        "/internal/llm-d/v1/chat/completions" => "chat_completions",
        "/v1/completions" => "completions",
        "/v1/responses" => "responses",
        "/v1/native/generate" => "native_generate",
        "/v1/embeddings" => "embeddings",
        "/v1/rerank" => "rerank",
        "/classify" => "classify",
        "/v1/videos/sync" => "video_generation",
        "/v1/encode" => "encode",
        _ => "other",
    }
}

fn status_class(status: StatusCode) -> &'static str {
    match status.as_u16() / 100 {
        1 => "1xx",
        2 => "2xx",
        3 => "3xx",
        4 => "4xx",
        5 => "5xx",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        RequestId,
        config::ServingEngineConfig,
        execution::{
            cache::{PagedCache, PagedPoolConfig, PrefixEventJournal},
            request_namespace, validate_llmd_cache_salt,
        },
        ports::{Executor, GenerationExecutor, GenerationStream},
        request::{FinishReason, GenerateInput, GenerationEvent, Prompt, RequestContext},
    };
    use axum::http::HeaderMap;
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use tokio_util::sync::CancellationToken;

    struct ShutdownProbe(Arc<AtomicUsize>);
    #[async_trait::async_trait]
    impl Executor for ShutdownProbe {
        fn is_ready(&self) -> bool {
            self.0.load(Ordering::Acquire) == 0
        }
        async fn shutdown(&self) -> Result<(), ServeError> {
            tokio::task::yield_now().await;
            self.0.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }
    #[async_trait::async_trait]
    impl GenerationExecutor for ShutdownProbe {
        fn context_window(&self) -> usize {
            32
        }
        async fn generate(
            &self,
            _: GenerateInput,
            _: RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, ServeError> {
            Err(ServeError::Unsupported("transport fixture".into()))
        }
    }

    struct LlmdRouteProbe {
        cache: PagedCache,
        checkpoint_identity: String,
        captured: tokio::sync::mpsc::UnboundedSender<CapturedLlmdRequest>,
    }

    struct CapturedLlmdRequest {
        token_ids: Vec<u32>,
        tenant: Option<String>,
        cache_salt: Option<String>,
        snapshot: crate::execution::cache::PrefixEventSnapshot,
    }

    #[async_trait::async_trait]
    impl Executor for LlmdRouteProbe {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), ServeError> {
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl GenerationExecutor for LlmdRouteProbe {
        fn context_window(&self) -> usize {
            64
        }

        async fn generate(
            &self,
            input: GenerateInput,
            context: RequestContext,
            _cancel: CancellationToken,
        ) -> Result<GenerationStream, ServeError> {
            let token_ids = match input.prompt() {
                Prompt::TokenIds(tokens) => tokens.clone(),
                _ => {
                    return Err(ServeError::InvalidRequest(
                        "llm-d route did not preserve token IDs".into(),
                    ));
                }
            };
            let model_revision = format!("transport-fixture:{}", self.checkpoint_identity);
            let namespace = request_namespace(
                &model_revision,
                "transport-fixture",
                context.tenant().unwrap_or("default"),
                context.adapter(),
            );
            validate_llmd_cache_salt(&namespace, context.llmd_cache_salt())?;
            let mut sequence = self.cache.reserve_sequence(namespace, token_ids.clone())?;
            sequence.reserve_append(0, &token_ids)?;
            sequence.commit_append(0, token_ids.len())?;
            drop(sequence);
            let snapshot = self.cache.prefix_event_snapshot()?;
            self.captured
                .send(CapturedLlmdRequest {
                    token_ids,
                    tenant: context.tenant().map(str::to_owned),
                    cache_salt: context.llmd_cache_salt().map(str::to_owned),
                    snapshot,
                })
                .map_err(|error| ServeError::Internal(error.to_string()))?;
            let events = vec![
                Ok(GenerationEvent::Started {
                    id: RequestId::new(),
                }),
                Ok(GenerationEvent::Delta {
                    choice: 0,
                    token_ids: vec![3],
                    text: "ok".into(),
                }),
                Ok(GenerationEvent::Finished {
                    choice: 0,
                    reason: FinishReason::Stop,
                }),
                Ok(GenerationEvent::Usage {
                    prompt_tokens: 4,
                    cached_tokens: 0,
                    completion_tokens: 1,
                }),
            ];
            Ok(Box::pin(futures_util::stream::iter(events)))
        }
    }

    #[tokio::test]
    async fn llmd_internal_route_preserves_tokens_and_cache_namespace_events() {
        use reqwest::StatusCode;
        use serde_json::{Value, json};
        use std::time::Duration;

        const REVISION: &str = "hf://org/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
        const TENANT_A_SALT: &str =
            "[\"hf://org/model@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"tenant-a\"]";

        let mut config = ServingEngineConfig::default();
        config.models.push(
            serde_json::from_value(json!({
                "alias": "transport-fixture",
                "checkpoint": "org/model",
                "revision": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            }))
            .unwrap(),
        );
        let cache = PagedCache::new_with_event_journal(
            vec![PagedPoolConfig::new(2, 8).unwrap()],
            PrefixEventJournal::new(0),
        )
        .unwrap();
        let (captured_tx, mut captured_rx) = tokio::sync::mpsc::unbounded_channel();
        let executor = LlmdRouteProbe {
            cache: cache.clone(),
            checkpoint_identity: REVISION.into(),
            captured: captured_tx,
        };
        let engine = crate::service::test_support::engine(config, Arc::new(executor));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let shutdown = CancellationToken::new();
        let serving = engine.clone();
        let signal = shutdown.clone().cancelled_owned();
        let server = tokio::spawn(async move { serving.serve_http(Some(listener), signal).await });
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(10))
            .build()
            .unwrap();
        let request_body = |tenant: &str, cache_salt: &str| {
            json!({
                "model": "transport-fixture",
                "messages": [{"role": "user", "content": "the trusted IDs are authoritative"}],
                "user": tenant,
                "cache_salt": cache_salt,
                "kv_transfer_params": {"prompt_token_ids": [1, 2, 3, 4]},
                "temperature": 0,
                "max_tokens": 1,
            })
        };

        let public_response = client
            .post(format!("http://{address}/v1/chat/completions"))
            .json(&request_body("tenant-a", TENANT_A_SALT))
            .send()
            .await
            .unwrap();
        assert_eq!(public_response.status(), StatusCode::BAD_REQUEST);

        let response = client
            .post(format!(
                "http://{address}/internal/llm-d/v1/chat/completions"
            ))
            .json(&request_body("tenant-a", TENANT_A_SALT))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let _: Value = response.json().await.unwrap();
        let captured = captured_rx.recv().await.unwrap();
        assert_eq!(captured.token_ids, [1, 2, 3, 4]);
        assert_eq!(captured.tenant.as_deref(), Some("tenant-a"));
        assert_eq!(captured.cache_salt.as_deref(), Some(TENANT_A_SALT));
        assert_eq!(captured.snapshot.blocks.len(), 2);
        for block in &captured.snapshot.blocks {
            assert_eq!(block.token_ids.len(), 2);
            assert_eq!(
                block.namespace.event_identity().unwrap().llmd_cache_salt,
                TENANT_A_SALT
            );
        }

        let tenant_a = request_namespace(
            &format!("transport-fixture:{REVISION}"),
            "transport-fixture",
            "tenant-a",
            None,
        );
        let tenant_b = request_namespace(
            &format!("transport-fixture:{REVISION}"),
            "transport-fixture",
            "tenant-b",
            None,
        );
        // Prefix probes exclude the final token because its KV may not be reusable.
        assert_eq!(cache.probe_prefix(&tenant_a, &[1, 2, 3, 4]), 2);
        assert_eq!(cache.probe_prefix(&tenant_b, &[1, 2, 3, 4]), 0);

        let wrong_tenant = client
            .post(format!(
                "http://{address}/internal/llm-d/v1/chat/completions"
            ))
            .json(&request_body("tenant-b", TENANT_A_SALT))
            .send()
            .await
            .unwrap();
        assert_eq!(wrong_tenant.status(), StatusCode::BAD_REQUEST);
        assert!(captured_rx.try_recv().is_err());

        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn start_failure_drains_engine_and_shutdown_is_idempotent() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = HttpServerConfig {
            bind: occupied.local_addr().unwrap(),
            ..HttpServerConfig::default()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = crate::service::test_support::engine(
            ServingEngineConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        );
        assert!(engine.is_ready());
        let result = HttpServer::start(engine.shared(), http).await;
        assert!(
            matches!(result, Err(ServeError::Io(error)) if error.kind() == std::io::ErrorKind::AddrInUse)
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(!engine.is_ready());
        engine.shutdown().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn start_rejects_unauthenticated_network_binds() {
        let engine = crate::service::test_support::engine(
            ServingEngineConfig::default(),
            Arc::new(ShutdownProbe(Arc::new(AtomicUsize::new(0)))),
        );
        assert!(matches!(
            HttpServer::start(
                engine,
                HttpServerConfig {
                    bind: "0.0.0.0:0".parse().unwrap(),
                    ..HttpServerConfig::default()
                }
            )
            .await,
            Err(ServeError::Config(_))
        ));
    }

    #[tokio::test]
    async fn start_drains_engine_after_http_configuration_failure() {
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = crate::service::test_support::engine(
            ServingEngineConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        );
        let http = HttpServerConfig {
            bind: "0.0.0.0:8000".parse().unwrap(),
            ..HttpServerConfig::default()
        };
        assert!(matches!(
            HttpServer::start(engine.shared(), http).await,
            Err(ServeError::Config(_))
        ));
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(!engine.is_ready());
        engine.shutdown().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn authentication_is_required_for_network_binds() {
        let loopback = HttpServerConfig {
            bind: "127.0.0.1:8000".parse().unwrap(),
            max_request_bytes: 1024,
            api_key_env: None,
            ray_routing_api_key_env: None,
        };
        let state = auth_state(&loopback).unwrap();
        assert!(state.api_key_hash.is_none());
        assert!(state.ray_routing_auth.key_hash.is_none());

        let network = HttpServerConfig {
            bind: "0.0.0.0:8000".parse().unwrap(),
            max_request_bytes: 1024,
            api_key_env: None,
            ray_routing_api_key_env: None,
        };
        assert!(matches!(auth_state(&network), Err(ServeError::Config(_))));
    }

    #[test]
    fn ray_routing_key_is_separate_from_public_bearer_auth() {
        let expected_hash: [u8; 32] = Sha256::digest(b"ray-routing-secret").into();
        let auth = RayRoutingAuth {
            key_hash: Some(expected_hash),
        };
        let mut headers = HeaderMap::new();
        assert!(matches!(
            authorize_ray_routing(auth, &headers),
            Err(ServeError::Unauthorized(_))
        ));
        headers.insert(
            "x-furiosa-opt-serve-routing-key",
            HeaderValue::from_static("wrong"),
        );
        assert!(matches!(
            authorize_ray_routing(auth, &headers),
            Err(ServeError::Unauthorized(_))
        ));
        headers.insert(
            "x-furiosa-opt-serve-routing-key",
            HeaderValue::from_static("ray-routing-secret"),
        );
        assert!(authorize_ray_routing(auth, &headers).is_ok());
        assert!(matches!(
            authorize_ray_routing(RayRoutingAuth { key_hash: None }, &headers),
            Err(ServeError::Unauthorized(_))
        ));
    }

    #[test]
    fn bearer_auth_accepts_one_token_and_rejects_ambiguous_headers() {
        let mut headers = HeaderMap::new();
        assert_eq!(bearer_token(&headers), None);

        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("bEaReR secret"),
        );
        assert_eq!(bearer_token(&headers), Some("secret"));
        let expected_hash: [u8; 32] = Sha256::digest(b"secret").into();
        assert!(token_matches("secret", &expected_hash));
        assert!(!token_matches("wrong", &expected_hash));

        for invalid in ["Basic secret", "Bearer", "Bearer two words"] {
            headers.insert(
                header::AUTHORIZATION,
                HeaderValue::from_bytes(invalid.as_bytes()).unwrap(),
            );
            assert_eq!(bearer_token(&headers), None, "{invalid}");
        }

        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer one"),
        );
        headers.append(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer two"),
        );
        assert_eq!(bearer_token(&headers), None);
    }

    #[cfg(backend = "npu")]
    mod npu_tests {
        use crate::{HttpServer, HttpServerConfig, ServingEngine, ServingEngineConfig};
        use furiosa_opt_std::prelude::Topology;
        use reqwest::{Client, StatusCode};
        use serde_json::{Value, json};
        use std::time::Duration;

        #[tokio::test(flavor = "multi_thread")]
        async fn qwen3_serves_chat_completion_over_http() {
            let device = tokio::task::spawn_blocking(|| {
                furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 })
            })
            .await
            .unwrap();
            let chips = device
                .placement()
                .chips
                .iter()
                .copied()
                .map(usize::from)
                .collect();
            let engine = ServingEngine::start_with_devices(config(chips), vec![device])
                .await
                .expect("the pinned Qwen3 HTTP model loads");
            let http = HttpServerConfig {
                bind: "127.0.0.1:0".parse().unwrap(),
                ..HttpServerConfig::default()
            };
            let (listener, app, metrics) = HttpServer::bind(&engine, http)
                .await
                .expect("the HTTP listener starts");
            let address = listener.local_addr().unwrap();
            let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel();
            let client = Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap();
            let server = super::run_http(listener, app, metrics, async {
                let _ = stop_receiver.await;
            });
            let request = async {
                let response = client
                    .post(format!("http://{address}/v1/chat/completions"))
                    .header("content-type", "application/json")
                    .body(
                        json!({
                            "model": "qwen3",
                            "messages": [{"role": "user", "content": "Say hello."}],
                            "temperature": 0,
                            "max_tokens": 8,
                        })
                        .to_string(),
                    )
                    .send()
                    .await
                    .expect("the real HTTP server answers the chat request");
                let status = response.status();
                let body = response.bytes().await.unwrap();
                stop_sender.send(()).unwrap();
                (status, body)
            };
            let (server_result, (status, body)) = tokio::join!(server, request);
            server_result.expect("HTTP shutdown completes");
            engine
                .shutdown()
                .await
                .expect("the Qwen3 engine drains cleanly");
            assert_eq!(status, StatusCode::OK, "{}", String::from_utf8_lossy(&body));
            let response: Value = serde_json::from_slice(&body).unwrap();
            assert!(response["usage"]["completion_tokens"].as_u64().unwrap() > 0);
            assert!(
                !response["choices"][0]["message"]["content"]
                    .as_str()
                    .expect("the chat response contains generated text")
                    .trim()
                    .is_empty()
            );
        }

        fn config(chips: Vec<usize>) -> ServingEngineConfig {
            let fixtures: Value = serde_json::from_str(include_str!(
                "../../../tests/serving_processor_fixtures.json"
            ))
            .unwrap();
            let row = fixtures["models"]
                .as_array()
                .unwrap()
                .iter()
                .find(|row| row["id"] == "Qwen/Qwen3-0.6B")
                .unwrap();
            let mut model = row["serve_model"].clone();
            model["checkpoint"] = row["id"].clone();
            model["revision"] = row["revision"].clone();
            model["chips"] = json!(chips);
            serde_json::from_value(json!({
                "dp_routing_profile": "load", "models": [model],
            }))
            .unwrap()
        }
    }
}
