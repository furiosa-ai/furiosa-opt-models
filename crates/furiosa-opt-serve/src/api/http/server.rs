//! The HTTP server binds the listener, authenticates requests, and records transport metrics.

use std::{
    future::Future,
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
use cfg_if::cfg_if;
use futures_util::StreamExt;
use metrics_exporter_prometheus::PrometheusHandle;
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tower_http::trace::TraceLayer;

use crate::{error::ServeError, metrics::prometheus_handle, service::ServingEngine};

use super::{HttpServerConfig, encode, health, native_generate, ready};
use crate::api::openai::{classify, embeddings, models, rerank, videos_sync};

/// Bundled HTTP routes, listener, and transport lifecycle over a serving engine.
///
/// The engine remains usable directly through its typed task methods. Serving consumes this
/// server and shuts its engine down after the listener stops, including startup failures.
pub struct HttpServer {
    engine: ServingEngine,
    config: HttpServerConfig,
}

#[derive(Clone, Copy)]
pub(super) struct AuthState {
    pub(super) api_key_hash: Option<[u8; 32]>,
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
    pub fn new(engine: ServingEngine, config: HttpServerConfig) -> Self {
        Self { engine, config }
    }

    /// Serve the bundled routes until SIGINT or SIGTERM, then drain accepted engine work.
    pub async fn serve(self) -> Result<(), ServeError> {
        let server_result = self.serve_http(None, shutdown_signal()).await;
        let shutdown_result = self.engine.shutdown().await;
        server_result?;
        shutdown_result
    }

    async fn serve_http(
        &self,
        listener: Option<TcpListener>,
        shutdown: impl Future<Output = ()> + Send + 'static,
    ) -> Result<(), ServeError> {
        let mut config = self.config.clone();
        if let Some(listener) = &listener {
            config.bind = listener.local_addr()?;
        }
        let auth = auth_state(&config)?;
        let listener = match listener {
            Some(listener) => listener,
            None => TcpListener::bind(config.bind).await?,
        };
        let metrics = prometheus_handle()?;
        let upkeep_metrics = metrics.clone();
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
            .layer(Extension(metrics))
            .with_state(self.engine.clone());
        let (upkeep_stop, upkeep_task) = spawn_prometheus_upkeep(upkeep_metrics);
        let result = axum::serve(listener, app)
            .with_graceful_shutdown(shutdown)
            .await;
        upkeep_stop.cancel();
        let upkeep_result = upkeep_task.await.map_err(|error| {
            ServeError::Internal(format!("Prometheus upkeep task failed: {error}"))
        });
        match (result, upkeep_result) {
            (Ok(()), Ok(())) => Ok(()),
            (Err(server_error), Ok(())) => Err(ServeError::Transport(server_error.to_string())),
            (Ok(()), Err(upkeep_error)) => Err(upkeep_error),
            (Err(server_error), Err(upkeep_error)) => Err(ServeError::Internal(format!(
                "HTTP server failed: {server_error}; {upkeep_error}"
            ))),
        }
    }
}

cfg_if! {
    if #[cfg(unix)] {
        async fn terminate_signal() {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut signal) => {
                    let _ = signal.recv().await;
                }
                Err(error) => {
                    tracing::error!(%error, "failed to install SIGTERM handler");
                    std::future::pending::<()>().await;
                }
            }
        }
    } else {
        async fn terminate_signal() {
            std::future::pending::<()>().await;
        }
    }
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate_signal() => {},
    }
}

pub(super) fn auth_state(config: &HttpServerConfig) -> Result<AuthState, ServeError> {
    let key = config.validate_and_read_api_key()?;
    Ok(AuthState {
        api_key_hash: key.map(|key| Sha256::digest(key.as_bytes()).into()),
    })
}

async fn authenticate(
    axum::extract::State(auth): axum::extract::State<AuthState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    if matches!(request.uri().path(), "/health" | "/ready")
        || auth.api_key_hash.is_none_or(|expected| {
            bearer_token(request.headers()).is_some_and(|token| token_matches(token, &expected))
        })
    {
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

fn spawn_prometheus_upkeep(
    handle: PrometheusHandle,
) -> (CancellationToken, tokio::task::JoinHandle<()>) {
    let stop = CancellationToken::new();
    let task_stop = stop.clone();
    let task = tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(10));
        loop {
            tokio::select! {
                _ = task_stop.cancelled() => break,
                _ = interval.tick() => handle.run_upkeep(),
            }
        }
    });
    (stop, task)
}

async fn metrics_endpoint(Extension(handle): Extension<PrometheusHandle>) -> Response {
    crate::execution::cache::record_kv_cache_occupancy();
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
        config::ServeConfig,
        ports::{Executor, GenerationExecutor, GenerationStream},
        request::{GenerateInput, RequestContext},
    };
    use axum::http::HeaderMap;
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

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

    #[tokio::test]
    async fn public_serve_drains_executors_after_bind_failure_and_shutdown_is_idempotent() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = HttpServerConfig {
            bind: occupied.local_addr().unwrap(),
            ..HttpServerConfig::default()
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = crate::service::test_support::engine(
            ServeConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        );
        assert!(engine.is_ready());
        let result = HttpServer::new(engine.clone(), http).serve().await;
        assert!(
            matches!(result, Err(ServeError::Io(error)) if error.kind() == std::io::ErrorKind::AddrInUse)
        );
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(!engine.is_ready());
        engine.shutdown().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[tokio::test]
    async fn injected_listener_authentication_uses_its_actual_network_address() {
        let listener = TcpListener::bind("0.0.0.0:0").await.unwrap();
        let engine = crate::service::test_support::engine(
            ServeConfig::default(),
            Arc::new(ShutdownProbe(Arc::new(AtomicUsize::new(0)))),
        );
        assert!(matches!(
            HttpServer::new(engine.clone(), HttpServerConfig::default())
                .serve_http(Some(listener), std::future::ready(()))
                .await,
            Err(ServeError::Config(_))
        ));
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn public_serve_drains_executors_after_http_configuration_failure() {
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = crate::service::test_support::engine(
            ServeConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        );
        let http = HttpServerConfig {
            bind: "0.0.0.0:8000".parse().unwrap(),
            ..HttpServerConfig::default()
        };
        assert!(matches!(
            HttpServer::new(engine.clone(), http).serve().await,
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
        };
        assert!(auth_state(&loopback).unwrap().api_key_hash.is_none());

        let network = HttpServerConfig {
            bind: "0.0.0.0:8000".parse().unwrap(),
            max_request_bytes: 1024,
            api_key_env: None,
        };
        assert!(matches!(auth_state(&network), Err(ServeError::Config(_))));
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
        use crate::{HttpServer, HttpServerConfig, ServeConfig, ServingEngine};
        use furiosa_opt_std::prelude::Topology;
        use reqwest::{Client, StatusCode};
        use serde_json::{Value, json};
        use std::time::Duration;
        use tokio::net::TcpListener;
        use tokio_util::sync::CancellationToken;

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
            let engine = ServingEngine::builder(config(chips))
                .with_devices(vec![device])
                .build()
                .await
                .expect("the pinned Qwen3 HTTP model loads");
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let shutdown = CancellationToken::new();
            let _shutdown_on_drop = shutdown.clone().drop_guard();
            let serving = HttpServer::new(engine.clone(), HttpServerConfig::default());
            let signal = shutdown.clone().cancelled_owned();
            let server =
                tokio::spawn(async move { serving.serve_http(Some(listener), signal).await });
            let client = Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap();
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
            shutdown.cancel();
            tokio::time::timeout(Duration::from_secs(30), server)
                .await
                .expect("HTTP shutdown drains promptly")
                .expect("the HTTP server task completes")
                .expect("the HTTP server shuts down cleanly");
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

        fn config(chips: Vec<usize>) -> ServeConfig {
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
