//! The HTTP server binds the listener, authenticates requests, and records transport metrics.

use std::{
    future::IntoFuture,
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

use crate::{EngineError, ProcessingConfig, engine::Engine};
use furiosa_opt_engine::metrics::prometheus_handle;

use super::{HttpConfig, HttpError, HttpState, encode, native_generate, ready};
use crate::protocol::{classify, embeddings, models, rerank, videos_sync};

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

/// Run the HTTP listener until a process shutdown signal or server exit.
///
/// Axum's graceful shutdown waits for active requests and response bodies to finish before this
/// function returns. The caller owns the engine lifecycle and should call [`Engine::shutdown`]
/// after this function returns.
pub async fn serve(
    engine: Arc<Engine>,
    http_config: HttpConfig,
    processing_config: ProcessingConfig,
) -> Result<(), HttpError> {
    let (listener, app, metrics) = bind(engine, http_config, processing_config).await?;
    let server = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .into_future();
    tokio::pin!(server);
    let mut upkeep = tokio::time::interval(Duration::from_secs(10));
    loop {
        tokio::select! {
            result = &mut server => {
                return result.map_err(HttpError::from);
            }
            _ = upkeep.tick() => metrics.run_upkeep(),
        }
    }
}

async fn bind(
    engine: Arc<Engine>,
    http_config: HttpConfig,
    processing_config: ProcessingConfig,
) -> Result<(TcpListener, Router, PrometheusHandle), HttpError> {
    let auth = auth_state(&http_config)?;
    let listener = TcpListener::bind(http_config.bind()).await?;
    let metrics = prometheus_handle()?;
    let state = Arc::new(HttpState::new(engine, &processing_config).await?);
    let app = router(
        state,
        auth,
        http_config.max_request_bytes(),
        metrics.clone(),
    );
    Ok((listener, app, metrics))
}

#[cfg(test)]
async fn bind_with_test_state(
    state: Arc<HttpState>,
    http_config: HttpConfig,
) -> Result<(TcpListener, Router, PrometheusHandle), HttpError> {
    let auth = auth_state(&http_config)?;
    let listener = TcpListener::bind(http_config.bind()).await?;
    let metrics = prometheus_handle()?;
    let app = router(
        state,
        auth,
        http_config.max_request_bytes(),
        metrics.clone(),
    );
    Ok((listener, app, metrics))
}

fn router(
    state: Arc<HttpState>,
    auth: AuthState,
    max_request_bytes: usize,
    metrics: PrometheusHandle,
) -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics_endpoint))
        .route("/v1/models", get(models))
        .route("/v1/models/{model}/control", post(super::model_control))
        .route(
            "/v1/chat/completions",
            post(crate::protocol::chat_completions),
        )
        .route("/v1/completions", post(crate::protocol::completions))
        .route("/v1/responses", post(crate::protocol::responses))
        .route("/v1/native/generate", post(native_generate))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/classify", post(classify))
        .route("/v1/videos/sync", post(videos_sync))
        .route("/v1/encode", post(encode))
        .layer(DefaultBodyLimit::max(max_request_bytes))
        .layer(TraceLayer::new_for_http())
        .layer(middleware::from_fn_with_state(auth, authenticate))
        .layer(middleware::from_fn(record_http_metrics))
        .layer(Extension(metrics))
        .with_state(state)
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

pub(super) fn auth_state(http_config: &HttpConfig) -> Result<AuthState, HttpError> {
    let api_key_hash = if let Some(name) = http_config.api_key_env() {
        let key = std::env::var(name).map_err(|_| {
            HttpError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                format!("API-key environment variable {name:?} is not set"),
            )
        })?;
        if key.is_empty() || key.bytes().any(|byte| !(0x21..=0x7e).contains(&byte)) {
            return Err(HttpError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
                "API key must contain visible ASCII characters only",
            ));
        }
        Some(Sha256::digest(key.as_bytes()).into())
    } else {
        None
    };
    Ok(AuthState { api_key_hash })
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

async fn metrics_endpoint(Extension(handle): Extension<PrometheusHandle>) -> Response {
    furiosa_opt_engine::metrics::record_kv_cache_occupancy();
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
    if let Some(model) = path.strip_prefix("/v1/models/")
        && let Some(alias) = model.strip_suffix("/control")
        && !alias.is_empty()
        && !alias.contains('/')
    {
        return "model_control";
    }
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
        config::EngineConfig,
        ports::{Executor, GenerationExecutor, GenerationStream},
        request::{GenerateInput, GenerationEvent, RequestContext},
    };
    use axum::http::HeaderMap;
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    struct ShutdownProbe(Arc<AtomicUsize>);

    fn http_config(
        bind: &str,
        api_key_env: Option<String>,
        max_request_bytes: usize,
    ) -> HttpConfig {
        HttpConfig::new(bind.parse().unwrap(), api_key_env, max_request_bytes).unwrap()
    }

    #[test]
    fn metrics_route_labels_model_control_by_alias() {
        assert_eq!(metrics_route("/v1/models/qwen/control"), "model_control");
        assert_eq!(metrics_route("/v1/models/qwen/control/extra"), "other");
        assert_eq!(metrics_route("/v1/models//control"), "other");
    }
    #[async_trait::async_trait]
    impl Executor for ShutdownProbe {
        fn is_ready(&self) -> bool {
            self.0.load(Ordering::Acquire) == 0
        }
        async fn shutdown(&self) -> Result<(), EngineError> {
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
        ) -> Result<GenerationStream, EngineError> {
            Err(EngineError::Unsupported("transport fixture".into()))
        }
    }

    #[derive(Default)]
    struct StreamingProbe {
        shutdown_calls: Arc<AtomicUsize>,
        generation_calls: AtomicUsize,
        started: tokio::sync::Notify,
        cancel: std::sync::Mutex<Option<CancellationToken>>,
    }

    #[async_trait::async_trait]
    impl Executor for StreamingProbe {
        fn is_ready(&self) -> bool {
            self.shutdown_calls.load(Ordering::Acquire) == 0
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
            Ok(())
        }
    }

    #[async_trait::async_trait]
    impl GenerationExecutor for StreamingProbe {
        fn context_window(&self) -> usize {
            32
        }

        async fn generate(
            &self,
            _: GenerateInput,
            _: RequestContext,
            cancel: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            self.generation_calls.fetch_add(1, Ordering::AcqRel);
            *self.cancel.lock().unwrap() = Some(cancel);
            self.started.notify_one();
            Ok(Box::pin(async_stream::stream! {
                yield Ok(GenerationEvent::Started {
                    id: crate::RequestId::new(),
                });
                std::future::pending::<()>().await;
            }))
        }
    }

    #[tokio::test]
    async fn serve_bind_failure_leaves_engine_shutdown_to_caller() {
        let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let http = HttpConfig::new(
            occupied.local_addr().unwrap(),
            None,
            HttpConfig::default().max_request_bytes(),
        )
        .unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = Arc::new(crate::engine::test_support::engine(
            EngineConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        ));
        assert!(engine.is_ready());
        let result = serve(Arc::clone(&engine), http, ProcessingConfig::default()).await;
        assert!(matches!(
            result,
            Err(error) if error.status() == StatusCode::INTERNAL_SERVER_ERROR
        ));
        assert_eq!(calls.load(Ordering::Acquire), 0);
        assert!(engine.is_ready());
        engine.shutdown().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
        assert!(!engine.is_ready());
    }

    #[test]
    fn construction_rejects_unauthenticated_network_binds() {
        assert!(matches!(
            HttpConfig::new("0.0.0.0:0".parse().unwrap(), None, 1024),
            Err(EngineError::Config(_))
        ));
    }

    #[tokio::test]
    async fn missing_api_key_failure_leaves_engine_shutdown_to_caller() {
        let calls = Arc::new(AtomicUsize::new(0));
        let engine = Arc::new(crate::engine::test_support::engine(
            EngineConfig::default(),
            Arc::new(ShutdownProbe(calls.clone())),
        ));
        let http = http_config(
            "0.0.0.0:8000",
            Some(format!("UNSET_OPT_SERVE_KEY_{}", std::process::id())),
            1024,
        );
        assert!(matches!(
            serve(Arc::clone(&engine), http, ProcessingConfig::default()).await,
            Err(error) if error.status() == StatusCode::INTERNAL_SERVER_ERROR
        ));
        assert_eq!(calls.load(Ordering::Acquire), 0);
        assert!(engine.is_ready());
        engine.shutdown().await.unwrap();
        assert_eq!(calls.load(Ordering::Acquire), 1);
    }

    #[test]
    fn authentication_is_required_for_network_binds() {
        let loopback = http_config("127.0.0.1:8000", None, 1024);
        assert!(auth_state(&loopback).unwrap().api_key_hash.is_none());

        assert!(matches!(
            HttpConfig::new("0.0.0.0:8000".parse().unwrap(), None, 1024),
            Err(EngineError::Config(_))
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

    #[tokio::test]
    async fn auth_middleware_checks_protected_routes_and_exempts_health_routes() {
        let key_name = format!("FURIOSA_OPT_SERVE_TEST_API_KEY_{}", std::process::id());
        let previous = std::env::var_os(&key_name);
        // This unique variable is read only while `bind` resolves its configuration.
        unsafe { std::env::set_var(&key_name, "secret") };
        let _restore_env = EnvVarRestore {
            name: key_name.clone(),
            previous,
        };
        let engine = Arc::new(crate::engine::test_support::engine(
            EngineConfig::default(),
            Arc::new(ShutdownProbe(Arc::new(AtomicUsize::new(0)))),
        ));
        let config = http_config("127.0.0.1:0", Some(key_name), 16 * 1024 * 1024);
        let state = Arc::new(HttpState::without_text(Arc::clone(&engine)));
        let (listener, app, _) = bind_with_test_state(state, config).await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel();
        let server = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_receiver.await;
            })
            .into_future();
        let server = tokio::spawn(server);
        let client = reqwest::Client::new();

        let missing = client
            .get(format!("http://{address}/v1/models"))
            .send()
            .await
            .unwrap();
        assert_eq!(missing.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(missing.headers()[header::WWW_AUTHENTICATE], "Bearer");
        let wrong = client
            .get(format!("http://{address}/v1/models"))
            .bearer_auth("wrong")
            .send()
            .await
            .unwrap();
        assert_eq!(wrong.status(), StatusCode::UNAUTHORIZED);
        assert_eq!(wrong.headers()[header::WWW_AUTHENTICATE], "Bearer");
        let valid = client
            .get(format!("http://{address}/metrics"))
            .bearer_auth("secret")
            .send()
            .await
            .unwrap();
        assert_eq!(valid.status(), StatusCode::OK);

        for path in ["/health", "/ready"] {
            let response = client
                .get(format!("http://{address}{path}"))
                .send()
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }

        stop_sender.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        engine.shutdown().await.unwrap();
    }

    struct EnvVarRestore {
        name: String,
        previous: Option<std::ffi::OsString>,
    }

    impl Drop for EnvVarRestore {
        fn drop(&mut self) {
            if let Some(previous) = &self.previous {
                unsafe { std::env::set_var(&self.name, previous) };
            } else {
                unsafe { std::env::remove_var(&self.name) };
            }
        }
    }

    #[tokio::test]
    async fn production_router_returns_413_for_request_over_body_limit() {
        let engine = Arc::new(crate::engine::test_support::engine(
            EngineConfig::default(),
            Arc::new(ShutdownProbe(Arc::new(AtomicUsize::new(0)))),
        ));
        let config = http_config("127.0.0.1:0", None, 128);
        let state = Arc::new(HttpState::without_text(Arc::clone(&engine)));
        let (listener, app, _) = bind_with_test_state(state, config).await.unwrap();
        let address = listener.local_addr().unwrap();
        let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel();
        let server = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_receiver.await;
            })
            .into_future();
        let server = tokio::spawn(server);

        let response = reqwest::Client::new()
            .post(format!("http://{address}/v1/native/generate"))
            .header("content-type", "application/json")
            .body(r#"{"model":"transport-fixture","prompt":{"kind":"text","value":"x"}}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UNPROCESSABLE_ENTITY);
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["error"]["type"], "unsupported_operation");

        let response = reqwest::Client::new()
            .post(format!("http://{address}/v1/native/generate"))
            .header("content-type", "application/json")
            .body(format!(
                r#"{{"model":"transport-fixture","prompt":"{}"}}"#,
                "x".repeat(160)
            ))
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::PAYLOAD_TOO_LARGE);
        let body: serde_json::Value = response.json().await.unwrap();
        assert_eq!(body["error"]["type"], "request_too_large");

        stop_sender.send(()).unwrap();
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        engine.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn graceful_http_shutdown_drains_response_body_before_engine_shutdown() {
        let executor = Arc::new(StreamingProbe::default());
        let engine = Arc::new(crate::engine::test_support::engine(
            EngineConfig::default(),
            executor.clone(),
        ));
        let state = Arc::new(HttpState::with_test_text(
            Arc::clone(&engine),
            "transport-fixture",
        ));
        let (listener, app, _) =
            bind_with_test_state(state, http_config("127.0.0.1:0", None, 16 * 1024 * 1024))
                .await
                .unwrap();
        let address = listener.local_addr().unwrap();
        let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel();
        let server = axum::serve(listener, app)
            .with_graceful_shutdown(async {
                let _ = stop_receiver.await;
            })
            .into_future();
        let mut server = tokio::spawn(server);
        let response = reqwest::Client::new()
            .post(format!("http://{address}/v1/native/generate"))
            .header("content-type", "application/json")
            .body(
                r#"{"model":"transport-fixture","prompt":{"kind":"text","value":"hello"},"max_output_tokens":1}"#,
            )
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        executor.started.notified().await;

        stop_sender.send(()).unwrap();
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut server)
                .await
                .is_err()
        );
        assert!(!server.is_finished());
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 0);

        drop(response);
        tokio::time::timeout(Duration::from_secs(5), server)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert!(
            executor
                .cancel
                .lock()
                .unwrap()
                .as_ref()
                .unwrap()
                .is_cancelled()
        );
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 0);

        engine.shutdown().await.unwrap();
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 1);
        assert_eq!(executor.generation_calls.load(Ordering::Acquire), 1);
    }

    #[cfg(backend = "npu")]
    mod npu_tests {
        use crate::{Engine, EngineConfig, HttpConfig};
        use furiosa_opt_std::prelude::Topology;
        use reqwest::{Client, StatusCode};
        use serde_json::{Value, json};
        use std::time::Duration;
        use std::{future::IntoFuture, sync::Arc};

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
            let engine = Arc::new(
                Engine::new_with_devices(config(chips), vec![device])
                    .await
                    .expect("the pinned Qwen3 HTTP model loads"),
            );
            let http = super::http_config("127.0.0.1:0", None, 16 * 1024 * 1024);
            let (listener, app, _metrics) = super::bind(
                Arc::clone(&engine),
                http,
                crate::ProcessingConfig::default(),
            )
            .await
            .expect("the HTTP listener starts");
            let address = listener.local_addr().unwrap();
            let (stop_sender, stop_receiver) = tokio::sync::oneshot::channel();
            let client = Client::builder()
                .timeout(Duration::from_secs(120))
                .build()
                .unwrap();
            // Exercise the bound production router with an explicit test-owned shutdown signal.
            let server = axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    let _ = stop_receiver.await;
                })
                .into_future();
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

        fn config(chips: Vec<usize>) -> EngineConfig {
            let fixtures: Value =
                serde_json::from_str(include_str!("../../tests/serving_processor_fixtures.json"))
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
