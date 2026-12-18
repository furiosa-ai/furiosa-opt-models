//! The HTTP server binds the listener, authenticates requests, and records transport metrics.

use std::{
    net::SocketAddr,
    sync::OnceLock,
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
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;
use tower_http::trace::TraceLayer;

use crate::{config::read_api_key, error::ServeError, service::ServeEngine};

use super::{encode_media, health, native_generate, ready};
use crate::api::openai::{classify, embeddings, generate_video, models, rerank};

pub(crate) struct HttpServerConfig {
    pub(crate) bind: SocketAddr,
    pub(crate) max_request_bytes: usize,
    pub(crate) api_key_env: Option<String>,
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

static PROMETHEUS_HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();

pub(crate) async fn serve(engine: ServeEngine, config: HttpServerConfig) -> Result<(), ServeError> {
    let auth = auth_state(&config)?;
    let metrics = prometheus_handle()?;
    let upkeep_metrics = metrics.clone();
    let app = Router::new()
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/metrics", get(metrics_endpoint))
        .route("/v1/models", get(models))
        .route(
            "/v1/chat/completions",
            post(crate::api::openai::chat_completions),
        )
        .route("/v1/completions", post(crate::api::openai::completions))
        .route("/v1/native/generate", post(native_generate))
        .route("/v1/embeddings", post(embeddings))
        .route("/v1/rerank", post(rerank))
        .route("/classify", post(classify))
        .route("/v1/videos/sync", post(generate_video))
        .route("/v1/encode", post(encode_media))
        .layer(DefaultBodyLimit::max(config.max_request_bytes))
        .layer(TraceLayer::new_for_http())
        .layer(middleware::from_fn_with_state(auth, authenticate))
        .layer(middleware::from_fn(record_http_metrics))
        .layer(Extension(metrics))
        .with_state(engine);
    let listener = TcpListener::bind(config.bind).await?;
    let (upkeep_stop, upkeep_task) = spawn_prometheus_upkeep(upkeep_metrics);
    let result = axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await;
    upkeep_stop.cancel();
    let upkeep_result = upkeep_task
        .await
        .map_err(|error| ServeError::Internal(format!("Prometheus upkeep task failed: {error}")));
    match (result, upkeep_result) {
        (Ok(()), Ok(())) => Ok(()),
        (Err(server_error), Ok(())) => Err(ServeError::Transport(server_error.to_string())),
        (Ok(()), Err(upkeep_error)) => Err(upkeep_error),
        (Err(server_error), Err(upkeep_error)) => Err(ServeError::Internal(format!(
            "HTTP server failed: {server_error}; {upkeep_error}"
        ))),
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
    let Some(name) = config.api_key_env.as_deref() else {
        if !config.bind.ip().is_loopback() {
            return Err(ServeError::Config(
                "non-loopback bind requires api_key_env".into(),
            ));
        }
        return Ok(AuthState { api_key_hash: None });
    };
    let key = read_api_key(name)?;
    Ok(AuthState {
        api_key_hash: Some(Sha256::digest(key.as_bytes()).into()),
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

fn prometheus_handle() -> Result<PrometheusHandle, ServeError> {
    PROMETHEUS_HANDLE
        .get_or_init(|| {
            PrometheusBuilder::new()
                .install_recorder()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map(Clone::clone)
        .map_err(|error| {
            ServeError::Internal(format!("failed to install Prometheus recorder: {error}"))
        })
}

pub(crate) fn try_prometheus_snapshot() -> Option<String> {
    let handle = prometheus_handle().ok()?;
    handle.run_upkeep();
    Some(handle.render())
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
    use axum::http::HeaderMap;
    use sha2::{Digest, Sha256};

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
}

impl ServeEngine {
    pub async fn serve(self) -> Result<(), ServeError> {
        let config = HttpServerConfig {
            bind: self.configuration().bind,
            max_request_bytes: self.configuration().limits.max_request_bytes,
            api_key_env: self.configuration().api_key_env.clone(),
        };
        let server_result = serve(self.clone(), config).await;
        let shutdown_result = self.shutdown().await;
        server_result?;
        shutdown_result
    }
}
