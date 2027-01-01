//! Recorder ownership and task observations shared by transports, service, and workers.

use crate::EngineError;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use std::{sync::OnceLock, time::Instant};

static PROMETHEUS_HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();

pub(crate) fn record_task_input_tokens(task: &'static str, prompt_tokens: usize) {
    metrics::counter!("opt_serve_task_input_tokens_total", "task" => task)
        .increment(prompt_tokens as u64);
}

/// Refresh the logical KV occupancy gauges for a server's metrics endpoint.
pub fn record_kv_cache_occupancy() {
    crate::execution::cache::record_kv_cache_occupancy();
}

pub fn prometheus_handle() -> Result<PrometheusHandle, EngineError> {
    PROMETHEUS_HANDLE
        .get_or_init(|| {
            PrometheusBuilder::new()
                .install_recorder()
                .map_err(|error| error.to_string())
        })
        .as_ref()
        .map(Clone::clone)
        .map_err(|error| {
            EngineError::Internal(format!("failed to install Prometheus recorder: {error}"))
        })
}

pub(crate) fn try_prometheus_snapshot() -> Option<String> {
    let handle = prometheus_handle().ok()?;
    handle.run_upkeep();
    Some(handle.render())
}

pub(crate) fn record_task_outcome<T>(
    task: &'static str,
    started: Instant,
    result: &Result<T, EngineError>,
) {
    let outcome = match result {
        Ok(_) => "success",
        Err(EngineError::InvalidRequest(_)) => "invalid_request",
        Err(EngineError::Unsupported(_)) => "unsupported",
        Err(EngineError::RequestTooLarge(_)) => "request_too_large",
        Err(EngineError::Capacity(_)) => "capacity",
        Err(EngineError::Timeout) => "timeout",
        Err(EngineError::Cancelled) => "cancelled",
        Err(EngineError::NotFound(_)) => "not_found",
        Err(EngineError::ModelUnavailable(_)) => "unavailable",
        Err(_) => "failed",
    };
    metrics::counter!("opt_serve_task_outcomes_total", "task" => task, "outcome" => outcome)
        .increment(1);
    metrics::histogram!(
        "opt_serve_non_stream_task_duration_seconds",
        "task" => task,
        "outcome" => outcome,
    )
    .record(started.elapsed().as_secs_f64());
}
