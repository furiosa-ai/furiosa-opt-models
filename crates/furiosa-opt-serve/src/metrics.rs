//! Recorder ownership and task observations shared by transports, service, and workers.

use crate::ServeError;
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use std::{sync::OnceLock, time::Instant};

static PROMETHEUS_HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();

pub(crate) fn record_task_input_tokens(task: &'static str, prompt_tokens: usize) {
    metrics::counter!("opt_serve_task_input_tokens_total", "task" => task)
        .increment(prompt_tokens as u64);
}

pub(crate) fn prometheus_handle() -> Result<PrometheusHandle, ServeError> {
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

pub(crate) fn record_task_outcome<T>(
    task: &'static str,
    started: Instant,
    result: &Result<T, ServeError>,
) {
    let outcome = match result {
        Ok(_) => "success",
        Err(ServeError::InvalidRequest(_)) => "invalid_request",
        Err(ServeError::Unsupported(_)) => "unsupported",
        Err(ServeError::RequestTooLarge(_)) => "request_too_large",
        Err(ServeError::Capacity(_)) => "capacity",
        Err(ServeError::Timeout) => "timeout",
        Err(ServeError::Cancelled) => "cancelled",
        Err(ServeError::NotFound(_)) => "not_found",
        Err(ServeError::ModelUnavailable(_)) => "unavailable",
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
