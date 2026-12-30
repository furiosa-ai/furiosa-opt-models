//! Recorder ownership and task observations shared by transports, service, and workers.

use crate::ServeError;
use furiosa_opt_models::serving::routing::{
    KV_CACHE_USAGE_RATIO_HELP, KV_CACHE_USAGE_RATIO_METRIC, QUEUED_REQUESTS_HELP,
    QUEUED_REQUESTS_METRIC, RESERVED_TOKENS_HELP, RESERVED_TOKENS_METRIC, RUNNING_REQUESTS_HELP,
    RUNNING_REQUESTS_METRIC, RoutingLoad,
};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::Instant,
};

static PROMETHEUS_HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();
static ROUTING_LOADS: OnceLock<Mutex<BTreeMap<(String, String), RoutingLoad>>> = OnceLock::new();

fn routing_loads() -> &'static Mutex<BTreeMap<(String, String), RoutingLoad>> {
    ROUTING_LOADS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn write_routing_load(model: &str, group: &str, load: RoutingLoad) {
    metrics::gauge!(QUEUED_REQUESTS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.queued_requests as f64);
    metrics::gauge!(RUNNING_REQUESTS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.running_requests as f64);
    metrics::gauge!(RESERVED_TOKENS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.reserved_tokens as f64);
}

/// Record the generation scheduler's live queue and active sequence counts for one DP group.
pub(crate) fn record_scheduler_routing_load(
    model: &str,
    group: usize,
    queued_requests: usize,
    running_requests: usize,
) {
    let key = (model.to_owned(), group.to_string());
    let mut loads = routing_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let load = loads.entry(key.clone()).or_default();
    load.queued_requests = u64::try_from(queued_requests).unwrap_or(u64::MAX);
    load.running_requests = u64::try_from(running_requests).unwrap_or(u64::MAX);
    let load = *load;
    drop(loads);
    write_routing_load(&key.0, &key.1, load);
}

/// Record the live prompt and generated-token reservation held by one DP group.
pub(crate) fn record_reserved_routing_tokens(model: &str, group: usize, reserved_tokens: usize) {
    let key = (model.to_owned(), group.to_string());
    let mut loads = routing_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let load = loads.entry(key.clone()).or_default();
    load.reserved_tokens = u64::try_from(reserved_tokens).unwrap_or(u64::MAX);
    let load = *load;
    drop(loads);
    write_routing_load(&key.0, &key.1, load);
}

/// Reapply the current routing gauges after a recorder is installed or before a scrape.
pub(crate) fn refresh_routing_load_metrics() {
    let loads = routing_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .map(|((model, group), load)| (model.clone(), group.clone(), *load))
        .collect::<Vec<_>>();
    for (model, group, load) in loads {
        write_routing_load(&model, &group, load);
    }
}

pub(crate) fn record_task_input_tokens(task: &'static str, prompt_tokens: usize) {
    metrics::counter!("opt_serve_task_input_tokens_total", "task" => task)
        .increment(prompt_tokens as u64);
}

pub(crate) fn prometheus_handle() -> Result<PrometheusHandle, ServeError> {
    PROMETHEUS_HANDLE
        .get_or_init(|| {
            let handle = PrometheusBuilder::new()
                .install_recorder()
                .map_err(|error| error.to_string())?;
            metrics::describe_gauge!(QUEUED_REQUESTS_METRIC, QUEUED_REQUESTS_HELP);
            metrics::describe_gauge!(RUNNING_REQUESTS_METRIC, RUNNING_REQUESTS_HELP);
            metrics::describe_gauge!(RESERVED_TOKENS_METRIC, RESERVED_TOKENS_HELP);
            metrics::describe_gauge!(KV_CACHE_USAGE_RATIO_METRIC, KV_CACHE_USAGE_RATIO_HELP);
            refresh_routing_load_metrics();
            Ok(handle)
        })
        .as_ref()
        .map(Clone::clone)
        .map_err(|error| {
            ServeError::Internal(format!("failed to install Prometheus recorder: {error}"))
        })
}

pub(crate) fn try_prometheus_snapshot() -> Option<String> {
    let handle = prometheus_handle().ok()?;
    refresh_routing_load_metrics();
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scheduler_counts_and_token_reservations_are_independent() {
        let model = "routing-telemetry-test";
        record_scheduler_routing_load(model, 7, 2, 3);
        record_reserved_routing_tokens(model, 7, 1536);

        let load = routing_loads()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&(model.to_owned(), "7".to_owned()))
            .copied()
            .unwrap();
        assert_eq!(load, RoutingLoad::new(2, 3, 1536));
    }
}
