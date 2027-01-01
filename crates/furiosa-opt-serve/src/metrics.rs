//! Recorder ownership and task observations shared by transports, service, and workers.

use crate::ServeError;
use crate::telemetry::replica_load::{
    KV_CACHE_BLOCK_SIZE_TOKENS_HELP, KV_CACHE_BLOCK_SIZE_TOKENS_METRIC,
    KV_CACHE_BLOCKS_CAPACITY_HELP, KV_CACHE_BLOCKS_CAPACITY_METRIC, KV_CACHE_BLOCKS_RESIDENT_HELP,
    KV_CACHE_BLOCKS_RESIDENT_METRIC, KV_CACHE_USAGE_RATIO_HELP, KV_CACHE_USAGE_RATIO_METRIC,
    REPLICA_QUEUED_REQUESTS_HELP, REPLICA_QUEUED_REQUESTS_METRIC, REPLICA_RESERVED_TOKENS_HELP,
    REPLICA_RESERVED_TOKENS_METRIC, REPLICA_RUNNING_REQUESTS_HELP, REPLICA_RUNNING_REQUESTS_METRIC,
    ReplicaLoad,
};
use metrics_exporter_prometheus::{PrometheusBuilder, PrometheusHandle};
use std::{
    collections::BTreeMap,
    sync::{Mutex, OnceLock},
    time::Instant,
};

static PROMETHEUS_HANDLE: OnceLock<Result<PrometheusHandle, String>> = OnceLock::new();
static REPLICA_LOADS: OnceLock<Mutex<BTreeMap<(String, String), ReplicaLoad>>> = OnceLock::new();
static KV_CACHE_BLOCK_SIZES: OnceLock<Mutex<BTreeMap<(String, String), usize>>> = OnceLock::new();

fn replica_loads() -> &'static Mutex<BTreeMap<(String, String), ReplicaLoad>> {
    REPLICA_LOADS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn kv_cache_block_sizes() -> &'static Mutex<BTreeMap<(String, String), usize>> {
    KV_CACHE_BLOCK_SIZES.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn write_replica_load(model: &str, group: &str, load: ReplicaLoad) {
    metrics::gauge!(REPLICA_QUEUED_REQUESTS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.queued_requests as f64);
    metrics::gauge!(REPLICA_RUNNING_REQUESTS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.running_requests as f64);
    metrics::gauge!(REPLICA_RESERVED_TOKENS_METRIC, "model" => model.to_owned(), "dp_group" => group.to_owned())
        .set(load.reserved_tokens.unwrap_or_default() as f64);
}

/// Record the generation scheduler's live queue and active sequence counts for one DP group.
pub(crate) fn record_scheduler_replica_load(
    model: &str,
    group: usize,
    queued_requests: usize,
    running_requests: usize,
) {
    let key = (model.to_owned(), group.to_string());
    let mut loads = replica_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let load = loads.entry(key.clone()).or_default();
    load.queued_requests = u64::try_from(queued_requests).unwrap_or(u64::MAX);
    load.running_requests = u64::try_from(running_requests).unwrap_or(u64::MAX);
    let load = *load;
    drop(loads);
    write_replica_load(&key.0, &key.1, load);
}

/// Record the live prompt and generated-token reservation held by one DP group.
pub(crate) fn record_reserved_replica_tokens(model: &str, group: usize, reserved_tokens: usize) {
    let key = (model.to_owned(), group.to_string());
    let mut loads = replica_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let load = loads.entry(key.clone()).or_default();
    load.reserved_tokens = Some(u64::try_from(reserved_tokens).unwrap_or(u64::MAX));
    let load = *load;
    drop(loads);
    write_replica_load(&key.0, &key.1, load);
}

/// Record the native token quantum used by one llm-d event publisher.
pub(crate) fn record_kv_cache_block_size_tokens(model: &str, group: usize, block_size: usize) {
    let key = (model.to_owned(), group.to_string());
    kv_cache_block_sizes()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(key.clone(), block_size);
    metrics::gauge!(
        KV_CACHE_BLOCK_SIZE_TOKENS_METRIC,
        "model" => key.0,
        "dp_group" => key.1
    )
    .set(block_size as f64);
}

/// Reapply replica gauges after a recorder is installed or before a scrape.
pub(crate) fn refresh_replica_load_metrics() {
    let loads = replica_loads()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .map(|((model, group), load)| (model.clone(), group.clone(), *load))
        .collect::<Vec<_>>();
    for (model, group, load) in loads {
        write_replica_load(&model, &group, load);
    }
    let block_sizes = kv_cache_block_sizes()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .iter()
        .map(|((model, group), block_size)| (model.clone(), group.clone(), *block_size))
        .collect::<Vec<_>>();
    for (model, group, block_size) in block_sizes {
        metrics::gauge!(
            KV_CACHE_BLOCK_SIZE_TOKENS_METRIC,
            "model" => model,
            "dp_group" => group
        )
        .set(block_size as f64);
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
            metrics::describe_gauge!(REPLICA_QUEUED_REQUESTS_METRIC, REPLICA_QUEUED_REQUESTS_HELP);
            metrics::describe_gauge!(
                REPLICA_RUNNING_REQUESTS_METRIC,
                REPLICA_RUNNING_REQUESTS_HELP
            );
            metrics::describe_gauge!(REPLICA_RESERVED_TOKENS_METRIC, REPLICA_RESERVED_TOKENS_HELP);
            metrics::describe_gauge!(
                KV_CACHE_BLOCKS_CAPACITY_METRIC,
                KV_CACHE_BLOCKS_CAPACITY_HELP
            );
            metrics::describe_gauge!(
                KV_CACHE_BLOCKS_RESIDENT_METRIC,
                KV_CACHE_BLOCKS_RESIDENT_HELP
            );
            metrics::describe_gauge!(KV_CACHE_USAGE_RATIO_METRIC, KV_CACHE_USAGE_RATIO_HELP);
            metrics::describe_gauge!(
                KV_CACHE_BLOCK_SIZE_TOKENS_METRIC,
                KV_CACHE_BLOCK_SIZE_TOKENS_HELP
            );
            refresh_replica_load_metrics();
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
    refresh_replica_load_metrics();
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
        let model = "replica-metrics-test";
        record_scheduler_replica_load(model, 7, 2, 3);
        record_reserved_replica_tokens(model, 7, 1536);

        let load = replica_loads()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get(&(model.to_owned(), "7".to_owned()))
            .copied()
            .unwrap();
        assert_eq!(load, ReplicaLoad::new(2, 3, Some(1536)));
    }
}
