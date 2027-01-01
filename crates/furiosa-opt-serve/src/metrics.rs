//! Prometheus recorder setup shared by the HTTP listener and engine task metrics.

pub(crate) use furiosa_opt_engine::metrics::prometheus_handle;

pub(crate) fn try_prometheus_snapshot() -> Option<String> {
    let handle = prometheus_handle().ok()?;
    handle.run_upkeep();
    Some(handle.render())
}

pub(crate) fn record_kv_cache_occupancy() {
    furiosa_opt_engine::metrics::record_kv_cache_occupancy();
}
