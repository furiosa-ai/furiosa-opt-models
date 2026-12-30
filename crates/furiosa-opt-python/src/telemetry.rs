//! Python access to metric names owned by the shared telemetry contract.

use furiosa_opt_models::telemetry::replica_load as contract;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        replica_load_metric_names,
        module
    )?)?;
    Ok(())
}

/// The canonical queued, running, reserved-token, and cache-ratio metric names.
#[gen_stub_pyfunction(module = "furiosa_opt_models.telemetry")]
#[pyfunction]
fn replica_load_metric_names() -> (&'static str, &'static str, &'static str, &'static str)
{
    (
        contract::REPLICA_QUEUED_REQUESTS_METRIC,
        contract::REPLICA_RUNNING_REQUESTS_METRIC,
        contract::REPLICA_RESERVED_TOKENS_METRIC,
        contract::KV_CACHE_USAGE_RATIO_METRIC,
    )
}
