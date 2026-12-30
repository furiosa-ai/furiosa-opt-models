//! Python access to metric names owned by the serving contract.

use furiosa_opt_models::serving::replica_load as contract;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::gen_stub_pyfunction;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(
        opt_serve_replica_load_metric_names,
        module
    )?)?;
    Ok(())
}

/// The canonical opt-serve queued, running, reserved-token, and cache-ratio metric names.
#[gen_stub_pyfunction(module = "furiosa_opt_models.serving")]
#[pyfunction]
fn opt_serve_replica_load_metric_names() -> (&'static str, &'static str, &'static str, &'static str)
{
    (
        contract::QUEUED_REQUESTS_METRIC,
        contract::RUNNING_REQUESTS_METRIC,
        contract::RESERVED_TOKENS_METRIC,
        contract::KV_CACHE_USAGE_RATIO_METRIC,
    )
}
