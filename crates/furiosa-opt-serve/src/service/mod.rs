//! Typed serving-engine API, independent of the bundled HTTP server.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{config::ServeConfig, execution::ModelInfo};

mod benchmark;
mod builder;
mod control;
mod dispatch;
mod executors;
mod inspection;
mod tool_call;
pub use benchmark::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    LatencySummary,
};
pub use builder::ServingEngineBuilder;

pub use crate::ports::GenerationStream;
pub(crate) use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

/// Typed serving tasks, admission, scheduling, routing, cancellation, and lifecycle.
///
/// Clones share one engine. Call [`Self::shutdown`] to close admission and drain accepted work
/// before releasing model/cache resources. HTTP listener and route ownership belongs to
/// [`crate::HttpServer`].
#[derive(Clone)]
pub struct ServingEngine {
    inner: Arc<ServeInner>,
}

struct ServeInner {
    config: ServeConfig,
    model_info: BTreeMap<String, ModelInfo>,
    executors: BTreeMap<String, TaskExecutors>,
    accepting: AtomicBool,
    shutdown_complete: tokio::sync::Mutex<bool>,
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    pub(crate) fn engine(
        mut config: ServeConfig,
        executor: Arc<dyn GenerationExecutor>,
    ) -> ServingEngine {
        if config.models.is_empty() {
            config.models.push(
                serde_json::from_value(serde_json::json!({
                    "alias": "transport-fixture", "checkpoint": "transport-fixture",
                }))
                .unwrap(),
            );
        }
        assert_eq!(config.models.len(), 1);
        assert_eq!(config.models[0].alias, "transport-fixture");
        let mut tasks = TaskExecutors::default();
        tasks
            .register(
                "transport-fixture",
                ExecutorRegistration::Generate(executor),
            )
            .unwrap();
        ServingEngine {
            inner: Arc::new(ServeInner {
                config,
                model_info: BTreeMap::new(),
                executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(false),
            }),
        }
    }
}
