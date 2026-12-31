//! Typed serving-engine API, independent of the bundled HTTP server.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{config::ServingEngineConfig, cpu::CpuWorkLimiter, execution::ModelInfo};

mod benchmark;
mod control;
mod dispatch;
mod executors;
mod inspection;
mod start;
mod tool_call;
pub use crate::ports::GenerationStream;
pub(crate) use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
pub use benchmark::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    LatencySummary,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

/// Typed serving tasks, admission, scheduling, routing, cancellation, and lifecycle.
///
/// HTTP route tasks share this engine's state internally. Call [`Self::shutdown`] to close
/// admission and drain accepted work before releasing model/cache resources. HTTP listener
/// ownership belongs to [`crate::HttpServer`].
pub struct ServingEngine {
    inner: Arc<ServeInner>,
}

impl ServingEngine {
    pub(crate) fn shared(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }

    pub(crate) fn cpu_workers(&self) -> CpuWorkLimiter {
        self.inner.cpu_workers.clone()
    }
}

struct ServeInner {
    config: ServingEngineConfig,
    model_info: BTreeMap<String, ModelInfo>,
    executors: BTreeMap<String, TaskExecutors>,
    cpu_workers: CpuWorkLimiter,
    accepting: AtomicBool,
    shutdown_complete: tokio::sync::Mutex<crate::lifecycle::ShutdownState>,
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    pub(crate) fn engine(
        config: ServingEngineConfig,
        executor: Arc<dyn GenerationExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Generate(executor))
    }

    pub(crate) fn video_engine(
        config: ServingEngineConfig,
        executor: Arc<dyn VideoGenerationExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Video(executor))
    }

    fn engine_with_registration(
        mut config: ServingEngineConfig,
        registration: ExecutorRegistration,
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
        tasks.register("transport-fixture", registration).unwrap();
        let cpu_workers = CpuWorkLimiter::new(config.limits.cpu_workers);
        ServingEngine {
            inner: Arc::new(ServeInner {
                config,
                model_info: BTreeMap::new(),
                executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
                cpu_workers,
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(
                    crate::lifecycle::ShutdownState::Running,
                ),
            }),
        }
    }
}
