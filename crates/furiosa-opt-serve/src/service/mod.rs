//! Typed Rust API for configuring, running, inspecting, and benchmarking the service.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{config::ServeConfig, execution::ModelInfo, media::MediaUrlFetcher};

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
pub use builder::ServeEngineBuilder;

pub use crate::ports::GenerationStream;
pub(crate) use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

#[derive(Clone)]
pub struct ServeEngine {
    inner: Arc<ServeInner>,
}

struct ServeInner {
    config: ServeConfig,
    model_info: BTreeMap<String, ModelInfo>,
    executors: BTreeMap<String, TaskExecutors>,
    media_url_fetchers: BTreeMap<String, MediaUrlFetcher>,
    accepting: AtomicBool,
    shutdown_complete: tokio::sync::Mutex<bool>,
}

impl ServeEngine {
    pub(crate) fn configuration(&self) -> &ServeConfig {
        &self.inner.config
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    pub(crate) fn engine(
        mut config: ServeConfig,
        executor: Arc<dyn GenerationExecutor>,
    ) -> ServeEngine {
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
        ServeEngine {
            inner: Arc::new(ServeInner {
                config,
                model_info: BTreeMap::new(),
                executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
                media_url_fetchers: BTreeMap::new(),
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(false),
            }),
        }
    }
}
