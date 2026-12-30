//! Typed Rust API for configuring, running, inspecting, and benchmarking the service.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{
    catalog::Catalog, config::ServeConfig, execution::EngineModelInfo, media::MediaUrlFetcher,
};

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
    catalog: Catalog,
    engine_models: BTreeMap<String, EngineModelInfo>,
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
