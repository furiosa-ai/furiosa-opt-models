//! HTTP server for OpenAI-compatible and native task routes over Furiosa model executors.

pub(crate) use furiosa_opt_engine::{
    EngineConfig, EngineError, FinishReason, GenerationStream, InspectionModel, ModelConfig,
    ModelControl, ModelControlResponse, RequestContext, RequestId, RequestLimits, RequestMetadata,
    ServiceRequest, ServiceResponse, ServingEngine, TopologyInfo, checkpoint, config, engine,
    lifecycle, ports, profiles, request, tasks,
};

pub mod benchmark;
pub mod codec;
pub mod http;
mod metrics;
pub mod processor;
pub mod protocol;
pub mod serve_config;
pub mod text;

pub use benchmark::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
};
pub use codec::{EncodeItem, MediaInput, VideoFrame};
pub use http::{HttpServerConfig, serve};
pub use serve_config::{ServeConfig, ServeInputLimits, ServeModelConfig};
pub use text::TextProcessors;

pub(crate) struct ServeState {
    pub(crate) engine: std::sync::Arc<furiosa_opt_engine::ServingEngine>,
    pub(crate) text_processors: text::TextProcessors,
    pub(crate) media_processors: processor::MediaProcessors,
    pub(crate) input_limits: ServeInputLimits,
}

impl ServeState {
    pub(crate) async fn new(
        engine: std::sync::Arc<furiosa_opt_engine::ServingEngine>,
        config: &ServeConfig,
    ) -> Result<Self, EngineError> {
        let text_processors = text::TextProcessors::load(&engine, config).await?;
        let media_processors = processor::MediaProcessors::load(&engine).await?;
        Ok(Self {
            engine,
            text_processors,
            media_processors,
            input_limits: config.input_limits().clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn without_text(engine: std::sync::Arc<furiosa_opt_engine::ServingEngine>) -> Self {
        Self {
            engine,
            text_processors: text::TextProcessors::default(),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ServeInputLimits::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_text(
        engine: std::sync::Arc<furiosa_opt_engine::ServingEngine>,
        alias: &str,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            engine,
            text_processors: text::TextProcessors::with_test_model(alias),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ServeInputLimits::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_test_serve_model(
        engine: std::sync::Arc<furiosa_opt_engine::ServingEngine>,
        alias: &str,
        model_config: ServeModelConfig,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            engine,
            text_processors: text::TextProcessors::with_test_model_config(alias, model_config),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ServeInputLimits::default(),
        })
    }
}

impl std::ops::Deref for ServeState {
    type Target = furiosa_opt_engine::ServingEngine;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}
