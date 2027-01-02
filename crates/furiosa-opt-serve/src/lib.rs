//! HTTP and protocol adapters for the typed, transport- and codec-independent `furiosa-opt-engine` API.

pub(crate) use furiosa_opt_engine::{
    Engine, EngineConfig, EngineError, FinishReason, GenerationStream, InspectionModel,
    ModelConfig, ModelControl, ModelControlResponse, RequestContext, RequestId, RequestLimits,
    RequestMetadata, ServiceRequest, ServiceResponse, TopologyInfo, checkpoint, config, engine,
    lifecycle, ports, profiles, request, tasks,
};

pub mod codec;
pub mod http;
mod metrics;
pub mod processing_config;
pub mod processor;
pub mod protocol;
pub mod text;

pub use codec::{EncodeItem, MediaInput, VideoFrame};
pub use http::{HttpConfig, HttpError, serve};
pub use processing_config::{ModelProcessingConfig, ProcessingConfig, ProcessingInputLimits};
pub use text::TextProcessors;

pub(crate) struct ServeState {
    pub(crate) engine: std::sync::Arc<furiosa_opt_engine::Engine>,
    pub(crate) text_processors: text::TextProcessors,
    pub(crate) media_processors: processor::MediaProcessors,
    pub(crate) input_limits: ProcessingInputLimits,
}

impl ServeState {
    pub(crate) async fn new(
        engine: std::sync::Arc<furiosa_opt_engine::Engine>,
        config: &ProcessingConfig,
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
    pub(crate) fn without_text(engine: std::sync::Arc<furiosa_opt_engine::Engine>) -> Self {
        Self {
            engine,
            text_processors: text::TextProcessors::default(),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_text(
        engine: std::sync::Arc<furiosa_opt_engine::Engine>,
        alias: &str,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            engine,
            text_processors: text::TextProcessors::with_test_model(alias),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_test_processing_model(
        engine: std::sync::Arc<furiosa_opt_engine::Engine>,
        alias: &str,
        model_config: ModelProcessingConfig,
    ) -> std::sync::Arc<Self> {
        std::sync::Arc::new(Self {
            engine,
            text_processors: text::TextProcessors::with_test_model_config(alias, model_config),
            media_processors: processor::MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        })
    }
}

impl std::ops::Deref for ServeState {
    type Target = furiosa_opt_engine::Engine;

    fn deref(&self) -> &Self::Target {
        &self.engine
    }
}
