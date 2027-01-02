//! HTTP listener and routes over the typed serving engine.

mod config;
mod routes;
mod server;

pub use config::HttpConfig;
pub use routes::HttpError;
pub use server::serve;

use routes::{encode, model_control, native_generate, ready};

use std::sync::Arc;

use crate::{
    Engine, EngineError, ModelProcessingConfig, ProcessingConfig, ProcessingInputLimits,
    processor::MediaProcessors, text::TextProcessors,
};

/// HTTP-specific processors and the caller-owned serving engine shared by route handlers.
pub(crate) struct HttpState {
    pub(crate) engine: Arc<Engine>,
    pub(crate) text_processors: TextProcessors,
    pub(crate) media_processors: MediaProcessors,
    pub(crate) input_limits: ProcessingInputLimits,
}

impl HttpState {
    pub(crate) async fn new(
        engine: Arc<Engine>,
        config: &ProcessingConfig,
    ) -> Result<Self, EngineError> {
        let text_processors = TextProcessors::load(&engine, config).await?;
        let media_processors = MediaProcessors::load(&engine).await?;
        Ok(Self {
            engine,
            text_processors,
            media_processors,
            input_limits: config.input_limits().clone(),
        })
    }

    #[cfg(test)]
    pub(crate) fn without_text(engine: Arc<Engine>) -> Self {
        Self {
            engine,
            text_processors: TextProcessors::default(),
            media_processors: MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        }
    }

    #[cfg(test)]
    pub(crate) fn with_test_text(engine: Arc<Engine>, alias: &str) -> Arc<Self> {
        Arc::new(Self {
            engine,
            text_processors: TextProcessors::with_test_model(alias),
            media_processors: MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        })
    }

    #[cfg(test)]
    pub(crate) fn with_test_processing_model(
        engine: Arc<Engine>,
        alias: &str,
        model_config: ModelProcessingConfig,
    ) -> Arc<Self> {
        Arc::new(Self {
            engine,
            text_processors: TextProcessors::with_test_model_config(alias, model_config),
            media_processors: MediaProcessors::default(),
            input_limits: ProcessingInputLimits::default(),
        })
    }
}
pub(crate) use routes::{
    keep_http_state_alive, no_cache_response, parse_json, relay_generation_stream,
};
