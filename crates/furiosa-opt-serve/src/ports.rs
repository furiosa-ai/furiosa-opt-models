//! Task executor contracts independent of service composition and implementations.

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use tokio_util::sync::CancellationToken;

use crate::{
    error::ServeError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestContext, RerankInput,
        RerankResponse, VideoGenerationInput, VideoGenerationResponse,
    },
};

/// Readiness and shutdown belong to the executor that owns the workers.
#[async_trait]
pub(crate) trait Executor: Send + Sync + 'static {
    fn is_ready(&self) -> bool;
    /// Stop admission and drain accepted work before returning, including on error.
    /// Repeated calls must be idempotent and may wait for the same completed drain.
    async fn shutdown(&self) -> Result<(), ServeError>;
}

pub type GenerationStream =
    Pin<Box<dyn Stream<Item = Result<GenerationEvent, ServeError>> + Send + 'static>>;

/// A model that runs generation requests through the shared Rust service path.
#[async_trait]
pub(crate) trait GenerationExecutor: Executor {
    fn context_window(&self) -> usize;

    /// Render and tokenize a request without admitting it to device work.
    ///
    /// External routers use this only when they must hash the exact prompt
    /// representation consumed by this executor. Non-native executors may
    /// leave the default unsupported.
    async fn prepare_prompt(&self, _input: GenerateInput) -> Result<Vec<u32>, ServeError> {
        Err(ServeError::Unsupported(
            "this generation executor does not expose prompt tokenization".into(),
        ))
    }

    /// Return the canonical external cache salt for this loaded model and request identity.
    fn external_cache_salt(
        &self,
        _tenant: Option<&str>,
        _adapter: Option<&str>,
    ) -> Result<String, ServeError> {
        Err(ServeError::Unsupported(
            "this generation executor does not expose an external cache identity".into(),
        ))
    }

    /// Return true only if each call honors `context.choice_index()` on choice-scoped events.
    fn supports_choice_fanout(&self) -> bool {
        false
    }

    /// Generate one completion and tag every choice-scoped event with `context.choice_index()`.
    async fn generate(
        &self,
        input: GenerateInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<GenerationStream, ServeError>;
}

/// A hidden-output decoder that pools or returns token embeddings.
#[async_trait]
pub(crate) trait EmbeddingExecutor: Executor {
    async fn embed(
        &self,
        input: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError>;
}

/// A model that runs native image, audio, or video encoding requests.
#[async_trait]
pub(crate) trait EncodeExecutor: Executor {
    async fn encode(
        &self,
        input: EncodeInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EncodeResponse, ServeError>;
}

/// A model that scores one query against its candidate documents.
#[async_trait]
pub(crate) trait RerankExecutor: Executor {
    async fn rerank(
        &self,
        input: RerankInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<RerankResponse, ServeError>;
}

/// A model that scores texts against one immutable, profile-declared label set.
#[async_trait]
pub(crate) trait ClassificationExecutor: Executor {
    /// Return labels in the profile's stable output order.
    fn labels(&self) -> &[String];

    async fn classify(
        &self,
        input: ClassificationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<ClassificationResponse, ServeError>;
}

/// A typed iterative pipeline that emits the fixed H3 MP4 artifact.
#[async_trait]
pub(crate) trait VideoGenerationExecutor: Executor {
    async fn generate_video(
        &self,
        input: VideoGenerationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoGenerationResponse, ServeError>;
}

/// Native model lifecycle and PEFT management, kept separate from task dispatch.
#[async_trait]
pub(crate) trait ModelController: Send + Sync + 'static {
    async fn control(
        &self,
        operation: crate::request::ModelControl,
    ) -> Result<crate::request::ModelControlResponse, ServeError>;
}
