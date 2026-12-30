//! Task executor contracts independent of service composition and implementations.

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use tokio_util::sync::CancellationToken;

use crate::{
    catalog::TaskCapabilities,
    error::ServeError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestContext, RerankInput,
        RerankResponse, VideoGenerationInput, VideoGenerationResponse,
    },
};

pub type GenerationStream =
    Pin<Box<dyn Stream<Item = Result<GenerationEvent, ServeError>> + Send + 'static>>;

/// A model that runs generation requests through the shared Rust service path.
#[async_trait]
pub(crate) trait GenerationExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    /// Return true only if each call honors `context.choice_index()` on choice-scoped events.
    fn supports_choice_fanout(&self) -> bool {
        false
    }

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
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
pub(crate) trait EmbeddingExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;
    fn is_ready(&self) -> bool {
        true
    }
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
    }
    async fn embed(
        &self,
        input: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, ServeError>;
}

/// A model that runs native image, audio, or video encoding requests.
#[async_trait]
pub(crate) trait EncodeExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
    }

    async fn encode(
        &self,
        input: EncodeInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EncodeResponse, ServeError>;
}

/// A model that scores one query against its candidate documents.
#[async_trait]
pub(crate) trait RerankExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
    }

    async fn rerank(
        &self,
        input: RerankInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<RerankResponse, ServeError>;
}

/// A model that scores texts against one immutable, profile-declared label set.
#[async_trait]
pub(crate) trait ClassificationExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    /// Return labels in the profile's stable output order.
    fn labels(&self) -> &[String];

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
    }

    async fn classify(
        &self,
        input: ClassificationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<ClassificationResponse, ServeError>;
}

/// A typed iterative pipeline that emits the fixed H3 MP4 artifact.
#[async_trait]
pub(crate) trait VideoGenerationExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
    async fn shutdown(&self) -> Result<(), ServeError> {
        Ok(())
    }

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
