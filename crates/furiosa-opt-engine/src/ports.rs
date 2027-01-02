//! Task executor contracts independent of service composition and implementations.

use std::pin::Pin;

use async_trait::async_trait;
use futures_util::Stream;
use tokio_util::sync::CancellationToken;

use crate::{
    error::EngineError,
    request::{
        ClassificationInput, ClassificationResponse, EmbeddingInput, EmbeddingResponse,
        EncodeInput, EncodeResponse, GenerateInput, GenerationEvent, RequestContext, RerankInput,
        RerankResponse, VideoGenerationInput, VideoLatents,
    },
};

/// Each executor reports readiness and drains its workers during shutdown.
#[async_trait]
pub trait Executor: Send + Sync + 'static {
    fn is_ready(&self) -> bool;
    /// Stop admission and drain accepted work before returning, including on error.
    /// Repeated calls must be idempotent and may wait for the same completed drain.
    async fn shutdown(&self) -> Result<(), EngineError>;
}

pub type ChoiceStream<'a> =
    Pin<Box<dyn Stream<Item = Result<GenerationEvent, EngineError>> + Send + 'a>>;

/// An owned generation stream returned by a task executor.
pub type GenerationStream = ChoiceStream<'static>;

/// A model that runs generation requests through the shared Rust service path.
#[async_trait]
pub trait GenerationExecutor: Executor {
    fn context_window(&self) -> usize;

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
    ) -> Result<GenerationStream, EngineError>;
}

/// A hidden-output decoder that pools or returns token embeddings.
#[async_trait]
pub trait EmbeddingExecutor: Executor {
    async fn embed(
        &self,
        input: EmbeddingInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EmbeddingResponse, EngineError>;
}

/// A model that runs native image, audio, or video encoding requests.
#[async_trait]
pub trait EncodeExecutor: Executor {
    async fn encode(
        &self,
        input: EncodeInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<EncodeResponse, EngineError>;
}

/// A model that scores one query against its candidate documents.
#[async_trait]
pub trait RerankExecutor: Executor {
    async fn rerank(
        &self,
        input: RerankInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<RerankResponse, EngineError>;
}

/// A model that scores texts against one immutable, profile-declared label set.
#[async_trait]
pub trait ClassificationExecutor: Executor {
    /// Return labels in the profile's stable output order.
    fn labels(&self) -> &[String];

    async fn classify(
        &self,
        input: ClassificationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<ClassificationResponse, EngineError>;
}

/// A typed iterative model pipeline that returns codec-independent latent values.
#[async_trait]
pub trait VideoGenerationExecutor: Executor {
    async fn generate_video(
        &self,
        input: VideoGenerationInput,
        context: RequestContext,
        cancel: CancellationToken,
    ) -> Result<VideoLatents, EngineError>;
}

/// Native model lifecycle and PEFT management, kept separate from task dispatch.
#[async_trait]
pub trait ModelController: Send + Sync + 'static {
    async fn control(
        &self,
        operation: crate::request::ModelControl,
    ) -> Result<crate::request::ModelControlResponse, EngineError>;
}
