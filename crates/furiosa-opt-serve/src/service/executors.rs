//! Define task executor contracts and the internal per-model executor registry.

use std::{pin::Pin, sync::Arc};

use async_trait::async_trait;
use futures_util::Stream;
use tokio_util::sync::CancellationToken;

use crate::{
    catalog::{TaskCapabilities, TaskKind},
    error::ServeError,
    lifecycle::join_shutdowns,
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

/// A model that runs embedding requests through the shared Rust service path.
#[async_trait]
pub(crate) trait EmbeddingExecutor: Send + Sync + 'static {
    fn capability(&self) -> TaskCapabilities;

    fn is_ready(&self) -> bool {
        true
    }

    /// Stop accepting work and release task-owned execution resources after accepted work drains.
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

pub(super) enum ExecutorRegistration {
    Generate(Arc<dyn GenerationExecutor>),
    Embed(Arc<dyn EmbeddingExecutor>),
    Encode(Arc<dyn EncodeExecutor>),
    Rerank(Arc<dyn RerankExecutor>),
    Classify(Arc<dyn ClassificationExecutor>),
    Video(Arc<dyn VideoGenerationExecutor>),
}

#[derive(Default)]
pub(super) struct TaskExecutors {
    generate: Option<RegisteredExecutor<dyn GenerationExecutor>>,
    embed: Option<RegisteredExecutor<dyn EmbeddingExecutor>>,
    encode: Option<RegisteredExecutor<dyn EncodeExecutor>>,
    rerank: Option<RegisteredExecutor<dyn RerankExecutor>>,
    classify: Option<RegisteredExecutor<dyn ClassificationExecutor>>,
    video: Option<RegisteredExecutor<dyn VideoGenerationExecutor>>,
}

struct RegisteredExecutor<E: ?Sized> {
    capability: TaskCapabilities,
    executor: Arc<E>,
}

impl TaskExecutors {
    pub(super) fn generation(&self) -> Option<&dyn GenerationExecutor> {
        self.generate
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn embedding(&self) -> Option<&dyn EmbeddingExecutor> {
        self.embed
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn encoding(&self) -> Option<&dyn EncodeExecutor> {
        self.encode
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn reranking(&self) -> Option<&dyn RerankExecutor> {
        self.rerank
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn classification(&self) -> Option<&dyn ClassificationExecutor> {
        self.classify
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn video_generation(&self) -> Option<&dyn VideoGenerationExecutor> {
        self.video
            .as_ref()
            .map(|registered| registered.executor.as_ref())
    }

    pub(super) fn register(
        &mut self,
        alias: &str,
        registration: ExecutorRegistration,
    ) -> Result<(), ServeError> {
        match registration {
            ExecutorRegistration::Generate(executor) => {
                let capability = executor.capability();
                if self.generate.is_some() || capability.task() != TaskKind::Generate {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or mismatched generation executor"
                    )));
                }
                self.generate = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
            ExecutorRegistration::Embed(executor) => {
                let capability = executor.capability();
                if self.embed.is_some() || capability.task() != TaskKind::Embed {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or mismatched embedding executor"
                    )));
                }
                self.embed = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
            ExecutorRegistration::Encode(executor) => {
                let capability = executor.capability();
                if self.encode.is_some() || capability.task() != TaskKind::Encode {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or mismatched encode executor"
                    )));
                }
                self.encode = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
            ExecutorRegistration::Rerank(executor) => {
                let capability = executor.capability();
                if self.rerank.is_some() || capability.task() != TaskKind::Rerank {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or mismatched reranking executor"
                    )));
                }
                self.rerank = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
            ExecutorRegistration::Classify(executor) => {
                let capability = executor.capability();
                let labels = executor.labels();
                if self.classify.is_some()
                    || capability.task() != TaskKind::Classify
                    || labels.is_empty()
                    || labels.iter().any(|label| label.trim().is_empty())
                    || labels
                        .iter()
                        .collect::<std::collections::HashSet<_>>()
                        .len()
                        != labels.len()
                {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or invalid classification executor"
                    )));
                }
                self.classify = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
            ExecutorRegistration::Video(executor) => {
                let capability = executor.capability();
                if self.video.is_some() || capability.task() != TaskKind::Pipeline {
                    return Err(ServeError::Config(format!(
                        "model {alias:?} has a duplicate or mismatched pipeline executor"
                    )));
                }
                self.video = Some(RegisteredExecutor {
                    capability,
                    executor,
                });
            }
        }
        Ok(())
    }

    pub(super) fn capabilities(&self) -> Vec<TaskCapabilities> {
        self.generate
            .as_ref()
            .map(|executor| executor.capability.clone())
            .into_iter()
            .chain(
                self.embed
                    .as_ref()
                    .map(|executor| executor.capability.clone()),
            )
            .chain(
                self.encode
                    .as_ref()
                    .map(|executor| executor.capability.clone()),
            )
            .chain(
                self.rerank
                    .as_ref()
                    .map(|executor| executor.capability.clone()),
            )
            .chain(
                self.classify
                    .as_ref()
                    .map(|executor| executor.capability.clone()),
            )
            .chain(
                self.video
                    .as_ref()
                    .map(|executor| executor.capability.clone()),
            )
            .collect()
    }

    pub(super) fn is_ready(&self) -> bool {
        let readiness = [
            self.generate
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.embed
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.encode
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.rerank
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.classify
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.video
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
        ];
        readiness.iter().any(Option::is_some) && readiness.into_iter().flatten().all(|ready| ready)
    }

    pub(super) fn is_loaded(&self) -> bool {
        self.generate.is_some()
            || self.embed.is_some()
            || self.encode.is_some()
            || self.rerank.is_some()
            || self.classify.is_some()
            || self.video.is_some()
    }

    pub(super) async fn shutdown(&self) -> Result<(), ServeError> {
        let results = join_shutdowns(
            self.generate
                .as_ref()
                .map(|executor| executor.executor.shutdown())
                .into_iter()
                .chain(
                    self.embed
                        .as_ref()
                        .map(|executor| executor.executor.shutdown()),
                )
                .chain(
                    self.encode
                        .as_ref()
                        .map(|executor| executor.executor.shutdown()),
                )
                .chain(
                    self.rerank
                        .as_ref()
                        .map(|executor| executor.executor.shutdown()),
                )
                .chain(
                    self.classify
                        .as_ref()
                        .map(|executor| executor.executor.shutdown()),
                )
                .chain(
                    self.video
                        .as_ref()
                        .map(|executor| executor.executor.shutdown()),
                ),
        )
        .await;
        results.into_iter().collect()
    }
}
