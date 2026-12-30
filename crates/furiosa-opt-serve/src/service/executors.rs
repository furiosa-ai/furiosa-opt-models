//! Per-model executor registration owned by service composition.

use crate::{
    catalog::{TaskCapabilities, TaskKind},
    error::ServeError,
    lifecycle::join_shutdowns,
    ports::{
        ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor,
        ModelController, RerankExecutor, VideoGenerationExecutor,
    },
};
use std::sync::Arc;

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
    controller: Option<Arc<dyn ModelController>>,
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
    pub(super) fn controller(&self) -> Option<Arc<dyn ModelController>> {
        self.controller.clone()
    }
    pub(super) fn with_controller(&mut self, controller: Arc<dyn ModelController>) {
        self.controller = Some(controller);
    }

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
            self.embed
                .as_ref()
                .map(|executor| executor.executor.is_ready()),
            self.generate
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
        self.embed.is_some()
            || self.generate.is_some()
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
