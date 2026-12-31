//! Per-model executor registration owned by service composition.

use crate::{
    error::ServeError,
    ports::{
        ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor,
        ModelController, RerankExecutor, VideoGenerationExecutor,
    },
    tasks::TaskKind,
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
    generate: Option<Arc<dyn GenerationExecutor>>,
    embed: Option<Arc<dyn EmbeddingExecutor>>,
    encode: Option<Arc<dyn EncodeExecutor>>,
    rerank: Option<Arc<dyn RerankExecutor>>,
    classify: Option<Arc<dyn ClassificationExecutor>>,
    video: Option<Arc<dyn VideoGenerationExecutor>>,
}

impl TaskExecutors {
    pub(super) fn controller(&self) -> Option<Arc<dyn ModelController>> {
        self.controller.clone()
    }
    pub(super) fn with_controller(&mut self, controller: Arc<dyn ModelController>) {
        self.controller = Some(controller);
    }

    pub(super) fn generation(&self) -> Option<&dyn GenerationExecutor> {
        self.generate.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn embedding(&self) -> Option<&dyn EmbeddingExecutor> {
        self.embed.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn encoding(&self) -> Option<&dyn EncodeExecutor> {
        self.encode.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn reranking(&self) -> Option<&dyn RerankExecutor> {
        self.rerank.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn classification(&self) -> Option<&dyn ClassificationExecutor> {
        self.classify.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn video_generation(&self) -> Option<&dyn VideoGenerationExecutor> {
        self.video.as_ref().map(|registered| registered.as_ref())
    }

    pub(super) fn register(
        &mut self,
        alias: &str,
        registration: ExecutorRegistration,
    ) -> Result<(), ServeError> {
        match registration {
            ExecutorRegistration::Generate(executor) => {
                register_task(&mut self.generate, executor, alias, TaskKind::Generate)
            }
            ExecutorRegistration::Embed(executor) => {
                register_task(&mut self.embed, executor, alias, TaskKind::Embed)
            }
            ExecutorRegistration::Encode(executor) => {
                register_task(&mut self.encode, executor, alias, TaskKind::Encode)
            }
            ExecutorRegistration::Rerank(executor) => {
                register_task(&mut self.rerank, executor, alias, TaskKind::Rerank)
            }
            ExecutorRegistration::Classify(executor) => {
                register_task(&mut self.classify, executor, alias, TaskKind::Classify)
            }
            ExecutorRegistration::Video(executor) => {
                register_task(&mut self.video, executor, alias, TaskKind::GenerateVideo)
            }
        }
    }

    pub(super) fn supported_tasks(&self) -> Vec<TaskKind> {
        [
            (self.generate.is_some(), TaskKind::Generate),
            (self.embed.is_some(), TaskKind::Embed),
            (self.encode.is_some(), TaskKind::Encode),
            (self.rerank.is_some(), TaskKind::Rerank),
            (self.classify.is_some(), TaskKind::Classify),
            (self.video.is_some(), TaskKind::GenerateVideo),
        ]
        .into_iter()
        .filter_map(|(present, task)| present.then_some(task))
        .collect()
    }

    pub(super) fn is_ready(&self) -> bool {
        let readiness = [
            self.embed.as_ref().map(|executor| executor.is_ready()),
            self.generate.as_ref().map(|executor| executor.is_ready()),
            self.encode.as_ref().map(|executor| executor.is_ready()),
            self.rerank.as_ref().map(|executor| executor.is_ready()),
            self.classify.as_ref().map(|executor| executor.is_ready()),
            self.video.as_ref().map(|executor| executor.is_ready()),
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
        let results = futures_util::future::join_all(
            self.generate
                .as_ref()
                .map(|executor| executor.shutdown())
                .into_iter()
                .chain(self.embed.as_ref().map(|executor| executor.shutdown()))
                .chain(self.encode.as_ref().map(|executor| executor.shutdown()))
                .chain(self.rerank.as_ref().map(|executor| executor.shutdown()))
                .chain(self.classify.as_ref().map(|executor| executor.shutdown()))
                .chain(self.video.as_ref().map(|executor| executor.shutdown())),
        )
        .await;
        results.into_iter().collect()
    }
}

fn register_task<E: ?Sized>(
    slot: &mut Option<Arc<E>>,
    executor: Arc<E>,
    alias: &str,
    task: TaskKind,
) -> Result<(), ServeError> {
    if slot.is_some() {
        return Err(ServeError::Config(format!(
            "model {alias:?} repeats task {task:?}"
        )));
    }
    *slot = Some(executor);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{ServeInner, ServingEngine};
    use super::*;
    use crate::{
        config::ServingEngineConfig,
        cpu::CpuWorkLimiter,
        ports::Executor,
        ports::GenerationStream,
        request::{
            EmbeddingInput, EmbeddingResponse, GenerateInput, GenerationEvent, RequestContext,
        },
        request::{Prompt, SamplingConfig, ServiceRequest},
    };
    use async_trait::async_trait;
    use std::{collections::BTreeMap, sync::atomic::AtomicBool};
    use tokio_util::sync::CancellationToken;

    struct HostExecutor {
        window: usize,
    }
    #[async_trait]
    impl Executor for HostExecutor {
        fn is_ready(&self) -> bool {
            true
        }
        async fn shutdown(&self) -> Result<(), ServeError> {
            Ok(())
        }
    }
    #[async_trait]
    impl GenerationExecutor for HostExecutor {
        fn context_window(&self) -> usize {
            self.window
        }
        async fn generate(
            &self,
            _: GenerateInput,
            _: RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, ServeError> {
            Ok(Box::pin(futures_util::stream::empty::<
                Result<GenerationEvent, ServeError>,
            >()))
        }
    }
    #[async_trait]
    impl EmbeddingExecutor for HostExecutor {
        async fn embed(
            &self,
            _: EmbeddingInput,
            _: RequestContext,
            _: CancellationToken,
        ) -> Result<EmbeddingResponse, ServeError> {
            Err(ServeError::Unsupported("host registration fixture".into()))
        }
    }
    #[tokio::test]
    async fn supported_tasks_follow_registered_executors_and_duplicates_preserve_the_original() {
        let mut tasks = TaskExecutors::default();
        assert!(tasks.supported_tasks().is_empty());
        assert!(!tasks.is_ready());
        tasks
            .register(
                "m",
                ExecutorRegistration::Generate(Arc::new(HostExecutor { window: 32 })),
            )
            .unwrap();
        assert_eq!(tasks.supported_tasks(), vec![TaskKind::Generate]);
        assert!(matches!(
            tasks.register(
                "m",
                ExecutorRegistration::Generate(Arc::new(HostExecutor { window: 128 }))
            ),
            Err(ServeError::Config(_))
        ));
        assert_eq!(tasks.generation().unwrap().context_window(), 32);
        tasks
            .register(
                "m",
                ExecutorRegistration::Embed(Arc::new(HostExecutor { window: 32 })),
            )
            .unwrap();
        assert_eq!(
            tasks.supported_tasks(),
            vec![TaskKind::Generate, TaskKind::Embed]
        );
        assert!(tasks.is_ready());
        tasks.shutdown().await.unwrap();
    }

    #[tokio::test]
    async fn dispatch_reports_unknown_models_and_unsupported_tasks_from_the_executor_map() {
        let mut tasks = TaskExecutors::default();
        tasks
            .register(
                "m",
                ExecutorRegistration::Generate(Arc::new(HostExecutor { window: 32 })),
            )
            .unwrap();
        let config = ServingEngineConfig::default();
        let cpu_workers = CpuWorkLimiter::new(config.limits.cpu_workers);
        let engine = ServingEngine {
            inner: Arc::new(ServeInner {
                config,
                model_info: BTreeMap::new(),
                executors: BTreeMap::from([("m".into(), tasks)]),
                cpu_workers,
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(
                    crate::lifecycle::ShutdownState::Running,
                ),
            }),
        };
        let input = EmbeddingInput::new(vec!["text".into()], None).unwrap();
        assert!(matches!(
            engine
                .embed(
                    ServiceRequest::new("m", input).unwrap(),
                    CancellationToken::new()
                )
                .await,
            Err(ServeError::Unsupported(_))
        ));
        let input =
            GenerateInput::new(Prompt::TokenIds(vec![1]), 1, SamplingConfig::default()).unwrap();
        assert!(matches!(
            engine
                .generate(
                    ServiceRequest::new("missing", input).unwrap(),
                    CancellationToken::new()
                )
                .await,
            Err(ServeError::NotFound(_))
        ));
    }
}
