//! Construct configured model executors and manage their serving lifecycle.

use std::{collections::BTreeMap, sync::Arc};

use crate::{
    config::EngineConfig,
    error::EngineError,
    execution::model::{H3VideoExecutor, MediaEncoderExecutor},
    execution::{DecoderExecutor, ModelInfo, inspect_checkpoint_async},
    tasks::TaskKind,
};

mod control;
mod dispatch;
mod executors;
mod inspection;
pub use crate::ports::{ChoiceStream, GenerationStream};
pub use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

#[derive(Clone, Copy)]
enum ExecutorTask {
    Encode,
    GenerateVideo,
    Decoder(DecoderTask),
}

#[derive(Clone, Copy)]
enum DecoderTask {
    Generate,
    Embed,
    Rerank,
    Classify,
}

impl From<TaskKind> for ExecutorTask {
    fn from(task: TaskKind) -> Self {
        match task {
            TaskKind::Encode => Self::Encode,
            TaskKind::GenerateVideo => Self::GenerateVideo,
            TaskKind::Generate => Self::Decoder(DecoderTask::Generate),
            TaskKind::Embed => Self::Decoder(DecoderTask::Embed),
            TaskKind::Rerank => Self::Decoder(DecoderTask::Rerank),
            TaskKind::Classify => Self::Decoder(DecoderTask::Classify),
        }
    }
}

/// Typed task requests, admission, scheduling, routing, cancellation, and lifecycle.
///
/// Pass an `Arc` to a transport adapter when needed. Before calling [`Self::shutdown`], direct API
/// callers must stop submitting requests, cancel abandoned setup futures through their request
/// tokens, and await or drop in-flight operations and streams. The HTTP listener in
/// `furiosa-opt-serve` owns and gracefully drains HTTP requests and response streams before its
/// caller shuts the engine down. Dropping without successful shutdown warns but does not drain
/// accepted work.
pub struct Engine {
    config: EngineConfig,
    model_info: BTreeMap<String, ModelInfo>,
    executors: BTreeMap<String, TaskExecutors>,
    stop_admission: tokio_util::sync::CancellationToken,
    shutdown_cell: tokio::sync::OnceCell<()>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let reason = self.shutdown_cell.get().is_none().then(|| {
            if self.stop_admission.is_cancelled() {
                "shutdown completion was unconfirmed".to_owned()
            } else {
                "shutdown was not completed".to_owned()
            }
        });
        if let Some(reason) = reason {
            tracing::warn!(%reason, "Engine dropped without a successful shutdown");
        }
    }
}

impl Engine {
    /// Reject public work after shutdown has closed admission.
    ///
    /// The serving owner coordinates shutdown with direct Engine callers; the HTTP server drains
    /// its active request and response bodies before calling `Engine::shutdown`.
    pub(super) fn check_admission(&self) -> Result<(), EngineError> {
        if self.stop_admission.is_cancelled() {
            Err(EngineError::ModelUnavailable(
                "serving engine is shutting down".into(),
            ))
        } else {
            Ok(())
        }
    }

    pub(super) fn executors(&self, alias: &str) -> Result<&TaskExecutors, EngineError> {
        self.executors
            .get(alias)
            .ok_or_else(|| EngineError::NotFound(alias.to_owned()))
    }

    /// Read the validated configuration used to construct this engine.
    pub fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Load configured models and initialize the active serving engine.
    pub async fn new(config: EngineConfig) -> Result<Self, EngineError> {
        Self::initialize(config, None).await
    }

    /// Initialize with caller-owned logical devices matched to configured placements.
    ///
    /// Each device may span multiple physical chips. Missing or unused devices fail
    /// initialization.
    pub async fn new_with_devices(
        config: EngineConfig,
        devices: Vec<furiosa_opt_std::prelude::Device>,
    ) -> Result<Self, EngineError> {
        Self::initialize(config, Some(devices)).await
    }

    async fn initialize(
        config: EngineConfig,
        supplied_devices: Option<Vec<furiosa_opt_std::prelude::Device>>,
    ) -> Result<Self, EngineError> {
        if config.models().is_empty() {
            return Err(EngineError::Config(
                "serving engine requires at least one model".into(),
            ));
        }
        let mut devices = supplied_devices.map_or_else(
            crate::devices::Devices::default,
            crate::devices::Devices::supplied,
        );
        let mut executors = BTreeMap::<String, TaskExecutors>::new();
        let mut inspected_models = Vec::with_capacity(config.models().len());
        for model in config.models() {
            let (info, snapshot) = inspect_checkpoint_async(model).await?;
            inspected_models.push((info, snapshot));
        }
        let model_info = config
            .models()
            .iter()
            .zip(&inspected_models)
            .map(|(model, (info, _))| (model.alias.clone(), (*info).clone()))
            .collect::<BTreeMap<_, _>>();
        let production_tasks = config
            .models()
            .iter()
            .zip(inspected_models)
            .map(|(model, (info, snapshot))| {
                let task = info.task.ok_or_else(|| {
                    EngineError::Unsupported(format!(
                        "model {:?} has no production task adapter for its registered output",
                        model.alias
                    ))
                })?;
                Ok((model, ExecutorTask::from(task), snapshot))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        let start_result = async {
            let mut devices = devices;
            for (model, task, snapshot) in production_tasks {
                let (registered, remaining_devices) = match task {
                    ExecutorTask::Encode => {
                        let (executor, devices) =
                            MediaEncoderExecutor::load(model.clone(), snapshot, devices).await?;
                        let executor: Arc<dyn EncodeExecutor> = executor;
                        let mut registered = TaskExecutors::default();
                        registered
                            .register(&model.alias, ExecutorRegistration::Encode(executor))?;
                        (registered, devices)
                    }
                    ExecutorTask::GenerateVideo => {
                        let (executor, devices) =
                            H3VideoExecutor::load(model.clone(), snapshot, devices).await?;
                        let executor: Arc<dyn VideoGenerationExecutor> = executor;
                        let mut registered = TaskExecutors::default();
                        registered.register(&model.alias, ExecutorRegistration::Video(executor))?;
                        (registered, devices)
                    }
                    ExecutorTask::Decoder(task) => {
                        let (executor, devices) = DecoderExecutor::load(
                            model.clone(),
                            snapshot,
                            config.limits().clone(),
                            config.scheduler().clone(),
                            config.dp_routing_profile(),
                            devices,
                        )
                        .await?;
                        let mut registered = TaskExecutors::default();
                        registered.with_controller(executor.clone());
                        match task {
                            DecoderTask::Generate => {
                                let executor: Arc<dyn GenerationExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Generate(executor),
                                )?;
                            }
                            DecoderTask::Embed => {
                                let executor: Arc<dyn EmbeddingExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Embed(executor),
                                )?;
                            }
                            DecoderTask::Rerank => {
                                let executor: Arc<dyn RerankExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Rerank(executor),
                                )?;
                            }
                            DecoderTask::Classify => {
                                let executor: Arc<dyn ClassificationExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Classify(executor),
                                )?;
                            }
                        }
                        (registered, devices)
                    }
                };
                devices = remaining_devices;
                executors.insert(model.alias.clone(), registered);
            }
            Ok::<_, EngineError>(devices)
        }
        .await;
        let devices = match start_result {
            Ok(devices) => devices,
            Err(error) => {
                shutdown_executors(&executors).await;
                return Err(error);
            }
        };
        if let Err(error) = devices.finish() {
            shutdown_executors(&executors).await;
            return Err(error);
        }
        Ok(Self {
            config,
            model_info,
            executors,
            stop_admission: tokio_util::sync::CancellationToken::new(),
            shutdown_cell: tokio::sync::OnceCell::new(),
        })
    }
}

async fn shutdown_executors(executors: &BTreeMap<String, TaskExecutors>) {
    let results =
        futures_util::future::join_all(executors.values().map(TaskExecutors::shutdown)).await;
    for error in results.into_iter().filter_map(Result::err) {
        tracing::warn!(%error, "failed to stop executor after serving-engine startup failure");
    }
}

#[cfg(test)]
mod construction_tests {
    use super::*;

    #[tokio::test]
    async fn active_engine_requires_at_least_one_model() {
        assert!(matches!(
            Engine::new(EngineConfig::default()).await,
            Err(EngineError::Config(message)) if message.contains("at least one model")
        ));
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod test_support {
    use super::*;

    pub fn engine_with_generation_aliases(
        config: EngineConfig,
        executor: Arc<dyn GenerationExecutor>,
    ) -> Engine {
        assert!(!config.models().is_empty());
        let executors = config
            .models()
            .iter()
            .map(|model| {
                let mut tasks = TaskExecutors::default();
                tasks
                    .register(
                        &model.alias,
                        ExecutorRegistration::Generate(Arc::clone(&executor)),
                    )
                    .unwrap();
                (model.alias.clone(), tasks)
            })
            .collect();
        Engine {
            config,
            model_info: BTreeMap::new(),
            executors,
            stop_admission: tokio_util::sync::CancellationToken::new(),
            shutdown_cell: tokio::sync::OnceCell::new(),
        }
    }

    pub fn engine(config: EngineConfig, executor: Arc<dyn GenerationExecutor>) -> Engine {
        engine_with_registration(config, ExecutorRegistration::Generate(executor))
    }

    pub fn video_engine(
        config: EngineConfig,
        executor: Arc<dyn VideoGenerationExecutor>,
    ) -> Engine {
        engine_with_registration(config, ExecutorRegistration::Video(executor))
    }

    pub fn embedding_engine(
        config: EngineConfig,
        executor: Arc<dyn crate::ports::EmbeddingExecutor>,
    ) -> Engine {
        engine_with_registration(config, ExecutorRegistration::Embed(executor))
    }

    pub fn rerank_engine(
        config: EngineConfig,
        executor: Arc<dyn crate::ports::RerankExecutor>,
    ) -> Engine {
        engine_with_registration(config, ExecutorRegistration::Rerank(executor))
    }

    pub fn classify_engine(
        config: EngineConfig,
        executor: Arc<dyn crate::ports::ClassificationExecutor>,
    ) -> Engine {
        engine_with_registration(config, ExecutorRegistration::Classify(executor))
    }

    fn engine_with_registration(
        config: EngineConfig,
        registration: ExecutorRegistration,
    ) -> Engine {
        let config = if config.models().is_empty() {
            config
                .with_model(
                    serde_json::from_value(serde_json::json!({
                        "alias": "transport-fixture", "checkpoint": "transport-fixture",
                        "chips": [0],
                    }))
                    .unwrap(),
                )
                .unwrap()
        } else {
            config
        };
        assert_eq!(config.models().len(), 1);
        assert_eq!(config.models()[0].alias, "transport-fixture");
        let mut tasks = TaskExecutors::default();
        tasks.register("transport-fixture", registration).unwrap();
        Engine {
            config,
            model_info: BTreeMap::new(),
            executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
            stop_admission: tokio_util::sync::CancellationToken::new(),
            shutdown_cell: tokio::sync::OnceCell::new(),
        }
    }
}

#[cfg(test)]
mod shutdown_admission_tests {
    use super::*;
    use crate::{
        error::EngineError,
        ports::{Executor, GenerationExecutor, GenerationStream},
        request::{
            GenerateInput, GenerationEvent, RequestContext, SamplingOptions, ServiceRequest,
        },
    };
    use async_trait::async_trait;
    use std::{
        collections::BTreeMap,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
    };
    use tokio_util::sync::CancellationToken;

    struct ShutdownProbe {
        generation_calls: AtomicUsize,
        shutdown_calls: AtomicUsize,
        lifecycle: crate::lifecycle::Lifecycle,
    }

    #[async_trait]
    impl Executor for ShutdownProbe {
        fn is_ready(&self) -> bool {
            self.shutdown_calls.load(Ordering::Acquire) == 0
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            crate::lifecycle::shutdown_workers(
                &self.lifecycle,
                [async {
                    self.shutdown_calls.fetch_add(1, Ordering::AcqRel);
                    Ok(())
                }],
            )
            .await
        }
    }

    #[async_trait]
    impl GenerationExecutor for ShutdownProbe {
        fn context_window(&self) -> usize {
            32
        }

        async fn generate(
            &self,
            _: GenerateInput,
            _: RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            self.generation_calls.fetch_add(1, Ordering::AcqRel);
            Ok(Box::pin(futures_util::stream::empty::<
                Result<GenerationEvent, EngineError>,
            >()))
        }
    }

    fn engine(executor: Arc<ShutdownProbe>) -> Engine {
        let mut tasks = TaskExecutors::default();
        tasks
            .register("m", ExecutorRegistration::Generate(executor))
            .unwrap();
        Engine {
            config: EngineConfig::default(),
            model_info: BTreeMap::new(),
            executors: BTreeMap::from([("m".into(), tasks)]),
            stop_admission: tokio_util::sync::CancellationToken::new(),
            shutdown_cell: tokio::sync::OnceCell::new(),
        }
    }

    fn generation_request() -> ServiceRequest<GenerateInput> {
        ServiceRequest::new(
            "m",
            GenerateInput::new(vec![1], 1, SamplingOptions::default(), Vec::new()).unwrap(),
        )
        .unwrap()
    }

    fn executor() -> Arc<ShutdownProbe> {
        Arc::new(ShutdownProbe {
            generation_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
            lifecycle: crate::lifecycle::Lifecycle::new(),
        })
    }

    #[tokio::test]
    async fn shutdown_rejects_late_calls_before_executor_access() {
        let executor = executor();
        let engine = engine(Arc::clone(&executor));
        engine.shutdown().await.unwrap();

        assert!(!engine.is_ready());
        assert!(engine.shutdown_cell.get().is_some());
        assert_eq!(executor.shutdown_calls.load(Ordering::Acquire), 1);

        assert!(matches!(
            engine
                .generate(generation_request(), CancellationToken::new())
                .await,
            Err(EngineError::ModelUnavailable(_))
        ));
        assert_eq!(executor.generation_calls.load(Ordering::Acquire), 0);
    }
}
