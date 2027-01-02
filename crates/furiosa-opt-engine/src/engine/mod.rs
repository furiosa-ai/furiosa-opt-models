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
pub use crate::ports::GenerationStream;
pub use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

struct EngineState {
    lifecycle: crate::lifecycle::LifecycleState,
    executors: BTreeMap<String, TaskExecutors>,
}

/// Typed task requests, admission, scheduling, routing, cancellation, and lifecycle.
///
/// Pass an `Arc` to a transport adapter when needed. Call [`Self::shutdown`] to close admission
/// and drain accepted work before releasing model and cache resources. The HTTP listener runs
/// through `furiosa-opt-serve`. Dropping without successful shutdown warns but does not drain
/// accepted work.
pub struct Engine {
    config: EngineConfig,
    model_info: BTreeMap<String, ModelInfo>,
    state: tokio::sync::RwLock<EngineState>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        let lifecycle = self
            .state
            .try_read()
            .map(|state| state.lifecycle.clone())
            .unwrap_or(crate::lifecycle::LifecycleState::ShuttingDown);
        if let Some(reason) = shutdown_drop_warning(&lifecycle) {
            tracing::warn!(%reason, "Engine dropped without a successful shutdown");
        }
    }
}

fn shutdown_drop_warning(state: &crate::lifecycle::LifecycleState) -> Option<&str> {
    match state {
        crate::lifecycle::LifecycleState::Running => Some("shutdown was not completed"),
        crate::lifecycle::LifecycleState::ShuttingDown => {
            Some("shutdown completion was unconfirmed")
        }
        crate::lifecycle::LifecycleState::Complete => None,
        crate::lifecycle::LifecycleState::Failed(error) => Some(error),
    }
}

impl Engine {
    async fn admit(&self) -> Result<tokio::sync::RwLockReadGuard<'_, EngineState>, EngineError> {
        let state = self.state.read().await;
        if matches!(&state.lifecycle, crate::lifecycle::LifecycleState::Running) {
            Ok(state)
        } else {
            Err(EngineError::ModelUnavailable(
                "serving engine is shutting down".into(),
            ))
        }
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
        let mut inspected_models = BTreeMap::new();
        for model in config.models() {
            let (info, snapshot) = inspect_checkpoint_async(model).await?;
            inspected_models.insert(model.alias.clone(), (info, snapshot));
        }
        let model_info = inspected_models
            .iter()
            .map(|(alias, (info, _))| (alias.clone(), (*info).clone()))
            .collect::<BTreeMap<_, _>>();
        let production_tasks = config
            .models()
            .iter()
            .map(|model| {
                let (info, snapshot) = inspected_models
                    .remove(&model.alias)
                    .expect("every configured model has been inspected");
                let task = info.task.ok_or_else(|| {
                    EngineError::Unsupported(format!(
                        "model {:?} has no production task adapter for its registered output",
                        model.alias
                    ))
                })?;
                Ok((model, task, snapshot))
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        drop(inspected_models);
        let start_result = async {
            let mut devices = devices;
            for (model, task, snapshot) in production_tasks {
                let (registered, remaining_devices) = match task {
                    TaskKind::Encode => {
                        let (executor, devices) =
                            MediaEncoderExecutor::load(model.clone(), snapshot, devices).await?;
                        let executor: Arc<dyn EncodeExecutor> = executor;
                        let mut registered = TaskExecutors::default();
                        registered
                            .register(&model.alias, ExecutorRegistration::Encode(executor))?;
                        (registered, devices)
                    }
                    TaskKind::GenerateVideo => {
                        let (executor, devices) =
                            H3VideoExecutor::load(model.clone(), snapshot, devices).await?;
                        let executor: Arc<dyn VideoGenerationExecutor> = executor;
                        let mut registered = TaskExecutors::default();
                        registered.register(&model.alias, ExecutorRegistration::Video(executor))?;
                        (registered, devices)
                    }
                    TaskKind::Generate
                    | TaskKind::Embed
                    | TaskKind::Rerank
                    | TaskKind::Classify => {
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
                            TaskKind::Generate => {
                                let executor: Arc<dyn GenerationExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Generate(executor),
                                )?;
                            }
                            TaskKind::Embed => {
                                let executor: Arc<dyn EmbeddingExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Embed(executor),
                                )?;
                            }
                            TaskKind::Rerank => {
                                let executor: Arc<dyn RerankExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Rerank(executor),
                                )?;
                            }
                            TaskKind::Classify => {
                                let executor: Arc<dyn ClassificationExecutor> = executor;
                                registered.register(
                                    &model.alias,
                                    ExecutorRegistration::Classify(executor),
                                )?;
                            }
                            TaskKind::Encode | TaskKind::GenerateVideo => {
                                unreachable!("production decoder task was preflighted")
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
            state: tokio::sync::RwLock::new(EngineState {
                lifecycle: crate::lifecycle::LifecycleState::Running,
                executors,
            }),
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
            state: tokio::sync::RwLock::new(EngineState {
                lifecycle: crate::lifecycle::LifecycleState::Running,
                executors,
            }),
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
            state: tokio::sync::RwLock::new(EngineState {
                lifecycle: crate::lifecycle::LifecycleState::Running,
                executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
            }),
        }
    }
}

#[cfg(test)]
mod drop_tests {
    use super::shutdown_drop_warning;
    use crate::lifecycle::LifecycleState;

    #[test]
    fn drop_warning_distinguishes_incomplete_complete_and_failed_shutdown() {
        assert_eq!(
            shutdown_drop_warning(&LifecycleState::Running),
            Some("shutdown was not completed")
        );
        assert_eq!(shutdown_drop_warning(&LifecycleState::Complete), None);

        let failed = LifecycleState::Failed("worker drain failed".into());
        assert_eq!(shutdown_drop_warning(&failed), Some("worker drain failed"));
    }
}

#[cfg(test)]
mod state_lock_tests {
    use super::*;
    use crate::{
        error::EngineError,
        ports::{Executor, GenerationExecutor, GenerationStream},
        request::{
            GenerateInput, GenerationEvent, RequestContext, SamplingOptions, ServiceRequest,
        },
    };
    use async_trait::async_trait;
    use std::{collections::BTreeMap, sync::Mutex, time::Duration};
    use tokio::sync::{Semaphore, oneshot};
    use tokio_util::sync::CancellationToken;

    struct BlockingExecutor {
        generation_entered: Mutex<Option<oneshot::Sender<()>>>,
        generation_release: Semaphore,
        shutdown_entered: Mutex<Option<oneshot::Sender<()>>>,
        shutdown_release: Semaphore,
    }

    impl BlockingExecutor {
        fn signal(slot: &Mutex<Option<oneshot::Sender<()>>>) {
            if let Some(sender) = slot.lock().unwrap().take() {
                let _ = sender.send(());
            }
        }
    }

    #[async_trait]
    impl Executor for BlockingExecutor {
        fn is_ready(&self) -> bool {
            true
        }

        async fn shutdown(&self) -> Result<(), EngineError> {
            Self::signal(&self.shutdown_entered);
            self.shutdown_release
                .acquire()
                .await
                .map_err(|error| EngineError::Internal(error.to_string()))?
                .forget();
            Ok(())
        }
    }

    #[async_trait]
    impl GenerationExecutor for BlockingExecutor {
        fn context_window(&self) -> usize {
            32
        }

        async fn generate(
            &self,
            _: GenerateInput,
            _: RequestContext,
            _: CancellationToken,
        ) -> Result<GenerationStream, EngineError> {
            Self::signal(&self.generation_entered);
            self.generation_release
                .acquire()
                .await
                .map_err(|error| EngineError::Internal(error.to_string()))?
                .forget();
            Ok(Box::pin(futures_util::stream::empty::<
                Result<GenerationEvent, EngineError>,
            >()))
        }
    }

    fn engine(executor: Arc<BlockingExecutor>) -> Engine {
        let mut tasks = TaskExecutors::default();
        tasks
            .register("m", ExecutorRegistration::Generate(executor))
            .unwrap();
        Engine {
            config: EngineConfig::default(),
            model_info: BTreeMap::new(),
            state: tokio::sync::RwLock::new(EngineState {
                lifecycle: crate::lifecycle::LifecycleState::Running,
                executors: BTreeMap::from([("m".into(), tasks)]),
            }),
        }
    }

    #[tokio::test]
    async fn engine_state_read_guard_covers_executor_admission_and_shutdown_drain() {
        let (generation_entered, generation_entered_rx) = oneshot::channel();
        let (shutdown_entered, mut shutdown_entered_rx) = oneshot::channel();
        let executor = Arc::new(BlockingExecutor {
            generation_entered: Mutex::new(Some(generation_entered)),
            generation_release: Semaphore::new(0),
            shutdown_entered: Mutex::new(Some(shutdown_entered)),
            shutdown_release: Semaphore::new(0),
        });
        let engine = Arc::new(engine(Arc::clone(&executor)));
        let request = ServiceRequest::new(
            "m",
            GenerateInput::new(vec![1], 1, SamplingOptions::default(), Vec::new()).unwrap(),
        )
        .unwrap();
        let request_engine = Arc::clone(&engine);
        let generation = tokio::spawn(async move {
            request_engine
                .generate(request, CancellationToken::new())
                .await
        });
        tokio::time::timeout(Duration::from_secs(5), generation_entered_rx)
            .await
            .unwrap()
            .unwrap();

        let shutdown_engine = Arc::clone(&engine);
        let shutdown = tokio::spawn(async move { shutdown_engine.shutdown().await });
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut shutdown_entered_rx)
                .await
                .is_err()
        );

        executor.generation_release.add_permits(1);
        let stream = tokio::time::timeout(Duration::from_secs(5), generation)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        tokio::time::timeout(Duration::from_secs(5), shutdown_entered_rx)
            .await
            .unwrap()
            .unwrap();

        let mut later_admission = Box::pin(engine.admit());
        assert!(
            tokio::time::timeout(Duration::from_millis(20), &mut later_admission)
                .await
                .is_err()
        );
        executor.shutdown_release.add_permits(1);
        shutdown.await.unwrap().unwrap();
        assert!(matches!(
            later_admission.await,
            Err(EngineError::ModelUnavailable(_))
        ));
        drop(stream);
    }
}
