//! Load model executors and start the serving engine's workers.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{
    config::ServingEngineConfig,
    cpu::CpuWorkLimiter,
    error::ServeError,
    execution::DecoderExecutor,
    execution::inspect_checkpoint_async,
    media::{H3VideoExecutor, MediaEncoderExecutor},
    tasks::TaskKind,
};

use super::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, ExecutorRegistration,
    GenerationExecutor, RerankExecutor, ServeInner, ServingEngine, TaskExecutors,
    VideoGenerationExecutor,
};

impl ServingEngine {
    /// Load configured models and start their workers.
    pub async fn start(config: ServingEngineConfig) -> Result<Self, ServeError> {
        start(config, crate::devices::Devices::default()).await
    }

    /// Start the engine using caller-owned devices matched to each configured placement.
    ///
    /// Every configured device must be supplied, and unused devices are rejected.
    pub async fn start_with_devices(
        config: ServingEngineConfig,
        devices: Vec<furiosa_opt_std::prelude::Device>,
    ) -> Result<Self, ServeError> {
        start(config, crate::devices::Devices::supplied(devices)).await
    }
}

async fn start(
    config: ServingEngineConfig,
    devices: crate::devices::Devices,
) -> Result<ServingEngine, ServeError> {
    config.validate()?;
    let cpu_workers = CpuWorkLimiter::new(config.limits.cpu_workers);
    let mut executors = BTreeMap::<String, TaskExecutors>::new();
    let mut inspected_models = BTreeMap::new();
    for model in &config.models {
        let (info, snapshot) = inspect_checkpoint_async(model).await?;
        inspected_models.insert(model.alias.clone(), (info, snapshot));
    }
    let model_info = inspected_models
        .iter()
        .map(|(alias, (info, _))| (alias.clone(), (*info).clone()))
        .collect::<BTreeMap<_, _>>();
    let engine_cpu_workers = cpu_workers.clone();
    let production_tasks = config
        .models
        .iter()
        .map(|model| {
            let (info, snapshot) = inspected_models
                .remove(&model.alias)
                .expect("every configured model has been inspected");
            let task = info.task.ok_or_else(|| {
                ServeError::Unsupported(format!(
                    "model {:?} has no production task adapter for its registered output",
                    model.alias
                ))
            })?;
            Ok((model, task, snapshot))
        })
        .collect::<Result<Vec<_>, ServeError>>()?;
    drop(inspected_models);
    let start_result = {
        let config_ref = &config;
        let devices_ref = &devices;
        let executors_ref = &mut executors;
        async move {
            for (model, task, snapshot) in production_tasks {
                let mut registered = TaskExecutors::default();
                match task {
                    TaskKind::Encode => {
                        let executor: Arc<dyn EncodeExecutor> = MediaEncoderExecutor::load(
                            model.clone(),
                            snapshot,
                            config_ref.limits.clone(),
                            cpu_workers.clone(),
                            devices_ref.to_owned(),
                        )
                        .await?;
                        registered
                            .register(&model.alias, ExecutorRegistration::Encode(executor))?;
                    }
                    TaskKind::GenerateVideo => {
                        let executor: Arc<dyn VideoGenerationExecutor> = H3VideoExecutor::load(
                            model.clone(),
                            snapshot,
                            config_ref.limits.clone(),
                            cpu_workers.clone(),
                            devices_ref.to_owned(),
                        )
                        .await?;
                        registered.register(&model.alias, ExecutorRegistration::Video(executor))?;
                    }
                    TaskKind::Generate
                    | TaskKind::Embed
                    | TaskKind::Rerank
                    | TaskKind::Classify => {
                        let executor = DecoderExecutor::load(
                            model.clone(),
                            snapshot,
                            config_ref.limits.clone(),
                            config_ref.scheduler.clone(),
                            config_ref.dp_routing_profile,
                            devices_ref.to_owned(),
                            cpu_workers.clone(),
                        )
                        .await?;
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
                    }
                }
                executors_ref.insert(model.alias.clone(), registered);
            }
            Ok::<_, ServeError>(())
        }
        .await
    };
    if let Err(error) = start_result {
        shutdown_executors(&executors).await;
        return Err(error);
    }
    if let Err(error) = devices.finish() {
        shutdown_executors(&executors).await;
        return Err(error);
    }
    Ok(ServingEngine {
        inner: Arc::new(ServeInner {
            config,
            model_info,
            executors,
            cpu_workers: engine_cpu_workers,
            accepting: AtomicBool::new(true),
            shutdown_complete: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
        }),
    })
}

async fn shutdown_executors(executors: &BTreeMap<String, TaskExecutors>) {
    let results =
        futures_util::future::join_all(executors.values().map(TaskExecutors::shutdown)).await;
    for error in results.into_iter().filter_map(Result::err) {
        tracing::warn!(%error, "failed to stop executor after serving-engine startup failure");
    }
}
