//! Build the public service facade from config and typed task executors.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{
    config::ServeConfig,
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

pub struct ServingEngineBuilder {
    config: ServeConfig,
    devices: crate::devices::Devices,
}

impl super::ServingEngine {
    pub fn builder(config: ServeConfig) -> ServingEngineBuilder {
        ServingEngineBuilder {
            config,
            devices: Default::default(),
        }
    }
}

impl ServingEngineBuilder {
    /// Consume caller-owned devices matched to each configured exact placement.
    ///
    /// Every configured device must be supplied, and unused devices are rejected.
    pub fn with_devices(mut self, devices: Vec<furiosa_opt_std::prelude::Device>) -> Self {
        self.devices = crate::devices::Devices::supplied(devices);
        self
    }

    pub async fn build(self) -> Result<ServingEngine, ServeError> {
        let ServingEngineBuilder { config, devices } = self;
        config.validate()?;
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
        for (model, task, snapshot) in production_tasks {
            let mut registered = TaskExecutors::default();
            match task {
                TaskKind::Encode => {
                    let executor: Arc<dyn EncodeExecutor> = MediaEncoderExecutor::load(
                        model.clone(),
                        snapshot,
                        config.limits.clone(),
                        devices.clone(),
                    )
                    .await?;
                    registered.register(&model.alias, ExecutorRegistration::Encode(executor))?;
                }
                TaskKind::GenerateVideo => {
                    let executor: Arc<dyn VideoGenerationExecutor> = H3VideoExecutor::load(
                        model.clone(),
                        snapshot,
                        config.limits.clone(),
                        devices.clone(),
                    )
                    .await?;
                    registered.register(&model.alias, ExecutorRegistration::Video(executor))?;
                }
                TaskKind::Generate | TaskKind::Embed | TaskKind::Rerank | TaskKind::Classify => {
                    let executor = DecoderExecutor::load(
                        model.clone(),
                        snapshot,
                        config.limits.clone(),
                        config.scheduler.clone(),
                        config.dp_routing_profile,
                        devices.clone(),
                    )
                    .await?;
                    registered.with_controller(executor.clone());
                    match task {
                        TaskKind::Generate => {
                            let executor: Arc<dyn GenerationExecutor> = executor;
                            registered
                                .register(&model.alias, ExecutorRegistration::Generate(executor))?;
                        }
                        TaskKind::Embed => {
                            let executor: Arc<dyn EmbeddingExecutor> = executor;
                            registered
                                .register(&model.alias, ExecutorRegistration::Embed(executor))?;
                        }
                        TaskKind::Rerank => {
                            let executor: Arc<dyn RerankExecutor> = executor;
                            registered
                                .register(&model.alias, ExecutorRegistration::Rerank(executor))?;
                        }
                        TaskKind::Classify => {
                            let executor: Arc<dyn ClassificationExecutor> = executor;
                            registered
                                .register(&model.alias, ExecutorRegistration::Classify(executor))?;
                        }
                        TaskKind::Encode | TaskKind::GenerateVideo => {
                            unreachable!("production decoder task was preflighted")
                        }
                    }
                }
            }
            executors.insert(model.alias.clone(), registered);
        }
        devices.finish()?;
        Ok(ServingEngine {
            inner: Arc::new(ServeInner {
                config,
                model_info,
                executors,
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(false),
            }),
        })
    }
}
