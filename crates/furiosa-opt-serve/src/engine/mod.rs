//! Owns model executors, typed task dispatch, request admission, and engine lifecycle.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use crate::{
    config::ServingEngineConfig,
    error::ServeError,
    execution::{DecoderExecutor, ModelInfo, inspect_checkpoint_async},
    media::{H3VideoExecutor, MediaEncoderExecutor},
    tasks::TaskKind,
};

mod benchmark;
mod control;
mod dispatch;
mod executors;
mod inspection;
mod tool_call;
pub use crate::ports::GenerationStream;
pub(crate) use crate::ports::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, GenerationExecutor, RerankExecutor,
    VideoGenerationExecutor,
};
pub use benchmark::{
    BenchmarkCacheTier, BenchmarkEngineTimings, BenchmarkMetricSummary, BenchmarkMetricsScope,
    BenchmarkModel, BenchmarkPlan, BenchmarkPromptReport, BenchmarkReport, BenchmarkSampling,
    BenchmarkTimingReport, BenchmarkTokenTotals, BenchmarkWorkload, BenchmarkWorkloadReport,
    LatencySummary,
};
use executors::{ExecutorRegistration, TaskExecutors};
pub use inspection::{InspectionModel, InspectionReport, TopologyInfo};

/// Typed serving requests, admission, scheduling, routing, cancellation, and lifecycle.
///
/// Share the engine with HTTP serving through `Arc` when needed. Call [`Self::shutdown`] to close
/// admission and drain accepted work before releasing model/cache resources. The HTTP listener
/// runs through [`crate::serve`]. Dropping without successful shutdown warns, but does not drain
/// accepted work.
pub struct ServingEngine {
    config: ServingEngineConfig,
    model_info: BTreeMap<String, ModelInfo>,
    executors: BTreeMap<String, TaskExecutors>,
    accepting: AtomicBool,
    shutdown_complete: tokio::sync::Mutex<crate::lifecycle::ShutdownState>,
}

impl Drop for ServingEngine {
    fn drop(&mut self) {
        match self.shutdown_complete.try_lock() {
            Ok(state) => {
                if let Some(reason) = shutdown_drop_warning(&state) {
                    tracing::warn!(%reason, "ServingEngine dropped without a successful shutdown");
                }
            }
            Err(_) => {
                tracing::warn!("ServingEngine dropped while shutdown completion was unconfirmed");
            }
        }
    }
}

fn shutdown_drop_warning(state: &crate::lifecycle::ShutdownState) -> Option<&str> {
    match state {
        crate::lifecycle::ShutdownState::Running => Some("shutdown was not completed"),
        crate::lifecycle::ShutdownState::Complete => None,
        crate::lifecycle::ShutdownState::Failed(error) => Some(error),
    }
}

#[cfg(test)]
mod drop_tests {
    use super::shutdown_drop_warning;
    use crate::lifecycle::ShutdownState;

    #[test]
    fn drop_warning_distinguishes_incomplete_complete_and_failed_shutdown() {
        assert_eq!(
            shutdown_drop_warning(&ShutdownState::Running),
            Some("shutdown was not completed")
        );
        assert_eq!(shutdown_drop_warning(&ShutdownState::Complete), None);

        let failed = ShutdownState::Failed("worker drain failed".into());
        assert_eq!(shutdown_drop_warning(&failed), Some("worker drain failed"));
    }
}

impl ServingEngine {
    /// Load configured models and initialize the active serving engine.
    pub async fn new(config: ServingEngineConfig) -> Result<Self, ServeError> {
        Self::new_with_devices(config, None).await
    }

    /// Initialize with caller-owned logical devices matched to configured placements.
    ///
    /// `Some` requires one logical `furiosa_opt_std::prelude::Device` per configured placement;
    /// each device may span multiple physical chips. Missing or unused devices fail initialization.
    /// `None` opens the configured placements normally.
    pub async fn new_with_devices(
        config: ServingEngineConfig,
        devices: Option<Vec<furiosa_opt_std::prelude::Device>>,
    ) -> Result<Self, ServeError> {
        let mut devices = devices.map_or_else(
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
                    ServeError::Unsupported(format!(
                        "model {:?} has no production task adapter for its registered output",
                        model.alias
                    ))
                })?;
                Ok((model, task, snapshot))
            })
            .collect::<Result<Vec<_>, ServeError>>()?;
        drop(inspected_models);
        let start_result = async {
            let mut devices = devices;
            for (model, task, snapshot) in production_tasks {
                let (registered, remaining_devices) = match task {
                    TaskKind::Encode => {
                        let (executor, devices) = MediaEncoderExecutor::load(
                            model.clone(),
                            snapshot,
                            config.limits().clone(),
                            devices,
                        )
                        .await?;
                        let executor: Arc<dyn EncodeExecutor> = executor;
                        let mut registered = TaskExecutors::default();
                        registered
                            .register(&model.alias, ExecutorRegistration::Encode(executor))?;
                        (registered, devices)
                    }
                    TaskKind::GenerateVideo => {
                        let (executor, devices) = H3VideoExecutor::load(
                            model.clone(),
                            snapshot,
                            config.limits().clone(),
                            devices,
                        )
                        .await?;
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
            Ok::<_, ServeError>(devices)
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
            accepting: AtomicBool::new(true),
            shutdown_complete: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
        })
    }

    pub(crate) fn default_max_output_tokens(&self) -> usize {
        self.config.limits().input.max_output_tokens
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
pub(crate) mod test_support {
    use super::*;
    pub(crate) fn engine(
        config: ServingEngineConfig,
        executor: Arc<dyn GenerationExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Generate(executor))
    }

    pub(crate) fn video_engine(
        config: ServingEngineConfig,
        executor: Arc<dyn VideoGenerationExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Video(executor))
    }

    pub(crate) fn embedding_engine(
        config: ServingEngineConfig,
        executor: Arc<dyn crate::ports::EmbeddingExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Embed(executor))
    }

    pub(crate) fn rerank_engine(
        config: ServingEngineConfig,
        executor: Arc<dyn crate::ports::RerankExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Rerank(executor))
    }

    pub(crate) fn classify_engine(
        config: ServingEngineConfig,
        executor: Arc<dyn crate::ports::ClassificationExecutor>,
    ) -> ServingEngine {
        engine_with_registration(config, ExecutorRegistration::Classify(executor))
    }

    fn engine_with_registration(
        config: ServingEngineConfig,
        registration: ExecutorRegistration,
    ) -> ServingEngine {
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
        ServingEngine {
            config,
            model_info: BTreeMap::new(),
            executors: BTreeMap::from([("transport-fixture".into(), tasks)]),
            accepting: AtomicBool::new(true),
            shutdown_complete: tokio::sync::Mutex::new(crate::lifecycle::ShutdownState::Running),
        }
    }
}
