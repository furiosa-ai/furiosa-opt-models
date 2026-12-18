//! Build the public service facade from config and typed task executors.

use std::{
    collections::BTreeMap,
    sync::{Arc, atomic::AtomicBool},
};

use tokio::sync::Semaphore;

use crate::{
    catalog::{Catalog, TaskKind},
    config::ServeConfig,
    error::ServeError,
    execution::EngineExecutor,
    execution::inspect_checkpoint_async,
    media::{MediaEncoderExecutor, MediaUrlFetcher},
    video::H3VideoExecutor,
};

use super::{
    ClassificationExecutor, EmbeddingExecutor, EncodeExecutor, ExecutorRegistration,
    GenerationExecutor, RerankExecutor, ServeEngine, ServeInner, TaskExecutors,
    VideoGenerationExecutor,
};

pub struct ServeEngineBuilder {
    config: ServeConfig,
    registrations: Vec<(String, ExecutorRegistration)>,
}

impl super::ServeEngine {
    pub fn builder(config: ServeConfig) -> ServeEngineBuilder {
        ServeEngineBuilder {
            config,
            registrations: Vec::new(),
        }
    }
}

impl ServeEngineBuilder {
    /// Register one typed generation implementation for a configured model alias.
    pub fn generation_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn GenerationExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Generate(executor)));
        self
    }

    /// Register one typed embedding implementation for a configured model alias.
    pub fn embedding_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn EmbeddingExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Embed(executor)));
        self
    }

    /// Register one native media encoding implementation for a configured model alias.
    pub fn encode_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn EncodeExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Encode(executor)));
        self
    }

    /// Register one query/document scoring implementation for a configured model alias.
    pub fn rerank_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn RerankExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Rerank(executor)));
        self
    }

    /// Register one fixed-label scoring implementation for a configured model alias.
    pub fn classification_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn ClassificationExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Classify(executor)));
        self
    }

    /// Register one typed pipeline implementation for a configured model alias.
    pub fn video_generation_executor(
        mut self,
        alias: impl Into<String>,
        executor: Arc<dyn VideoGenerationExecutor>,
    ) -> Self {
        self.registrations
            .push((alias.into(), ExecutorRegistration::Video(executor)));
        self
    }

    pub async fn build(self) -> Result<ServeEngine, ServeError> {
        let ServeEngineBuilder {
            config,
            registrations,
        } = self;
        config.validate()?;
        let media_fetch_slots = Arc::new(Semaphore::new(config.limits.media_workers));
        let media_url_fetchers = config
            .models
            .iter()
            .filter(|model| !model.media_url_origins.is_empty())
            .map(|model| {
                MediaUrlFetcher::new(&model.media_url_origins, media_fetch_slots.clone())
                    .map(|fetcher| (model.alias.clone(), fetcher))
            })
            .collect::<Result<BTreeMap<_, _>, _>>()?;
        let configured = config
            .models
            .iter()
            .map(|model| model.alias.as_str())
            .collect::<std::collections::HashSet<_>>();
        let mut executors = BTreeMap::<String, TaskExecutors>::new();
        for (alias, registration) in registrations {
            if !configured.contains(alias.as_str()) {
                return Err(ServeError::Config(format!(
                    "executor registered for unknown alias {alias:?}"
                )));
            }
            executors
                .entry(alias.clone())
                .or_default()
                .register(&alias, registration)?;
        }
        let mut inspected_models = BTreeMap::new();
        for model in &config.models {
            let (info, snapshot, processor) = inspect_checkpoint_async(model).await?;
            inspected_models.insert(model.alias.clone(), (info, snapshot, processor));
        }
        let engine_models = inspected_models
            .iter()
            .map(|(alias, (info, _, _))| (alias.clone(), (*info).clone()))
            .collect::<BTreeMap<_, _>>();
        let production_tasks = config
            .models
            .iter()
            .filter(|model| !executors.contains_key(&model.alias))
            .map(|model| {
                let (info, snapshot, processor) = inspected_models
                    .remove(&model.alias)
                    .expect("every configured model has been inspected");
                let task = info.task.ok_or_else(|| {
                    ServeError::Unsupported(format!(
                        "model {:?} has no production task adapter for its registered output",
                        model.alias
                    ))
                })?;
                Ok((model, task, snapshot, processor))
            })
            .collect::<Result<Vec<_>, ServeError>>()?;
        drop(inspected_models);
        for (model, task, snapshot, processor) in production_tasks {
            let mut registered = TaskExecutors::default();
            match task {
                TaskKind::Encode => {
                    let executor: Arc<dyn EncodeExecutor> =
                        MediaEncoderExecutor::load(model.clone(), snapshot, config.limits.clone())
                            .await?;
                    registered.register(&model.alias, ExecutorRegistration::Encode(executor))?;
                }
                TaskKind::Pipeline => {
                    let executor: Arc<dyn VideoGenerationExecutor> =
                        H3VideoExecutor::load(model.clone(), snapshot, config.limits.clone())
                            .await?;
                    registered.register(&model.alias, ExecutorRegistration::Video(executor))?;
                }
                TaskKind::Generate | TaskKind::Embed | TaskKind::Rerank | TaskKind::Classify => {
                    let executor = EngineExecutor::load(
                        model.clone(),
                        snapshot,
                        processor,
                        config.limits.clone(),
                        config.scheduler.clone(),
                        config.dp_routing_profile,
                    )
                    .await?;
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
                        TaskKind::Encode | TaskKind::Pipeline => {
                            unreachable!("production decoder task was preflighted")
                        }
                    }
                }
            }
            executors.insert(model.alias.clone(), registered);
        }
        let mut catalog = Catalog::from_config(&config.models)?;
        for model in &config.models {
            if let Some(executor) = executors.get(&model.alias) {
                catalog.set_tasks(&model.alias, executor.capabilities())?;
            }
        }
        Ok(ServeEngine {
            inner: Arc::new(ServeInner {
                config,
                catalog,
                engine_models,
                executors,
                media_url_fetchers,
                accepting: AtomicBool::new(true),
                shutdown_complete: tokio::sync::Mutex::new(false),
            }),
        })
    }
}
