//! Inspect configured and loaded models through their validated native root metadata.

use super::{Engine, TaskExecutors};
use crate::{
    config::{EngineConfig, ModelConfig},
    error::EngineError,
    execution::{ModelInfo, inspect_checkpoint_async},
    tasks::TaskKind,
};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct InspectionModel {
    pub model: ModelInfo,
    pub loaded: bool,
    pub configured_topology: TopologyInfo,
    pub supported_tasks: Vec<TaskKind>,
}

#[derive(Clone, Debug, Serialize)]
pub struct TopologyInfo {
    pub data_parallel: usize,
    pub tensor_parallel: usize,
    pub pipeline_parallel: usize,
    pub chips: Vec<usize>,
}

#[derive(Clone, Debug, Serialize)]
pub struct InspectionReport {
    pub ready: bool,
    pub models: Vec<InspectionModel>,
}

impl Engine {
    pub async fn inspect_config(
        config: &EngineConfig,
        alias: Option<&str>,
    ) -> Result<InspectionReport, EngineError> {
        if let Some(alias) = alias
            && !config.models().iter().any(|model| model.alias == alias)
        {
            return Err(EngineError::NotFound(alias.to_owned()));
        }
        let mut models = Vec::new();
        for configured in config
            .models()
            .iter()
            .filter(|model| alias.is_none_or(|alias| model.alias == alias))
        {
            let (model, _) = inspect_checkpoint_async(configured).await?;
            let supported_tasks = model.task.into_iter().collect();
            models.push(InspectionModel {
                model,
                loaded: false,
                configured_topology: TopologyInfo::from(configured),
                supported_tasks,
            });
        }
        Ok(InspectionReport {
            ready: false,
            models,
        })
    }

    pub fn inspect(&self, alias: Option<&str>) -> Result<InspectionReport, EngineError> {
        let state = self.state.try_read().map_err(|_| {
            EngineError::ModelUnavailable("serving engine state is being shut down".into())
        })?;
        if let Some(alias) = alias {
            if !state.executors.contains_key(alias) {
                return Err(EngineError::NotFound(alias.to_owned()));
            }
        }
        let models = self
            .config
            .models()
            .iter()
            .filter(|model| alias.is_none_or(|alias| model.alias == alias))
            .map(|config| {
                let executor = state.executors.get(&config.alias);
                InspectionModel {
                    model: self.model_info[&config.alias].clone(),
                    loaded: executor.is_some_and(TaskExecutors::is_loaded),
                    configured_topology: TopologyInfo::from(config),
                    supported_tasks: executor
                        .map(TaskExecutors::supported_tasks)
                        .unwrap_or_default(),
                }
            })
            .collect();
        let ready = matches!(&state.lifecycle, crate::lifecycle::LifecycleState::Running)
            && !self.config.models().is_empty()
            && self.config.models().iter().all(|model| {
                state
                    .executors
                    .get(&model.alias)
                    .is_some_and(TaskExecutors::is_ready)
            });
        Ok(InspectionReport { ready, models })
    }
}
impl From<&ModelConfig> for TopologyInfo {
    fn from(model: &ModelConfig) -> Self {
        Self {
            data_parallel: model.data_parallel,
            tensor_parallel: model.tensor_parallel,
            pipeline_parallel: model.pipeline_parallel,
            chips: model.chips.clone(),
        }
    }
}
