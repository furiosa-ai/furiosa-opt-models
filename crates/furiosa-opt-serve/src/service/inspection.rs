//! Inspect configured and loaded models through their validated native root metadata.

use super::{ServeEngine, TaskExecutors};
use crate::{
    config::{ModelConfig, ServeConfig},
    error::ServeError,
    execution::{ModelInfo, inspect_checkpoint},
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

impl ServeEngine {
    pub fn inspect_config(
        config: &ServeConfig,
        alias: Option<&str>,
    ) -> Result<InspectionReport, ServeError> {
        config.validate()?;
        if let Some(alias) = alias
            && !config.models.iter().any(|model| model.alias == alias)
        {
            return Err(ServeError::NotFound(alias.to_owned()));
        }
        let models = config
            .models
            .iter()
            .filter(|model| alias.is_none_or(|alias| model.alias == alias))
            .map(|config| {
                let model = inspect_checkpoint(config)?;
                let supported_tasks = model.task.into_iter().collect();
                Ok(InspectionModel {
                    model,
                    loaded: false,
                    configured_topology: TopologyInfo::from(config),
                    supported_tasks,
                })
            })
            .collect::<Result<Vec<_>, ServeError>>()?;
        Ok(InspectionReport {
            ready: false,
            models,
        })
    }

    pub fn inspect(&self, alias: Option<&str>) -> Result<InspectionReport, ServeError> {
        if let Some(alias) = alias {
            self.executors(alias)?;
        }
        let models = self
            .inner
            .config
            .models
            .iter()
            .filter(|model| alias.is_none_or(|alias| model.alias == alias))
            .map(|config| {
                let executor = self.inner.executors.get(&config.alias);
                InspectionModel {
                    model: self.inner.model_info[&config.alias].clone(),
                    loaded: executor.is_some_and(TaskExecutors::is_loaded),
                    configured_topology: TopologyInfo::from(config),
                    supported_tasks: executor
                        .map(TaskExecutors::supported_tasks)
                        .unwrap_or_default(),
                }
            })
            .collect();
        Ok(InspectionReport {
            ready: self.is_ready(),
            models,
        })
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
