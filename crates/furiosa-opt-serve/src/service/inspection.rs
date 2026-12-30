//! Report configured manifests, loaded models, topology, and validated root specifications.

use serde::Serialize;

use crate::{
    catalog::{EngineRegistryInfo, ModelManifest, engine_registry},
    config::{ModelConfig, ServeConfig},
    error::ServeError,
    execution::{EngineModelInfo, inspect_checkpoint},
};

use super::{ServeEngine, TaskExecutors};

#[derive(Clone, Debug, Serialize)]
pub struct InspectionModel {
    pub manifest: ModelManifest,
    pub loaded: bool,
    pub configured_topology: Option<TopologyInfo>,
    pub engine: Option<EngineModelInfo>,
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
    /// Configured implementations, derived from their validated model specifications.
    pub engine_registry: Vec<EngineRegistryInfo>,
}

impl ServeEngine {
    /// Inspect checkpoint registry choices without opening devices or loading model weights.
    pub fn inspect_config(
        config: &ServeConfig,
        alias: Option<&str>,
    ) -> Result<InspectionReport, ServeError> {
        config.validate()?;
        if let Some(alias) = alias
            && !config.models.iter().any(|model| model.alias == alias)
        {
            return Err(ServeError::ModelUnavailable(alias.to_owned()));
        }
        let catalog = super::builder::catalog_from_config(&config.models)?;
        let models = catalog
            .manifests()
            .filter(|manifest| alias.is_none_or(|selected| manifest.alias == selected))
            .map(|manifest| {
                let model = config
                    .models
                    .iter()
                    .find(|model| model.alias == manifest.alias)
                    .expect("catalog aliases come from configuration");
                Ok(InspectionModel {
                    manifest: manifest.clone(),
                    loaded: false,
                    engine: Some(inspect_checkpoint(model)?),
                    configured_topology: Some(TopologyInfo::from(model)),
                })
            })
            .collect::<Result<Vec<_>, ServeError>>()?;
        Ok(InspectionReport {
            ready: false,
            engine_registry: engine_registry(
                &models
                    .iter()
                    .filter_map(|model| model.engine.clone())
                    .collect::<Vec<_>>(),
            ),
            models,
        })
    }

    pub fn inspect(&self, alias: Option<&str>) -> Result<InspectionReport, ServeError> {
        if let Some(alias) = alias {
            if self.inner.catalog.get(alias).is_none() {
                return Err(ServeError::ModelUnavailable(alias.to_owned()));
            }
        }
        let models: Vec<InspectionModel> = self
            .inner
            .catalog
            .manifests()
            .filter(|manifest| alias.is_none_or(|selected| manifest.alias == selected))
            .map(|manifest| {
                let loaded = self
                    .inner
                    .executors
                    .get(&manifest.alias)
                    .is_some_and(TaskExecutors::is_loaded);
                InspectionModel {
                    manifest: manifest.clone(),
                    loaded,
                    engine: self.inner.engine_models.get(&manifest.alias).cloned(),
                    configured_topology: self
                        .inner
                        .config
                        .models
                        .iter()
                        .find(|model| model.alias == manifest.alias)
                        .map(TopologyInfo::from),
                }
            })
            .collect();
        Ok(InspectionReport {
            ready: self.is_ready(),
            engine_registry: engine_registry(
                &models
                    .iter()
                    .filter_map(|model| model.engine.clone())
                    .collect::<Vec<_>>(),
            ),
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
