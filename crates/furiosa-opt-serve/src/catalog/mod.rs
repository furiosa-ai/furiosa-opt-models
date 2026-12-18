use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::topology::ModelTopology;
use crate::{config::ModelConfig, error::ServeError};

mod capability;

use furiosa_opt_models::models::Class;

pub use capability::{CapabilityError, SamplerFeature, TaskCapabilities, TaskCapabilitySpec};

/// Task selected by `furiosa-opt-serve` for a registered model implementation.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskKind {
    Generate,
    Embed,
    Rerank,
    Classify,
    Encode,
    Pipeline,
}

impl TaskKind {
    /// Infer the frontend task from a registered output, leaving score heads to task profiles.
    pub(crate) const fn from_registered_output(
        pipeline: bool,
        output: Option<furiosa_opt_engine::decoder::Output>,
    ) -> Option<Self> {
        if pipeline {
            return Some(Self::Pipeline);
        }
        match output {
            Some(furiosa_opt_engine::decoder::Output::Tokens) => Some(Self::Generate),
            Some(furiosa_opt_engine::decoder::Output::Hidden) => None,
            Some(furiosa_opt_engine::decoder::Output::Scores) => None,
            None => Some(Self::Encode),
        }
    }

    pub(crate) const fn from_decoder_output(
        output: furiosa_opt_engine::decoder::Output,
    ) -> Option<Self> {
        Self::from_registered_output(false, Some(output))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ModelManifest {
    pub alias: String,
    pub checkpoint: String,
    #[serde(default)]
    pub checkpoint_digest: Option<String>,
    pub tasks: Vec<TaskCapabilities>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EngineImplementationInfo {
    pub size: String,
    pub class: String,
    pub task: Option<TaskKind>,
    pub required_chips: usize,
    pub topologies: Vec<ModelTopology>,
    pub output: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EngineRegistryInfo {
    pub architecture: String,
    pub implementations: Vec<EngineImplementationInfo>,
}

/// Snapshot engine's public registry. Empty/refused architecture rows are excluded by contract.
pub fn engine_registry() -> Vec<EngineRegistryInfo> {
    furiosa_opt_engine::registry::ARCHITECTURES
        .iter()
        .filter(|(_, implementations)| !implementations.is_empty())
        .map(|(architecture, implementations)| EngineRegistryInfo {
            architecture: (*architecture).to_owned(),
            implementations: implementations
                .iter()
                .map(|implementation| EngineImplementationInfo {
                    size: implementation.size().to_owned(),
                    class: format!("{:?}", implementation.class()),
                    // Registry entries expose identity and chip count. Decoder output is known
                    // only after selecting an executable for a concrete checkpoint.
                    task: is_pipeline_class(implementation.class()).then_some(TaskKind::Pipeline),
                    required_chips: implementation.chips(),
                    output: None,
                    topologies: if is_pipeline_class(implementation.class()) {
                        Vec::new()
                    } else {
                        registered_topologies(implementation.chips())
                    },
                })
                .collect(),
        })
        .collect()
}

pub(crate) fn is_pipeline_class(class: Class) -> bool {
    class.family == "minimax_h3" && class.name == "Pipeline"
}

pub(crate) fn registered_topologies(chips: usize) -> Vec<ModelTopology> {
    // Required decoder/encoder routes are single-chip. Pipeline chip ownership is independent
    // of decoder TP/PP degrees; data-parallel replicas each use the single-chip model contract.
    if chips == 1 {
        vec![ModelTopology::SINGLE]
    } else {
        Vec::new()
    }
}

#[derive(Clone, Debug, Default)]
pub struct Catalog {
    by_alias: BTreeMap<String, ModelManifest>,
}

impl Catalog {
    pub fn from_manifests(
        manifests: impl IntoIterator<Item = ModelManifest>,
    ) -> Result<Self, ServeError> {
        let mut by_alias = BTreeMap::new();
        for manifest in manifests {
            validate_manifest(&manifest)?;
            let alias = manifest.alias.clone();
            if by_alias.insert(alias.clone(), manifest).is_some() {
                return Err(ServeError::Config(format!(
                    "duplicate model manifest alias {alias:?}"
                )));
            }
        }
        Ok(Self { by_alias })
    }

    pub fn from_config(configs: &[ModelConfig]) -> Result<Self, ServeError> {
        let manifests = configs.iter().map(|config| ModelManifest {
            alias: config.alias.clone(),
            checkpoint: config.checkpoint.clone(),
            checkpoint_digest: config.revision.clone(),
            // Runtime-discovered capabilities replace this bootstrap placeholder as each model
            // loads. Never infer modalities or topology support from an alias.
            tasks: Vec::new(),
        });
        Self::from_manifests(manifests)
    }

    pub fn get(&self, alias: &str) -> Option<&ModelManifest> {
        self.by_alias.get(alias)
    }

    pub fn manifests(&self) -> impl Iterator<Item = &ModelManifest> {
        self.by_alias.values()
    }

    pub fn require_task(
        &self,
        alias: &str,
        task: TaskKind,
    ) -> Result<&TaskCapabilities, ServeError> {
        let manifest = self
            .get(alias)
            .ok_or_else(|| ServeError::NotFound(alias.to_owned()))?;
        manifest
            .tasks
            .iter()
            .find(|capability| capability.task() == task)
            .ok_or_else(|| {
                ServeError::Unsupported(format!("model {alias:?} does not declare task {task:?}"))
            })
    }

    pub fn set_tasks(
        &mut self,
        alias: &str,
        tasks: Vec<TaskCapabilities>,
    ) -> Result<(), ServeError> {
        let manifest = self
            .by_alias
            .get_mut(alias)
            .ok_or_else(|| ServeError::ModelUnavailable(alias.to_owned()))?;
        validate_tasks(&manifest.alias, &tasks)?;
        manifest.tasks = tasks;
        Ok(())
    }
}

fn validate_manifest(manifest: &ModelManifest) -> Result<(), ServeError> {
    if manifest.alias.trim().is_empty() || manifest.checkpoint.trim().is_empty() {
        return Err(ServeError::Config(
            "model manifest alias and checkpoint must not be empty".into(),
        ));
    }
    validate_tasks(&manifest.alias, &manifest.tasks)
}

fn validate_tasks(alias: &str, tasks: &[TaskCapabilities]) -> Result<(), ServeError> {
    let mut seen = std::collections::HashSet::new();
    for task in tasks {
        if !seen.insert(task.task()) {
            return Err(ServeError::Config(format!(
                "manifest {alias:?} repeats task {:?}",
                task.task(),
            )));
        }
    }
    Ok(())
}
