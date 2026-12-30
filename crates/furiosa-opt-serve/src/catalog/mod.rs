use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::ServeError;
use crate::topology::ModelTopology;

mod capability;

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
        output: Option<furiosa_opt_models::decoder::Kind>,
    ) -> Option<Self> {
        if pipeline {
            return Some(Self::Pipeline);
        }
        match output {
            Some(furiosa_opt_models::decoder::Kind::Tokens) => Some(Self::Generate),
            Some(furiosa_opt_models::decoder::Kind::Hidden) => None,
            Some(furiosa_opt_models::decoder::Kind::Scores) => None,
            None => Some(Self::Encode),
        }
    }

    pub(crate) const fn from_decoder_output(
        output: furiosa_opt_models::decoder::Kind,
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

/// Summarize validated configured roots without duplicating the model registry.
pub fn engine_registry(models: &[crate::execution::EngineModelInfo]) -> Vec<EngineRegistryInfo> {
    let mut architectures = BTreeMap::<String, Vec<EngineImplementationInfo>>::new();
    for model in models {
        let entries = architectures.entry(model.architecture.clone()).or_default();
        if entries.iter().any(|entry| {
            entry.size == model.implementation_size
                && entry.class == model.model_class
                && entry.required_chips == model.required_chips_per_group
        }) {
            continue;
        }
        entries.push(EngineImplementationInfo {
            size: model.implementation_size.clone(),
            class: model.model_class.clone(),
            task: model.task,
            required_chips: model.required_chips_per_group,
            topologies: model.topologies.clone(),
            output: None,
        });
    }
    architectures
        .into_iter()
        .map(|(architecture, implementations)| EngineRegistryInfo {
            architecture,
            implementations,
        })
        .collect()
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
