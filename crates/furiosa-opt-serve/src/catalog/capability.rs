use serde::{Deserialize, Serialize};
use std::{error::Error, fmt};

use super::TaskKind;
use crate::request::Modality;
use crate::topology::ModelTopology;

/// Sampling behavior implemented by a task's execution adapter.
#[derive(Clone, Copy, Debug, Deserialize, Eq, Hash, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerFeature {
    Greedy,
}

/// Complete capability declaration validated before it becomes a task profile.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TaskCapabilitySpec {
    pub task: TaskKind,
    #[serde(default)]
    pub accepts: Vec<Modality>,
    #[serde(default)]
    pub generates: Vec<Modality>,
    pub context_window: usize,
    /// Maximum input units per task call: decoder rows, encoding items, or pipeline requests.
    pub max_rows: usize,
    #[serde(default)]
    pub topologies: Vec<ModelTopology>,
    /// Fixed physical chip width for a pipeline with no decoder TP/PP topology.
    #[serde(default)]
    pub fixed_chips: Option<std::num::NonZeroUsize>,
    #[serde(default)]
    pub sampler: Vec<SamplerFeature>,
}

/// One model task's declared inputs, outputs, context and task-call limits.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(try_from = "TaskCapabilitySpec")]
pub struct TaskCapabilities {
    task: TaskKind,
    accepts: Vec<Modality>,
    generates: Vec<Modality>,
    context_window: usize,
    max_rows: usize,
    topologies: Vec<ModelTopology>,
    #[serde(skip_serializing_if = "Option::is_none")]
    fixed_chips: Option<std::num::NonZeroUsize>,
    sampler: Vec<SamplerFeature>,
}

impl TaskCapabilities {
    /// Construct one complete capability after validating its task, limits, and feature sets.
    pub fn new(spec: TaskCapabilitySpec) -> Result<Self, CapabilityError> {
        spec.try_into()
    }

    pub const fn task(&self) -> TaskKind {
        self.task
    }

    pub fn accepts(&self) -> &[Modality] {
        &self.accepts
    }

    pub fn generates(&self) -> &[Modality] {
        &self.generates
    }

    pub const fn context_window(&self) -> usize {
        self.context_window
    }

    /// Maximum decoder rows, encoding items or pipeline requests in one task call.
    pub const fn max_rows(&self) -> usize {
        self.max_rows
    }

    pub fn topologies(&self) -> &[ModelTopology] {
        &self.topologies
    }

    /// Physical chip width of a fixed pipeline, independent of decoder TP/PP.
    pub fn fixed_chips(&self) -> Option<usize> {
        self.fixed_chips.map(std::num::NonZeroUsize::get)
    }

    pub fn sampler(&self) -> &[SamplerFeature] {
        &self.sampler
    }

    /// Validate task-local limits and require unique, executable topologies.
    fn validate(&self) -> Result<(), CapabilityError> {
        if (self.task == TaskKind::Encode) != (self.context_window == 0) {
            return Err(CapabilityError::InvalidContextWindow(self.task));
        }
        if self.max_rows == 0 {
            return Err(CapabilityError::ZeroRows);
        }
        if self.accepts.is_empty() {
            return Err(CapabilityError::NoAcceptedModalities(self.task));
        }
        if self.task == TaskKind::Encode && self.accepts.contains(&Modality::Text) {
            return Err(CapabilityError::TextInputForEncoder);
        }
        if self.task != TaskKind::Generate && !self.sampler.is_empty() {
            return Err(CapabilityError::SamplerForNonGenerationTask(self.task));
        }
        for modalities in [&self.accepts, &self.generates] {
            let mut seen = std::collections::HashSet::with_capacity(modalities.len());
            if let Some(modality) = modalities.iter().find(|modality| !seen.insert(**modality)) {
                return Err(CapabilityError::DuplicateModality(*modality));
            }
        }
        let mut seen_sampler = std::collections::HashSet::with_capacity(self.sampler.len());
        if let Some(feature) = self
            .sampler
            .iter()
            .find(|feature| !seen_sampler.insert(**feature))
        {
            return Err(CapabilityError::DuplicateSamplerFeature(*feature));
        }
        if self.fixed_chips.is_some()
            && (self.task != TaskKind::Pipeline || !self.topologies.is_empty())
        {
            return Err(CapabilityError::InvalidFixedPlacement);
        }
        if self.topologies.is_empty() && self.fixed_chips.is_none() {
            return Err(CapabilityError::NoTopologies);
        }
        let mut seen = std::collections::HashSet::with_capacity(self.topologies.len());
        if let Some(topology) = self
            .topologies
            .iter()
            .find(|topology| !seen.insert(**topology))
        {
            return Err(CapabilityError::DuplicateTopology(*topology));
        }
        Ok(())
    }
}

impl TryFrom<TaskCapabilitySpec> for TaskCapabilities {
    type Error = CapabilityError;

    fn try_from(spec: TaskCapabilitySpec) -> Result<Self, Self::Error> {
        let capabilities = Self {
            task: spec.task,
            accepts: spec.accepts,
            generates: spec.generates,
            context_window: spec.context_window,
            max_rows: spec.max_rows,
            topologies: spec.topologies,
            fixed_chips: spec.fixed_chips,
            sampler: spec.sampler,
        };
        capabilities.validate()?;
        Ok(capabilities)
    }
}

/// Invalid task-local capability metadata.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CapabilityError {
    InvalidContextWindow(TaskKind),
    ZeroRows,
    NoAcceptedModalities(TaskKind),
    TextInputForEncoder,
    SamplerForNonGenerationTask(TaskKind),
    DuplicateModality(Modality),
    DuplicateSamplerFeature(SamplerFeature),
    NoTopologies,
    InvalidFixedPlacement,
    DuplicateTopology(ModelTopology),
}

impl fmt::Display for CapabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidContextWindow(task) => match task {
                TaskKind::Encode => formatter.write_str("encode context_window must be zero"),
                _ => formatter.write_str("task context_window must be positive"),
            },
            Self::ZeroRows => formatter.write_str("max_rows must be positive"),
            Self::NoAcceptedModalities(task) => {
                write!(formatter, "task {task:?} must accept at least one modality")
            }
            Self::TextInputForEncoder => {
                formatter.write_str("an encode task may accept only media modalities")
            }
            Self::SamplerForNonGenerationTask(task) => {
                write!(formatter, "task {task:?} cannot declare sampler features")
            }
            Self::DuplicateModality(modality) => {
                write!(formatter, "modality {modality:?} is repeated")
            }
            Self::DuplicateSamplerFeature(feature) => {
                write!(formatter, "sampler feature {feature:?} is repeated")
            }
            Self::InvalidFixedPlacement => formatter.write_str(
                "fixed chip placement requires a pipeline task and no decoder topologies",
            ),
            Self::NoTopologies => formatter.write_str("at least one topology is required"),
            Self::DuplicateTopology(topology) => {
                write!(formatter, "topology {topology:?} is repeated")
            }
        }
    }
}

impl Error for CapabilityError {}
