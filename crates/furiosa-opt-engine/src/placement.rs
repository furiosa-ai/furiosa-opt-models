//! One-host chip placement owned by `furiosa-opt-serve`.

use std::collections::HashSet;

use crate::topology::ModelTopology;

use crate::error::EngineError;

/// One validated DP replica's physical chip assignment.
///
/// Chips are ordered stage-major, then tensor-rank-major: index `pp * TP + tp`.
#[derive(Clone, Debug)]
pub(crate) struct ModelGroupPlacement {
    chips: Vec<u8>,
}

/// Validated chip assignments for one decoder topology or one native pipeline.
#[derive(Clone, Debug)]
pub(crate) enum ModelPlacement {
    Decoder {
        topology: ModelTopology,
        groups: Vec<ModelGroupPlacement>,
    },
    PipelineDeclared {
        chips: Vec<u8>,
    },
}

impl ModelPlacement {
    /// Validate decoder group widths and chip uniqueness once at configuration resolution.
    pub(crate) fn decoder(
        topology: ModelTopology,
        groups: Vec<Vec<u8>>,
        alias: &str,
    ) -> Result<Self, EngineError> {
        let groups = validate_groups(groups, topology.chips(), alias)?;
        Ok(Self::Decoder {
            topology,
            groups: groups
                .into_iter()
                .map(|chips| ModelGroupPlacement { chips })
                .collect(),
        })
    }

    /// Validate physical chips for a pipeline whose native root declares its width.
    pub(crate) fn pipeline_declared(chips: Vec<u8>, alias: &str) -> Result<Self, EngineError> {
        if chips.is_empty() {
            return Err(EngineError::Config(format!(
                "model {alias:?} pipeline execution needs at least one chip ID"
            )));
        }
        validate_unique_chips(std::iter::once(chips.as_slice()), alias)?;
        Ok(Self::PipelineDeclared { chips })
    }

    /// Compiled TP/PP topology shared by decoder and encoder DP groups.
    pub(crate) fn decoder_topology(&self) -> Result<ModelTopology, EngineError> {
        match self {
            Self::Decoder { topology, .. } => Ok(*topology),
            Self::PipelineDeclared { .. } => Err(EngineError::Config(
                "native pipeline placement has no configured decoder topology".into(),
            )),
        }
    }

    /// Return one DP group's configured PP-major, then TP-major rank placement.
    pub(crate) fn group_chips(&self, group: usize) -> Result<&[u8], EngineError> {
        match self {
            Self::Decoder { groups, .. } => groups
                .get(group)
                .map(ModelGroupPlacement::chips)
                .ok_or_else(|| {
                    EngineError::Config(format!("model placement has no DP group {group}"))
                }),
            Self::PipelineDeclared { chips } if group == 0 => Ok(chips),
            Self::PipelineDeclared { .. } => Err(EngineError::Config(format!(
                "native pipeline placement has no DP group {group}"
            ))),
        }
    }

    /// Return a decoder group already validated against this placement's topology.
    pub(crate) fn decoder_group(&self, group: usize) -> Result<&ModelGroupPlacement, EngineError> {
        match self {
            Self::Decoder { groups, .. } => groups.get(group).ok_or_else(|| {
                EngineError::Config(format!("model placement has no DP group {group}"))
            }),
            Self::PipelineDeclared { .. } => Err(EngineError::Config(
                "native pipeline placement cannot load a decoder group".into(),
            )),
        }
    }
}

impl ModelGroupPlacement {
    /// Chip IDs in stage-major, tensor-rank-major order.
    pub(crate) fn chips(&self) -> &[u8] {
        &self.chips
    }
}

fn validate_groups(
    groups: Vec<Vec<u8>>,
    chips_per_group: usize,
    alias: &str,
) -> Result<Vec<Vec<u8>>, EngineError> {
    if groups.is_empty() || chips_per_group == 0 {
        return Err(EngineError::Config(format!(
            "model {alias:?} placement must contain non-empty chip groups"
        )));
    }
    for chips in &groups {
        if chips.len() != chips_per_group {
            return Err(EngineError::Config(format!(
                "model {alias:?} DP group needs {chips_per_group} chip IDs, got {}",
                chips.len()
            )));
        }
    }
    validate_unique_chips(groups.iter().map(Vec::as_slice), alias)?;
    Ok(groups)
}

fn validate_unique_chips<'a>(
    groups: impl IntoIterator<Item = &'a [u8]>,
    alias: &str,
) -> Result<(), EngineError> {
    let mut unique = HashSet::new();
    for chips in groups {
        if let Some(chip) = chips.iter().find(|chip| !unique.insert(**chip)) {
            return Err(EngineError::Config(format!(
                "model {alias:?} repeats chip ID {chip}"
            )));
        }
    }
    Ok(())
}
