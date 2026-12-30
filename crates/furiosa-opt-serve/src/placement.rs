//! One-host chip placement owned by `furiosa-opt-serve`.

use std::collections::HashSet;

use crate::topology::ModelTopology;

use crate::error::ServeError;

/// One validated DP replica's physical chip assignment.
///
/// Chips are ordered stage-major, then tensor-rank-major: index `pp * TP + tp`.
#[derive(Clone, Debug)]
pub(crate) struct ModelGroupPlacement {
    chips: Vec<u8>,
}

/// Validated chip assignments for one decoder topology or one engine-declared pipeline.
#[derive(Clone, Debug)]
pub(crate) enum ModelPlacement {
    Decoder {
        topology: ModelTopology,
        groups: Vec<ModelGroupPlacement>,
    },
    EngineDeclared {
        chips: Vec<u8>,
    },
}

impl ModelPlacement {
    /// Validate decoder group widths and chip uniqueness once at configuration resolution.
    pub(crate) fn decoder(
        topology: ModelTopology,
        groups: Vec<Vec<u8>>,
        alias: &str,
    ) -> Result<Self, ServeError> {
        let groups = validate_groups(groups, topology.chips(), alias)?;
        Ok(Self::Decoder {
            topology,
            groups: groups
                .into_iter()
                .map(|chips| ModelGroupPlacement { chips })
                .collect(),
        })
    }

    /// Validate a pipeline's physical chips when its engine manifest owns the group width.
    pub(crate) fn engine_declared(chips: Vec<u8>, alias: &str) -> Result<Self, ServeError> {
        if chips.is_empty() {
            return Err(ServeError::Config(format!(
                "model {alias:?} pipeline execution needs at least one chip ID"
            )));
        }
        validate_unique_chips(std::iter::once(chips.as_slice()), alias)?;
        Ok(Self::EngineDeclared { chips })
    }

    /// Compiled TP/PP topology shared by decoder and encoder DP groups.
    pub(crate) fn decoder_topology(&self) -> Result<ModelTopology, ServeError> {
        match self {
            Self::Decoder { topology, .. } => Ok(*topology),
            Self::EngineDeclared { .. } => Err(ServeError::Config(
                "engine-declared pipeline placement has no configured decoder topology".into(),
            )),
        }
    }

    /// Return one DP group's configured PP-major, then TP-major rank placement.
    pub(crate) fn group_chips(&self, group: usize) -> Result<&[u8], ServeError> {
        match self {
            Self::Decoder { groups, .. } => groups
                .get(group)
                .map(ModelGroupPlacement::chips)
                .ok_or_else(|| {
                    ServeError::Config(format!("model placement has no DP group {group}"))
                }),
            Self::EngineDeclared { chips } if group == 0 => Ok(chips),
            Self::EngineDeclared { .. } => Err(ServeError::Config(format!(
                "engine-declared pipeline placement has no DP group {group}"
            ))),
        }
    }

    /// Return a decoder group already validated against this placement's topology.
    pub(crate) fn decoder_group(&self, group: usize) -> Result<&ModelGroupPlacement, ServeError> {
        match self {
            Self::Decoder { groups, .. } => groups.get(group).ok_or_else(|| {
                ServeError::Config(format!("model placement has no DP group {group}"))
            }),
            Self::EngineDeclared { .. } => Err(ServeError::Config(
                "engine-declared pipeline placement cannot load a decoder group".into(),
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
) -> Result<Vec<Vec<u8>>, ServeError> {
    if groups.is_empty() || chips_per_group == 0 {
        return Err(ServeError::Config(format!(
            "model {alias:?} placement must contain non-empty chip groups"
        )));
    }
    for chips in &groups {
        if chips.len() != chips_per_group {
            return Err(ServeError::Config(format!(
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
) -> Result<(), ServeError> {
    let mut unique = HashSet::new();
    for chips in groups {
        if let Some(chip) = chips.iter().find(|chip| !unique.insert(**chip)) {
            return Err(ServeError::Config(format!(
                "model {alias:?} repeats chip ID {chip}"
            )));
        }
    }
    Ok(())
}
