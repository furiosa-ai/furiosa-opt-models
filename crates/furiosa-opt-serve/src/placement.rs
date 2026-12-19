//! One-host chip and decoder-stage placement owned by `furiosa-opt-serve`.

use std::collections::HashSet;

use crate::topology::{LayerRange, ModelTopology, TopologyError};
use furiosa_opt_std::prelude::Placement;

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

/// One pipeline stage's contiguous layers and ordered TP chip assignment.
#[derive(Clone, Debug)]
pub(crate) struct ModelStagePlacement {
    stage: usize,
    layers: LayerRange,
    chips: Vec<u8>,
}

/// A contiguous assignment of every decoder layer to one PP stage.
struct StagePlan {
    stages: Vec<LayerRange>,
}

/// The exclusive inputs accepted by decoder stage planning.
pub(crate) enum DecoderStagePlanning<'a> {
    Balanced { layer_count: usize },
    ByLayerBytes { layer_bytes: &'a [usize] },
}

/// Plan every PP stage from a validated DP group and its model topology.
pub(crate) fn plan_decoder_stages(
    group: &ModelGroupPlacement,
    topology: ModelTopology,
    planning: DecoderStagePlanning<'_>,
) -> Result<Vec<ModelStagePlacement>, ServeError> {
    let plan = match planning {
        DecoderStagePlanning::Balanced { layer_count } => {
            StagePlan::balanced(topology, layer_count)?
        }
        DecoderStagePlanning::ByLayerBytes { layer_bytes } => {
            StagePlan::by_layer_bytes(topology, layer_bytes)?
        }
    };
    plan.placements(topology, group)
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

impl ModelStagePlacement {
    /// Zero-based PP stage index.
    pub(crate) const fn stage(&self) -> usize {
        self.stage
    }

    /// Contiguous model layers owned by this stage.
    pub(crate) const fn layers(&self) -> LayerRange {
        self.layers
    }

    /// Physical chip IDs in tensor-rank order for this pipeline stage.
    pub(crate) fn chips(&self) -> &[u8] {
        &self.chips
    }

    /// Runtime placement for this stage's devices.
    pub(crate) fn device_placement(&self, pes: std::ops::Range<u8>) -> Placement {
        Placement {
            chips: self.chips.clone(),
            pes,
        }
    }
}

impl StagePlan {
    /// Divide layers evenly by count, assigning remainder layers to earlier stages.
    fn balanced(topology: ModelTopology, layer_count: usize) -> Result<Self, ServeError> {
        let stage_count = topology.pipeline_parallel();
        if layer_count == 0 || stage_count > layer_count {
            return Err(ServeError::Config(format!(
                "cannot divide {layer_count} decoder layers across {stage_count} pipeline stages"
            )));
        }

        let base = layer_count / stage_count;
        let remainder = layer_count % stage_count;
        let mut stages = Vec::with_capacity(stage_count);
        let mut start = 0;
        for stage in 0..stage_count {
            let len = base + if stage < remainder { 1 } else { 0 };
            let end = start + len;
            stages.push(layer_range(start, end)?);
            start = end;
        }
        Ok(Self { stages })
    }

    /// Minimize the maximum layer-weight bytes assigned to a contiguous PP stage.
    fn by_layer_bytes(topology: ModelTopology, layer_bytes: &[usize]) -> Result<Self, ServeError> {
        let layer_count = layer_bytes.len();
        let stage_count = topology.pipeline_parallel();
        if layer_count == 0 || stage_count > layer_count {
            return Err(ServeError::Config(format!(
                "cannot divide {layer_count} decoder layers across {stage_count} pipeline stages"
            )));
        }

        let mut prefix = Vec::with_capacity(layer_count + 1);
        let mut total = 0usize;
        prefix.push(total);
        for bytes in layer_bytes {
            total = total.checked_add(*bytes).ok_or_else(|| {
                ServeError::Config("total decoder layer weight bytes overflow usize".into())
            })?;
            prefix.push(total);
        }

        let mut best = vec![vec![None; layer_count + 1]; stage_count + 1];
        let mut split = vec![vec![None; layer_count + 1]; stage_count + 1];
        best[0][0] = Some(0usize);
        for stages in 1..=stage_count {
            for end in stages..=layer_count {
                for start in stages - 1..end {
                    let Some(previous) = best[stages - 1][start] else {
                        continue;
                    };
                    let candidate = previous.max(prefix[end] - prefix[start]);
                    if best[stages][end].is_none_or(|known| candidate < known) {
                        best[stages][end] = Some(candidate);
                        split[stages][end] = Some(start);
                    }
                }
            }
        }

        let mut stages = Vec::with_capacity(stage_count);
        let mut end = layer_count;
        for count in (1..=stage_count).rev() {
            let start = split[count][end].ok_or_else(|| {
                ServeError::Internal("decoder stage partition could not be reconstructed".into())
            })?;
            stages.push(layer_range(start, end)?);
            end = start;
        }
        stages.reverse();
        Ok(Self { stages })
    }

    /// Bind each planned layer range to its stage's configured chips.
    fn placements(
        &self,
        topology: ModelTopology,
        group: &ModelGroupPlacement,
    ) -> Result<Vec<ModelStagePlacement>, ServeError> {
        self.stages
            .iter()
            .enumerate()
            .map(|(stage, &layers)| {
                let tensor_parallel = topology.tensor_parallel();
                let start = stage
                    .checked_mul(tensor_parallel)
                    .ok_or_else(|| ServeError::Internal("pipeline chip offset overflows".into()))?;
                let end = start
                    .checked_add(tensor_parallel)
                    .ok_or_else(|| ServeError::Internal("pipeline chip range overflows".into()))?;
                let chips = group.chips.get(start..end).ok_or_else(|| {
                    ServeError::Internal(format!(
                        "DP group has no chip assignment for stage {stage}"
                    ))
                })?;
                Ok(ModelStagePlacement {
                    stage,
                    layers,
                    chips: chips.to_vec(),
                })
            })
            .collect()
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

fn layer_range(start: usize, end: usize) -> Result<LayerRange, ServeError> {
    LayerRange::new(start, end)
        .map_err(|error: TopologyError| ServeError::Config(error.to_string()))
}
