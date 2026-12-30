//! Inspect checkpoint registry choices before model execution.

use serde::Serialize;

use super::decoder::load::DecoderRoot;
use super::media_encoding::MediaEncoderLoadPlan;
use crate::topology::ModelTopology;
use crate::{
    catalog::TaskKind,
    config::{DecoderOutputMode, ModelConfig, ModelExecution},
    error::ServeError,
    execution::model::{CheckpointRevision, CheckpointSnapshot},
    preprocessing::Processor,
};
use furiosa_opt_models::{Diffusion, decoder, diffusion, host};

/// Registry selection resolved from checkpoint config without constructing a device.
#[derive(Clone, Debug, Serialize)]
pub struct EngineModelInfo {
    pub alias: String,
    pub checkpoint: String,
    pub architecture: String,
    pub implementation_size: String,
    pub model_class: String,
    /// Default task inferable from the selected registered implementation; `None` means the
    /// implementation's output has no production task adapter.
    pub task: Option<TaskKind>,
    pub required_chips_per_group: usize,
    pub topologies: Vec<ModelTopology>,
}

/// Validate local checkpoint metadata and registry selection through opt-models's public API.
/// No model implementation or runtime type crosses this inspection boundary.
pub(crate) fn inspect_checkpoint(model: &ModelConfig) -> Result<EngineModelInfo, ServeError> {
    let placement = model.resolve_placement()?;
    let checkpoint_snapshot = open_checkpoint(model)?;
    inspect_checkpoint_snapshot(model, &checkpoint_snapshot, placement).map(|(info, _)| info)
}

/// Resolve and inspect one checkpoint off the async runtime before its executor loads it.
pub(crate) async fn inspect_checkpoint_async(
    model: &ModelConfig,
) -> Result<(EngineModelInfo, CheckpointSnapshot, Option<Processor>), ServeError> {
    let model = model.clone();
    tokio::task::spawn_blocking(move || {
        let placement = model.resolve_placement()?;
        let snapshot = open_checkpoint(&model)?;
        let (info, processor) = inspect_checkpoint_snapshot(&model, &snapshot, placement)?;
        Ok((info, snapshot, processor))
    })
    .await
    .map_err(|error| ServeError::Internal(format!("checkpoint inspection task: {error}")))?
}

fn inspect_checkpoint_snapshot(
    model: &ModelConfig,
    checkpoint_snapshot: &CheckpointSnapshot,
    placement: crate::placement::ModelPlacement,
) -> Result<(EngineModelInfo, Option<Processor>), ServeError> {
    let checkpoint = checkpoint_snapshot.open()?;
    let inspect_decoder = || {
        let options = decoder::Options::default().chips(placement.decoder_topology()?.chips());
        let decoder = DecoderRoot::<host::Storage>::new(&checkpoint, options)?;
        let spec = decoder.spec();
        let output: decoder::Kind = decoder.output().into();
        let info = model_info(
            model,
            spec.architecture,
            spec.size,
            format!("{output:?}"),
            spec.chips,
            TaskKind::from_decoder_output(output),
        );
        Ok::<_, ServeError>((info, Some(output)))
    };
    let inspect_encoder = || {
        let encoder = MediaEncoderLoadPlan::from_checkpoint(
            &checkpoint,
            furiosa_opt_models::encoder::Options::default()
                .chips(placement.decoder_topology()?.chips()),
        )?;
        let spec = encoder.spec();
        Ok::<_, ServeError>((
            model_info(
                model,
                spec.architecture,
                spec.size,
                "MediaEncoder".into(),
                spec.chips,
                Some(TaskKind::Encode),
            ),
            None,
        ))
    };
    let inspect_pipeline = || {
        let pipeline = Diffusion::<host::Storage>::new(&checkpoint, diffusion::Options::default())?;
        let spec = pipeline.spec();
        if placement.group_chips(0)?.len() != spec.chips {
            return Err(ServeError::Unsupported(format!(
                "pipeline requires {} chips",
                spec.chips
            )));
        }
        Ok::<_, ServeError>((
            model_info(
                model,
                spec.architecture,
                spec.size,
                "Pipeline".into(),
                spec.chips,
                Some(TaskKind::Pipeline),
            ),
            None,
        ))
    };
    let (info, output) = match model.execution {
        ModelExecution::Decoder => inspect_decoder()?,
        ModelExecution::MediaEncoder => inspect_encoder()?,
        ModelExecution::Pipeline => inspect_pipeline()?,
        ModelExecution::Auto => match inspect_decoder() {
            Ok(info) => info,
            Err(error) if model.decoder_output != DecoderOutputMode::Auto => return Err(error),
            Err(decoder_error) => inspect_encoder().map_err(|encoder_error| ServeError::Unsupported(format!("model {:?} is neither a loadable decoder ({decoder_error}) nor a media encoder ({encoder_error})",model.alias)))?,
        },
    };
    if let Some(expected) = model.decoder_output.execution_output() {
        if output.map(Into::into) != Some(expected) {
            return Err(ServeError::Unsupported(format!(
                "model {:?} requests {expected:?} but its registered class produces {output:?}",
                model.alias
            )));
        }
    }
    if model.tool_parser.is_some() {
        return Err(ServeError::Unsupported(
            "tool parsing and constrained generation are unsupported by this greedy frontend"
                .into(),
        ));
    }
    if output == Some(furiosa_opt_models::decoder::Kind::Hidden) {
        return Err(ServeError::Unsupported(
            "pooled embedding serving is unavailable".into(),
        ));
    }
    if model.task_profile.is_some() && output != Some(furiosa_opt_models::decoder::Kind::Scores) {
        return Err(ServeError::Unsupported(
            "scoring profiles require a score-output decoder".into(),
        ));
    }
    if let Some(profile) = &model.task_profile {
        profile.validate_checkpoint(&checkpoint)?;
    }
    Ok((info, None))
}

fn model_info(
    model: &ModelConfig,
    architecture: &str,
    size: &str,
    class: String,
    chips: usize,
    task: Option<TaskKind>,
) -> EngineModelInfo {
    EngineModelInfo {
        alias: model.alias.clone(),
        checkpoint: model.checkpoint.clone(),
        architecture: architecture.to_owned(),
        implementation_size: size.to_owned(),
        model_class: class,
        task: model
            .task_profile
            .as_ref()
            .map(crate::profiles::ScoringTaskProfile::task)
            .or(task),
        required_chips_per_group: chips,
        topologies: if task == Some(TaskKind::Pipeline) {
            Vec::new()
        } else {
            crate::catalog::registered_topologies(chips)
        },
    }
}

fn open_checkpoint(model: &ModelConfig) -> Result<CheckpointSnapshot, ServeError> {
    resolve_checkpoint(&model.checkpoint, model.revision.as_deref())
}

fn resolve_checkpoint(
    location: &str,
    revision: Option<&str>,
) -> Result<CheckpointSnapshot, ServeError> {
    let revision = revision.map(CheckpointRevision::parse).transpose()?;
    Ok(CheckpointSnapshot::resolve(location, revision)?)
}
