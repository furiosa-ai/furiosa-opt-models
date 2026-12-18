//! Inspect checkpoint registry choices before model execution.

use serde::Serialize;

use crate::topology::ModelTopology;
use crate::{
    catalog::TaskKind,
    config::{DecoderOutputMode, ModelConfig, ModelExecution},
    error::ServeError,
    execution::model::{CheckpointRevision, CheckpointSnapshot},
    media::processor::Processor,
};
use furiosa_opt_engine::Checkpoint;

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

/// Validate local checkpoint metadata and registry selection through opt-engine's public API.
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
        let mut options = furiosa_opt_engine::decoder::Options::default()
            .chips(placement.decoder_topology()?.chips())?;
        if let Some(output) = model.decoder_output.execution_output() {
            options = options.output(output.into());
        }
        let decoder = furiosa_opt_engine::Decoder::new(&checkpoint, options)?;
        let info = model_info(
            model,
            decoder.architecture(),
            decoder.size(),
            format!("{:?}", decoder.class()),
            decoder.chips(),
            TaskKind::from_decoder_output(decoder.output()),
        );
        Ok::<_, ServeError>((info, Some(decoder.output())))
    };
    let inspect_encoder = || {
        let options = furiosa_opt_engine::encoder::Options::default()
            .chips(placement.decoder_topology()?.chips())?;
        let encoder = furiosa_opt_engine::Encoder::new(&checkpoint, options)?;
        Ok::<_, ServeError>((
            model_info(
                model,
                encoder.architecture(),
                encoder.size(),
                format!("{:?}", encoder.class()),
                encoder.chips(),
                Some(TaskKind::Encode),
            ),
            None,
        ))
    };
    let inspect_pipeline = || {
        use furiosa_opt_engine::diffusion::minimax_h3::Pipeline;
        use furiosa_opt_models::models::Implements;
        Pipeline::check(&checkpoint)?;
        if placement.group_chips(0)?.len() != Pipeline::CHIPS {
            return Err(ServeError::Unsupported(
                "MiniMax H3 requires four chips".into(),
            ));
        }
        Ok::<_, ServeError>((
            model_info(
                model,
                Pipeline::CLASS.name,
                Pipeline::SIZE,
                format!("{:?}", Pipeline::CLASS),
                Pipeline::CHIPS,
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
    if output == Some(furiosa_opt_engine::decoder::Output::Hidden) {
        return Err(ServeError::Unsupported(
            "pooled embedding serving is unavailable".into(),
        ));
    }
    if model.task_profile.is_some() && output != Some(furiosa_opt_engine::decoder::Output::Scores) {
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
            .map(crate::execution::ScoringTaskProfile::task)
            .or(task),
        required_chips_per_group: chips,
        topologies: crate::catalog::registered_topologies(chips),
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
