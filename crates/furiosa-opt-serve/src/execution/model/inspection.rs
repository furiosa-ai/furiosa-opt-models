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
use crate::engine_adapter::{Config, LoadOptions};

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
    let parse_decoder = || {
        let options = decoder_load_options(model, placement.decoder_topology()?)?;
        parse_config(model, &checkpoint, &options, "decoder")
    };
    let parse_encoder = || {
        let options = media_encoder_load_options(placement.decoder_topology()?)?;
        parse_config(model, &checkpoint, &options, "media encoder")
    };
    let parse_pipeline = || {
        let chips = placement.group_chips(0)?.len();
        let options = LoadOptions::new().chips(chips).map_err(|error| {
            ServeError::Unsupported(format!(
                "model {:?} pipeline placement: {error}",
                model.alias
            ))
        })?;
        let config = parse_config(model, &checkpoint, &options, "pipeline")?;
        if !config.is_pipeline() {
            return Err(ServeError::Unsupported(format!(
                "model {:?} selects {} {} which is not a registered pipeline",
                model.alias,
                config.architecture(),
                config.size()
            )));
        }
        Ok(config)
    };
    let config = match model.execution {
        ModelExecution::Decoder => parse_decoder()?,
        ModelExecution::MediaEncoder => parse_encoder()?,
        ModelExecution::Pipeline => parse_pipeline()?,
        ModelExecution::Auto => match parse_decoder() {
            Ok(config) => config,
            Err(decoder_error) if model.decoder_output != DecoderOutputMode::Auto => {
                return Err(decoder_error);
            }
            Err(decoder_error) => parse_encoder().map_err(|encoder_error| {
                ServeError::Unsupported(format!(
                    "model {:?} is neither a loadable decoder ({decoder_error}) nor a loadable media encoder ({encoder_error})",
                    model.alias
                ))
            })?,
        },
    };
    if let Some(expected) = model.decoder_output.execution_output() {
        let actual = config.output().map(Into::into);
        if actual != Some(expected) {
            return Err(ServeError::Unsupported(format!(
                "model {:?} requests {expected:?} but its registered class produces {actual:?}",
                model.alias
            )));
        }
    }
    let processor = if model.tool_parser.is_some() {
        if config.output() != Some(furiosa_opt_engine::decoder::Output::Logits) {
            return Err(ServeError::Unsupported(format!(
                "model {:?} tool parser requires a logits-output decoder",
                model.alias
            )));
        }
        let processor = Processor::load(checkpoint_snapshot)?;
        processor.validate_chat_tool_support().map_err(|error| {
            ServeError::Unsupported(format!(
                "model {:?} tool parser preflight: {error}",
                model.alias
            ))
        })?;
        Some(processor)
    } else {
        None
    };
    if model.task_profile.is_some()
        && config.output() != Some(furiosa_opt_engine::decoder::Output::Scores)
    {
        return Err(ServeError::Unsupported(format!(
            "model {:?} declares a scoring task profile but its registered decoder output is {:?}",
            model.alias,
            config.output()
        )));
    }
    if let Some(profile) = &model.task_profile {
        profile.validate_checkpoint(&checkpoint)?;
    }
    Ok((model_info(model, &config), processor))
}

fn model_info(model: &ModelConfig, config: &Config) -> EngineModelInfo {
    EngineModelInfo {
        alias: model.alias.clone(),
        checkpoint: model.checkpoint.clone(),
        architecture: config.architecture().to_owned(),
        implementation_size: config.size().to_owned(),
        model_class: format!("{:?}", config.class()),
        task: model
            .task_profile
            .as_ref()
            .map(crate::execution::ScoringTaskProfile::task)
            .or_else(|| TaskKind::from_registered_output(config.is_pipeline(), config.output())),
        required_chips_per_group: config.chips(),
        topologies: crate::catalog::registered_topologies(config.chips()),
    }
}

fn parse_config(
    model: &ModelConfig,
    checkpoint: &Checkpoint,
    options: &LoadOptions,
    task: &str,
) -> Result<Config, ServeError> {
    options.parse(checkpoint).map_err(|error| {
        ServeError::Unsupported(format!("model {:?} {task}: {error}", model.alias))
    })
}

fn decoder_load_options(
    model: &ModelConfig,
    topology: ModelTopology,
) -> Result<LoadOptions, ServeError> {
    let options = topology_load_options(topology)?;
    Ok(match model.decoder_output.execution_output() {
        Some(output) => options.output(output.into()),
        None => options,
    })
}

fn media_encoder_load_options(topology: ModelTopology) -> Result<LoadOptions, ServeError> {
    Ok(topology_load_options(topology)?.encoder())
}

fn topology_load_options(topology: ModelTopology) -> Result<LoadOptions, ServeError> {
    LoadOptions::new()
        .chips(topology.chips())
        .map_err(|error| ServeError::Unsupported(format!("topology {topology:?}: {error}")))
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
