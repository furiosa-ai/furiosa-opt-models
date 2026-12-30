//! Inspect the selected native model roots before execution.

use serde::Serialize;

use super::decoder::load::DecoderRoot;
use super::media_encoding::MediaEncoderLoadPlan;
use crate::topology::ModelTopology;
use crate::{
    config::{DecoderOutputMode, ModelConfig, ModelExecution},
    error::ServeError,
    execution::model::{CheckpointRevision, CheckpointSnapshot},
    preprocessing::Processor,
    tasks::TaskKind,
};
use furiosa_opt_models::{Diffusion, decoder, diffusion, host};

/// Metadata derived from the selected native root before constructing a device.
#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub alias: String,
    pub checkpoint: String,
    pub revision: Option<String>,
    pub architecture: String,
    pub size: String,
    /// Decoder output kind, media embeddings, or audio/video velocities.
    pub output: String,
    /// Default task inferable from the selected native root; `None` means its output has no
    /// production task adapter.
    pub task: Option<TaskKind>,
    pub required_chips_per_group: usize,
    pub topologies: Vec<ModelTopology>,
    pub context_window: Option<usize>,
    pub rows: Option<usize>,
    pub prompt_slots: Option<usize>,
}

/// Validate local checkpoint metadata and registry selection through opt-models's public API.
/// No model implementation or runtime type crosses this inspection boundary.
pub(crate) fn inspect_checkpoint(model: &ModelConfig) -> Result<ModelInfo, ServeError> {
    let placement = model.resolve_placement()?;
    let checkpoint_snapshot = open_checkpoint(model)?;
    inspect_checkpoint_snapshot(model, &checkpoint_snapshot, placement).map(|(info, _)| info)
}

/// Resolve and inspect one checkpoint off the async runtime before its executor loads it.
pub(crate) async fn inspect_checkpoint_async(
    model: &ModelConfig,
) -> Result<(ModelInfo, CheckpointSnapshot, Option<Processor>), ServeError> {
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
) -> Result<(ModelInfo, Option<Processor>), ServeError> {
    let checkpoint = checkpoint_snapshot.open()?;
    let inspect_decoder = || {
        let options = model.decoder_options(placement.decoder_topology()?.chips());
        let decoder = DecoderRoot::<host::Storage>::selected(
            &checkpoint,
            options,
            model.decoder_output.execution_output(),
        )?;
        let spec = decoder.spec();
        let output: decoder::Kind = decoder.output().into();
        let mut info = model_info(
            model,
            spec.architecture,
            spec.size,
            format!("{output:?}"),
            spec.chips,
            TaskKind::from_decoder_output(output),
        );
        info.context_window = Some(spec.window);
        info.rows = Some(spec.rows);
        info.prompt_slots = spec.prompt_slots;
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
                "media_embeddings".into(),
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
                "audio_video".into(),
                spec.chips,
                Some(TaskKind::GenerateVideo),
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
                "model {:?} requests {expected:?} but its native root produces {output:?}",
                model.alias
            )));
        }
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
    output: String,
    chips: usize,
    task: Option<TaskKind>,
) -> ModelInfo {
    ModelInfo {
        alias: model.alias.clone(),
        checkpoint: model.checkpoint.clone(),
        revision: model.revision.clone(),
        architecture: architecture.to_owned(),
        size: size.to_owned(),
        output,
        task: model
            .task_profile
            .as_ref()
            .map(crate::profiles::ScoringTaskProfile::task)
            .or(task),
        required_chips_per_group: chips,
        context_window: None,
        rows: None,
        prompt_slots: None,
        topologies: if task == Some(TaskKind::GenerateVideo) {
            Vec::new()
        } else {
            ModelTopology::new(chips, 1).into_iter().collect()
        },
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    #[test]
    fn inspection_retains_configured_identity_when_root_specifications_are_equal() {
        let mut config: ModelConfig = serde_json::from_value(serde_json::json!({"alias":"configured-name","checkpoint":"owner/model","revision":"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"})).unwrap();
        let first = model_info(
            &config,
            "Qwen3",
            "fixture",
            "Tokens".into(),
            1,
            Some(TaskKind::Generate),
        );
        config.revision = Some("bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb".into());
        let second = model_info(
            &config,
            "Qwen3",
            "fixture",
            "Tokens".into(),
            1,
            Some(TaskKind::Generate),
        );
        assert_eq!(first.alias, config.alias);
        assert_eq!(first.checkpoint, config.checkpoint);
        assert_eq!(first.architecture, second.architecture);
        assert_eq!(first.size, second.size);
        assert_ne!(first.revision, second.revision);
        assert_eq!(
            serde_json::to_value(second).unwrap()["revision"],
            config.revision.unwrap()
        );
    }
}

fn open_checkpoint(model: &ModelConfig) -> Result<CheckpointSnapshot, ServeError> {
    resolve_checkpoint(&model.checkpoint, model.revision.as_deref())
        .map(|snapshot| snapshot.with_overrides(&model.hf_overrides))
}

fn resolve_checkpoint(
    location: &str,
    revision: Option<&str>,
) -> Result<CheckpointSnapshot, ServeError> {
    let revision = revision.map(CheckpointRevision::parse).transpose()?;
    Ok(CheckpointSnapshot::resolve(location, revision)?)
}
