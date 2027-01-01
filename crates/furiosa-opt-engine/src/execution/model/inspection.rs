//! Inspect the selected native model roots before execution.

use serde::Serialize;

use super::decoder::DecoderRoot;
use super::encoder::MediaEncoderLoadPlan;
use crate::topology::ModelTopology;
use crate::{
    checkpoint::{CheckpointRevision, CheckpointSnapshot},
    config::{DecoderOutputMode, ModelConfig, ModelExecution},
    error::EngineError,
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

/// Await snapshot resolution, then validate native roots off the async runtime.
pub(crate) async fn inspect_checkpoint_async(
    model: &ModelConfig,
) -> Result<(ModelInfo, CheckpointSnapshot), EngineError> {
    let placement = model.resolve_placement()?;
    let revision = model
        .revision
        .as_deref()
        .map(CheckpointRevision::parse)
        .transpose()?;
    let snapshot = CheckpointSnapshot::resolve(&model.checkpoint, revision)
        .await?
        .with_overrides(&model.hf_overrides);
    let model = model.clone();
    tokio::task::spawn_blocking(move || {
        let info = inspect_checkpoint_snapshot(&model, &snapshot, placement)?;
        Ok((info, snapshot))
    })
    .await
    .map_err(|error| EngineError::Internal(format!("checkpoint inspection task: {error}")))?
}

fn inspect_checkpoint_snapshot(
    model: &ModelConfig,
    checkpoint_snapshot: &CheckpointSnapshot,
    placement: crate::placement::ModelPlacement,
) -> Result<ModelInfo, EngineError> {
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
        Ok::<_, EngineError>((info, Some(output)))
    };
    let inspect_encoder = || {
        let encoder = MediaEncoderLoadPlan::from_checkpoint(
            &checkpoint,
            furiosa_opt_models::encoder::Options::default()
                .chips(placement.decoder_topology()?.chips()),
        )?;
        let spec = encoder.spec();
        Ok::<_, EngineError>((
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
            return Err(EngineError::Unsupported(format!(
                "pipeline requires {} chips",
                spec.chips
            )));
        }
        Ok::<_, EngineError>((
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
            Err(decoder_error) => inspect_encoder().map_err(|encoder_error| EngineError::Unsupported(format!("model {:?} is neither a loadable decoder ({decoder_error}) nor a media encoder ({encoder_error})",model.alias)))?,
        },
    };
    if let Some(task) = info.task {
        model.validate_task(task)?;
    }
    if let Some(expected) = model.decoder_output.execution_output() {
        if output.map(Into::into) != Some(expected) {
            return Err(EngineError::Unsupported(format!(
                "model {:?} requests {expected:?} but its native root produces {output:?}",
                model.alias
            )));
        }
    }
    if model.task_profile.is_some() && output != Some(furiosa_opt_models::decoder::Kind::Scores) {
        return Err(EngineError::Unsupported(
            "scoring profiles require a score-output decoder".into(),
        ));
    }
    if let Some(profile) = &model.task_profile {
        profile.validate_checkpoint(&checkpoint)?;
    }
    Ok(info)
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
