//! Model management runs only with no live requests or accepted device step.
use super::WorkerState;
use crate::{
    ServeError,
    checkpoint::CheckpointSnapshot,
    execution::ControlCommand,
    request::{ModelControl, ModelGroupStatus},
};

pub(super) async fn handle(
    state: &mut WorkerState,
    command: ControlCommand,
) -> Result<ModelGroupStatus, ServeError> {
    match command {
        ControlCommand::CheckIdle => {
            state.paused = true;
            if !state.sequences.is_empty() {
                return Err(ServeError::Capacity(
                    "model management requires no active requests".into(),
                ));
            }
        }
        ControlCommand::Resume => {
            state.paused = !state.group.is_ready();
        }
        ControlCommand::Operate(operation) => {
            return operate(state, operation).await;
        }
    }
    Ok(state.group.status(0))
}
pub(super) async fn operate(
    state: &mut WorkerState,
    operation: ModelControl,
) -> Result<ModelGroupStatus, ServeError> {
    if operation.mutates() && !state.sequences.is_empty() {
        return Err(ServeError::Capacity(
            "model management requires no active requests".into(),
        ));
    }
    match operation {
        ModelControl::Status | ModelControl::ListAdapters => {}
        ModelControl::Sleep { level, tags } => {
            if !state.model_config.enable_sleep_mode {
                return Err(ServeError::Unsupported(
                    "sleep mode is not enabled for this decoder".into(),
                ));
            }
            state.group.sleep(&tags, level)?;
        }
        ModelControl::Wake { tags } => {
            if !state.model_config.enable_sleep_mode {
                return Err(ServeError::Unsupported(
                    "sleep mode is not enabled for this decoder".into(),
                ));
            }
            state
                .group
                .wake(&state.model_config, &state.snapshot, &tags)?;
        }
        ModelControl::Reload => {
            state.group.reload(&state.model_config, &state.snapshot)?;
        }
        ModelControl::LoadAdapter {
            name,
            checkpoint,
            revision,
            pinned,
            replace,
        } => {
            if !state.model_config.enable_lora {
                return Err(ServeError::Unsupported(
                    "LoRA is not enabled for this decoder".into(),
                ));
            }
            let revision = revision
                .map(crate::checkpoint::CheckpointRevision::parse)
                .transpose()?;
            let snapshot = CheckpointSnapshot::resolve(checkpoint, revision).await?;
            let source = tokio::task::spawn_blocking(move || snapshot.open())
                .await
                .map_err(|error| ServeError::Internal(format!("adapter load task: {error}")))??;
            state.group.load_adapter(
                name,
                &source,
                state.model_config.adapter_capacity,
                pinned,
                replace,
            )?;
        }
        ModelControl::UnloadAdapter { name } => {
            state.group.unload_adapter(&name)?;
        }
        ModelControl::PinAdapter { name, pinned } => {
            state.group.pin_adapter(&name, pinned)?;
        }
    }
    Ok(state.group.status(0))
}
