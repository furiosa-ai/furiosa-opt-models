//! Model management runs only with no live requests or accepted device step.
use super::WorkerState;
use crate::{
    EngineError,
    checkpoint::CheckpointSnapshot,
    execution::ControlCommand,
    request::{ModelControl, ModelGroupStatus},
};

pub(super) async fn handle(
    mut state: WorkerState,
    command: ControlCommand,
) -> (WorkerState, Result<ModelGroupStatus, EngineError>) {
    match command {
        ControlCommand::CheckIdle => {
            state.paused = true;
            if !state.sequences.is_empty() {
                return (
                    state,
                    Err(EngineError::Capacity(
                        "model management requires no active requests".into(),
                    )),
                );
            }
        }
        ControlCommand::Resume => {
            state.paused = !state.group.is_ready();
        }
        ControlCommand::Operate(operation) => return operate(state, operation).await,
    }
    let status = state.group.status(0);
    (state, Ok(status))
}

pub(super) async fn operate(
    mut state: WorkerState,
    operation: ModelControl,
) -> (WorkerState, Result<ModelGroupStatus, EngineError>) {
    if operation.mutates() && !state.sequences.is_empty() {
        return (
            state,
            Err(EngineError::Capacity(
                "model management requires no active requests".into(),
            )),
        );
    }
    match operation {
        ModelControl::Status | ModelControl::ListAdapters => {
            let status = state.group.status(0);
            (state, Ok(status))
        }
        ModelControl::Sleep { level, tags } => {
            if !state.model_config.enable_sleep_mode {
                return (
                    state,
                    Err(EngineError::Unsupported(
                        "sleep mode is not enabled for this decoder".into(),
                    )),
                );
            }
            let (state, result) =
                blocking_state(state, move |state| state.group.sleep(&tags, level)).await;
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
        ModelControl::Wake { tags } => {
            if !state.model_config.enable_sleep_mode {
                return (
                    state,
                    Err(EngineError::Unsupported(
                        "sleep mode is not enabled for this decoder".into(),
                    )),
                );
            }
            let (state, result) = blocking_state(state, move |state| {
                state
                    .group
                    .wake(&state.model_config, &state.snapshot, &tags)
            })
            .await;
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
        ModelControl::Reload => {
            let (state, result) = blocking_state(state, |state| {
                state.group.reload(&state.model_config, &state.snapshot)
            })
            .await;
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
        ModelControl::LoadAdapter {
            name,
            checkpoint,
            revision,
            pinned,
            replace,
        } => {
            if !state.model_config.enable_lora {
                return (
                    state,
                    Err(EngineError::Unsupported(
                        "LoRA is not enabled for this decoder".into(),
                    )),
                );
            }
            let revision = match revision
                .map(crate::checkpoint::CheckpointRevision::parse)
                .transpose()
            {
                Ok(revision) => revision,
                Err(error) => return (state, Err(error)),
            };
            let snapshot = match CheckpointSnapshot::resolve(checkpoint, revision).await {
                Ok(snapshot) => snapshot,
                Err(error) => return (state, Err(error)),
            };
            let source = match tokio::task::spawn_blocking(move || snapshot.open()).await {
                Ok(Ok(source)) => source,
                Ok(Err(error)) => return (state, Err(error.into())),
                Err(error) => {
                    return (
                        state,
                        Err(EngineError::Internal(format!("adapter load task: {error}"))),
                    );
                }
            };
            let (state, result) = blocking_state(state, move |state| {
                state.group.load_adapter(
                    name,
                    &source,
                    state.model_config.adapter_capacity,
                    pinned,
                    replace,
                )
            })
            .await;
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
        ModelControl::UnloadAdapter { name } => {
            let (state, result) =
                blocking_state(state, move |state| state.group.unload_adapter(&name)).await;
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
        ModelControl::PinAdapter { name, pinned } => {
            let result = state.group.pin_adapter(&name, pinned);
            let result = result.map(|()| state.group.status(0));
            (state, result)
        }
    }
}

async fn blocking_state<T, F>(state: WorkerState, operation: F) -> (WorkerState, T)
where
    T: Send + 'static,
    F: FnOnce(&mut WorkerState) -> T + Send + 'static,
{
    tokio::task::spawn_blocking(move || {
        let mut state = state;
        let result = operation(&mut state);
        (state, result)
    })
    .await
    .unwrap_or_else(|error| panic!("blocking model-management task failed: {error}"))
}
