//! Model management runs only with no live requests or accepted device step.
use super::super::control::{pause_group_for_mutation, resume_group_after_mutation};
use super::WorkerState;
use crate::{
    EngineError,
    checkpoint::{CheckpointRevision, CheckpointSnapshot},
    execution::ControlCommand,
    request::{ModelControl, ModelGroupStatus},
};
use std::{
    any::Any,
    panic::{AssertUnwindSafe, catch_unwind},
    sync::{Arc, Mutex},
};

pub(super) async fn handle(
    mut state: WorkerState,
    command: ControlCommand,
) -> (WorkerState, Result<ModelGroupStatus, EngineError>) {
    match command {
        ControlCommand::CheckIdle => {
            let idle = state.sequences.is_empty();
            if let Err(error) = pause_group_for_mutation(&mut state.paused, idle) {
                return (state, Err(error));
            }
        }
        ControlCommand::Resume => resume_group_after_mutation(&mut state.paused),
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
            let revision = match parse_adapter_revision(revision) {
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

fn parse_adapter_revision(
    revision: Option<String>,
) -> Result<Option<CheckpointRevision>, EngineError> {
    revision
        .map(|revision| {
            CheckpointRevision::parse(revision).map_err(|error| match error {
                EngineError::Config(message) => EngineError::InvalidRequest(message),
                error => error,
            })
        })
        .transpose()
}

async fn blocking_state<F>(
    state: WorkerState,
    operation: F,
) -> (WorkerState, Result<(), EngineError>)
where
    F: FnOnce(&mut WorkerState) -> Result<(), EngineError> + Send + 'static,
{
    let returned_state = Arc::new(Mutex::new(Some(state)));
    let worker_state = Arc::clone(&returned_state);
    match tokio::task::spawn_blocking(move || {
        let state = worker_state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
            .expect("blocking model-management task owns the saved worker state");
        let mut state = ReturnWorkerState {
            state: Some(state),
            returned_state: Arc::clone(&worker_state),
        };
        let result = match catch_unwind(AssertUnwindSafe(|| operation(state.as_mut()))) {
            Ok(result) => result,
            Err(payload) => {
                let message = panic_message(payload.as_ref());
                state.as_mut().group.retire_cache();
                return (
                    state.take(),
                    Err(EngineError::Internal(format!(
                        "model-management operation panicked: {message}"
                    ))),
                );
            }
        };
        (state.take(), result)
    })
    .await
    {
        Ok(result) => result,
        Err(error) => {
            let state = returned_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
                .expect("blocking model-management task returns its worker state on failure");
            let mut state = state;
            state.group.retire_cache();
            (
                state,
                Err(crate::EngineError::Internal(format!(
                    "blocking model-management task failed: {error}"
                ))),
            )
        }
    }
}

struct ReturnWorkerState {
    state: Option<WorkerState>,
    returned_state: Arc<Mutex<Option<WorkerState>>>,
}

impl ReturnWorkerState {
    fn as_mut(&mut self) -> &mut WorkerState {
        self.state
            .as_mut()
            .expect("worker state remains owned until blocking operation completes")
    }

    fn take(&mut self) -> WorkerState {
        self.state
            .take()
            .expect("worker state is returned exactly once")
    }
}

impl Drop for ReturnWorkerState {
    fn drop(&mut self) {
        if let Some(state) = self.state.take() {
            let mut returned = self
                .returned_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *returned = Some(state);
        }
    }
}

fn panic_message(payload: &(dyn Any + Send)) -> &str {
    payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&'static str>().copied())
        .unwrap_or("non-string panic payload")
}

#[cfg(test)]
mod tests {
    use super::parse_adapter_revision;
    use crate::EngineError;

    #[test]
    fn malformed_adapter_revision_is_an_invalid_request() {
        assert!(matches!(
            parse_adapter_revision(Some("branch-name".into())),
            Err(EngineError::InvalidRequest(_))
        ));
    }
}
