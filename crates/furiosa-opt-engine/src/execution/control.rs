//! Serialize model management and resume admission even when an operation is refused.
use super::{ControlCommand, DecoderExecutor, WorkerMessage};
use crate::{
    EngineError,
    ports::ModelController,
    request::{ModelControl, ModelControlResponse, ModelGroupStatus},
};
use async_trait::async_trait;
use futures_util::future::join_all;
use std::sync::{Arc, atomic::Ordering};

#[derive(Clone)]
struct ControlWorker {
    id: super::GroupId,
    commands: tokio::sync::mpsc::Sender<WorkerMessage>,
}

impl From<&super::DecoderGroupHandle> for ControlWorker {
    fn from(worker: &super::DecoderGroupHandle) -> Self {
        Self {
            id: worker.id,
            commands: worker.commands.clone(),
        }
    }
}

impl ControlWorker {
    async fn control(&self, command: ControlCommand) -> Result<ModelGroupStatus, EngineError> {
        send_control(self.id, &self.commands, command).await
    }
}

async fn send_control(
    id: super::GroupId,
    commands: &tokio::sync::mpsc::Sender<WorkerMessage>,
    command: ControlCommand,
) -> Result<ModelGroupStatus, EngineError> {
    let (reply, receiver) = tokio::sync::oneshot::channel();
    commands
        .send(WorkerMessage::Control { command, reply })
        .await
        .map_err(|_| EngineError::ModelUnavailable("model command queue is closed".into()))?;
    let mut status = receiver.await.map_err(|_| {
        EngineError::ModelUnavailable("model worker stopped during control".into())
    })??;
    status.group = id.get() as usize;
    Ok(status)
}

impl super::DecoderGroupHandle {
    pub(super) async fn control(
        &self,
        command: ControlCommand,
    ) -> Result<ModelGroupStatus, EngineError> {
        send_control(self.id, &self.commands, command).await
    }
}
#[async_trait]
impl ModelController for DecoderExecutor {
    async fn control(&self, operation: ModelControl) -> Result<ModelControlResponse, EngineError> {
        if !operation.mutates() {
            let complete = self.shutdown_lock.lock().await;
            if complete.is_stopped() {
                return Err(EngineError::ModelUnavailable("model has shut down".into()));
            }
            let groups = join_all(
                self.workers
                    .iter()
                    .map(|worker| worker.control(ControlCommand::Operate(operation.clone()))),
            )
            .await
            .into_iter()
            .collect::<Result<_, _>>()?;
            return Ok(ModelControlResponse { groups });
        }

        let workers = self.workers.iter().map(ControlWorker::from).collect();
        let accepting = Arc::clone(&self.accepting);
        let shutdown_lock = Arc::clone(&self.shutdown_lock);
        tokio::spawn(async move {
            let complete = shutdown_lock.lock().await;
            if complete.is_stopped() {
                return Err(EngineError::ModelUnavailable("model has shut down".into()));
            }
            mutate(workers, accepting, operation).await
        })
        .await
        .map_err(|error| EngineError::Internal(format!("model control transaction: {error}")))?
    }
}

async fn mutate(
    workers: Vec<ControlWorker>,
    accepting: Arc<std::sync::atomic::AtomicBool>,
    operation: ModelControl,
) -> Result<ModelControlResponse, EngineError> {
    accepting.store(false, Ordering::Release);
    let allows_unready = matches!(&operation, ModelControl::Sleep { .. });
    let prepared = join_all(
        workers
            .iter()
            .map(|worker| worker.control(ControlCommand::CheckIdle)),
    )
    .await;
    let failure = prepared.into_iter().find_map(Result::err);
    let operation_attempted = failure.is_none();
    let (operated, sleep_refused_without_mutation) = if let Some(error) = failure {
        (Err(error), false)
    } else {
        let results = join_all(
            workers
                .iter()
                .map(|worker| worker.control(ControlCommand::Operate(operation.clone()))),
        )
        .await;
        // Sleep's only Unsupported path is its sleep-mode check before group state changes.
        // Other operations can return Unsupported after mutating part of a group.
        let sleep_refused_without_mutation = matches!(&operation, ModelControl::Sleep { .. })
            && !results.is_empty()
            && results
                .iter()
                .all(|result| matches!(result, Err(EngineError::Unsupported(_))));
        (
            results.into_iter().collect::<Result<Vec<_>, _>>(),
            sleep_refused_without_mutation,
        )
    };
    let resumed = join_all(
        workers
            .iter()
            .map(|worker| worker.control(ControlCommand::Resume)),
    )
    .await;
    finish_mutation(
        &accepting,
        operation_attempted,
        allows_unready,
        sleep_refused_without_mutation,
        operated,
        resumed,
    )
}

fn finish_mutation(
    accepting: &std::sync::atomic::AtomicBool,
    operation_attempted: bool,
    allows_unready: bool,
    sleep_refused_without_mutation: bool,
    operated: Result<Vec<ModelGroupStatus>, EngineError>,
    resumed: Vec<Result<ModelGroupStatus, EngineError>>,
) -> Result<ModelControlResponse, EngineError> {
    let resumed_ready = resumed
        .iter()
        .all(|status| status.as_ref().is_ok_and(|status| status.ready));
    let resumed = resumed.into_iter().collect::<Result<Vec<_>, _>>();
    let not_ready = resumed.as_ref().ok().map(|groups| {
        groups
            .iter()
            .filter(|status| !status.ready)
            .map(|status| status.group)
            .collect::<Vec<_>>()
    });
    let should_accept =
        (!operation_attempted || operated.is_ok() || sleep_refused_without_mutation)
            && not_ready.as_ref().is_some_and(Vec::is_empty);
    accepting.store(should_accept, Ordering::Release);

    match (operated, resumed) {
        (Ok(groups), Ok(_)) if should_accept => Ok(ModelControlResponse { groups }),
        (Ok(groups), Ok(_)) if allows_unready => Ok(ModelControlResponse { groups }),
        (Ok(_), Ok(_)) => Err(EngineError::ModelUnavailable(format!(
            "model groups {:?} are not ready after resume; admission remains closed",
            not_ready.unwrap_or_default()
        ))),
        (Err(operation), Err(resume)) => Err(EngineError::Internal(format!(
            "model operation failed ({operation}); resuming model groups also failed ({resume}); admission remains closed (all resumed ready: {resumed_ready})"
        ))),
        (Err(operation), Ok(_)) => Err(operation),
        (Ok(_), Err(resume)) => Err(resume),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::request::AdapterInfo;

    fn status(group: usize, ready: bool) -> ModelGroupStatus {
        ModelGroupStatus {
            group,
            ready,
            asleep: Vec::new(),
            adapters: Vec::<AdapterInfo>::new(),
        }
    }

    #[test]
    fn partial_operation_and_resume_failure_keep_admission_closed_and_report_both() {
        let accepting = std::sync::atomic::AtomicBool::new(false);
        // The operation error represents one group applying the mutation before another failed.
        let error = finish_mutation(
            &accepting,
            true,
            false,
            false,
            Err(EngineError::Device(
                "group 1 mutation failed after group 0 applied".into(),
            )),
            vec![
                Ok(status(0, true)),
                Err(EngineError::ModelUnavailable(
                    "group 1 resume failed".into(),
                )),
            ],
        )
        .unwrap_err();

        assert!(!accepting.load(Ordering::Acquire));
        let message = error.to_string();
        assert!(message.contains("group 1 mutation failed after group 0 applied"));
        assert!(message.contains("group 1 resume failed"));
        assert!(message.contains("admission remains closed"));
    }

    #[test]
    fn successful_mutation_reopens_admission_only_when_every_group_is_ready() {
        let accepting = std::sync::atomic::AtomicBool::new(false);
        let response = finish_mutation(
            &accepting,
            true,
            false,
            false,
            Ok(vec![status(0, true), status(1, true)]),
            vec![Ok(status(0, true)), Ok(status(1, true))],
        )
        .unwrap();

        assert!(accepting.load(Ordering::Acquire));
        assert_eq!(response.groups.len(), 2);
    }

    #[test]
    fn successful_mutation_keeps_admission_closed_when_a_group_is_not_ready() {
        let accepting = std::sync::atomic::AtomicBool::new(false);
        let error = finish_mutation(
            &accepting,
            true,
            false,
            false,
            Ok(vec![status(0, true), status(1, true)]),
            vec![Ok(status(0, true)), Ok(status(1, false))],
        )
        .unwrap_err();

        assert!(!accepting.load(Ordering::Acquire));
        assert!(error.to_string().contains("groups [1] are not ready"));
    }

    #[test]
    fn idle_refusal_reopens_admission_after_every_group_resumes() {
        let accepting = std::sync::atomic::AtomicBool::new(false);
        let error = finish_mutation(
            &accepting,
            false,
            false,
            false,
            Err(EngineError::Capacity("model is active".into())),
            vec![Ok(status(0, true)), Ok(status(1, true))],
        )
        .unwrap_err();

        assert!(accepting.load(Ordering::Acquire));
        assert!(matches!(error, EngineError::Capacity(_)));
    }

    #[tokio::test]
    async fn dropping_control_waiter_does_not_cancel_the_resume_transaction() {
        let (commands, mut receiver) = tokio::sync::mpsc::channel(4);
        let idle_received = Arc::new(tokio::sync::Notify::new());
        let actor_idle_received = Arc::clone(&idle_received);
        let (release_check, wait_for_release) = tokio::sync::oneshot::channel();
        let actor = tokio::spawn(async move {
            let mut wait_for_release = Some(wait_for_release);
            while let Some(WorkerMessage::Control { command, reply }) = receiver.recv().await {
                if matches!(command, ControlCommand::CheckIdle) {
                    actor_idle_received.notify_one();
                    if let Some(wait) = wait_for_release.take() {
                        let _ = wait.await;
                    }
                }
                let done = matches!(command, ControlCommand::Resume);
                let _ = reply.send(Ok(status(0, true)));
                if done {
                    break;
                }
            }
        });
        let worker = ControlWorker {
            id: super::super::GroupId::new(0),
            commands,
        };
        let accepting = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let transaction = tokio::spawn(mutate(
            vec![worker],
            Arc::clone(&accepting),
            ModelControl::Reload,
        ));
        let waiter = tokio::spawn(async move { transaction.await });

        idle_received.notified().await;
        waiter.abort();
        assert!(waiter.await.unwrap_err().is_cancelled());
        release_check.send(()).unwrap();

        actor.await.unwrap();
        assert!(accepting.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn busy_request_refusal_resumes_admission_for_the_next_control() {
        let (commands, mut receiver) = tokio::sync::mpsc::channel(8);
        let actor = tokio::spawn(async move {
            let mut idle_checks = 0;
            let mut resume_count = 0;
            while let Some(WorkerMessage::Control { command, reply }) = receiver.recv().await {
                let result = match command {
                    ControlCommand::CheckIdle if idle_checks == 0 => {
                        idle_checks += 1;
                        Err(EngineError::Capacity("one active request remains".into()))
                    }
                    ControlCommand::CheckIdle => {
                        idle_checks += 1;
                        Ok(status(0, true))
                    }
                    ControlCommand::Resume => {
                        resume_count += 1;
                        Ok(status(0, true))
                    }
                    ControlCommand::Operate(_) => Ok(status(0, true)),
                };
                let _ = reply.send(result);
                if resume_count == 2 {
                    break;
                }
            }
        });
        let worker = ControlWorker {
            id: super::super::GroupId::new(0),
            commands,
        };
        let accepting = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let refused = mutate(
            vec![worker.clone()],
            Arc::clone(&accepting),
            ModelControl::Reload,
        )
        .await;
        assert!(matches!(refused, Err(EngineError::Capacity(_))));
        assert!(accepting.load(Ordering::Acquire));

        let accepted = mutate(vec![worker], Arc::clone(&accepting), ModelControl::Reload)
            .await
            .unwrap();
        assert_eq!(accepted.groups.len(), 1);
        assert!(accepting.load(Ordering::Acquire));
        actor.await.unwrap();
    }

    #[tokio::test]
    async fn successful_sleep_reports_asleep_and_keeps_admission_closed() {
        let (commands, mut receiver) = tokio::sync::mpsc::channel(4);
        let actor = tokio::spawn(async move {
            let mut phases = Vec::new();
            while let Some(WorkerMessage::Control { command, reply }) = receiver.recv().await {
                let (phase, result, done) = match command {
                    ControlCommand::CheckIdle => ("check-idle", Ok(status(0, true)), false),
                    ControlCommand::Operate(ModelControl::Sleep { .. }) => {
                        ("sleep", Ok(status(0, false)), false)
                    }
                    ControlCommand::Resume => ("resume", Ok(status(0, false)), true),
                    ControlCommand::Operate(_) => (
                        "unexpected-operation",
                        Err(EngineError::Internal("unexpected operation".into())),
                        true,
                    ),
                };
                phases.push(phase);
                let _ = reply.send(result);
                if done {
                    break;
                }
            }
            phases
        });
        let worker = ControlWorker {
            id: super::super::GroupId::new(0),
            commands,
        };
        let accepting = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let response = mutate(
            vec![worker],
            Arc::clone(&accepting),
            ModelControl::Sleep {
                level: crate::request::SleepLevel::KeepHostWeights,
                tags: vec![],
            },
        )
        .await
        .unwrap();

        assert_eq!(actor.await.unwrap(), ["check-idle", "sleep", "resume"]);
        assert!(!response.groups[0].ready);
        assert!(!accepting.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn unsupported_sleep_refusal_reopens_admission_after_resume() {
        let (commands, mut receiver) = tokio::sync::mpsc::channel(4);
        let actor = tokio::spawn(async move {
            let mut phases = Vec::new();
            while let Some(WorkerMessage::Control { command, reply }) = receiver.recv().await {
                let (phase, result, done) = match command {
                    ControlCommand::CheckIdle => ("check-idle", Ok(status(0, true)), false),
                    ControlCommand::Operate(ModelControl::Sleep { .. }) => (
                        "sleep-refused",
                        Err(EngineError::Unsupported("sleep mode is disabled".into())),
                        false,
                    ),
                    ControlCommand::Resume => ("resume", Ok(status(0, true)), true),
                    ControlCommand::Operate(_) => (
                        "unexpected-operation",
                        Err(EngineError::Internal("unexpected operation".into())),
                        true,
                    ),
                };
                phases.push(phase);
                let _ = reply.send(result);
                if done {
                    break;
                }
            }
            phases
        });
        let worker = ControlWorker {
            id: super::super::GroupId::new(0),
            commands,
        };
        let accepting = Arc::new(std::sync::atomic::AtomicBool::new(true));

        let error = mutate(
            vec![worker],
            Arc::clone(&accepting),
            ModelControl::Sleep {
                level: crate::request::SleepLevel::KeepHostWeights,
                tags: vec![],
            },
        )
        .await
        .unwrap_err();

        assert!(matches!(error, EngineError::Unsupported(_)));
        assert_eq!(
            actor.await.unwrap(),
            ["check-idle", "sleep-refused", "resume"]
        );
        assert!(accepting.load(Ordering::Acquire));
    }
}
