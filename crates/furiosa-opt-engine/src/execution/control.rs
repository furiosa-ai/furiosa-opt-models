//! Serialize model management and resume admission even when an operation is refused.
use super::{ControlCommand, DecoderExecutor, WorkerMessage};
use crate::{
    EngineError,
    ports::ModelController,
    request::{ModelControl, ModelControlResponse, ModelGroupStatus},
};
use async_trait::async_trait;
use futures_util::future::join_all;
use std::sync::Arc;

/// The actor-local mutation barrier used by Submit and Score handling.
pub(super) fn check_group_admission(paused: bool) -> Result<(), EngineError> {
    if paused {
        Err(EngineError::ModelUnavailable(
            "model admission is paused".into(),
        ))
    } else {
        Ok(())
    }
}

/// Pause before checking idleness so messages ordered behind CheckIdle cannot be admitted.
pub(super) fn pause_group_for_mutation(paused: &mut bool, idle: bool) -> Result<(), EngineError> {
    *paused = true;
    if idle {
        Ok(())
    } else {
        Err(EngineError::Capacity(
            "model management requires no active requests".into(),
        ))
    }
}

pub(super) fn resume_group_after_mutation(paused: &mut bool) {
    *paused = false;
}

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
            let lifecycle = Arc::clone(&self.lifecycle);
            let _operation = lifecycle.lock_operation().await;
            if lifecycle.is_shut_down() {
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
        let lifecycle = Arc::clone(&self.lifecycle);
        tokio::spawn(async move { run_mutating_control(workers, lifecycle, operation).await })
            .await
            .map_err(|error| EngineError::Internal(format!("model control transaction: {error}")))?
    }
}

async fn run_mutating_control(
    workers: Vec<ControlWorker>,
    lifecycle: Arc<crate::lifecycle::Lifecycle>,
    operation: ModelControl,
) -> Result<ModelControlResponse, EngineError> {
    let _operation = lifecycle.lock_operation().await;
    if lifecycle.is_shut_down() {
        return Err(EngineError::ModelUnavailable("model has shut down".into()));
    }
    mutate(workers, operation).await
}

async fn mutate(
    workers: Vec<ControlWorker>,
    operation: ModelControl,
) -> Result<ModelControlResponse, EngineError> {
    let allows_unready = matches!(&operation, ModelControl::Sleep { .. });
    let prepared = join_all(
        workers
            .iter()
            .map(|worker| worker.control(ControlCommand::CheckIdle)),
    )
    .await;
    let failures = prepared
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    if !failures.is_empty() {
        let expected_busy_refusal = failures
            .iter()
            .all(|error| matches!(error, EngineError::Capacity(_)));
        let error = failures.into_iter().next().expect("failures is nonempty");
        // A busy check is a safe refusal: no Operate ran, so resume only if every
        // group reported the same expected Capacity refusal. Other check failures
        // leave the model paused because the group state is not known to be safe.
        if expected_busy_refusal {
            let resumed = join_all(
                workers
                    .iter()
                    .map(|worker| worker.control(ControlCommand::Resume)),
            )
            .await;
            return finish_mutation(false, Err(error), resumed, &workers).await;
        }
        return Err(error);
    }

    let results = join_all(
        workers
            .iter()
            .map(|worker| worker.control(ControlCommand::Operate(operation.clone()))),
    )
    .await;
    let sleep_refused_without_mutation = matches!(&operation, ModelControl::Sleep { .. })
        && !results.is_empty()
        && results
            .iter()
            .all(|result| matches!(result, Err(EngineError::Unsupported(_))));
    let operated = results.into_iter().collect::<Result<Vec<_>, _>>();
    if operated.is_err() && !sleep_refused_without_mutation {
        // Operate may have changed some groups before another group failed. Keep
        // every actor paused so requests cannot observe a mixed model state.
        return operated.map(|groups| ModelControlResponse { groups });
    }
    if !allows_unready && let Ok(groups) = &operated {
        let unready = groups
            .iter()
            .filter(|status| !status.ready)
            .map(|status| status.group)
            .collect::<Vec<_>>();
        if !unready.is_empty() {
            return Err(EngineError::ModelUnavailable(format!(
                "model groups {unready:?} remain unavailable after operation; admission remains paused"
            )));
        }
    }

    let resumed = join_all(
        workers
            .iter()
            .map(|worker| worker.control(ControlCommand::Resume)),
    )
    .await;
    finish_mutation(
        allows_unready && operated.is_ok(),
        operated,
        resumed,
        &workers,
    )
    .await
}

async fn finish_mutation(
    allows_unready: bool,
    operated: Result<Vec<ModelGroupStatus>, EngineError>,
    resumed: Vec<Result<ModelGroupStatus, EngineError>>,
    workers: &[ControlWorker],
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
    let resume_failed = resumed.is_err()
        || (!allows_unready && not_ready.as_ref().is_some_and(|groups| !groups.is_empty()));
    if resume_failed {
        // CheckIdle pauses before checking active work, making it the actor-local
        // fail-closed command if a partial Resume or unhealthy status is observed.
        let _ = join_all(
            workers
                .iter()
                .map(|worker| worker.control(ControlCommand::CheckIdle)),
        )
        .await;
    }

    match (operated, resumed) {
        (Ok(groups), Ok(_)) if !resume_failed => Ok(ModelControlResponse { groups }),
        (Ok(_), Ok(_)) => Err(EngineError::ModelUnavailable(format!(
            "model groups {:?} failed resume; admission remains paused",
            not_ready.unwrap_or_default()
        ))),
        (Err(operation), Err(resume)) => Err(EngineError::Internal(format!(
            "model operation failed ({operation}); resuming model groups also failed ({resume}); admission remains paused (all resumed ready: {resumed_ready})"
        ))),
        (Err(operation), Ok(_)) => Err(operation),
        (Ok(_), Err(resume)) => Err(resume),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        execution::{
            Command, PrefixProbe, PreparedGeneration, ScoreOutput, WorkerMessage,
            cache::CacheNamespace,
        },
        profiles::EmbeddingPooling,
        request::{AdapterInfo, GenerationEvent, ModelControl, RequestMetadata, SamplingOptions},
        scheduling::GroupId,
    };
    use std::{
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        time::Instant,
    };
    use tokio::sync::{mpsc, oneshot};
    use tokio_util::sync::CancellationToken;

    fn status(group: usize, ready: bool) -> ModelGroupStatus {
        ModelGroupStatus {
            group,
            ready,
            asleep: Vec::new(),
            adapters: Vec::<AdapterInfo>::new(),
        }
    }

    fn generation_message() -> (
        WorkerMessage,
        oneshot::Receiver<Result<(), EngineError>>,
        mpsc::Receiver<Result<GenerationEvent, EngineError>>,
    ) {
        let generation = PreparedGeneration {
            prompt_tokens: vec![1].into(),
            max_cached_prefix_tokens: 0,
            max_output_tokens: 1,
            sampling: SamplingOptions::default(),
            stop_sequences: Vec::new(),
        };
        let input =
            crate::request::GenerateInput::new(vec![1], 1, SamplingOptions::default(), Vec::new())
                .unwrap();
        let context = crate::request::ServiceRequest::new("test", input)
            .unwrap()
            .with_metadata(RequestMetadata::default())
            .into_parts()
            .1
            .into_context();
        let (accepted, accepted_receiver) = oneshot::channel();
        let (events, event_receiver) = mpsc::channel(4);
        (
            WorkerMessage::Submit(Command {
                generation,
                context,
                choice_index: 0,
                cancel: CancellationToken::new(),
                enqueued_at: Instant::now(),
                accepted,
                events,
            }),
            accepted_receiver,
            event_receiver,
        )
    }

    fn score_message() -> (
        WorkerMessage,
        oneshot::Receiver<Result<ScoreOutput, EngineError>>,
    ) {
        let (reply, receiver) = oneshot::channel();
        (
            WorkerMessage::Score {
                inputs: vec![Arc::<[u32]>::from(vec![1])],
                pooling: EmbeddingPooling::Last,
                return_token_rows: false,
                adapter: None,
                tenant: "default".into(),
                cancel: CancellationToken::new(),
                deadline: None,
                reply,
            },
            receiver,
        )
    }

    struct TestActor {
        worker: ControlWorker,
        active: Arc<AtomicUsize>,
        task: tokio::task::JoinHandle<Vec<&'static str>>,
    }

    fn spawn_actor(
        group: usize,
        fail_operation: bool,
        unsupported_sleep: bool,
        check_idle_hold: Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>,
    ) -> TestActor {
        spawn_actor_with_operate_readiness(
            group,
            fail_operation,
            unsupported_sleep,
            check_idle_hold,
            true,
        )
    }

    fn spawn_actor_with_operate_readiness(
        group: usize,
        fail_operation: bool,
        unsupported_sleep: bool,
        check_idle_hold: Option<(oneshot::Sender<()>, oneshot::Receiver<()>)>,
        operate_ready: bool,
    ) -> TestActor {
        let (commands, mut receiver) = mpsc::channel(16);
        let worker = ControlWorker {
            id: GroupId::new(group as u32),
            commands,
        };
        let active = Arc::new(AtomicUsize::new(0));
        let actor_active = Arc::clone(&active);
        let task = tokio::spawn(async move {
            let mut paused = false;
            let mut fail_operation = fail_operation;
            let mut check_idle_hold = check_idle_hold;
            let mut phases = Vec::new();
            while let Some(message) = receiver.recv().await {
                match message {
                    WorkerMessage::Submit(command) => {
                        let result = check_group_admission(paused).map(|()| {
                            actor_active.fetch_add(1, Ordering::AcqRel);
                        });
                        phases.push(if result.is_ok() {
                            "submit-accepted"
                        } else {
                            "submit-rejected"
                        });
                        let _ = command.accepted.send(result);
                    }
                    WorkerMessage::Score { reply, .. } => {
                        let result = check_group_admission(paused).map(|()| ScoreOutput {
                            token_rows: Vec::new(),
                            rows: Vec::new(),
                            prompt_tokens: 1,
                        });
                        phases.push(if result.is_ok() {
                            "score-accepted"
                        } else {
                            "score-rejected"
                        });
                        let _ = reply.send(result);
                    }
                    WorkerMessage::Control { command, reply } => {
                        let result = match command {
                            ControlCommand::CheckIdle => {
                                phases.push("check-idle");
                                let result = pause_group_for_mutation(
                                    &mut paused,
                                    actor_active.load(Ordering::Acquire) == 0,
                                )
                                .map(|()| status(group, true));
                                if let Some((entered, release)) = check_idle_hold.take() {
                                    let _ = entered.send(());
                                    let _ = release.await;
                                }
                                result
                            }
                            ControlCommand::Operate(operation) => {
                                if matches!(operation, ModelControl::Sleep { .. })
                                    && unsupported_sleep
                                {
                                    phases.push("sleep-refused");
                                    Err(EngineError::Unsupported("sleep mode is disabled".into()))
                                } else if std::mem::take(&mut fail_operation) {
                                    phases.push("operate-failed");
                                    Err(EngineError::Device("injected operation failure".into()))
                                } else {
                                    phases.push("operate");
                                    Ok(status(group, operate_ready))
                                }
                            }
                            ControlCommand::Resume => {
                                phases.push("resume");
                                resume_group_after_mutation(&mut paused);
                                Ok(status(group, true))
                            }
                        };
                        let _ = reply.send(result);
                    }
                    WorkerMessage::ProbePrefix { reply, .. } => {
                        phases.push("probe-prefix");
                        let _ = reply.send(PrefixProbe {
                            cached_prefix_tokens: 0,
                        });
                    }
                    WorkerMessage::Shutdown => {
                        phases.push("shutdown");
                        break;
                    }
                }
            }
            phases
        });
        TestActor {
            worker,
            active,
            task,
        }
    }

    async fn submit(worker: &ControlWorker) -> Result<(), EngineError> {
        let (message, accepted, _events) = generation_message();
        worker.commands.send(message).await.unwrap();
        accepted.await.unwrap()
    }

    async fn score(worker: &ControlWorker) -> Result<ScoreOutput, EngineError> {
        let (message, reply) = score_message();
        worker.commands.send(message).await.unwrap();
        reply.await.unwrap()
    }

    fn queue_probe(worker: &ControlWorker) -> oneshot::Receiver<PrefixProbe> {
        let (reply, response) = oneshot::channel();
        worker
            .commands
            .try_send(WorkerMessage::ProbePrefix {
                namespace: CacheNamespace::new("test"),
                tokens: vec![1].into(),
                reply,
            })
            .unwrap();
        response
    }

    async fn stop_actor(actor: TestActor) -> Vec<&'static str> {
        actor
            .worker
            .commands
            .send(WorkerMessage::Shutdown)
            .await
            .unwrap();
        actor.task.await.unwrap()
    }

    #[tokio::test]
    async fn submit_before_check_idle_refuses_control_then_resume_preserves_active_work() {
        let actor = spawn_actor(0, false, false, None);
        assert!(submit(&actor.worker).await.is_ok());
        assert_eq!(actor.active.load(Ordering::Acquire), 1);

        let error = mutate(vec![actor.worker.clone()], ModelControl::Reload)
            .await
            .unwrap_err();
        assert!(matches!(error, EngineError::Capacity(_)));
        assert_eq!(actor.active.load(Ordering::Acquire), 1);

        assert!(submit(&actor.worker).await.is_ok());
        assert_eq!(actor.active.load(Ordering::Acquire), 2);
        assert_eq!(
            stop_actor(actor).await,
            [
                "submit-accepted",
                "check-idle",
                "resume",
                "submit-accepted",
                "shutdown"
            ]
        );
    }

    #[tokio::test]
    async fn check_idle_blocks_target_submit_and_score_while_unrelated_model_stays_open() {
        let (entered, entered_rx) = oneshot::channel();
        let (release, release_rx) = oneshot::channel();
        let target = spawn_actor(0, false, false, Some((entered, release_rx)));
        let unrelated = spawn_actor(1, false, false, None);
        let mutation_worker = target.worker.clone();
        let mutation =
            tokio::spawn(async move { mutate(vec![mutation_worker], ModelControl::Reload).await });

        entered_rx.await.unwrap();
        let (target_submit, target_acceptance, _target_events) = generation_message();
        target.worker.commands.send(target_submit).await.unwrap();
        let (target_score, target_score_reply) = score_message();
        target.worker.commands.send(target_score).await.unwrap();
        let target_probe = queue_probe(&target.worker);
        // ProbePrefix is mailbox ordered but does not admit work, so it completes after CheckIdle.
        assert!(submit(&unrelated.worker).await.is_ok());
        release.send(()).unwrap();

        assert!(matches!(
            target_acceptance.await.unwrap(),
            Err(EngineError::ModelUnavailable(_))
        ));
        assert!(matches!(
            target_score_reply.await.unwrap(),
            Err(EngineError::ModelUnavailable(_))
        ));
        assert_eq!(target_probe.await.unwrap().cached_prefix_tokens, 0);
        assert!(mutation.await.unwrap().is_ok());
        assert_eq!(target.active.load(Ordering::Acquire), 0);
        assert_eq!(unrelated.active.load(Ordering::Acquire), 1);
        assert!(submit(&target.worker).await.is_ok());

        let target_phases = stop_actor(target).await;
        assert_eq!(
            target_phases,
            [
                "check-idle",
                "submit-rejected",
                "score-rejected",
                "probe-prefix",
                "operate",
                "resume",
                "submit-accepted",
                "shutdown",
            ]
        );
        stop_actor(unrelated).await;
    }

    #[tokio::test]
    async fn partial_operate_failure_keeps_target_groups_paused_and_unrelated_model_open() {
        let first = spawn_actor(0, false, false, None);
        let second = spawn_actor(1, true, false, None);
        let unrelated = spawn_actor(2, false, false, None);
        let error = mutate(
            vec![first.worker.clone(), second.worker.clone()],
            ModelControl::Reload,
        )
        .await
        .unwrap_err();
        assert!(matches!(error, EngineError::Device(_)));
        assert!(matches!(
            submit(&first.worker).await,
            Err(EngineError::ModelUnavailable(_))
        ));
        assert!(matches!(
            submit(&second.worker).await,
            Err(EngineError::ModelUnavailable(_))
        ));
        assert!(submit(&unrelated.worker).await.is_ok());

        let first_phases = stop_actor(first).await;
        let second_phases = stop_actor(second).await;
        assert!(!first_phases.contains(&"resume"));
        assert!(!second_phases.contains(&"resume"));
        assert!(first_phases.contains(&"submit-rejected"));
        assert!(second_phases.contains(&"submit-rejected"));
        stop_actor(unrelated).await;
    }

    #[tokio::test]
    async fn mixed_readiness_after_mutation_keeps_every_target_group_paused() {
        let ready = spawn_actor_with_operate_readiness(0, false, false, None, true);
        let unavailable = spawn_actor_with_operate_readiness(1, false, false, None, false);

        let error = mutate(
            vec![ready.worker.clone(), unavailable.worker.clone()],
            ModelControl::Reload,
        )
        .await
        .unwrap_err();

        assert!(matches!(
            error,
            EngineError::ModelUnavailable(message)
                if message.contains("[1]") && message.contains("admission remains paused")
        ));
        assert!(matches!(
            submit(&ready.worker).await,
            Err(EngineError::ModelUnavailable(_))
        ));
        assert!(matches!(
            submit(&unavailable.worker).await,
            Err(EngineError::ModelUnavailable(_))
        ));

        let ready_phases = stop_actor(ready).await;
        let unavailable_phases = stop_actor(unavailable).await;
        assert!(!ready_phases.contains(&"resume"));
        assert!(!unavailable_phases.contains(&"resume"));
        assert!(ready_phases.contains(&"submit-rejected"));
        assert!(unavailable_phases.contains(&"submit-rejected"));
    }

    #[tokio::test]
    async fn unsupported_sleep_is_a_safe_refusal_and_resumes_target_groups() {
        let actor = spawn_actor(0, false, true, None);
        let error = mutate(
            vec![actor.worker.clone()],
            ModelControl::Sleep {
                level: crate::request::SleepLevel::KeepHostWeights,
                tags: vec![],
            },
        )
        .await
        .unwrap_err();
        assert!(matches!(error, EngineError::Unsupported(_)));
        assert!(submit(&actor.worker).await.is_ok());
        let phases = stop_actor(actor).await;
        assert_eq!(
            phases,
            [
                "check-idle",
                "sleep-refused",
                "resume",
                "submit-accepted",
                "shutdown"
            ]
        );
    }
}
