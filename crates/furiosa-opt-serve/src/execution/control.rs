//! Serialize model management and resume admission even when an operation is refused.
use super::{ControlCommand, EngineExecutor, WorkerMessage};
use crate::{
    ServeError,
    ports::ModelController,
    request::{ModelControl, ModelControlResponse, ModelGroupStatus},
};
use async_trait::async_trait;
use futures_util::future::join_all;
use std::sync::atomic::Ordering;

impl super::DecoderGroupHandle {
    pub(super) async fn control(
        &self,
        command: ControlCommand,
    ) -> Result<ModelGroupStatus, ServeError> {
        let (reply, receiver) = tokio::sync::oneshot::channel();
        self.commands
            .try_send(WorkerMessage::Control { command, reply })
            .map_err(|_| ServeError::Capacity("model command queue is full or closed".into()))?;
        let mut status = receiver.await.map_err(|_| {
            ServeError::ModelUnavailable("model worker stopped during control".into())
        })??;
        status.group = self.id.get() as usize;
        Ok(status)
    }
}
#[async_trait]
impl ModelController for EngineExecutor {
    async fn control(&self, operation: ModelControl) -> Result<ModelControlResponse, ServeError> {
        let complete = self.shutdown_lock.lock().await;
        if *complete {
            return Err(ServeError::ModelUnavailable("model has shut down".into()));
        }
        if !operation.mutates() {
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
        self.accepting.store(false, Ordering::Release);
        let prepared = join_all(
            self.workers
                .iter()
                .map(|worker| worker.control(ControlCommand::CheckIdle)),
        )
        .await;
        let failure = prepared.into_iter().find_map(Result::err);
        let operated = if let Some(error) = failure {
            Err(error)
        } else {
            join_all(
                self.workers
                    .iter()
                    .map(|worker| worker.control(ControlCommand::Operate(operation.clone()))),
            )
            .await
            .into_iter()
            .collect::<Result<Vec<_>, _>>()
        };
        let resumed = join_all(
            self.workers
                .iter()
                .map(|worker| worker.control(ControlCommand::Resume)),
        )
        .await;
        self.accepting.store(
            resumed
                .iter()
                .all(|status| status.as_ref().is_ok_and(|status| status.ready)),
            Ordering::Release,
        );
        let groups = operated?;
        resumed.into_iter().collect::<Result<Vec<_>, _>>()?;
        if !self.accepting.load(Ordering::Acquire) {
            return Err(ServeError::ModelUnavailable(
                "model admission did not resume after control".into(),
            ));
        }
        Ok(ModelControlResponse { groups })
    }
}
