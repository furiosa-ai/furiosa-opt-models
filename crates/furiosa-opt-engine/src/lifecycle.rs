use std::{
    future::Future,
    sync::{Mutex, PoisonError},
    time::Instant,
};

use tokio_util::sync::CancellationToken;

use crate::EngineError;

#[derive(Clone, Debug, Default)]
pub(crate) enum LifecycleState {
    #[default]
    Running,
    ShuttingDown,
    Complete,
    Failed(String),
}

/// Per-executor shutdown outcome and the lock serializing controls and shutdown.
pub(crate) struct Lifecycle {
    state: Mutex<LifecycleState>,
    operation: tokio::sync::Mutex<()>,
}

impl Lifecycle {
    pub(crate) fn new() -> Self {
        Self {
            state: Mutex::new(LifecycleState::Running),
            operation: tokio::sync::Mutex::new(()),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, LifecycleState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn state(&self) -> LifecycleState {
        self.lock_state().clone()
    }

    pub(crate) fn is_shut_down(&self) -> bool {
        matches!(
            &*self.lock_state(),
            LifecycleState::ShuttingDown | LifecycleState::Complete | LifecycleState::Failed(_)
        )
    }

    pub(crate) async fn lock_operation(&self) -> tokio::sync::MutexGuard<'_, ()> {
        self.operation.lock().await
    }

    fn begin_shutdown(&self) {
        *self.lock_state() = LifecycleState::ShuttingDown;
    }

    fn finish_shutdown(&self, result: &Result<(), EngineError>) {
        *self.lock_state() = match result {
            Ok(()) => LifecycleState::Complete,
            Err(error) => LifecycleState::Failed(error.to_string()),
        };
    }
}

pub(crate) async fn shutdown_workers<I, F>(
    lifecycle: &Lifecycle,
    shutdowns: I,
) -> Result<(), EngineError>
where
    I: IntoIterator<Item = F> + Send,
    I::IntoIter: Send,
    F: Future<Output = Result<(), EngineError>> + Send,
{
    let _operation = lifecycle.lock_operation().await;
    match lifecycle.state() {
        LifecycleState::Running | LifecycleState::ShuttingDown => {}
        LifecycleState::Complete => return Ok(()),
        LifecycleState::Failed(message) => {
            return Err(EngineError::Internal(format!(
                "previous shutdown failed: {message}"
            )));
        }
    }
    lifecycle.begin_shutdown();
    let result = collect_shutdown_results(futures_util::future::join_all(shutdowns).await);
    lifecycle.finish_shutdown(&result);
    result
}

pub(crate) fn collect_shutdown_results(
    results: impl IntoIterator<Item = Result<(), EngineError>>,
) -> Result<(), EngineError> {
    let mut errors = results
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    match errors.len() {
        0 => Ok(()),
        1 => Err(errors.remove(0)),
        _ => Err(EngineError::Internal(format!(
            "multiple worker shutdowns failed: {}",
            errors
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join("; ")
        ))),
    }
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    #[test]
    fn shutdown_result_keeps_single_error_and_reports_every_multiple_error() {
        assert!(matches!(
            collect_shutdown_results([Ok(()), Err(EngineError::Device("one".into()))]),
            Err(EngineError::Device(message)) if message == "one"
        ));
        let Err(EngineError::Internal(message)) = collect_shutdown_results([
            Err(EngineError::Device("first".into())),
            Err(EngineError::Io(std::io::Error::other("second"))),
        ]) else {
            panic!("multiple shutdown failures must be aggregated");
        };
        assert!(message.contains("first"));
        assert!(message.contains("second"));
    }

    #[tokio::test]
    async fn shutdown_closes_admission_drains_workers_concurrently_and_repeats_without_polling() {
        let lifecycle = Arc::new(Lifecycle::new());
        let completed = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let workers = (0..2).map(|_| {
            let lifecycle = lifecycle.clone();
            let completed = completed.clone();
            let barrier = barrier.clone();
            async move {
                assert!(lifecycle.is_shut_down());
                barrier.wait().await;
                completed.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            shutdown_workers(&lifecycle, workers),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(completed.load(Ordering::Acquire), 2);
        let replayed = AtomicUsize::new(0);
        shutdown_workers(
            &lifecycle,
            [async {
                replayed.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }],
        )
        .await
        .unwrap();
        assert_eq!(replayed.load(Ordering::Acquire), 0);
    }

    #[tokio::test]
    async fn failed_shutdown_remains_failed_on_repeated_calls() {
        let lifecycle = Lifecycle::new();
        let first = shutdown_workers(
            &lifecycle,
            [async { Err(EngineError::Device("worker drain failed".into())) }],
        )
        .await;
        assert!(matches!(first, Err(EngineError::Device(_))));

        let repeated = shutdown_workers(&lifecycle, [async { Ok(()) }]).await;
        assert!(matches!(
            repeated,
            Err(EngineError::Internal(message)) if message.contains("worker drain failed")
        ));
        assert!(lifecycle.is_shut_down());
    }
}

pub fn check_lifecycle(
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<(), EngineError> {
    if cancel.is_cancelled() {
        return Err(EngineError::Cancelled);
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(EngineError::Timeout);
    }
    Ok(())
}

pub async fn wait_with_lifecycle<F: Future>(
    future: F,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<F::Output, EngineError> {
    match deadline {
        Some(deadline) => {
            tokio::select! {
                output = future => Ok(output),
                _ = cancel.cancelled() => Err(EngineError::Cancelled),
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => Err(EngineError::Timeout),
            }
        }
        None => tokio::select! {
            output = future => Ok(output),
            _ = cancel.cancelled() => Err(EngineError::Cancelled),
        },
    }
}

/// Run synchronous request work on Tokio's blocking pool and observe cancellation/deadline.
/// Cancelling this wait does not abort a closure that has already started.
pub async fn spawn_blocking<T, F>(
    cancel: &CancellationToken,
    deadline: Option<Instant>,
    operation: &'static str,
    work: F,
) -> Result<T, EngineError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EngineError> + Send + 'static,
{
    let joined = wait_with_lifecycle(tokio::task::spawn_blocking(work), cancel, deadline).await?;
    joined.map_err(|error| EngineError::Internal(format!("{operation}: {error}")))?
}

/// Run synchronous work to completion after accepted native work, despite request cancellation.
pub async fn spawn_blocking_to_completion<T, F>(
    operation: &'static str,
    work: F,
) -> Result<T, EngineError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EngineError> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| EngineError::Internal(format!("{operation}: {error}")))?
}
