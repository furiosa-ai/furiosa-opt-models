use std::{
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tokio_util::sync::CancellationToken;

use crate::ServeError;

#[derive(Debug, Default)]
pub(crate) enum ShutdownState {
    #[default]
    Running,
    Complete,
    Failed(String),
}

impl ShutdownState {
    pub(crate) fn is_stopped(&self) -> bool {
        !matches!(self, Self::Running)
    }
}

pub(crate) async fn shutdown_workers<I, F>(
    accepting: &AtomicBool,
    shutdown_state: &tokio::sync::Mutex<ShutdownState>,
    shutdowns: I,
) -> Result<(), ServeError>
where
    I: IntoIterator<Item = F> + Send,
    I::IntoIter: Send,
    F: Future<Output = Result<(), ServeError>> + Send,
{
    let mut state = shutdown_state.lock().await;
    match &*state {
        ShutdownState::Running => {}
        ShutdownState::Complete => return Ok(()),
        ShutdownState::Failed(message) => {
            return Err(ServeError::Internal(format!(
                "previous shutdown failed: {message}"
            )));
        }
    }
    accepting.store(false, Ordering::Release);
    let result = collect_shutdown_results(futures_util::future::join_all(shutdowns).await);
    match result {
        Ok(()) => {
            *state = ShutdownState::Complete;
            Ok(())
        }
        Err(error) => {
            *state = ShutdownState::Failed(error.to_string());
            Err(error)
        }
    }
}

pub(crate) fn collect_shutdown_results(
    results: impl IntoIterator<Item = Result<(), ServeError>>,
) -> Result<(), ServeError> {
    let mut errors = results
        .into_iter()
        .filter_map(Result::err)
        .collect::<Vec<_>>();
    match errors.len() {
        0 => Ok(()),
        1 => Err(errors.remove(0)),
        _ => Err(ServeError::Internal(format!(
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
    use std::sync::{Arc, atomic::AtomicUsize};

    #[test]
    fn shutdown_result_keeps_single_error_and_reports_every_multiple_error() {
        assert!(matches!(
            collect_shutdown_results([Ok(()), Err(ServeError::Device("one".into()))]),
            Err(ServeError::Device(message)) if message == "one"
        ));
        let Err(ServeError::Internal(message)) = collect_shutdown_results([
            Err(ServeError::Device("first".into())),
            Err(ServeError::Io(std::io::Error::other("second"))),
        ]) else {
            panic!("multiple shutdown failures must be aggregated");
        };
        assert!(message.contains("first"));
        assert!(message.contains("second"));
    }

    #[tokio::test]
    async fn shutdown_closes_admission_drains_workers_concurrently_and_repeats_without_polling() {
        let accepting = Arc::new(AtomicBool::new(true));
        let completed = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let drained = tokio::sync::Mutex::new(ShutdownState::Running);
        let workers = (0..2).map(|_| {
            let accepting = accepting.clone();
            let completed = completed.clone();
            let barrier = barrier.clone();
            async move {
                assert!(!accepting.load(Ordering::Acquire));
                barrier.wait().await;
                completed.fetch_add(1, Ordering::AcqRel);
                Ok(())
            }
        });
        tokio::time::timeout(
            std::time::Duration::from_secs(5),
            shutdown_workers(&accepting, &drained, workers),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(completed.load(Ordering::Acquire), 2);
        let replayed = AtomicBool::new(false);
        shutdown_workers(
            &accepting,
            &drained,
            [async {
                replayed.store(true, Ordering::Release);
                Ok(())
            }],
        )
        .await
        .unwrap();
        assert!(!replayed.load(Ordering::Acquire));
    }

    #[tokio::test]
    async fn failed_shutdown_remains_failed_on_repeated_calls() {
        let accepting = AtomicBool::new(true);
        let state = tokio::sync::Mutex::new(ShutdownState::Running);
        let first = shutdown_workers(
            &accepting,
            &state,
            [async { Err(ServeError::Device("worker drain failed".into())) }],
        )
        .await;
        assert!(matches!(first, Err(ServeError::Device(_))));

        let repeated = shutdown_workers(&accepting, &state, [async { Ok(()) }]).await;
        assert!(matches!(
            repeated,
            Err(ServeError::Internal(message)) if message.contains("worker drain failed")
        ));
        assert!(!accepting.load(Ordering::Acquire));
    }
}

pub(crate) fn check_lifecycle(
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<(), ServeError> {
    if cancel.is_cancelled() {
        return Err(ServeError::Cancelled);
    }
    if deadline.is_some_and(|deadline| Instant::now() >= deadline) {
        return Err(ServeError::Timeout);
    }
    Ok(())
}

pub(crate) async fn wait_with_lifecycle<F: Future>(
    future: F,
    cancel: &CancellationToken,
    deadline: Option<Instant>,
) -> Result<F::Output, ServeError> {
    match deadline {
        Some(deadline) => {
            tokio::select! {
                output = future => Ok(output),
                _ = cancel.cancelled() => Err(ServeError::Cancelled),
                _ = tokio::time::sleep_until(tokio::time::Instant::from_std(deadline)) => Err(ServeError::Timeout),
            }
        }
        None => tokio::select! {
            output = future => Ok(output),
            _ = cancel.cancelled() => Err(ServeError::Cancelled),
        },
    }
}

/// Run synchronous request work on Tokio's blocking pool and observe cancellation/deadline.
/// Cancelling this wait does not abort a closure that has already started.
pub(crate) async fn spawn_blocking<T, F>(
    cancel: &CancellationToken,
    deadline: Option<Instant>,
    operation: &'static str,
    work: F,
) -> Result<T, ServeError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ServeError> + Send + 'static,
{
    let joined = wait_with_lifecycle(tokio::task::spawn_blocking(work), cancel, deadline).await?;
    joined.map_err(|error| ServeError::Internal(format!("{operation}: {error}")))?
}

/// Run synchronous work to completion after accepted native work, despite request cancellation.
pub(crate) async fn spawn_blocking_to_completion<T, F>(
    operation: &'static str,
    work: F,
) -> Result<T, ServeError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, ServeError> + Send + 'static,
{
    tokio::task::spawn_blocking(work)
        .await
        .map_err(|error| ServeError::Internal(format!("{operation}: {error}")))?
}
