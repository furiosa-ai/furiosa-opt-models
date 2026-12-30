use std::{
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tokio_util::sync::CancellationToken;

use crate::ServeError;

/// Stop every worker concurrently, then return each worker's result in input order.
pub(crate) async fn join_shutdowns<I, F>(shutdowns: I) -> Vec<Result<(), ServeError>>
where
    I: IntoIterator<Item = F> + Send,
    I::IntoIter: Send,
    F: Future<Output = Result<(), ServeError>> + Send,
{
    futures_util::future::join_all(shutdowns).await
}

pub(crate) async fn shutdown_workers<I, F>(
    accepting: &AtomicBool,
    shutdown_complete: &tokio::sync::Mutex<bool>,
    shutdowns: I,
) -> Result<(), ServeError>
where
    I: IntoIterator<Item = F> + Send,
    I::IntoIter: Send,
    F: Future<Output = Result<(), ServeError>> + Send,
{
    let mut complete = shutdown_complete.lock().await;
    if *complete {
        return Ok(());
    }
    accepting.store(false, Ordering::Release);
    let result: Result<(), ServeError> = join_shutdowns(shutdowns).await.into_iter().collect();
    *complete = true;
    result
}

pub(crate) fn worker_runtime() -> std::io::Result<tokio::runtime::Runtime> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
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
