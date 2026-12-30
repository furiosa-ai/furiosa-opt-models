use std::{
    future::Future,
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use tokio_util::sync::CancellationToken;

use crate::ServeError;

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
    let result: Result<(), ServeError> = futures_util::future::join_all(shutdowns)
        .await
        .into_iter()
        .collect();
    *complete = true;
    result
}

#[cfg(test)]
mod shutdown_tests {
    use super::*;
    use std::sync::{Arc, atomic::AtomicUsize};
    #[tokio::test]
    async fn shutdown_closes_admission_drains_workers_concurrently_and_repeats_without_polling() {
        let accepting = Arc::new(AtomicBool::new(true));
        let completed = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let drained = tokio::sync::Mutex::new(false);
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
