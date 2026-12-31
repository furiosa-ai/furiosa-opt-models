//! Limit concurrent request-scoped CPU work submitted to Tokio's blocking pool.

use std::{sync::Arc, time::Instant};

use tokio::sync::Semaphore;
use tokio_util::sync::CancellationToken;

use crate::{ServeError, lifecycle::wait_with_lifecycle};

/// A shared permit limit; Tokio owns and schedules the blocking worker pool.
#[derive(Clone)]
pub(crate) struct CpuWorkLimiter {
    semaphore: Arc<Semaphore>,
}

impl CpuWorkLimiter {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(limit)),
        }
    }

    /// Run blocking work under the shared permit limit and await it with request cancellation.
    ///
    /// Cancellation stops waiting but cannot abort a closure already running; the closure keeps
    /// its permit until it exits.
    pub(crate) async fn spawn_blocking<T, F>(
        &self,
        cancel: &CancellationToken,
        deadline: Option<Instant>,
        operation: &'static str,
        work: F,
    ) -> Result<T, ServeError>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, ServeError> + Send + 'static,
    {
        let permit = wait_with_lifecycle(self.semaphore.clone().acquire_owned(), cancel, deadline)
            .await?
            .map_err(|_| ServeError::Internal("CPU worker pool is closed".into()))?;
        let task = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        });
        let joined = wait_with_lifecycle(task, cancel, deadline).await?;
        joined.map_err(|error| ServeError::Internal(format!("{operation}: {error}")))?
    }

    /// Run blocking work and await completion without a request cancellation boundary.
    ///
    /// Use this only after native work has been accepted and its output/cache transaction must
    /// complete even if the requesting task is cancelled.
    pub(crate) async fn spawn_blocking_to_completion<T, F>(
        &self,
        operation: &'static str,
        work: F,
    ) -> Result<T, ServeError>
    where
        T: Send + 'static,
        F: FnOnce() -> Result<T, ServeError> + Send + 'static,
    {
        let permit = self
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .map_err(|_| ServeError::Internal("CPU worker pool is closed".into()))?;
        let joined = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            work()
        })
        .await
        .map_err(|error| ServeError::Internal(format!("{operation}: {error}")))?;
        joined
    }
}
