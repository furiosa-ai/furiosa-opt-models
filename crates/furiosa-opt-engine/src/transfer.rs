//! Lossless asynchronous transfers between memory tiers (`Storage`, `Host`, and `Hbm`).
//!
//! - [`Priority`] separates latency-sensitive foreground work from bulk offload and prefetch.
//! - [`Pending`] conceals host outputs until DMA finishes, implementing [`Future`] alongside a
//!   non-blocking [`Pending::done`] probe.
//! - [`Transfer`] moves already-laid-out storage to target tier `To` on a device.

use std::future::Future;
use std::io;
use std::mem;
use std::pin::Pin;
use std::sync::{Mutex, PoisonError};
use std::task::{Context, Poll, Waker};

pub use furiosa_opt_models::tensor::memory::{Hbm, Host, Storage};
use furiosa_opt_std::prelude::Device;

/// Queue lane priority for device transfers and execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Priority {
    /// Latency-sensitive foreground work such as decode and speculative drafting.
    #[default]
    Foreground,
    /// Background work such as KV offload and prefetch that yields to foreground calls.
    Bulk,
}

/// Lossless asynchronous transfer of already-laid-out storage to target memory tier `To`.
pub trait Transfer<To> {
    /// Completion handle returned on acceptance (`Submission` for `Hbm`, [`Pending`] for `Host`).
    type Output;

    /// Submit a transfer to tier `To` on `device` at `priority`.
    fn transfer(&self, device: &mut Device, priority: Priority) -> io::Result<Self::Output>;
}

type Running<T> = Pin<Box<dyn Future<Output = io::Result<T>> + Send>>;

enum State<T> {
    Running(Running<T>),
    Ready(io::Result<T>),
    Taken,
}

/// In-flight host-producing transfer that conceals `T` until DMA completes.
pub struct Pending<T> {
    state: Mutex<State<T>>,
}

impl<T> Pending<T> {
    /// Wrap a host-producing transfer future.
    pub fn new(future: impl Future<Output = io::Result<T>> + Send + 'static) -> Self {
        Self {
            state: Mutex::new(State::Running(Box::pin(future))),
        }
    }

    /// Wrap an already-resolved transfer result.
    pub fn ready(result: io::Result<T>) -> Self {
        Self {
            state: Mutex::new(State::Ready(result)),
        }
    }

    /// Probe once without blocking: `Ok(false)` while running, `Ok(true)` once ready, or the
    /// transfer error once failed.
    pub fn done(&self) -> io::Result<bool> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        match &mut *state {
            State::Running(future) => {
                let mut context = Context::from_waker(Waker::noop());
                match future.as_mut().poll(&mut context) {
                    Poll::Pending => Ok(false),
                    Poll::Ready(Ok(value)) => {
                        *state = State::Ready(Ok(value));
                        Ok(true)
                    }
                    Poll::Ready(Err(error)) => {
                        let reported = io::Error::new(error.kind(), error.to_string());
                        *state = State::Ready(Err(error));
                        Err(reported)
                    }
                }
            }
            State::Ready(Ok(_)) | State::Taken => Ok(true),
            State::Ready(Err(error)) => Err(io::Error::new(error.kind(), error.to_string())),
        }
    }
}

impl<T> Future for Pending<T> {
    type Output = io::Result<T>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let mut state = self
            .as_ref()
            .get_ref()
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match &mut *state {
            State::Running(future) => match future.as_mut().poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(result) => {
                    *state = State::Taken;
                    Poll::Ready(result)
                }
            },
            State::Ready(_) => match mem::replace(&mut *state, State::Taken) {
                State::Ready(result) => Poll::Ready(result),
                State::Running(_) | State::Taken => unreachable!("state matched Ready"),
            },
            State::Taken => Poll::Ready(Err(io::Error::other(
                "pending transfer was already awaited",
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// Foreground is the default priority lane and stays distinct from bulk traffic.
    #[test]
    fn priority_defaults_foreground() {
        assert_eq!(Priority::default(), Priority::Foreground);
        assert_ne!(Priority::Foreground, Priority::Bulk);
    }

    /// `done` caches the completed value without re-polling, and awaiting yields it once.
    #[test]
    fn pending_caches_value() {
        let ready = Arc::new(AtomicBool::new(false));
        let polls = Arc::new(AtomicUsize::new(0));
        let gate = Arc::clone(&ready);
        let counter = Arc::clone(&polls);
        let pending = Pending::new(std::future::poll_fn(move |_| {
            counter.fetch_add(1, Ordering::Relaxed);
            if gate.load(Ordering::Acquire) {
                Poll::Ready(Ok(123usize))
            } else {
                Poll::Pending
            }
        }));

        assert!(!pending.done().unwrap());
        assert_eq!(polls.load(Ordering::Relaxed), 1);

        ready.store(true, Ordering::Release);
        assert!(pending.done().unwrap());
        assert!(pending.done().unwrap());
        assert_eq!(polls.load(Ordering::Relaxed), 2);
        assert_eq!(crate::residency::block_on(pending).unwrap(), 123);
        assert_eq!(polls.load(Ordering::Relaxed), 2);
    }

    /// A failed transfer reports its error from `done` without losing it for `await`.
    #[test]
    fn pending_retains_error() {
        let pending: Pending<u32> = Pending::new(std::future::ready(Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "dma failed",
        ))));

        let first = pending.done().unwrap_err();
        assert_eq!(first.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(first.to_string(), "dma failed");

        let second = pending.done().unwrap_err();
        assert_eq!(second.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(second.to_string(), "dma failed");

        let awaited = crate::residency::block_on(pending).unwrap_err();
        assert_eq!(awaited.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(awaited.to_string(), "dma failed");
    }

    /// Awaiting a running transfer wakes when the underlying future completes.
    #[test]
    fn pending_wakes_waiter() {
        let ready = Arc::new(AtomicBool::new(false));
        let gate = Arc::clone(&ready);
        let (send_waker, recv_waker) = mpsc::sync_channel(1);
        let pending = Pending::new(std::future::poll_fn(move |cx| {
            if gate.load(Ordering::Acquire) {
                Poll::Ready(Ok(vec![1u8, 2, 3]))
            } else {
                let _ = send_waker.try_send(cx.waker().clone());
                Poll::Pending
            }
        }));

        let worker = thread::spawn(move || {
            let waker = recv_waker.recv_timeout(Duration::from_secs(5)).unwrap();
            ready.store(true, Ordering::Release);
            waker.wake();
        });

        assert_eq!(crate::residency::block_on(pending).unwrap(), [1, 2, 3]);
        worker.join().unwrap();
    }

    /// Polling an already-consumed transfer returns an error instead of panicking.
    #[test]
    fn pending_refuses_repoll() {
        let mut pending = Pending::ready(Ok(5u8));
        let mut context = Context::from_waker(Waker::noop());
        assert!(matches!(
            Pin::new(&mut pending).poll(&mut context),
            Poll::Ready(Ok(5))
        ));
        assert!(pending.done().unwrap());
        let second = Pin::new(&mut pending).poll(&mut context);
        assert!(matches!(
            second,
            Poll::Ready(Err(ref error)) if error.kind() == io::ErrorKind::Other
        ));
    }
}
