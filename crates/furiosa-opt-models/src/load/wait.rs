use std::future::Future;
use std::sync::{Arc, Condvar, Mutex, PoisonError};
use std::task::{self, Poll, Wake, Waker};

/// Waits for a future without entering an executor, outside any device-context lock.
/// Each call owns its notification state, so nested waits cannot consume each other's wakes.
pub fn block_on<F: Future>(future: F) -> F::Output {
    #[derive(Default)]
    struct Notify {
        pending: Mutex<bool>,
        changed: Condvar,
    }
    impl Wake for Notify {
        fn wake(self: Arc<Self>) {
            self.wake_by_ref();
        }

        fn wake_by_ref(self: &Arc<Self>) {
            *self.pending.lock().unwrap_or_else(PoisonError::into_inner) = true;
            self.changed.notify_one();
        }
    }
    let notify = Arc::new(Notify::default());
    let waker = Waker::from(Arc::clone(&notify));
    let mut context = task::Context::from_waker(&waker);
    let mut future = std::pin::pin!(future);
    loop {
        if let Poll::Ready(output) = future.as_mut().poll(&mut context) {
            return output;
        }
        let mut pending = notify
            .pending
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        while !*pending {
            pending = notify
                .changed
                .wait(pending)
                .unwrap_or_else(PoisonError::into_inner);
        }
        *pending = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::future::poll_fn;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    /// An inner synchronous wait must not consume a wake already sent to the outer future.
    #[test]
    fn preserves_outer_wake() {
        let (rescue, rescue_waker) = mpsc::channel();
        let (done, result) = mpsc::channel();
        let worker = thread::spawn(move || {
            let mut first = true;
            let value = block_on(poll_fn(move |cx| {
                if !first {
                    return Poll::Ready(42);
                }
                first = false;
                rescue.send(cx.waker().clone()).unwrap();
                cx.waker().wake_by_ref();
                block_on(crate::tests::pending_once(|| ()));
                Poll::Pending
            }));
            done.send(value).unwrap();
        });
        let rescue = rescue_waker.recv_timeout(Duration::from_secs(5)).unwrap();
        let value = result.recv_timeout(Duration::from_secs(5));
        rescue.wake();
        worker.join().unwrap();
        assert_eq!(value.unwrap(), 42);
    }

    /// A worker wake reaches a synchronous wait inside an executor.
    #[test]
    fn receives_worker_wake() {
        let ready = Arc::new(AtomicBool::new(false));
        let signal = Arc::clone(&ready);
        let (polled, polling) = mpsc::sync_channel::<Waker>(1);
        let (done, result) = mpsc::channel();
        let waiter = thread::spawn(move || {
            let value = futures_executor::block_on(async {
                block_on(poll_fn(move |cx| {
                    if ready.load(Ordering::Acquire) {
                        return Poll::Ready(42);
                    }
                    let _ = polled.try_send(cx.waker().clone());
                    Poll::Pending
                }))
            });
            done.send(value).unwrap();
        });
        let waker = polling.recv_timeout(Duration::from_secs(5)).unwrap();
        signal.store(true, Ordering::Release);
        waker.wake();
        assert_eq!(result.recv_timeout(Duration::from_secs(5)).unwrap(), 42);
        waiter.join().unwrap();
    }
}
