//! Model-independent lifecycle for a loaded diffusion request.

use std::io;

/// Completed model steps and the number selected by its checked schedule.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Progress {
    pub completed: usize,
    pub total: usize,
}

/// A frontend may cancel at a completed execution boundary without owning model state.
pub trait Control {
    fn checkpoint(&mut self, progress: Progress) -> io::Result<()>;
}

impl Control for () {
    fn checkpoint(&mut self, _: Progress) -> io::Result<()> {
        Ok(())
    }
}

/// An exclusively admitted model request. Dropping it retires its execution and cache state.
#[allow(async_fn_in_trait)]
pub(crate) trait Request {
    type Output;

    /// Validate/transfer an accepted handle before frontend callbacks observe its state.
    fn validate(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn progress(&self) -> Progress;
    async fn step(&mut self) -> io::Result<()>;
    async fn decode(self) -> io::Result<Self::Output>;
}

/// Execute a model's checked schedule and consume its decoder through the same lifecycle.
/// Generation entry points also checkpoint before preparation; this first checkpoint follows it.
pub(crate) async fn run<R: Request, C: Control>(
    mut request: R,
    control: &mut C,
) -> io::Result<R::Output> {
    loop {
        request.validate()?;
        let progress = request.progress();
        if progress.completed > progress.total {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "diffusion request advanced past its schedule",
            ));
        }
        control.checkpoint(progress)?;
        if progress.completed == progress.total {
            break;
        }
        request.step().await?;
        let next = request.progress();
        if next.total != progress.total || next.completed != progress.completed + 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "diffusion request did not advance exactly within its schedule",
            ));
        }
    }
    let progress = request.progress();
    let output = request.decode().await?;
    control.checkpoint(progress)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        future::Future,
        sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        },
        task::{Context, Poll, Waker},
    };
    use tokio::sync::{Mutex, OwnedMutexGuard};

    struct Accepted {
        _lease: OwnedMutexGuard<()>,
        dropped: Arc<AtomicUsize>,
        decoded: Arc<AtomicUsize>,
        completed: usize,
        pending: bool,
    }

    impl Drop for Accepted {
        fn drop(&mut self) {
            self.dropped.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl Request for Accepted {
        type Output = usize;
        fn progress(&self) -> Progress {
            Progress {
                completed: self.completed,
                total: 1,
            }
        }
        async fn step(&mut self) -> io::Result<()> {
            if self.pending {
                std::future::pending::<()>().await;
            }
            self.completed += 1;
            Ok(())
        }
        async fn decode(self) -> io::Result<usize> {
            self.decoded.fetch_add(1, Ordering::SeqCst);
            Ok(self.completed)
        }
    }

    struct Cancel;
    impl Control for Cancel {
        fn checkpoint(&mut self, _: Progress) -> io::Result<()> {
            Err(io::Error::other("cancelled"))
        }
    }

    #[test]
    fn one_shot_and_explicit_step_decode_drain_the_same_lifecycle() {
        fn request(owner: &Arc<Mutex<()>>, decoded: &Arc<AtomicUsize>) -> Accepted {
            Accepted {
                _lease: owner.clone().try_lock_owned().unwrap(),
                dropped: Arc::default(),
                decoded: decoded.clone(),
                completed: 0,
                pending: false,
            }
        }
        let owner = Arc::new(Mutex::new(()));
        let decoded = Arc::new(AtomicUsize::new(0));
        let one_shot = futures_executor::block_on(run(request(&owner, &decoded), &mut ())).unwrap();
        let mut stepped = request(&owner, &decoded);
        while stepped.progress().completed < stepped.progress().total {
            futures_executor::block_on(stepped.step()).unwrap();
        }
        let explicit = futures_executor::block_on(stepped.decode()).unwrap();
        assert_eq!(one_shot, explicit);
        assert_eq!(decoded.load(Ordering::SeqCst), 2);
        assert!(owner.try_lock().is_ok());
    }

    #[test]
    fn frontend_cancellation_retires_the_accepted_request() {
        let owner = Arc::new(Mutex::new(()));
        let dropped = Arc::new(AtomicUsize::new(0));
        let request = Accepted {
            _lease: owner.clone().try_lock_owned().unwrap(),
            dropped: dropped.clone(),
            decoded: Arc::default(),
            completed: 0,
            pending: false,
        };
        assert!(futures_executor::block_on(run(request, &mut Cancel)).is_err());
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert!(owner.try_lock().is_ok());
    }

    #[test]
    fn cancellation_after_the_completed_step_never_decodes_and_releases_the_owner() {
        struct AfterStep;
        impl Control for AfterStep {
            fn checkpoint(&mut self, progress: Progress) -> io::Result<()> {
                if progress.completed == 1 {
                    Err(io::Error::other("cancelled after step"))
                } else {
                    Ok(())
                }
            }
        }
        let owner = Arc::new(Mutex::new(()));
        let dropped = Arc::new(AtomicUsize::new(0));
        let decoded = Arc::new(AtomicUsize::new(0));
        let request = Accepted {
            _lease: owner.clone().try_lock_owned().unwrap(),
            dropped: dropped.clone(),
            decoded: decoded.clone(),
            completed: 0,
            pending: false,
        };
        assert!(futures_executor::block_on(run(request, &mut AfterStep)).is_err());
        assert_eq!(decoded.load(Ordering::SeqCst), 0);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        let next = Accepted {
            _lease: owner.clone().try_lock_owned().unwrap(),
            dropped,
            decoded: decoded.clone(),
            completed: 0,
            pending: false,
        };
        assert_eq!(futures_executor::block_on(run(next, &mut ())).unwrap(), 1);
        assert_eq!(decoded.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn dropping_during_a_step_releases_the_same_owner_for_the_next_request() {
        let owner = Arc::new(Mutex::new(()));
        let dropped = Arc::new(AtomicUsize::new(0));
        let request = Accepted {
            _lease: owner.clone().try_lock_owned().unwrap(),
            dropped: dropped.clone(),
            decoded: Arc::default(),
            completed: 0,
            pending: true,
        };
        let mut control = ();
        let mut execution = Box::pin(run(request, &mut control));
        assert!(matches!(
            execution
                .as_mut()
                .poll(&mut Context::from_waker(Waker::noop())),
            Poll::Pending
        ));
        drop(execution);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        let next = Accepted {
            _lease: owner.clone().try_lock_owned().unwrap(),
            dropped,
            decoded: Arc::default(),
            completed: 0,
            pending: false,
        };
        assert_eq!(futures_executor::block_on(run(next, &mut ())).unwrap(), 1);
    }
}
