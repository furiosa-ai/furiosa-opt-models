//! Synchronous request ownership shared by every model on one device context.

use std::{
    any::Any,
    collections::{HashMap, HashSet},
    io,
    sync::{Arc, Mutex, OnceLock, PoisonError, Weak},
    thread::{self, ThreadId},
};

#[derive(Default)]
pub(super) struct Ownership {
    threads: Mutex<HashSet<ThreadId>>,
    pub(super) requests: Arc<tokio::sync::Mutex<()>>,
}

pub(super) type Callers = Arc<Ownership>;

/// One accepted session keeps exclusive request ownership across idle step boundaries.
pub(crate) struct RequestLease {
    admission: RequestAdmission,
    _exclusive: tokio::sync::OwnedMutexGuard<()>,
}

impl RequestLease {
    pub(super) fn new(
        admission: RequestAdmission,
        exclusive: tokio::sync::OwnedMutexGuard<()>,
    ) -> Self {
        Self {
            admission,
            _exclusive: exclusive,
        }
    }

    pub(crate) fn transfer(&mut self) -> io::Result<()> {
        self.admission.transfer()
    }
}

pub(super) fn callers(identity: usize) -> Callers {
    static CONTEXTS: OnceLock<Mutex<HashMap<usize, Weak<Ownership>>>> = OnceLock::new();
    let mut contexts = CONTEXTS
        .get_or_init(Mutex::default)
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    contexts.retain(|_, callers| callers.strong_count() != 0);
    if let Some(callers) = contexts.get(&identity).and_then(Weak::upgrade) {
        return callers;
    }
    let callers = Callers::default();
    contexts.insert(identity, Arc::downgrade(&callers));
    callers
}

/// A frontend call or unconsumed handle that must not synchronously re-enter its own context.
pub struct RequestAdmission {
    callers: Callers,
    thread: ThreadId,
    owner: Option<Arc<dyn Any + Send + Sync>>,
}

impl RequestAdmission {
    pub(super) fn enter(callers: &Callers) -> io::Result<Self> {
        let thread = thread::current().id();
        if !callers
            .threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(thread)
        {
            return Err(reentry());
        }
        Ok(Self {
            callers: Arc::clone(callers),
            thread,
            owner: None,
        })
    }

    pub(super) fn retain_context(mut self, owner: Arc<dyn Any + Send + Sync>) -> Self {
        self.owner = Some(owner);
        self
    }

    pub fn transfer(&mut self) -> io::Result<()> {
        let thread = thread::current().id();
        if thread != self.thread {
            let mut callers = self
                .callers
                .threads
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if !callers.insert(thread) {
                return Err(reentry());
            }
            callers.remove(&self.thread);
            self.thread = thread;
        }
        Ok(())
    }
}

impl Drop for RequestAdmission {
    fn drop(&mut self) {
        self.callers
            .threads
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.thread);
    }
}

fn reentry() -> io::Error {
    io::Error::other(
        "cannot reenter a diffusion device while this thread holds a request or device result",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_retains_exclusive_ownership_and_transfers_callback_admission() {
        let calls = callers(2);
        let exclusive = calls.requests.clone().try_lock_owned().unwrap();
        let lease = RequestLease::new(RequestAdmission::enter(&calls).unwrap(), exclusive);
        assert!(RequestAdmission::enter(&calls).is_err());
        assert!(calls.requests.try_lock().is_err());
        let other = calls.clone();
        let lease = std::thread::spawn(move || {
            let mut lease = lease;
            lease.transfer().unwrap();
            assert!(RequestAdmission::enter(&other).is_err());
            assert!(other.requests.try_lock().is_err());
            lease
        })
        .join()
        .unwrap();
        drop(lease);
        assert!(calls.requests.try_lock().is_ok());
        assert!(RequestAdmission::enter(&calls).is_ok());
    }

    #[test]
    fn callbacks_reject_same_context_reentry_and_other_threads_can_serialize() {
        let calls = callers(1);
        let accepted = RequestAdmission::enter(&calls).unwrap();
        let same_context = callers(1);
        assert!(RequestAdmission::enter(&same_context).is_err());
        std::thread::spawn(move || drop(RequestAdmission::enter(&same_context).unwrap()))
            .join()
            .unwrap();
        drop(accepted);
        drop(RequestAdmission::enter(&calls).unwrap());
    }
}
