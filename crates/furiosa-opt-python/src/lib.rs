//! The engine's Python binding, the extension module `furiosa_opt_engine._native` that the
//! `furiosa_opt_engine` wheel installs: devices, the tensors a framework moves between its host and
//! a device, checkpoints and the options that load a model from one, and the requests and cache of
//! a decoder's calls.
//!
//! - `Device(placement)` opens chips; every tensor, buffer and cache on it keeps it open. Any
//!   thread may use and drop them; the transfers and calls on one device run one at a time.
//! - A load returns a `Decoder`, which serves every model alike, as an object of its model type's
//!   class: each model type that loads has a submodule of its own for its classes, such as `qwen3`.
//!   A load of a model's media encoder alone returns an `Encoder`, whatever its model.
//! - The submodule `decoder` holds the requests and cache a decoder's calls take, and what they
//!   return; `vision_language` holds the images and audio a media encoder's calls take.
//! - A failure raises `ValueError` for invalid input or data, `NotImplementedError` for what the
//!   engine does not serve, `RuntimeError` for a device failure and `OSError` for a file that
//!   cannot be read.
//!
//! # Implementation
//!
//! Every object on one device holds the same `Shared` context: the opened device and the runtime
//! that drives it, behind one lock.

use furiosa_opt_models::load::LoadError;
use furiosa_opt_std::prelude::Device;
use furiosa_opt_std::runtime::{DeviceError, ToPlacements};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::io::{self, ErrorKind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use tokio::runtime::Runtime;

mod decoder;
mod model;
mod stub;
mod tensor;
mod vision_language;

pub use stub::stub_info;

/// Registers the engine's Python API.
#[pymodule(name = "_native")]
fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = pyo3_log::try_init();
    // Load
    module.add_class::<model::Checkpoint>()?;
    module.add_class::<model::LoadOptions>()?;
    module.add_class::<model::Decoder>()?;
    module.add_class::<model::Encoder>()?;
    module.add_class::<tensor::Placement>()?;
    // Memory
    module.add_class::<tensor::Device>()?;
    module.add_class::<tensor::HbmBuffer>()?;
    module.add_class::<tensor::HostBuffer>()?;
    module.add_class::<tensor::Transfer>()?;
    module.add_class::<tensor::HostTensor>()?;
    module.add_class::<tensor::HbmTensor>()?;
    // Calls
    submodule(module, "decoder", decoder::register)?;
    submodule(module, "vision_language", vision_language::register)?;
    for (name, register, _) in model::FAMILIES {
        submodule(module, name, register)?;
    }
    submodule(module, "minimax_h3", model::minimax_h3::register)?;
    Ok(())
}

/// Adds the submodule `name`, whose classes `classes` adds, to `module`.
fn submodule(
    module: &Bound<'_, PyModule>,
    name: &str,
    classes: impl FnOnce(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = module.py();
    let child = PyModule::new(py, name)?;
    classes(&child)?;
    module.add_submodule(&child)?;
    // PyO3's `add_submodule` makes no package, so an import finds the child only through
    // `sys.modules`, under the package that re-exports this private module.
    let parent = module.name()?;
    let parent = parent.to_str()?;
    let package = parent
        .rsplit_once('.')
        .map_or(parent, |(package, _)| package);
    let qualified = format!("{package}.{name}");
    child.setattr("__name__", &qualified)?;
    py.import("sys")?
        .getattr("modules")?
        .set_item(qualified, child)
}

/// The opened device and the runtime that drives its transfers and calls.
struct Context {
    device: Device,
    runtime: Runtime,
}

impl Context {
    /// Opens a device on the first of `placements` that is free, with the runtime that drives it.
    fn open(placements: impl ToPlacements) -> Result<Shared, Error> {
        Self::with_device(Device::new(placements)?)
    }

    fn with_device(device: Device) -> Result<Shared, Error> {
        let chips = usize::from(device.topology().chips);
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Arc::new(Gate {
            context: PriorityLock::new(Self { device, runtime }),
            chips,
        }))
    }

    /// The context of `shared`, for a thread that holds the GIL: while another thread holds the
    /// context, this one waits for it without the GIL while keeping its foreground reservation.
    fn lock<'a>(shared: &'a Shared, py: Python<'_>) -> Lease<'a, Self> {
        let mut urgent = Urgent::enter(&shared.context);
        loop {
            match urgent.try_lock() {
                Ok(lease) => return lease,
                Err(held) => urgent = held,
            }
            py.detach(|| shared.context.wait_free());
        }
    }

    /// Runs `task`, a host copy or a wait for the device, on the device of `shared` without the
    /// GIL.
    fn transfer<T: Send>(
        shared: &Shared,
        py: Python<'_>,
        task: impl AsyncFnOnce(&mut Device) -> Result<T, furiosa_opt_std::Error> + Send,
    ) -> Result<T, Error> {
        Ok(py.detach(move || {
            let mut context = shared.lock();
            let Context { device, runtime } = &mut *context;
            runtime.block_on(task(device))
        })?)
    }
}

/// Mutual exclusion with a foreground lane: bulk callers yield whenever a foreground caller waits
/// or holds the lock, preventing convoy and futex barge-in.
struct PriorityLock<T> {
    inner: Mutex<T>,
    urgent: Mutex<usize>,
    idle: std::sync::Condvar,
}

struct Urgent<'a, T>(&'a PriorityLock<T>);

impl<'a, T> Urgent<'a, T> {
    fn enter(lock: &'a PriorityLock<T>) -> Self {
        *lock.urgent.lock().unwrap_or_else(PoisonError::into_inner) += 1;
        Self(lock)
    }

    fn try_lock(self) -> Result<Lease<'a, T>, Self> {
        match self.0.inner.try_lock() {
            Ok(guard) => Ok(Lease::new(guard, Some(self))),
            // A panicked call leaves the device and runtime usable, so later calls still run.
            Err(TryLockError::Poisoned(guard)) => Ok(Lease::new(guard.into_inner(), Some(self))),
            Err(TryLockError::WouldBlock) => Err(self),
        }
    }
}

impl<T> Drop for Urgent<'_, T> {
    fn drop(&mut self) {
        let mut count = self.0.urgent.lock().unwrap_or_else(PoisonError::into_inner);
        *count -= 1;
        if *count == 0 {
            self.0.idle.notify_all();
        }
    }
}

/// Exclusive access to a [`PriorityLock`]; releases the mutex before waking bulk waiters.
struct Lease<'a, T> {
    inner: Option<MutexGuard<'a, T>>,
    urgent: Option<Urgent<'a, T>>,
}

impl<'a, T> Lease<'a, T> {
    fn new(inner: MutexGuard<'a, T>, urgent: Option<Urgent<'a, T>>) -> Self {
        Self {
            inner: Some(inner),
            urgent,
        }
    }
}

impl<T> Drop for Lease<'_, T> {
    fn drop(&mut self) {
        // Release the mutex before decrementing urgent so woken bulk callers see it unlocked.
        drop(self.inner.take());
        drop(self.urgent.take());
    }
}

impl<T> std::ops::Deref for Lease<'_, T> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        match &self.inner {
            Some(guard) => guard,
            None => unreachable!("lease holds its mutex until drop"),
        }
    }
}

impl<T> std::ops::DerefMut for Lease<'_, T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        match &mut self.inner {
            Some(guard) => guard,
            None => unreachable!("lease holds its mutex until drop"),
        }
    }
}

impl<T> PriorityLock<T> {
    fn new(value: T) -> Self {
        Self {
            inner: Mutex::new(value),
            urgent: Mutex::new(0),
            idle: std::sync::Condvar::new(),
        }
    }

    fn wait_free(&self) {
        drop(self.inner.lock().unwrap_or_else(PoisonError::into_inner));
    }

    fn lock(&self) -> Lease<'_, T> {
        let urgent = Urgent::enter(self);
        let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
        Lease::new(guard, Some(urgent))
    }

    fn lock_bulk(&self) -> Lease<'_, T> {
        loop {
            let mut urgent = self.urgent.lock().unwrap_or_else(PoisonError::into_inner);
            while *urgent > 0 {
                urgent = self
                    .idle
                    .wait(urgent)
                    .unwrap_or_else(PoisonError::into_inner);
            }
            drop(urgent);
            let guard = self.inner.lock().unwrap_or_else(PoisonError::into_inner);
            if *self.urgent.lock().unwrap_or_else(PoisonError::into_inner) > 0 {
                drop(guard);
                continue;
            }
            return Lease::new(guard, None);
        }
    }
}

/// The device context and immutable chip count shared by every object on one device.
struct Gate {
    context: PriorityLock<Context>,
    chips: usize,
}

impl Gate {
    fn lock(&self) -> Lease<'_, Context> {
        self.context.lock()
    }

    fn lock_lane(&self, bulk: bool) -> Lease<'_, Context> {
        if bulk {
            self.context.lock_bulk()
        } else {
            self.context.lock()
        }
    }

    fn chips(&self) -> usize {
        self.chips
    }
}

impl furiosa_opt_engine::residency::DeviceLock for Gate {
    fn with_device(&self, call: &mut dyn FnMut(&mut Device)) {
        let mut context = self.lock();
        call(&mut context.device);
    }
}

/// The context every object on one device holds; the device stays open while any of them lives.
/// Lock order: the context, then the GIL; a GIL holder only try-locks it (`Context::lock`).
type Shared = Arc<Gate>;

/// An engine error, raised in Python by its cause as this module lists them, and a memory request
/// the runtime refuses as `ValueError`; a Python error stays itself.
#[derive(Debug)]
struct Error(Box<dyn std::error::Error + Send + Sync>);

impl<E: Into<Box<dyn std::error::Error + Send + Sync>>> From<E> for Error {
    fn from(error: E) -> Self {
        Self(error.into())
    }
}

impl From<Error> for PyErr {
    fn from(Error(error): Error) -> Self {
        let message = error.to_string();
        let error = match error.downcast::<PyErr>() {
            Ok(error) => return *error,
            Err(error) => error,
        };
        if let Some(error) = error.downcast_ref::<LoadError>() {
            return match error {
                LoadError::Missing(_)
                | LoadError::Unexpected(_)
                | LoadError::InvalidData { .. } => PyValueError::new_err(message),
                LoadError::Unsupported { .. } => PyNotImplementedError::new_err(message),
                LoadError::Device { .. } => PyRuntimeError::new_err(message),
            };
        }
        let error = match error.downcast::<io::Error>() {
            Ok(error) => match error.kind() {
                ErrorKind::InvalidInput | ErrorKind::InvalidData => {
                    return PyValueError::new_err(message);
                }
                ErrorKind::Unsupported => return PyNotImplementedError::new_err(message),
                // A call reports a device failure as the source of an `Other` error.
                ErrorKind::Other => match error.into_inner() {
                    Some(source) => source,
                    None => return PyRuntimeError::new_err(message),
                },
                _ => return PyErr::from(*error),
            },
            Err(error) => error,
        };
        match error.downcast_ref::<furiosa_opt_std::Error>() {
            Some(
                furiosa_opt_std::Error::Invalid(_)
                | furiosa_opt_std::Error::Device(DeviceError::ForeignBuffer),
            ) => PyValueError::new_err(message),
            _ => PyRuntimeError::new_err(message),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use furiosa_opt_std::prelude::Topology;

    /// The context of a one-chip device, for objects that need a device but run no entry.
    pub(super) fn context() -> Shared {
        Context::with_device(furiosa_opt_models::tests::open(Topology {
            chips: 1,
            pes: 8,
        }))
        .unwrap()
    }

    /// Each refusal reaches Python as the exception its cause names, with its message: invalid
    /// input or data a `ValueError`, what the engine does not serve a `NotImplementedError`, a
    /// device failure a `RuntimeError`, a file error its `OSError`; a Python error stays itself.
    #[test]
    fn raises_each_refusal_as_its_cause() {
        use furiosa_opt_std::Error as Runtime;
        use pyo3::exceptions::{PyFileNotFoundError, PyTypeError};
        Python::initialize();
        Python::attach(|py| {
            let invalid = || LoadError::InvalidData {
                name: "a".into(),
                reason: "b".into(),
            };
            let other = |source: Runtime| io::Error::new(ErrorKind::Other, source);
            let cases: [(Error, fn(Python<'_>, &PyErr) -> bool, &str); 14] = [
                (
                    LoadError::missing(["a".to_owned()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "missing from the checkpoint: a",
                ),
                (
                    LoadError::Unexpected(vec!["a".into()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    &LoadError::Unexpected(vec!["a".into()]).to_string(),
                ),
                (
                    invalid().into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "a: b",
                ),
                (
                    LoadError::Unsupported {
                        name: "a".into(),
                        reason: "b".into(),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyNotImplementedError>(py),
                    "a: unsupported, b",
                ),
                (
                    LoadError::Device {
                        path: "a".into(),
                        source: Runtime::Poisoned,
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    &format!("a: {}", Runtime::Poisoned),
                ),
                (
                    io::Error::new(ErrorKind::InvalidInput, "c").into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    io::Error::new(ErrorKind::InvalidData, "c").into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    io::Error::new(ErrorKind::Unsupported, "c").into(),
                    |py, error| error.is_instance_of::<PyNotImplementedError>(py),
                    "c",
                ),
                (
                    other(Runtime::Invalid("d")).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "invalid request: d",
                ),
                (
                    other(Runtime::Poisoned).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    &Runtime::Poisoned.to_string(),
                ),
                (
                    io::Error::from(ErrorKind::Other).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    "other error",
                ),
                (
                    io::Error::new(ErrorKind::NotFound, "e").into(),
                    |py, error| error.is_instance_of::<PyFileNotFoundError>(py),
                    "e",
                ),
                (
                    Runtime::Device(DeviceError::ForeignBuffer).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    &Runtime::Device(DeviceError::ForeignBuffer).to_string(),
                ),
                (
                    PyTypeError::new_err("f").into(),
                    |py, error| error.is_instance_of::<PyTypeError>(py),
                    "f",
                ),
            ];
            for (error, raised, message) in cases {
                let error = PyErr::from(error);
                assert!(raised(py, &error), "{error}");
                assert_eq!(error.value(py).to_string(), message);
            }
        });
    }

    /// Bulk callers yield while a foreground caller holds or waits for `PriorityLock`, `try_lock`
    /// reserves the foreground lane, and all lanes recover from poisoned mutexes.
    #[test]
    fn bulk_lock_yields_to_foreground_waiters() {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        let lock = Arc::new(PriorityLock::new(0usize));
        {
            let lease = Urgent::enter(&lock)
                .try_lock()
                .ok()
                .expect("uncontended try_lock succeeds");
            assert_eq!(*lock.urgent.lock().unwrap(), 1);
            let held = Urgent::enter(&lock)
                .try_lock()
                .err()
                .expect("contended try_lock preserves reservation");
            assert_eq!(*lock.urgent.lock().unwrap(), 2);
            drop(held);
            assert_eq!(*lock.urgent.lock().unwrap(), 1);
            drop(lease);
        }
        assert_eq!(*lock.urgent.lock().unwrap(), 0);

        let (bulk_held_tx, bulk_held_rx) = mpsc::channel();
        let (bulk_release_tx, bulk_release_rx) = mpsc::channel();
        let (bulk_done_tx, bulk_done_rx) = mpsc::channel();
        let bulk_lock = Arc::clone(&lock);
        let bulk = std::thread::spawn(move || {
            let first_bulk = bulk_lock.lock_bulk();
            bulk_held_tx.send(()).unwrap();
            bulk_release_rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap();
            drop(first_bulk);

            let mut second_bulk = bulk_lock.lock_bulk();
            *second_bulk += 10;
            bulk_done_tx.send(*second_bulk).unwrap();
        });
        bulk_held_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let (fg1_held_tx, fg1_held_rx) = mpsc::channel();
        let (fg1_release_tx, fg1_release_rx) = mpsc::channel();
        let fg1_lock = Arc::clone(&lock);
        let fg1 = std::thread::spawn(move || {
            let mut value = fg1_lock.lock();
            *value += 1;
            fg1_held_tx.send(*value).unwrap();
            fg1_release_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while *lock.urgent.lock().unwrap() < 1 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(*lock.urgent.lock().unwrap(), 1);

        bulk_release_tx.send(()).unwrap();
        assert_eq!(fg1_held_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 1);

        let (fg2_done_tx, fg2_done_rx) = mpsc::channel();
        let fg2_lock = Arc::clone(&lock);
        let fg2 = std::thread::spawn(move || {
            let mut value = fg2_lock.lock();
            *value += 1;
            fg2_done_tx.send(*value).unwrap();
        });
        let deadline = Instant::now() + Duration::from_secs(2);
        while *lock.urgent.lock().unwrap() < 2 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(*lock.urgent.lock().unwrap(), 2);

        fg1_release_tx.send(()).unwrap();
        assert_eq!(fg2_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(), 2);
        assert_eq!(
            bulk_done_rx.recv_timeout(Duration::from_secs(2)).unwrap(),
            12
        );
        fg1.join().unwrap();
        fg2.join().unwrap();
        bulk.join().unwrap();

        let poison_lock = Arc::clone(&lock);
        let _ = std::thread::spawn(move || {
            let mut value = poison_lock.lock();
            *value = 99;
            panic!("intentional poison");
        })
        .join();
        assert_eq!(
            *Urgent::enter(&lock)
                .try_lock()
                .ok()
                .expect("try_lock recovers poison"),
            99
        );
        assert_eq!(*lock.lock(), 99);
        assert_eq!(*lock.lock_bulk(), 99);
    }

    /// `Context::lock` keeps a single foreground reservation across GIL detach so bulk callers yield.
    #[test]
    fn context_lock_preempts_bulk_across_gil_detach() {
        use std::sync::mpsc;
        use std::time::{Duration, Instant};

        Python::initialize();
        let shared = context();
        Python::attach(|py| {
            let lease = Context::lock(&shared, py);
            assert_eq!(*shared.context.urgent.lock().unwrap(), 1);
            drop(lease);
        });
        assert_eq!(*shared.context.urgent.lock().unwrap(), 0);
        let order = Arc::new(Mutex::new(Vec::<&'static str>::new()));

        let (bulk_held_tx, bulk_held_rx) = mpsc::channel();
        let (bulk_release_tx, bulk_release_rx) = mpsc::channel();
        let bulk_shared = Arc::clone(&shared);
        let bulk_order = Arc::clone(&order);
        let bulk = std::thread::spawn(move || {
            let first = bulk_shared.lock_lane(true);
            bulk_held_tx.send(()).unwrap();
            bulk_release_rx
                .recv_timeout(Duration::from_secs(2))
                .unwrap();
            drop(first);

            let _second = bulk_shared.lock_lane(true);
            bulk_order.lock().unwrap().push("bulk");
        });
        bulk_held_rx.recv_timeout(Duration::from_secs(2)).unwrap();

        let fg_shared = Arc::clone(&shared);
        let fg_order = Arc::clone(&order);
        let fg = std::thread::spawn(move || {
            Python::attach(|py| {
                let lease = Context::lock(&fg_shared, py);
                assert_eq!(*fg_shared.context.urgent.lock().unwrap(), 1);
                fg_order.lock().unwrap().push("fg");
                drop(lease);
            });
        });

        let deadline = Instant::now() + Duration::from_secs(2);
        while *shared.context.urgent.lock().unwrap() < 1 && Instant::now() < deadline {
            std::thread::yield_now();
        }
        assert_eq!(*shared.context.urgent.lock().unwrap(), 1);

        bulk_release_tx.send(()).unwrap();
        fg.join().unwrap();
        bulk.join().unwrap();
        assert_eq!(*order.lock().unwrap(), vec!["fg", "bulk"]);

        let bound = furiosa_opt_engine::residency::SharedDevice::bind(Arc::clone(&shared));
        bound
            .with_device(|device| {
                assert_eq!(*shared.context.urgent.lock().unwrap(), 1);
                assert_eq!(device.topology().chips, 1);
                Ok(())
            })
            .unwrap();
    }
}
