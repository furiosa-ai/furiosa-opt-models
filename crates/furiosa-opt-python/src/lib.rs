//! The Python binding of the models crate: the extension module `furiosa_opt_models._native` that
//! the `furiosa_opt_models` wheel installs. It holds devices, tensors and buffers across
//! `Storage`, `Host`, and `Hbm`, checkpoints, model roots (`Decoder`, `CausalLM`, `Classifier`,
//! `Diffusion`, `Vision`, `Audio`), and decoder batches and caches.
//!
//! - `Device(placement)` opens chips and retains that placement; every tensor, buffer, cache and
//!   loaded model on it keeps the device open. Any thread may use and drop them; the transfers and
//!   calls on one device run one at a time.
//! - `Decoder.open`, `CausalLM.open`, `Classifier.open`, `Diffusion.open`, `Vision.open`, and
//!   `Audio.open` validate a checkpoint in `Storage` without a device; `to_host()` stages weights
//!   in `Host`, and `to_hbm(device)` loads weights into `Hbm`.
//! - The submodule `decoder` holds the batches and cache a decoder's calls take, and what they
//!   return; `encoder` holds the image and clip inputs `Vision` and `Audio` take; `diffusion`
//!   holds the component views and prepared step handles a `Diffusion` pipeline returns.
//! - A failure raises `ValueError` for invalid input or data, `NotImplementedError` for what
//!   the models crate does not serve, `RuntimeError` for a device failure and `OSError` for a
//!   file that cannot be read.
//!
//! # Implementation
//!
//! Every object on one device holds the same `Shared` context: the opened device and the runtime
//! that drives it, behind one lock.

use furiosa_opt_models as models;
use furiosa_opt_std::prelude::Device;
use furiosa_opt_std::runtime::{DeviceError, ToPlacements};
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::io::{self, ErrorKind};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, TryLockError};
use tokio::runtime::Runtime;

mod decoder;
mod encoder;
mod model;
mod stub;
mod tensor;

pub use stub::stub_info;

/// Registers the engine's Python API.
#[pymodule(name = "_native")]
fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = pyo3_log::try_init();
    // Model
    module.add_class::<model::Storage>()?;
    module.add_class::<model::Host>()?;
    module.add_class::<model::Hbm>()?;
    module.add_class::<model::Checkpoint>()?;
    module.add_class::<model::Decoder>()?;
    module.add_class::<model::CausalLM>()?;
    module.add_class::<model::Classifier>()?;
    module.add_class::<model::Diffusion>()?;
    module.add_class::<model::Vision>()?;
    module.add_class::<model::Audio>()?;
    module.add_class::<tensor::Placement>()?;
    // Memory
    module.add_class::<tensor::Device>()?;
    module.add_class::<tensor::HbmBuffer>()?;
    module.add_class::<tensor::HostBuffer>()?;
    module.add_class::<tensor::Submitted>()?;
    module.add_class::<tensor::Tensor>()?;
    // Calls
    let native = module.name()?;
    let native = native.to_str()?;
    let package = native
        .rsplit_once('.')
        .map_or(native, |(package, _)| package);
    add_submodule(module, package, "decoder", decoder::register)?;
    add_submodule(module, package, "encoder", encoder::register)?;
    // The wheel ships a Python package `diffusion`, which a child of the same name would hide.
    add_submodule(module, native, "diffusion", model::diffusion::register)?;
    Ok(())
}

/// Adds the submodule `name`, whose classes `classes` adds, to `module`; Python imports it as
/// `parent.name`.
fn add_submodule(
    module: &Bound<'_, PyModule>,
    parent: &str,
    name: &str,
    classes: impl FnOnce(&Bound<'_, PyModule>) -> PyResult<()>,
) -> PyResult<()> {
    let py = module.py();
    let child = PyModule::new(py, name)?;
    classes(&child)?;
    module.add_submodule(&child)?;
    // PyO3's `add_submodule` makes no package, so an import finds the child only through
    // `sys.modules`.
    let qualified = format!("{parent}.{name}");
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
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        Ok(Arc::new(Mutex::new(Self { device, runtime })))
    }

    /// The context of `shared`, for a thread that holds the GIL: while another thread holds the
    /// context, this one waits for it without the GIL.
    fn lock<'a>(shared: &'a Shared, py: Python<'_>) -> MutexGuard<'a, Self> {
        loop {
            match shared.try_lock() {
                Ok(context) => return context,
                // A panicked call leaves the device and runtime usable, so later calls still run.
                Err(TryLockError::Poisoned(context)) => return context.into_inner(),
                Err(TryLockError::WouldBlock) => py.detach(|| drop(shared.lock())),
            }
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
            let mut context = shared.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *context;
            runtime.block_on(task(device))
        })?)
    }
}

/// The context every object on one device holds; the device stays open while any of them lives.
/// Lock order: the context, then the GIL; a GIL holder only try-locks it (`Context::lock`).
type Shared = Arc<Mutex<Context>>;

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
        let error: Box<dyn std::error::Error + Send + Sync> =
            match error.downcast::<models::Error>() {
                Ok(error) => match *error {
                    models::Error::Missing(_)
                    | models::Error::Unexpected(_)
                    | models::Error::InvalidData { .. }
                    | models::Error::InvalidInput(_) => return PyValueError::new_err(message),
                    models::Error::Unsupported { .. } => {
                        return PyNotImplementedError::new_err(message);
                    }
                    models::Error::OutOfMemory(_) | models::Error::Internal(_) => {
                        return PyRuntimeError::new_err(message);
                    }
                    // Raised by its kind, as a bare `io::Error` is.
                    models::Error::Io(error) => error.into(),
                    // Raised by its source, as a bare runtime error is.
                    models::Error::Device { source, .. } => source.into(),
                    // A cause this module does not list.
                    _ => return PyRuntimeError::new_err(message),
                },
                Err(error) => error,
            };
        let error = match error.downcast::<io::Error>() {
            Ok(error) => match error.kind() {
                ErrorKind::InvalidInput | ErrorKind::InvalidData => {
                    return PyValueError::new_err(message);
                }
                ErrorKind::Unsupported => return PyNotImplementedError::new_err(message),
                // A call reports a device failure as the source of one of these errors.
                ErrorKind::Other | ErrorKind::OutOfMemory => match error.into_inner() {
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
        Context::with_device(furiosa_opt_kernels::tests::open(Topology {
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
            let invalid = || models::Error::InvalidData {
                name: "a".into(),
                reason: "b".into(),
            };
            let other = |source: Runtime| io::Error::new(ErrorKind::Other, source);
            let cases: [(Error, fn(Python<'_>, &PyErr) -> bool, &str); 22] = [
                (
                    models::Error::missing(["a".to_owned()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "missing from the checkpoint: a",
                ),
                (
                    models::Error::Unexpected(vec!["a".into()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    &models::Error::Unexpected(vec!["a".into()]).to_string(),
                ),
                (
                    invalid().into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "a: b",
                ),
                (
                    models::Error::InvalidInput("c".into()).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    models::Error::OutOfMemory("c".into()).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    "c",
                ),
                (
                    models::Error::Internal("c".into()).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    "c",
                ),
                (
                    models::Error::Unsupported {
                        name: "a".into(),
                        reason: "b".into(),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyNotImplementedError>(py),
                    "a: unsupported, b",
                ),
                (
                    models::Error::Device {
                        path: "a".into(),
                        source: Runtime::Poisoned,
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    &format!("a: {}", Runtime::Poisoned),
                ),
                (
                    models::Error::Device {
                        path: "cache".into(),
                        source: Runtime::Invalid("d"),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "cache: invalid request: d",
                ),
                (
                    models::Error::Device {
                        path: "a".into(),
                        source: Runtime::Device(DeviceError::ForeignBuffer),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    &format!("a: {}", Runtime::Device(DeviceError::ForeignBuffer)),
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
                    models::Error::Io(io::Error::new(ErrorKind::InvalidInput, "c")).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    models::Error::Io(other(Runtime::Invalid("d"))).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "invalid request: d",
                ),
                (
                    models::Error::Io(io::Error::new(ErrorKind::NotFound, "e")).into(),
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
}
