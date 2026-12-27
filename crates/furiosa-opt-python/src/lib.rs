//! The Python binding of the models crate: the extension module `furiosa_opt_models._native` that
//! the `furiosa_opt_models` wheel installs, whose classes bind the crate's items of the same names.
//!
//! - A tensor or model root names its memory as a type parameter: `host.Storage`, `host.Dram` or
//!   `device.Dram`. It is one class at run time, and a call its memory does not serve raises
//!   `TypeError`.
//! - `Device(placement)` opens chips. Nothing else holds the device: every transfer and call on it
//!   takes it as its first argument, and refuses memory of another device with `ValueError`. Any
//!   thread may use it; its transfers and calls run one at a time.
//! - `from_checkpoint` of a model root validates a checkpoint without a device; `to_host()` stages
//!   its weights in host memory, and `to_device(device)` loads them onto a device.
//! - The submodule `decoder` holds the batches and cache a decoder's calls take; `encoder` the
//!   images and clips `Vision` and `Audio` take; `diffusion` the component views of a `Diffusion`
//!   pipeline.
//! - `Checkpoint` is a dataclass of the Python package; a root reads its `config` and `tensors`.
//! - A failure raises `ValueError` for invalid input or data, `NotImplementedError` for what
//!   the models crate does not serve, `RuntimeError` for a device failure and `OSError` for a
//!   file that cannot be read.

use furiosa_opt_models as models;
use furiosa_opt_std::runtime::DeviceError;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::io::{self, ErrorKind};

mod decoder;
mod encoder;
mod memory;
mod model;
mod stub;
mod tensor;

pub use stub::stub_info;

/// Registers the engine's Python API.
#[pymodule(name = "_native")]
fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = pyo3_log::try_init();
    // Model
    module.add_class::<model::Decoder>()?;
    module.add_class::<model::CausalLM>()?;
    module.add_class::<model::Classifier>()?;
    module.add_class::<model::Adapter>()?;
    module.add_class::<model::Diffusion>()?;
    module.add_class::<model::Vision>()?;
    module.add_class::<model::Audio>()?;
    // The package's `Checkpoint` calls it; set as an attribute, it stays out of `__all__`.
    module.setattr(
        "_checkpoint_from_dir",
        wrap_pyfunction!(model::_checkpoint_from_dir, module)?,
    )?;
    // Memory
    module.add_class::<tensor::Placement>()?;
    module.add_class::<tensor::Device>()?;
    module.add_class::<tensor::StorageBuffer>()?;
    module.add_class::<tensor::HostBuffer>()?;
    module.add_class::<tensor::DramBuffer>()?;
    module.add_class::<tensor::Submitted>()?;
    module.add_class::<tensor::Tensor>()?;
    // Submodules
    let native = module.name()?;
    let native = native.to_str()?;
    let package = native
        .rsplit_once('.')
        .map_or(native, |(package, _)| package);
    add_submodule(module, package, "host", memory::host::register)?;
    add_submodule(module, package, "device", memory::device::register)?;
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
