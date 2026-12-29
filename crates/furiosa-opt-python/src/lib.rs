//! The Python binding of the models crate: the extension module `furiosa_opt_models._native` that
//! the `furiosa_opt_models` wheel installs, whose classes bind the crate's items of the same names.
//!
//! - A tensor or model root names its memory as a type parameter: `host.Storage`, `host.Dram` or
//!   `device.Dram`. It is one class at run time, and a call its memory does not serve raises
//!   `TypeError`.
//! - `Device(placement)` opens chips. Nothing else holds the device: every transfer and call on it
//!   takes it as its first argument, and refuses memory of another device with `ValueError`. Any
//!   thread may use it; its transfers and calls run one at a time.
//! - A model root, called on a checkpoint, validates it without a device; `to_host()` stages its
//!   weights in host memory, and `to_device(device)` loads them onto a device.
//! - The submodule `decoder` holds the batches a decoder's calls take, and `decoder.cache` the
//!   caches they attend to; `encoder` the images and clips `Vision` and `Audio` take; `diffusion`
//!   the component views of a `Diffusion` pipeline; `checkpoint` the functions that read a
//!   directory's documents and tensors.
//! - `Checkpoint` is a dataclass of the Python package; a root reads its `configs` and `tensors`.
//! - A failure raises `ValueError` for invalid input or data, `NotImplementedError` for what
//!   the models crate does not serve, `RuntimeError` for a device failure and `OSError` for a
//!   file that cannot be read.

use furiosa_opt_std::runtime::DeviceError;
use pyo3::exceptions::{PyNotImplementedError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::{StubGenConfig, StubInfo};
use std::io::{self, ErrorKind};

mod checkpoint;
mod models;
mod tensor;

/// Registers the Python API.
#[pymodule(name = "_native")]
fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = pyo3_log::try_init();
    // Model
    module.add_class::<models::Decoder>()?;
    module.add_class::<models::CausalLM>()?;
    module.add_class::<models::Classifier>()?;
    module.add_class::<models::Adapter>()?;
    module.add_class::<models::Diffusion>()?;
    module.add_class::<models::Vision>()?;
    module.add_class::<models::Audio>()?;
    module.add_class::<models::Quantization>()?;
    // Memory
    module.add_class::<tensor::Placement>()?;
    module.add_class::<tensor::Device>()?;
    module.add_class::<tensor::Submitted>()?;
    module.add_class::<tensor::Tensor>()?;
    // Submodules
    let native = module.name()?;
    let native = native.to_str()?;
    let package = native
        .rsplit_once('.')
        .map_or(native, |(package, _)| package);
    add_submodule(module, package, "host", tensor::memory::host::register)?;
    add_submodule(module, package, "device", tensor::memory::device::register)?;
    add_submodule(module, package, "checkpoint", checkpoint::register)?;
    let decoder = add_submodule(module, package, "decoder", models::decoder::register)?;
    let parent = format!("{package}.decoder");
    add_submodule(&decoder, &parent, "cache", models::decoder::cache::register)?;
    add_submodule(module, package, "encoder", models::encoder::register)?;
    add_submodule(module, package, "diffusion", models::diffusion::register)?;
    Ok(())
}

/// The stub information each binding registers as an `inventory` item, which only this crate, whose
/// items they are, can gather; `src/bin/stub.rs` writes the package's `.pyi` files from it.
pub fn stub_info() -> pyo3_stub_gen::Result<StubInfo> {
    StubInfo::from_project_root(
        "furiosa_opt_models".into(),
        env!("CARGO_MANIFEST_DIR").into(),
        false,
        StubGenConfig::default(),
    )
}

/// Adds the submodule `name`, whose classes `classes` adds, to `module`; Python imports it as
/// `parent.name`.
fn add_submodule<'py>(
    module: &Bound<'py, PyModule>,
    parent: &str,
    name: &str,
    classes: impl FnOnce(&Bound<'py, PyModule>) -> PyResult<()>,
) -> PyResult<Bound<'py, PyModule>> {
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
        .set_item(qualified, &child)?;
    Ok(child)
}

/// An error of the models crate, raised in Python by its cause as this module lists them, and a
/// memory request the runtime refuses as `ValueError`; a Python error stays itself.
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
            match error.downcast::<furiosa_opt_models::Error>() {
                Ok(error) => match *error {
                    furiosa_opt_models::Error::Missing(_)
                    | furiosa_opt_models::Error::Unexpected(_)
                    | furiosa_opt_models::Error::InvalidData { .. }
                    | furiosa_opt_models::Error::InvalidInput(_) => {
                        return PyValueError::new_err(message);
                    }
                    furiosa_opt_models::Error::Unsupported { .. } => {
                        return PyNotImplementedError::new_err(message);
                    }
                    furiosa_opt_models::Error::OutOfMemory(_)
                    | furiosa_opt_models::Error::Internal(_) => {
                        return PyRuntimeError::new_err(message);
                    }
                    // Raised by its kind, as a bare `io::Error` is.
                    furiosa_opt_models::Error::Io(error) => error.into(),
                    // Raised by its source, as a bare runtime error is.
                    furiosa_opt_models::Error::Device { source, .. } => source.into(),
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
    use std::collections::BTreeSet;

    /// Each refusal reaches Python as the exception its cause names, with its message: invalid
    /// input or data a `ValueError`, what no model serves a `NotImplementedError`, a
    /// device failure a `RuntimeError`, a file error its `OSError`; a Python error stays itself.
    #[test]
    fn raises_each_refusal_as_its_cause() {
        use furiosa_opt_std::Error as Runtime;
        use pyo3::exceptions::{PyFileNotFoundError, PyTypeError};
        Python::initialize();
        Python::attach(|py| {
            let invalid = || furiosa_opt_models::Error::InvalidData {
                name: "a".into(),
                reason: "b".into(),
            };
            let other = |source: Runtime| io::Error::new(ErrorKind::Other, source);
            let cases: [(Error, fn(Python<'_>, &PyErr) -> bool, &str); 22] = [
                (
                    furiosa_opt_models::Error::missing(["a".to_owned()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "missing from the checkpoint: a",
                ),
                (
                    furiosa_opt_models::Error::Unexpected(vec!["a".into()]).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    &furiosa_opt_models::Error::Unexpected(vec!["a".into()]).to_string(),
                ),
                (
                    invalid().into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "a: b",
                ),
                (
                    furiosa_opt_models::Error::InvalidInput("c".into()).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    furiosa_opt_models::Error::OutOfMemory("c".into()).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    "c",
                ),
                (
                    furiosa_opt_models::Error::Internal("c".into()).into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    "c",
                ),
                (
                    furiosa_opt_models::Error::Unsupported {
                        name: "a".into(),
                        reason: "b".into(),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyNotImplementedError>(py),
                    "a: unsupported, b",
                ),
                (
                    furiosa_opt_models::Error::Device {
                        path: "a".into(),
                        source: Runtime::Poisoned,
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyRuntimeError>(py),
                    &format!("a: {}", Runtime::Poisoned),
                ),
                (
                    furiosa_opt_models::Error::Device {
                        path: "cache".into(),
                        source: Runtime::Invalid("d"),
                    }
                    .into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "cache: invalid request: d",
                ),
                (
                    furiosa_opt_models::Error::Device {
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
                    furiosa_opt_models::Error::Io(io::Error::new(ErrorKind::InvalidInput, "c"))
                        .into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "c",
                ),
                (
                    furiosa_opt_models::Error::Io(other(Runtime::Invalid("d"))).into(),
                    |py, error| error.is_instance_of::<PyValueError>(py),
                    "invalid request: d",
                ),
                (
                    furiosa_opt_models::Error::Io(io::Error::new(ErrorKind::NotFound, "e")).into(),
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

    /// Every class, function and constant the Python module exports has matching stub information,
    /// without opening a device.
    #[test]
    fn describes_registered_classes() -> pyo3_stub_gen::Result<()> {
        let info = stub_info()?;
        Python::initialize();
        Python::attach(|py| -> pyo3_stub_gen::Result<()> {
            let registered = PyModule::new(py, "furiosa_opt_models")?;
            register(&registered)?;
            for (name, module) in &info.modules {
                let described = module
                    .class
                    .values()
                    .map(|class| class.name)
                    .chain(module.enum_.values().map(|enumeration| enumeration.name))
                    .chain(module.function.keys().copied())
                    .chain(module.variables.keys().copied())
                    .map(str::to_string)
                    .chain(module.submodules.iter().cloned())
                    .chain(
                        (module.module_re_exports.iter())
                            .flat_map(|exports| exports.items.iter().cloned()),
                    )
                    .collect::<BTreeSet<_>>();
                let registered = match name.strip_prefix("furiosa_opt_models.") {
                    Some(name) => (name.split('.'))
                        .try_fold(registered.clone().into_any(), |module, name| {
                            module.getattr(name)
                        })?,
                    None => registered.clone().into_any(),
                };
                assert_eq!(
                    described,
                    registered
                        .getattr("__all__")?
                        .extract::<Vec<String>>()?
                        .into_iter()
                        .collect::<BTreeSet<_>>(),
                    "registered exports in {name}"
                );
            }
            Ok(())
        })
    }
}
