//! Checkpoints: the documents and named tensors of the package's `Checkpoint` dataclass, which a
//! model root reads, and the submodule `checkpoint`, whose functions read each from a directory.

use crate::Error;
use crate::tensor::Tensor;
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::gen_stub_pyfunction;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(configs, module)?)?;
    module.add_function(wrap_pyfunction!(tensors, module)?)?;
    Ok(())
}

/// A Python `Checkpoint`: its `configs`, and its `tensors` in `host.Storage`.
pub(crate) struct Checkpoint(pub(crate) models::Checkpoint);

impl<'a, 'py> FromPyObject<'a, 'py> for Checkpoint {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let json = object.py().import("json")?;
        let configs = object
            .getattr("configs")?
            .cast::<PyDict>()?
            .iter()
            .map(|(name, document)| {
                let name: String = name.extract()?;
                let text: String = json.call_method1("dumps", (document,))?.extract()?;
                let document = parse_config(&name, &text)?;
                Ok((name, document))
            })
            .collect::<PyResult<_>>()?;
        let tensors = named_tensors(&object.getattr("tensors")?, |tensor| {
            tensor.as_storage().cloned()
        })?;
        Ok(Self(models::Checkpoint { configs, tensors }))
    }
}

impl PyStubType for Checkpoint {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Checkpoint")
    }
}

/// The JSON documents of a model's or a pipeline's `directory` by their paths in it, such as
/// `config.json`, `tokenizer.json` or `transformer/config.json`; opens no weight file.
///
/// Raises:
///     ValueError: A document is malformed.
///     OSError: The directory or a file cannot be read.
#[gen_stub_pyfunction(module = "furiosa_opt_models.checkpoint")]
#[pyfunction]
#[gen_stub(override_return_type(type_repr = "dict[str, typing.Any]", imports = ("typing",)))]
fn configs(py: Python<'_>, directory: PathBuf) -> Result<Bound<'_, PyDict>, Error> {
    let json = py.import("json")?;
    let configs = PyDict::new(py);
    for (name, document) in py.detach(|| models::checkpoint::configs(directory))? {
        configs.set_item(name, json.call_method1("loads", (document.to_string(),))?)?;
    }
    Ok(configs)
}

/// The tensors of a model's or a pipeline's `directory` by name, their bytes mapped; reads no
/// config. A pipeline's names start with their folders' dotted path.
///
/// Raises:
///     ValueError: A file is malformed, or two files hold one tensor.
///     OSError: The directory or a file cannot be read.
#[gen_stub_pyfunction(module = "furiosa_opt_models.checkpoint")]
#[pyfunction]
#[gen_stub(override_return_type(type_repr = "dict[str, furiosa_opt_models.Tensor[furiosa_opt_models.host.Storage]]", imports = ("furiosa_opt_models",)))]
fn tensors(py: Python<'_>, directory: PathBuf) -> Result<Bound<'_, PyDict>, Error> {
    let tensors = PyDict::new(py);
    for (name, tensor) in py.detach(|| models::checkpoint::tensors(directory))? {
        tensors.set_item(name, Tensor::from_storage(tensor))?;
    }
    Ok(tensors)
}

type Stored = models::Tensor<models::host::Storage>;

/// The tensors of the `dict` `tensors` by name, each as `read` stores it.
pub(crate) fn named_tensors(
    tensors: &Bound<'_, PyAny>,
    read: impl Fn(&Tensor) -> PyResult<Stored>,
) -> PyResult<BTreeMap<String, Stored>> {
    tensors
        .cast::<PyDict>()?
        .iter()
        .map(|(name, tensor)| {
            let tensor = read(tensor.cast::<Tensor>()?.get())?;
            Ok((name.extract::<String>()?, tensor))
        })
        .collect()
}

/// `json`, as Python's `json.dumps` writes it, parsed as the document `name`. Python spells an infinite float
/// as a bare `Infinity`, which JSON lacks; `1e9999` overflows to the same float.
fn parse_config<C: FromStr<Err: Display>>(name: &str, json: &str) -> Result<C, Error> {
    let mut quoted = false;
    let normalized: String = json
        .split_inclusive('"')
        .map(|part| {
            let body = part.trim_end_matches('"');
            let escapes = body.len() - body.trim_end_matches('\\').len();
            let text = match quoted {
                true => part.to_owned(),
                false => part.replace("Infinity", "1e9999"),
            };
            quoted = !quoted || escapes % 2 == 1;
            text
        })
        .collect();
    normalized.parse::<C>().map_err(|error| {
        let (name, reason) = (name.to_owned(), error.to_string());
        models::Error::InvalidData { name, reason }.into()
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use pyo3::exceptions::{PyTypeError, PyValueError};

    /// A scope that holds `Checkpoint(configs, tensors)`, as the package's dataclass, and `Tensor`.
    pub(crate) fn scope(py: Python<'_>) -> Bound<'_, PyDict> {
        let scope = PyDict::new(py);
        scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
        let code = c"
import types

def Checkpoint(configs, tensors=None):
    return types.SimpleNamespace(configs=configs, tensors=tensors or {})
";
        py.run(code, Some(&scope), None).unwrap();
        scope
    }

    /// A checkpoint is documents that JSON spells, infinite floats included, and stored tensors, both
    /// by name; a `NaN` is refused with `ValueError`, and other values or names with `TypeError`.
    #[test]
    fn reads_documents_and_stored_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = scope(py);
            let read = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap())
                    .extract::<Checkpoint>()
                    .map(|Checkpoint(checkpoint)| checkpoint)
            };
            let stored = c"Checkpoint({'config.json': {'a': 1}, 'b/config.json': [2]}, {'w': Tensor.from_bytes('uint8', [2], b'ab')})";
            let checkpoint = read(stored).unwrap();
            assert_eq!(checkpoint.configs["config.json"]["a"], 1);
            assert_eq!(checkpoint.configs["b/config.json"][0], 2);
            assert_eq!(checkpoint.tensors["w"].bytes(), b"ab");
            // An infinity inside a string stays, past an escaped quote too.
            let infinite = c"Checkpoint({'c': {'a': 'x\" Infinity', 'b': [-float('inf')]}})";
            assert_eq!(read(infinite).unwrap().configs["c"]["a"], "x\" Infinity");

            let error = read(c"Checkpoint({'config.json': {'a': float('nan')}})")
                .err()
                .unwrap();
            assert!(error.is_instance_of::<PyValueError>(py), "{error}");
            let reason = error.value(py).to_string();
            assert_eq!(reason, "config.json: expected value at line 1 column 7");
            for refused in [
                c"Checkpoint(None)",
                c"Checkpoint({1: {}})",
                c"Checkpoint({}, [1])",
                c"Checkpoint({}, {'w': 1})",
                c"Checkpoint({}, {'w': Tensor([1])})",
                c"Checkpoint({}, {1: Tensor.from_bytes('uint8', [1], b'a')})",
            ] {
                let error = read(refused).err().unwrap();
                assert!(error.is_instance_of::<PyTypeError>(py), "{refused:?}");
            }
        });
    }

    /// A directory gives its documents without opening a weight file, and its tensors by name
    /// without parsing a document.
    #[test]
    fn maps_a_directory() {
        Python::initialize();
        Python::attach(|py| {
            let scope = scope(py);
            let module = PyModule::new(py, "checkpoint").unwrap();
            register(&module).unwrap();
            scope.set_item("checkpoint", module).unwrap();
            let code = c"
import json
import pathlib
import struct
import tempfile

raw = struct.pack('<2f', 1.0, 2.0)
with tempfile.TemporaryDirectory() as tmp:
    header = json.dumps({'w': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
    (pathlib.Path(tmp) / 'model.safetensors').write_bytes(
        struct.pack('<Q', len(header)) + header + raw
    )
    (pathlib.Path(tmp) / 'config.json').write_text('{')
    tensors = checkpoint.tensors(tmp)
    assert list(tensors) == ['w']
    assert (tensors['w'].shape, tensors['w'].dtype) == ([2], 'float32')
    assert bytes(tensors['w']) == raw
    (pathlib.Path(tmp) / 'config.json').write_text(json.dumps({'a': [1, 0.5]}))
    (pathlib.Path(tmp) / 'model.safetensors').write_bytes(b'short')
    assert checkpoint.configs(tmp) == {'config.json': {'a': [1, 0.5]}}
    try:
        checkpoint.tensors(tmp)
    except ValueError:
        pass
    else:
        raise AssertionError('a malformed file must raise ValueError')
for read in (checkpoint.configs, checkpoint.tensors):
    try:
        read('/nonexistent')
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('a missing directory must raise FileNotFoundError')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
