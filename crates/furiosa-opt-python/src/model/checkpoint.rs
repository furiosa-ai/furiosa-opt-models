//! Checkpoints: the config and named tensors of the package's `Checkpoint` dataclass, which a model
//! root reads.

use super::named_tensors;
use crate::Error;
use crate::tensor::Tensor;
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

/// A Python `Checkpoint`: its `config`, and its `tensors` in `host.Storage`.
pub(crate) struct Checkpoint(pub(crate) models::Checkpoint);

impl<'a, 'py> FromPyObject<'a, 'py> for Checkpoint {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let json: String = (object.py().import("json")?)
            .call_method1("dumps", (object.getattr("config")?,))?
            .extract()?;
        let config = parse_config(&json)?;
        let tensors = named_tensors(&object.getattr("tensors")?, |tensor| {
            tensor.as_storage().cloned()
        })?;
        Ok(Self(models::Checkpoint { config, tensors }))
    }
}

impl PyStubType for Checkpoint {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Checkpoint")
    }
}

/// The config of the checkpoint directory at `path`, `None` when it has none, and its tensors by
/// name, mapped.
#[pyfunction]
pub(crate) fn _checkpoint_from_dir(
    py: Python<'_>,
    path: PathBuf,
) -> Result<(Py<PyAny>, Py<PyDict>), Error> {
    let mapped = py.detach(|| models::Checkpoint::from_dir(path))?;
    let config = py
        .import("json")?
        .call_method1("loads", (mapped.config.to_string(),))?;
    let tensors = PyDict::new(py);
    for (name, tensor) in mapped.tensors {
        tensors.set_item(name, Tensor::from_storage(tensor))?;
    }
    Ok((config.unbind(), tensors.unbind()))
}

/// `json`, as Python's `json.dumps` writes it, parsed as a config. Python spells an infinite float
/// as a bare `Infinity`, which JSON lacks; `1e9999` overflows to the same float.
fn parse_config<C: FromStr<Err: Display>>(json: &str) -> Result<C, Error> {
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
        let (name, reason) = ("config".into(), error.to_string());
        models::Error::InvalidData { name, reason }.into()
    })
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use pyo3::exceptions::{PyTypeError, PyValueError};

    /// A scope that holds `Checkpoint(config, tensors)`, as the package's dataclass, and `Tensor`.
    pub(in crate::model) fn scope(py: Python<'_>) -> Bound<'_, PyDict> {
        let scope = PyDict::new(py);
        scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
        let code = c"
import types

def Checkpoint(config, tensors=None):
    return types.SimpleNamespace(config=config, tensors=tensors or {})
";
        py.run(code, Some(&scope), None).unwrap();
        scope
    }

    /// A checkpoint is a config that JSON spells, infinite floats included, and stored tensors by
    /// name; a `NaN` is refused with `ValueError`, and other tensors or names with `TypeError`.
    #[test]
    fn reads_a_config_and_stored_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = scope(py);
            let read = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap())
                    .extract::<Checkpoint>()
                    .map(|Checkpoint(checkpoint)| checkpoint)
            };
            let stored = c"Checkpoint({'a': 1}, {'w': Tensor.from_bytes('uint8', [2], b'ab')})";
            let checkpoint = read(stored).unwrap();
            assert_eq!(checkpoint.config["a"], 1);
            assert_eq!(checkpoint.tensors["w"].bytes(), b"ab");
            // An infinity inside a string stays, past an escaped quote too.
            let infinite = c"Checkpoint({'a': 'x\" Infinity', 'b': [-float('inf')]})";
            assert_eq!(read(infinite).unwrap().config["a"], "x\" Infinity");
            assert!(read(c"Checkpoint(None)").unwrap().config.is_null());

            let error = read(c"Checkpoint({'a': float('nan')})").err().unwrap();
            assert!(error.is_instance_of::<PyValueError>(py), "{error}");
            let reason = error.value(py).to_string();
            assert_eq!(reason, "config: expected value at line 1 column 7");
            for refused in [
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

    /// A directory gives its config, `None` without a `config.json`, and its tensors by name.
    #[test]
    fn maps_a_directory() {
        Python::initialize();
        Python::attach(|py| {
            let scope = scope(py);
            scope
                .set_item(
                    "from_dir",
                    wrap_pyfunction!(_checkpoint_from_dir, py).unwrap(),
                )
                .unwrap();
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
    config, tensors = from_dir(tmp)
    assert config is None and list(tensors) == ['w']
    assert (tensors['w'].shape, tensors['w'].dtype) == ([2], 'float32')
    assert bytes(tensors['w'].buffer) == raw
    (pathlib.Path(tmp) / 'config.json').write_text(json.dumps({'a': [1, 0.5]}))
    assert from_dir(tmp)[0] == {'a': [1, 0.5]}
try:
    from_dir('/nonexistent')
except FileNotFoundError:
    pass
else:
    raise AssertionError('a missing directory must raise FileNotFoundError')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
