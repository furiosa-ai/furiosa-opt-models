//! Checkpoints: the named tensors and the config a model root opens from.

use crate::Error;
use crate::tensor::Tensor;
use furiosa_opt_models as models;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;
use std::fmt::Display;
use std::path::PathBuf;
use std::str::FromStr;

/// The tensors of a checkpoint directory, mapped or read into host memory, and the config of its
/// model.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(crate) struct Checkpoint(pub(crate) models::Checkpoint);

#[gen_stub_pymethods]
#[pymethods]
impl Checkpoint {
    /// Map the checkpoint's indexed weights and configuration at `path`, including pipeline
    /// components, with `config` as the model's config when it is given.
    ///
    /// Raises:
    ///     ValueError: The config or a file is malformed, or two files hold one tensor.
    ///     OSError: A file cannot be read.
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        #[gen_stub(override_type(type_repr = "dict[str, typing.Any] | None", imports = ("typing",)))]
        config: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        let Some(config) = config else {
            let mapped = py.detach(|| models::Checkpoint::from_dir(&path))?;
            // A directory without a config opens with a null one, and here that is a missing file.
            if mapped.config.is_null() {
                std::fs::metadata(path.join("config.json"))?;
            }
            return Ok(Self(mapped));
        };
        let json: String = py
            .import("json")?
            .call_method1("dumps", (config,))?
            .extract()?;
        let config = parse_config(&json)?;
        let mut mapped = py.detach(|| models::Checkpoint::from_dir(path))?;
        mapped.config = config;
        Ok(Self(mapped))
    }

    /// Build an in-memory checkpoint from named `Tensor[Storage]` entries, with no config.
    ///
    /// Raises:
    ///     TypeError: A key is not `str` or a value is not `Tensor[Storage]`.
    #[staticmethod]
    fn from_tensors(
        #[gen_stub(override_type(type_repr = "dict[str, Tensor[Storage]]"))] tensors: &Bound<
            '_,
            PyDict,
        >,
    ) -> Result<Self, Error> {
        let map = tensors
            .iter()
            .map(|(name, tensor)| {
                let name = name.extract::<String>()?;
                let tensor = tensor.cast::<Tensor>()?.get().as_storage()?.clone();
                Ok((name, tensor))
            })
            .collect::<PyResult<BTreeMap<_, _>>>()?;
        Ok(Self(models::Checkpoint {
            tensors: map,
            ..Default::default()
        }))
    }

    /// This checkpoint with every tensor copied into host memory, where neither the page cache's
    /// eviction nor a later change to its files reaches them.
    fn read(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| {
            let mut read = self.0.clone();
            for tensor in read.tensors.values_mut() {
                *tensor = tensor.detach();
            }
            read
        }))
    }

    /// Tensor names in the checkpoint, in order.
    fn keys(&self) -> Vec<String> {
        self.0.tensors.keys().cloned().collect()
    }

    /// Stored tensor named `name`.
    ///
    /// Raises:
    ///     KeyError: `name` is not present in the checkpoint.
    #[gen_stub(override_return_type(type_repr = "Tensor[Storage]"))]
    fn __getitem__(&self, name: &str) -> PyResult<Tensor> {
        let stored = self.0.tensors.get(name).cloned();
        stored
            .map(Tensor::from_storage)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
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
mod tests {
    use super::*;

    /// `Checkpoint.from_tensors` builds an in-memory checkpoint from `dict[str, Tensor[Storage]]`
    /// (including `Tensor.from_bytes`) and refuses invalid inputs with `TypeError` or
    /// `ValueError`.
    #[test]
    fn builds_checkpoint_from_storage_tensors() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope
                .set_item("Checkpoint", py.get_type::<Checkpoint>())
                .unwrap();
            scope.set_item("Tensor", py.get_type::<Tensor>()).unwrap();
            let code = c"
import json
import pathlib
import struct
import tempfile

empty = Checkpoint.from_tensors({})
assert empty.keys() == []
raw = struct.pack('<2f', 3.5, -1.25)
created = Tensor.from_bytes('float32', [2], raw)
assert created.shape == [2] and created.dtype == 'float32'
assert created.to_host().numpy().tobytes() == raw
from_mem = Checkpoint.from_tensors({'w': created})
assert from_mem.keys() == ['w']
assert from_mem['w'].to_host().numpy().tobytes() == raw
for bad_args in (('float32', [3], raw), ('nope', [2], raw)):
    try:
        Tensor.from_bytes(*bad_args)
    except ValueError:
        pass
    else:
        raise AssertionError(f'{bad_args!r} must raise ValueError')
try:
    Tensor.from_bytes('float32', [2], 123)
except TypeError:
    pass
else:
    raise AssertionError('non-buffer data must raise TypeError')
with tempfile.TemporaryDirectory() as tmp:
    header = json.dumps({'w': {'dtype': 'F32', 'shape': [2], 'data_offsets': [0, 8]}}).encode()
    (pathlib.Path(tmp) / 'model.safetensors').write_bytes(
        struct.pack('<Q', len(header)) + header + struct.pack('<2f', 1.0, 2.0)
    )
    try:
        Checkpoint(tmp)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError('a directory without a config must raise FileNotFoundError')
    # A bare infinity is a number, and one inside a string stays, past an escaped quote too.
    Checkpoint(tmp, {'a': 'x\" Infinity', 'b': float('inf'), 'c': [-float('inf')]})
    (pathlib.Path(tmp) / 'config.json').write_text('{}')
    source = Checkpoint(tmp)
    assert source.read()['w'].to_host().numpy().tobytes() == struct.pack('<2f', 1.0, 2.0)
    rebuilt = Checkpoint.from_tensors({'a': source['w']})
    assert rebuilt.keys() == ['a']
    assert rebuilt['a'].shape == [2] and rebuilt['a'].dtype == 'float32'
    for bad in ({'a': 1}, {'a': Tensor([1.0, 2.0])}, {1: source['w']}):
        try:
            Checkpoint.from_tensors(bad)
        except TypeError:
            pass
        else:
            raise AssertionError(f'{bad!r} must raise TypeError')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
