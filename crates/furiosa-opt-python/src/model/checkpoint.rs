//! Checkpoints: the named tensors and the config a model root opens from.

use crate::Error;
use crate::tensor::Tensor;
use furiosa_opt_models as models;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::BTreeMap;
use std::path::PathBuf;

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
        // Python's `json` spells an infinite float as a bare `Infinity`, as the reader expects.
        let config: Option<String> = match config {
            Some(config) => py
                .import("json")?
                .call_method1("dumps", (config,))?
                .extract()?,
            None => None,
        };
        let config = config.as_deref().map(str::as_bytes);
        let opened = py.detach(|| models::Checkpoint::open_with_json(path, config));
        Ok(Self(opened?))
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
        Ok(Self(models::Checkpoint::from_tensors(map)))
    }

    /// This checkpoint with every tensor copied into host memory, where neither the page cache's
    /// eviction nor a later change to its files reaches them.
    fn read(&self, py: Python<'_>) -> Result<Self, Error> {
        Ok(Self(py.detach(|| self.0.read())?))
    }

    /// Tensor names in the checkpoint, in order.
    fn keys(&self) -> Vec<String> {
        self.0.names().map(str::to_owned).collect()
    }

    /// Stored tensor named `name`.
    ///
    /// Raises:
    ///     KeyError: `name` is not present in the checkpoint.
    #[gen_stub(override_return_type(type_repr = "Tensor[Storage]"))]
    fn __getitem__(&self, name: &str) -> PyResult<Tensor> {
        self.0
            .tensor(name)
            .map(Tensor::from_storage)
            .ok_or_else(|| PyKeyError::new_err(name.to_owned()))
    }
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
    (pathlib.Path(tmp) / 'config.json').write_text('{}')
    source = Checkpoint(tmp)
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
