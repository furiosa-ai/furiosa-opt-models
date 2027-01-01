//! The metadata of a decoder's call (`Metadata`): what its sequences' rows are, packed on the host
//! and placed on a device before the call runs.

use super::{Cache, Input, Sequence};
use crate::Error;
use crate::models::{InMemory, Shared};
use crate::tensor::{Device, Submitted, Tensor};
use furiosa_opt_models::{decoder, host};
use pyo3::IntoPyObjectExt;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::convert::Infallible;

/// The metadata of one call in the memory its type names, which `metadata` of a root packs and
/// `forward` reads: each row's position and cache entry, its attention work and the rows the call
/// returns.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.decoder")]
pub(crate) struct Metadata(
    InMemory<Infallible, decoder::Metadata<host::Dram>, Shared<decoder::Metadata>>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Metadata {
    /// Copy to the memory of `device` in one transfer: into new memory, returned once the copy is
    /// submitted, or into `out`, returning a `Submitted` handle. A call that reads the metadata waits
    /// for it on the device.
    ///
    /// Raises:
    ///     TypeError: This metadata is already in `device.Dram`, or `out` is not.
    ///     ValueError: `out` lies on another device or has no room for this metadata.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device, out=None))]
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | furiosa_opt_models.Submitted", imports = ("furiosa_opt_models",)))]
    fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
        out: Option<&Metadata>,
    ) -> PyResult<Py<PyAny>> {
        let packed = self.0.staged("metadata")?;
        let Some(out) = out else {
            let placed = Self::empty(py, device, self)?;
            // A copy that already failed raises here; a later failure raises where a result is read.
            self.to_device(py, device, Some(&placed))?;
            return placed.into_py_any(py);
        };
        let placed = out.0.placed("out")?;
        let copy = device.block_on(py, async |device| {
            let mut placed = placed.write();
            Ok::<_, Error>(packed.to_device(device).output(&mut *placed).submit())
        })?;
        Submitted::new(py, copy)?.into_py_any(py)
    }

    /// Uninitialized memory of `device` that holds what `packed` does, which `to_device` of packed
    /// metadata fills as its `out`; a call refuses it before.
    ///
    /// Raises:
    ///     TypeError: `packed` is not in `host.Dram`.
    ///     RuntimeError: The device fails.
    #[staticmethod]
    fn empty(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
        #[gen_stub(override_type(type_repr = "Metadata[furiosa_opt_models.host.Dram]", imports = ("furiosa_opt_models",)))]
        packed: &Metadata,
    ) -> Result<Self, Error> {
        let packed = packed.0.staged("packed")?;
        let placed = device.with(py, |device| decoder::Metadata::empty(device, packed))?;
        Ok(Self(InMemory::Device(Shared::new(placed))))
    }
}

impl Metadata {
    /// The call of `sequences` on `caches`, as `model` packs it without the GIL.
    pub(super) fn pack<const K: decoder::Kind>(
        py: Python<'_>,
        model: &Shared<decoder::Model<K>>,
        sequences: &[PyRef<'_, Sequence>],
        caches: &[PyRef<'_, Cache>],
    ) -> Result<Self, Error> {
        let sequences = (sequences.iter())
            .map(|sequence| sequence.read())
            .collect::<Result<Vec<_>, _>>()?;
        let caches: Vec<&decoder::Cache> = caches.iter().map(|cache| &cache.0).collect();
        let packed = py.detach(|| model.read().metadata(&sequences, &caches))?;
        Ok(Self(InMemory::Host(packed)))
    }

    /// Runs the call on `input` and `caches` with `model`, which lies on `device`.
    pub(super) fn run<const K: decoder::Kind>(
        &self,
        py: Python<'_>,
        model: &Shared<decoder::Model<K>>,
        device: &Device,
        input: &Input,
        mut caches: Vec<PyRefMut<'_, Cache>>,
    ) -> Result<Tensor, Error> {
        let metadata = self.0.placed("metadata")?;
        let mut caches: Vec<_> = caches.iter_mut().map(|cache| &mut cache.0).collect();
        // Each step takes the model and the metadata again, since they are taken after the device.
        let rows = device.detach(py, || {
            device.hold(|device| {
                model
                    .read()
                    .prepare(device, &input.0, &metadata.read(), &mut caches)
            })?;
            device.settle(model.read().settle())?;
            device.hold(|device| {
                model
                    .read()
                    .forward(device, &input.0, &metadata.read(), &mut caches)
            })
        })??;
        Ok(Tensor::from_device(rows))
    }
}
