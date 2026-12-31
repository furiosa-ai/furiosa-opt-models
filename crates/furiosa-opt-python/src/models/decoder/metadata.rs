//! The metadata of a decoder's call (`Metadata`): what its sequences' rows are, packed on the host
//! and placed on a device before the call runs.

use super::{Cache, Input, Sequence};
use crate::Error;
use crate::models::{InMemory, place, shared};
use crate::tensor::{Context, Device, Tensor};
use furiosa_opt_models::{self as models, decoder};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::convert::Infallible;
use std::sync::RwLock;

/// The metadata of one call in the memory its type names, which `metadata` of a root packs and
/// `forward` reads: each row's position and cache entry, its attention work and the rows the call
/// returns.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models.decoder")]
pub(crate) struct Metadata(
    InMemory<Infallible, decoder::Metadata<models::host::Dram>, decoder::Metadata>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Metadata {
    /// Copy to the memory of `device` in one transfer, returning once it is submitted; a call that
    /// reads the metadata waits for it on the device.
    ///
    /// Raises:
    ///     TypeError: This metadata is already in `device.Dram`.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Metadata[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
    pub(super) fn to_device(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Device", imports = ("furiosa_opt_models",)))]
        device: &Device,
    ) -> Result<Self, Error> {
        Ok(Self(InMemory::Device(place(
            py,
            self.0.staged("metadata")?,
            device,
        )?)))
    }
}

impl Metadata {
    /// The call of `sequences` on `caches`, as `model` packs it without the GIL.
    pub(super) fn pack<const K: decoder::Kind>(
        py: Python<'_>,
        model: &RwLock<decoder::Model<K>>,
        sequences: &[PyRef<'_, Sequence>],
        caches: &[PyRef<'_, Cache>],
    ) -> Result<Self, Error> {
        let sequences = (sequences.iter())
            .map(|sequence| sequence.read())
            .collect::<Result<Vec<_>, _>>()?;
        Self::pack_sequences(py, model, &sequences, caches)
    }

    /// Pack Rust sequences through the same model boundary as the mirrored Python interface.
    pub(super) fn pack_sequences<const K: decoder::Kind>(
        py: Python<'_>,
        model: &RwLock<decoder::Model<K>>,
        sequences: &[decoder::Sequence],
        caches: &[PyRef<'_, Cache>],
    ) -> Result<Self, Error> {
        let caches: Vec<&decoder::Cache> = caches.iter().map(|cache| &cache.0).collect();
        let packed = py.detach(|| shared(model).metadata(sequences, &caches))?;
        Ok(Self(InMemory::Host(packed)))
    }

    /// Runs the call on `input` and `caches` with `model`, which lies on `device`.
    pub(super) fn run<const K: decoder::Kind>(
        &self,
        py: Python<'_>,
        model: &RwLock<decoder::Model<K>>,
        device: &Device,
        input: &Input,
        caches: &mut [PyRefMut<'_, Cache>],
    ) -> Result<Tensor, Error> {
        let metadata = self.0.placed("metadata")?;
        let mut caches: Vec<_> = caches.iter_mut().map(|cache| &mut cache.0).collect();
        let rows = device.run(py, |Context { device, runtime }| {
            // The runtime drives the launch the call submits.
            let _entered = runtime.enter();
            shared(model).forward(device, &input.0, metadata, &mut caches)
        })?;
        Ok(Tensor::from_device(rows))
    }
}
