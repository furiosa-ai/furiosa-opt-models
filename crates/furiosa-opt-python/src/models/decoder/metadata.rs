//! The metadata of a decoder's call (`Metadata`): what its sequences' rows are, packed on the host
//! and placed on a device before the call runs.

use super::{Cache, Input, Sequence};
use crate::Error;
use crate::models::{InMemory, shared};
use crate::tensor::{Context, Device, Tensor};
use furiosa_opt_models::decoder;
use pyo3::prelude::*;
use std::sync::RwLock;

metadata! {
    /// The metadata of one call in the memory its type names, which `metadata` of a root packs and
    /// `forward` reads: each row's position and cache entry, its attention work and the rows the
    /// call returns.
    decoder in "furiosa_opt_models.decoder"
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
        let caches: Vec<&decoder::Cache> = caches.iter().map(|cache| &cache.0).collect();
        let packed = py.detach(|| shared(model).metadata(&sequences, &caches))?;
        Ok(Self(InMemory::Host(packed)))
    }

    /// Runs the call on `input` and `caches` with `model`, which lies on `device`.
    pub(super) fn run<const K: decoder::Kind>(
        &self,
        py: Python<'_>,
        model: &RwLock<decoder::Model<K>>,
        device: &Device,
        input: &Input,
        mut caches: Vec<PyRefMut<'_, Cache>>,
    ) -> Result<Tensor, Error> {
        let metadata = self.0.placed("metadata")?;
        let mut caches: Vec<_> = caches.iter_mut().map(|cache| &mut cache.0).collect();
        let rows = device.run(py, |Context { device, runtime }| {
            // The runtime drives the launch the call submits.
            let _entered = runtime.enter();
            shared(model).forward(device, &input.0, &shared(metadata), &mut caches)
        })?;
        Ok(Tensor::from_device(rows))
    }
}
