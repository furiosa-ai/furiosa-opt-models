//! The LoRA `Adapter` a decoder root opens and its calls bind to their sequences.

use crate::Error;
use crate::models::{ModelMemory, shared};
use crate::tensor::Device;
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// A LoRA adapter in the memory its type names: a PEFT checkpoint `adapter` of a decoder root
/// validated, its terms staged on the host, or on a device, where a `Sequence` of that root's calls
/// binds it.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Adapter(
    ModelMemory<
        models::Adapter<models::host::Storage>,
        models::Adapter<models::host::Dram>,
        models::Adapter<models::device::Dram>,
    >,
);

impl Adapter {
    pub(super) fn stored(adapter: models::Adapter<models::host::Storage>) -> Self {
        Self(ModelMemory::stored("adapter", adapter))
    }

    /// The adapter a call binds, refused unless it lies on a device.
    pub(super) fn as_device(&self) -> PyResult<models::Adapter> {
        Ok(shared(self.0.placed()?).clone())
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl Adapter {
    /// Stage this adapter's terms from its checkpoint, or download them from `device`, which holds
    /// them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This adapter is already in `host.Dram`, or `device` is given without an
    ///         adapter in `device.Dram` or missing with one.
    ///     ValueError: A factor is missing, malformed or of another shape, or the checkpoint
    ///         holds a tensor no adapted module reads.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Adapter[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        let staged = self.0.move_to_host(
            py,
            device,
            |adapter| adapter.to_host(),
            |adapter, device| adapter.to_host(device),
        );
        staged.map(Self)
    }

    /// Load this adapter's terms from its checkpoint or host memory into the memory of `device`.
    ///
    /// Raises:
    ///     TypeError: This adapter is already in `device.Dram`.
    ///     ValueError: A factor is missing, malformed or of another shape, or the checkpoint
    ///         holds a tensor no adapted module reads.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Adapter[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let placed = self.0.move_to_device(
            py,
            device,
            |adapter, device| adapter.to_device(device),
            |adapter, device| adapter.to_device(device),
        );
        placed.map(Self)
    }
}
