//! The LoRA `Adapter` a decoder root opens and its calls bind to their sequences.

use crate::Error;
use crate::models::Tier;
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
    Tier<
        models::Adapter<models::host::Storage>,
        models::Adapter<models::host::Dram>,
        models::Adapter,
    >,
);

const KIND: &str = "adapter";

impl Adapter {
    pub(super) fn stored(adapter: models::Adapter<models::host::Storage>) -> Self {
        Self(Tier::Storage(adapter))
    }

    pub(crate) fn as_device(&self) -> PyResult<&models::Adapter> {
        self.0.placed(KIND)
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
        self.0
            .to_host(
                py,
                device,
                KIND,
                |adapter| adapter.to_host(),
                |adapter, device| adapter.to_host(device),
            )
            .map(Self)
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
        self.0
            .to_device(
                py,
                device,
                KIND,
                |adapter, device| adapter.to_device(device),
                |adapter, device| adapter.to_device(device),
            )
            .map(Self)
    }
}
