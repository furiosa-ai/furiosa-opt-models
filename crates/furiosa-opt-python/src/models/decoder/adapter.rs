//! The LoRA `Adapter` a decoder root opens and its calls bind to their sequences.

use crate::Error;
use crate::models::InMemory;
use crate::tensor::Device;
use furiosa_opt_models::{self as models, host};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// A LoRA adapter in the memory its type names: a PEFT checkpoint `adapter` of a decoder root
/// validated, its terms staged on the host, or on a device, where a `Sequence` of that root's calls
/// binds it.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Adapter(
    InMemory<models::Adapter<host::Storage>, models::Adapter<host::Dram>, models::Adapter>,
);

#[gen_stub_pymethods]
#[pymethods]
impl Adapter {
    /// Load this adapter's terms from its checkpoint or host memory into the memory of `device`.
    ///
    /// Raises:
    ///     TypeError: This adapter is already in `device.Dram`.
    ///     ValueError: A factor is missing, malformed or of another shape, or the checkpoint
    ///         holds a tensor no adapted module reads.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Adapter[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        let placed = match &self.0 {
            InMemory::Storage(adapter) => device.with(py, |device| adapter.to_device(device))?,
            InMemory::Host(adapter) => device.with(py, |device| adapter.to_device(device))?,
            InMemory::Device(_) => {
                return Err(PyTypeError::new_err("adapter is already in device.Dram").into());
            }
        };
        Ok(Self(InMemory::Device(placed)))
    }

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
        let staged = match (&self.0, device) {
            (InMemory::Storage(adapter), None) => py.detach(|| adapter.to_host())?,
            (InMemory::Device(adapter), Some(device)) => {
                device.with(py, |device| adapter.to_host(device))?
            }
            (InMemory::Host(_), _) => {
                return Err(PyTypeError::new_err("adapter is already in host.Dram").into());
            }
            (InMemory::Storage(_), Some(_)) | (InMemory::Device(_), None) => {
                return Err(Device::refusal(device, "adapter").into());
            }
        };
        Ok(Self(InMemory::Host(staged)))
    }
}

impl Adapter {
    pub(super) fn stored(adapter: models::Adapter<host::Storage>) -> Self {
        Self(InMemory::Storage(adapter))
    }

    /// The adapter a call binds, refused unless it lies on a device.
    pub(super) fn as_device(&self) -> PyResult<models::Adapter> {
        self.0.placed("adapter").cloned()
    }
}
