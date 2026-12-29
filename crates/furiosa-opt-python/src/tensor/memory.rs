//! The memories tensors and model roots lie in, which Python names as their type parameter:
//! `Tensor[host.Dram]`.

/// Memories the host reads.
pub(crate) mod host {
    use pyo3::prelude::*;
    use pyo3_stub_gen::derive::gen_stub_pyclass;

    /// A checkpoint's own bytes: a mapped file, or bytes given in its place.
    #[gen_stub_pyclass]
    #[pyclass(frozen, module = "furiosa_opt_models.host")]
    pub(crate) struct Storage;

    /// Host memory a transfer to a device reads.
    #[gen_stub_pyclass]
    #[pyclass(frozen, module = "furiosa_opt_models.host")]
    pub(crate) struct Dram;

    pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<Storage>()?;
        module.add_class::<Dram>()?;
        Ok(())
    }
}

/// Memories a device reads.
pub(crate) mod device {
    use pyo3::prelude::*;
    use pyo3_stub_gen::derive::gen_stub_pyclass;

    /// The device's own memory, its HBM.
    #[gen_stub_pyclass]
    #[pyclass(frozen, module = "furiosa_opt_models.device")]
    pub(crate) struct Dram;

    pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
        module.add_class::<Dram>()?;
        Ok(())
    }
}
