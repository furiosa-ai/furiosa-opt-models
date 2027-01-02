//! Sequence classifier root (`Classifier`): a decoder that scores the rows it keeps.

use super::{Adapter, Cache, Input, Metadata, Quantization, Sequence, Spec, decoder_options};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::models::{ModelMemory, Updates};
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Sequence classifier root in the memory its type names, whose calls return scores.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Classifier(
    pub(super)  ModelMemory<
        models::Classifier<models::host::Storage>,
        models::Classifier<models::host::Dram>,
        models::Classifier<models::device::Dram>,
    >,
);

#[gen_stub_pymethods]
#[pymethods]
impl Classifier {
    /// Select and validate a sequence classifier from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve a sequence classifier, or the
    ///         registry refuses the architecture or a requested option.
    #[new]
    #[gen_stub(override_return_type(type_repr = "Classifier[host.Storage]"))]
    #[pyo3(signature = (
        checkpoint,
        *,
        chips=None,
        kv_cache=None,
        architecture=None,
        batch_invariant=false,
        quantization=None,
        adapters=false,
    ))]
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        batch_invariant: bool,
        quantization: Option<Quantization>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let options = decoder_options(
            chips,
            kv_cache,
            architecture,
            batch_invariant,
            quantization,
            adapters,
        );
        let model = models::Classifier::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored("sequence classifier", model)))
    }

    /// Capabilities, compiled limits and labels of this sequence classifier.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
    /// an adapter this sequence classifier's calls run with.
    ///
    /// Raises:
    ///     ValueError: The configuration is malformed.
    ///     NotImplementedError: This sequence classifier runs no adapters, or the configuration
    ///         asks for an update no term holds, such as DoRA, a bias or a rank past
    ///         `spec.adapters.rank`.
    #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
    fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
        let adapter = match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
        Ok(Adapter::stored(adapter?))
    }

    /// Stage this sequence classifier's weights from its checkpoint, or download them from
    /// `device`, which holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in `host.Dram`, or `device` is given
    ///         without one in `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Classifier[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.to_host(py, device).map(Self)
    }

    /// Load this sequence classifier's weights from its checkpoint or host memory into the memory
    /// of `device`.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new sequence classifier in the same memory from the tensors of `updates`, by their
    /// checkpoint names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Classifier[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this sequence classifier's weights in place with the tensors of `updates`, by
    /// their checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (updates, *, device=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, &updates, device)
    }

    /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on the host
    /// alone: another call may run on the device meanwhile.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is not in `device.Dram`.
    ///     ValueError: The sequences break a rule of the call or exceed the model's limits.
    ///     NotImplementedError: A sequence asks for what the model does not serve.
    #[gen_stub(override_return_type(type_repr = "decoder.Metadata[host.Dram]"))]
    fn metadata(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Sequence]", imports = ("collections.abc",)))]
        sequences: Vec<PyRef<'_, Sequence>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRef<'_, Cache>>,
    ) -> Result<Metadata, Error> {
        Metadata::pack(py, self.0.placed()?, &sequences, &caches)
    }

    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the `caches` it was packed on, returning `[rows, columns]` FP32 scores of the kept rows
    /// with the label columns first once the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is not in `device.Dram`, or `metadata` is not.
    ///     ValueError: The input or the caches do not fit the metadata, or the model, a cache or a
    ///         tensor lies on another device.
    ///     NotImplementedError: The input is one the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        input: &Input,
        #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))] metadata: &Metadata,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        mut caches: Vec<PyRefMut<'_, Cache>>,
    ) -> Result<Tensor, Error> {
        metadata.run(py, self.0.placed()?, device, input, &mut caches)
    }

    /// Alias for `forward(device, input, metadata, caches)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        input: &Input,
        #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))] metadata: &Metadata,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRefMut<'_, Cache>>,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, input, metadata, caches)
    }
}
