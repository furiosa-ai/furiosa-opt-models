//! Sequence classifier root (`Classifier`): a decoder that scores batches on a cache.

use super::decoder::decoder_options;
use super::{Adapter, Checkpoint, ClassifierModel, ModelMemory};
use crate::Error;
use crate::decoder::{self, Batch, Cache, Spec};
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Sequence classifier root in the memory its type names, whose calls return scores.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Classifier(ModelMemory<ClassifierModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Classifier {
    /// Select and validate a sequence classifier from `checkpoint`'s config and options, reading no
    /// weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve a sequence classifier, or the
    ///         registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Classifier[host.Storage]"))]
    #[pyo3(signature = (
        checkpoint,
        *,
        chips=None,
        kv_cache=None,
        architecture=None,
        layers=None,
        batch_invariant=false,
        quantization=None,
        adapters=false,
    ))]
    fn from_checkpoint(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let options = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let model =
            models::Classifier::<models::host::Storage>::from_checkpoint(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities and compiled limits of this sequence classifier.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(model.spec().clone()))
    }

    /// Labels each kept row is scored on.
    #[getter]
    fn num_labels(&self, py: Python<'_>) -> usize {
        with_model!(self.0, py, model => model.num_labels())
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
    /// an adapter this sequence classifier's calls run with.
    ///
    /// Raises:
    ///     ValueError: The configuration is malformed.
    ///     NotImplementedError: This sequence classifier runs no adapters, or the configuration
    ///         asks for an update no term holds, such as DoRA, a bias or a rank past
    ///         `decoder.RANK`.
    #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
    fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
        let adapter = with_model!(self.0, py, model => model.adapter(&checkpoint.0));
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
    #[pyo3(signature = (device=None, updates=None))]
    #[gen_stub(override_return_type(type_repr = "Classifier[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, device, updates).map(Self)
    }

    /// Overwrite this sequence classifier's weights in place with the tensors of `updates`, by
    /// their checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None, updates=None))]
    fn overwrite(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "Updates | None"))] updates: Option<&Bound<'_, PyAny>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, device, updates)
    }

    /// Run `batch` on `cache`, returning `[rows, columns]` FP32 scores of the kept rows with the
    /// label columns first once the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is not in `device.Dram`.
    ///     ValueError: The batch breaks a rule of the call, exceeds `decoder.SLOTS` distinct
    ///         adapters, or the model, cache or a tensor lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        cache: &Cache,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        decoder::forward_with(py, self.0.placed()?, device, cache, batch)
    }

    /// Alias for `forward(device, cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        cache: &Cache,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, cache, batch)
    }
}
