//! Decoder roots (`Decoder`, `CausalLM`): models that run batches on caches.

use super::{Adapter, CausalModel, Checkpoint, DecoderModel, ModelMemory};
use crate::Error;
use crate::decoder::{self, Batch, Cache, Spec};
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models as models;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyRange, PyRangeMethods, PyTuple};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};
use std::ops::Range;

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "engine"
)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Quantization {
    /// One scale per projection, shared by the projections of one input that vLLM fuses.
    Fp8PerTensor,
    /// One scale per output channel.
    Fp8PerChannel,
}

impl From<Quantization> for models::Quantization {
    fn from(quantization: Quantization) -> Self {
        match quantization {
            Quantization::Fp8PerTensor => Self::Fp8PerTensor,
            Quantization::Fp8PerChannel => Self::Fp8PerChannel,
        }
    }
}

/// Base model root in the memory its type names, whose calls return hidden values.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Decoder(ModelMemory<DecoderModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Decoder {
    /// Select and validate a base model from `checkpoint`'s config and options, reading no weights
    /// and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve hidden states, or the registry
    ///         refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[new]
    #[gen_stub(override_return_type(type_repr = "Decoder[host.Storage]"))]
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
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<Quantization>,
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
        let model = models::Decoder::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities and compiled limits of this decoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(model.spec().clone()))
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
    /// an adapter this decoder's calls run with.
    ///
    /// Raises:
    ///     ValueError: The configuration is malformed.
    ///     NotImplementedError: This decoder runs no adapters, or the configuration asks for an
    ///         update no term holds, such as DoRA, a bias or a rank past
    ///         `spec.adapters.rank`.
    #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
    fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
        let adapter = with_model!(self.0, py, model => model.adapter(&checkpoint.0));
        Ok(Adapter::stored(adapter?))
    }

    /// Stage this decoder's weights from its checkpoint, or download them from `device`, which
    /// holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in `host.Dram`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "Decoder[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.to_host(py, device).map(Self)
    }

    /// Load this decoder's weights from its checkpoint or host memory into the memory of `device`.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new decoder in the same memory from the tensors of `updates`, by their checkpoint
    /// names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    #[gen_stub(override_return_type(type_repr = "Decoder[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, args, kwargs).map(Self)
    }

    /// Overwrite this decoder's weights in place with the tensors of `updates`, by their checkpoint
    /// names.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    fn overwrite(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, args, kwargs)
    }

    /// Run `batch` on `caches`, one for each of `spec.cache` in order, returning the kept
    /// rows' hidden values, `[rows, hidden]` BF16 in sequence order and then position order, once
    /// the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `device.Dram`.
    ///     ValueError: The batch breaks a rule of the call or exceeds the model's limits, or the
    ///         model, a cache or a tensor lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRef<'_, Cache>>,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        decoder::forward_with(py, self.0.placed()?, device, &caches, batch)
    }

    /// Alias for `forward(device, caches, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRef<'_, Cache>>,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, caches, batch)
    }
}

/// Causal language model root in the memory its type names, whose calls return greedy token IDs.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct CausalLM(ModelMemory<CausalModel>);

#[gen_stub_pymethods]
#[pymethods]
impl CausalLM {
    /// Select and validate a causal language model from `checkpoint`'s config and options, reading
    /// no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve a causal language model, or the
    ///         registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[new]
    #[gen_stub(override_return_type(type_repr = "CausalLM[host.Storage]"))]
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
    fn new(
        checkpoint: Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<Quantization>,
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
        let model = models::CausalLM::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored(model)))
    }

    /// Capabilities and compiled limits of this causal language model.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        with_model!(self.0, py, model => Spec(model.spec().clone()))
    }

    /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
    /// an adapter this causal language model's calls run with.
    ///
    /// Raises:
    ///     ValueError: The configuration is malformed.
    ///     NotImplementedError: This causal language model runs no adapters, or the configuration
    ///         asks for an update no term holds, such as DoRA, a bias or a rank past
    ///         `spec.adapters.rank`.
    #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
    fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
        let adapter = with_model!(self.0, py, model => model.adapter(&checkpoint.0));
        Ok(Adapter::stored(adapter?))
    }

    /// Stage this causal language model's weights from its checkpoint, or download them from
    /// `device`, which holds them, into host memory.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in `host.Dram`, or `device` is given
    ///         without one in `device.Dram` or missing with one.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (device=None))]
    #[gen_stub(override_return_type(type_repr = "CausalLM[host.Dram]"))]
    fn to_host(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.to_host(py, device).map(Self)
    }

    /// Load this causal language model's weights from its checkpoint or host memory into the memory
    /// of `device`.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in `device.Dram`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[device.Dram]"))]
    fn to_device(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_device(py, device).map(Self)
    }

    /// Build a new causal language model in the same memory from the tensors of `updates`, by their
    /// checkpoint names, sharing every other leaf zero-copy.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    #[gen_stub(override_return_type(type_repr = "CausalLM[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<Self, Error> {
        self.0.replace(py, args, kwargs).map(Self)
    }

    /// Overwrite this causal language model's weights in place with the tensors of `updates`, by
    /// their checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `host.Storage`, or `device` is given without
    ///         one in `device.Dram` or missing with one.
    ///     ValueError: An update is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (*args, **kwargs))]
    fn overwrite(
        &self,
        py: Python<'_>,
        args: &Bound<'_, PyTuple>,
        kwargs: Option<&Bound<'_, PyDict>>,
    ) -> Result<(), Error> {
        self.0.overwrite(py, args, kwargs)
    }

    /// Run `batch` on `caches`, one for each of `spec.cache` in order, returning the kept
    /// rows' greedy token IDs, one-dimensional I32 in sequence order and then position order, once
    /// the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This causal language model is not in `device.Dram`.
    ///     ValueError: The batch breaks a rule of the call or exceeds the model's limits, or the
    ///         model, a cache or a tensor lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn forward(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRef<'_, Cache>>,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        decoder::forward_with(py, self.0.placed()?, device, &caches, batch)
    }

    /// Alias for `forward(device, caches, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
    fn __call__(
        &self,
        py: Python<'_>,
        device: &Device,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
        caches: Vec<PyRef<'_, Cache>>,
        batch: &Batch,
    ) -> Result<Tensor, Error> {
        self.forward(py, device, caches, batch)
    }
}

pub(super) fn decoder_options(
    chips: Option<usize>,
    kv_cache: Option<Element>,
    architecture: Option<String>,
    layers: Option<&Bound<'_, PyRange>>,
    batch_invariant: bool,
    quantization: Option<Quantization>,
    adapters: bool,
) -> Result<models::decoder::Options, Error> {
    let mut opts = models::decoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips);
    }
    if let Some(dtype) = kv_cache {
        opts = opts.kv_cache(dtype.0);
    }
    if let Some(name) = architecture {
        opts = opts.architecture(name);
    }
    if let Some(range) = layers {
        opts = opts.layers(layer_range(range)?);
    }
    if batch_invariant {
        opts = opts.batch_invariant();
    }
    if let Some(quantization) = quantization {
        opts = opts.quantization(quantization.into());
    }
    if adapters {
        opts = opts.adapters();
    }
    Ok(opts)
}

fn layer_range(layers: &Bound<'_, PyRange>) -> PyResult<Range<usize>> {
    let layer = |bound: isize| usize::try_from(bound).ok();
    match (
        layers.step()?,
        layer(layers.start()?),
        layer(layers.stop()?),
    ) {
        (1, Some(start), Some(stop)) => Ok(start..stop),
        _ => Err(PyValueError::new_err(
            "layers are a range of consecutive layers",
        )),
    }
}
