//! Decoder roots (`Decoder`, `CausalLM` and, in `classifier`, `Classifier`), and the batches and
//! caches their calls take, as a framework builds them.
//!
//! - A `Batch` pairs a flat `Input` and `Position` across all appended tokens of a step with one
//!   `Sequence` per sequence, which names its `past` cached tokens and a `Table` for each cache.
//! - A root's `spec` is a `Spec`: its architecture, precision and the limits of a call, with a
//!   `cache.Spec` for each cache its calls take. The submodule `cache` holds those caches.
//! - A root's `forward(device, caches, batch)` takes the caches sequences append to and the flat
//!   batch, and returns the rows they keep.

use super::{ModelMemory, Updates, shared};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Context, Device, Element, Tensor};
use cache::Table;
use furiosa_opt_models::{self as models, Dtype, decoder};
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::IntoPyObjectExt;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};
use pyo3_stub_gen::{PyStubType, TypeInfo};
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::RwLock;

mod adapter;
pub(crate) mod cache;
mod classifier;

pub(crate) use adapter::Adapter;
pub(crate) use cache::Cache;
pub(crate) use classifier::Classifier;

pyo3_stub_gen::reexport_module_members!("furiosa_opt_models.decoder" from "furiosa_opt_models.decoder.cache"; "Cache");

/// Adds the batch and spec classes, and `Cache`, to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Batch>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<Input>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Spec>()?;
    module.add_class::<ClassifierSpec>()?;
    module.add_class::<AdapterLimits>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// The quantization a load gives the projections of a checkpoint that stores them in BF16: E4M3
/// codes, restored to BF16 before each contraction.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "furiosa_opt_models"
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
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct Decoder(
    ModelMemory<
        models::Decoder<models::host::Storage>,
        models::Decoder<models::host::Dram>,
        models::Decoder<models::device::Dram>,
    >,
);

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
        each_tier!(self.0.read(py), model => Spec(model.spec().clone()))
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
        let adapter = each_tier!(self.0.read(py), model => model.adapter(&checkpoint.0));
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
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "Decoder[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this decoder's weights in place with the tensors of `updates`, by their checkpoint
    /// names.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `host.Storage`, or `device` is given without one in
    ///         `device.Dram` or missing with one.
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
        forward_with(py, self.0.placed()?, device, &caches, batch)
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
#[pyclass(frozen, generic, module = "furiosa_opt_models")]
pub(crate) struct CausalLM(
    ModelMemory<
        models::CausalLM<models::host::Storage>,
        models::CausalLM<models::host::Dram>,
        models::CausalLM<models::device::Dram>,
    >,
);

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
        each_tier!(self.0.read(py), model => Spec(model.spec().clone()))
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
        let adapter = each_tier!(self.0.read(py), model => model.adapter(&checkpoint.0));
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
    #[pyo3(signature = (updates, *, device=None))]
    #[gen_stub(override_return_type(type_repr = "CausalLM[_M]"))]
    fn replace(
        &self,
        py: Python<'_>,
        updates: Updates,
        #[gen_stub(override_type(type_repr = "Device | None"))] device: Option<&Device>,
    ) -> Result<Self, Error> {
        self.0.replace(py, &updates, device).map(Self)
    }

    /// Overwrite this causal language model's weights in place with the tensors of `updates`, by
    /// their checkpoint names.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `host.Storage`, or `device` is given without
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
        forward_with(py, self.0.placed()?, device, &caches, batch)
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

fn decoder_options(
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

/// A model root on a device whose calls run batches on caches.
trait Run: Send + Sync {
    async fn run(
        &self,
        device: &mut NpuDevice,
        caches: &[&decoder::Cache],
        batch: &decoder::Batch,
    ) -> Result<models::Tensor, models::Error>;
}

macro_rules! impl_run {
    ($($root:ident),+) => {$(
        impl Run for models::$root {
            async fn run(
                &self,
                device: &mut NpuDevice,
                caches: &[&decoder::Cache],
                batch: &decoder::Batch,
            ) -> Result<models::Tensor, models::Error> {
                self.forward(device, caches, batch).await
            }
        }
    )+};
}

impl_run!(Decoder, CausalLM, Classifier);

/// Runs `batch` on `caches` with `model`, which lies on `device`.
fn forward_with<M: Run>(
    py: Python<'_>,
    model: &RwLock<M>,
    device: &Device,
    caches: &[PyRef<'_, Cache>],
    batch: &Batch,
) -> Result<Tensor, Error> {
    let sequences = batch
        .sequences
        .iter()
        .map(|sequence| sequence.get().read())
        .collect::<Result<Vec<_>, _>>()?;
    let batch = decoder::Batch::new(
        batch.input.get().0.clone(),
        batch.position.get().0.clone(),
        sequences,
    )?;
    let caches: Vec<&decoder::Cache> = caches.iter().map(|cache| &cache.0).collect();
    let rows = device.run(py, |Context { device, runtime }| {
        runtime.block_on(shared(model).run(device, &caches, &batch))
    })?;
    Ok(Tensor::from_device(rows))
}

/// The one-dimensional I32 token IDs `tensor` holds on a device.
fn token_ids(tensor: &Tensor) -> PyResult<models::Tensor> {
    let ids = tensor.as_device()?;
    match (ids.dtype(), ids.shape()) {
        (Dtype::I32, [_]) => Ok(ids.clone()),
        _ => Err(PyValueError::new_err("tokens are one-dimensional I32 IDs")),
    }
}

/// The two-dimensional BF16 embedding rows `tensor` holds on a device.
fn embedding_rows(tensor: &Tensor) -> PyResult<models::Tensor> {
    let rows = tensor.as_device()?;
    match (rows.dtype(), rows.shape()) {
        (Dtype::Bf16, [_, _]) => Ok(rows.clone()),
        _ => Err(PyValueError::new_err(
            "embeddings are two-dimensional BF16 rows",
        )),
    }
}

fn describe(tensor: &models::Tensor) -> String {
    format!("<{} {:?}>", tensor.dtype(), tensor.shape())
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| value.to_string())
}

/// Flat batch input across all appended tokens of a step.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Input(decoder::Input);

#[gen_stub_pymethods]
#[pymethods]
impl Input {
    /// One-dimensional I32 token IDs across all appended tokens. No call checks an ID's range, so
    /// the framework keeps every ID within the model's vocabulary.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs.
    #[staticmethod]
    fn ids(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        ids: &Tensor,
    ) -> PyResult<Self> {
        token_ids(ids).map(decoder::Input::Ids).map(Self)
    }

    /// One-dimensional I32 token IDs, of which some rows take embeddings instead: each of `overrides`
    /// is an offset within the flat batch and the BF16 rows `[count, hidden]` that the `count` rows
    /// from it take.
    ///
    /// Raises:
    ///     ValueError: `ids` are not one-dimensional I32 IDs, or an override's rows are not
    ///         two-dimensional BF16 ones.
    #[staticmethod]
    fn mixed(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        ids: &Tensor,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]]]", imports = ("collections.abc", "furiosa_opt_models")))]
        overrides: Vec<(usize, PyRef<'_, Tensor>)>,
    ) -> PyResult<Self> {
        let overrides = (overrides.iter())
            .map(|(offset, rows)| Ok((*offset, embedding_rows(rows)?)))
            .collect::<PyResult<_>>()?;
        Ok(Self(decoder::Input::Mixed {
            ids: token_ids(ids)?,
            overrides,
        }))
    }

    /// Two-dimensional BF16 embeddings `[tokens, hidden]` on the device.
    ///
    /// Raises:
    ///     ValueError: `embeddings` are not two-dimensional BF16 rows.
    #[staticmethod]
    fn embeddings(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        embeddings: &Tensor,
    ) -> PyResult<Self> {
        embedding_rows(embeddings)
            .map(decoder::Input::Embeddings)
            .map(Self)
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Input::Ids(ids) => format!("Input.ids({})", describe(ids)),
            decoder::Input::Mixed { ids, overrides } => {
                let overrides: Vec<_> = overrides
                    .iter()
                    .map(|(offset, rows)| format!("({offset}, {})", describe(rows)))
                    .collect();
                format!("Input.mixed({}, [{}])", describe(ids), overrides.join(", "))
            }
            decoder::Input::Embeddings(rows) => format!("Input.embeddings({})", describe(rows)),
            input => format!("{input:?}"),
        }
    }
}

/// Flat position specification across a batch's appended tokens.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Position(decoder::Position);

#[gen_stub_pymethods]
#[pymethods]
impl Position {
    /// Assign positions `past .. past + len` per sequence.
    #[staticmethod]
    fn sequential() -> Self {
        Self(decoder::Position::Sequential)
    }

    /// Explicit I32 positions `[tokens]` or `[sections, tokens]`.
    #[staticmethod]
    fn explicit(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        positions: &Tensor,
    ) -> PyResult<Self> {
        let positions = positions.as_device()?.clone();
        Ok(Self(decoder::Position::Explicit(positions)))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Position::Sequential => "Position.sequential()".to_owned(),
            decoder::Position::Explicit(rows) => format!("Position.explicit({})", describe(rows)),
            position => format!("{position:?}"),
        }
    }
}

/// In-step attention visibility mask for one sequence's appended rows.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Mask(decoder::Mask);

#[gen_stub_pymethods]
#[pymethods]
impl Mask {
    /// Standard causal visibility among appended rows.
    #[staticmethod]
    fn causal() -> Self {
        Self(decoder::Mask::Causal)
    }

    /// Bidirectional visibility across all appended rows.
    #[staticmethod]
    fn full() -> Self {
        Self(decoder::Mask::Full)
    }

    /// Causal visibility with bidirectional attention inside each `range` span.
    ///
    /// Raises:
    ///     ValueError: A span has a step other than 1, a negative bound, or ends before it starts.
    #[staticmethod]
    fn spans(
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[range]",
            imports = ("collections.abc",)
        ))]
        spans: Vec<Bound<'_, PyRange>>,
    ) -> PyResult<Self> {
        let bound = |value: isize| usize::try_from(value).ok();
        let ranges = spans
            .iter()
            .map(
                |span| match (span.step()?, bound(span.start()?), bound(span.stop()?)) {
                    (1, Some(start), Some(stop)) if start <= stop => Ok(start..stop),
                    _ => Err(PyValueError::new_err(
                        "mask spans are ranges of consecutive rows",
                    )),
                },
            )
            .collect::<PyResult<Vec<_>>>()?;
        Ok(Self(decoder::Mask::Spans(ranges)))
    }

    /// Arbitrary `[len, len]` boolean or uint8 visibility matrix.
    #[staticmethod]
    fn custom(
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Tensor[furiosa_opt_models.device.Dram]", imports = ("furiosa_opt_models",)))]
        mask: &Tensor,
    ) -> PyResult<Self> {
        Ok(Self(decoder::Mask::Custom(mask.as_device()?.clone())))
    }

    fn __repr__(&self) -> String {
        match &self.0 {
            decoder::Mask::Causal => "Mask.causal()".to_owned(),
            decoder::Mask::Full => "Mask.full()".to_owned(),
            decoder::Mask::Spans(spans) => {
                let spans: Vec<_> = spans
                    .iter()
                    .map(|span| format!("range({}, {})", span.start, span.end))
                    .collect();
                format!("Mask.spans([{}])", spans.join(", "))
            }
            decoder::Mask::Custom(mask) => format!("Mask.custom({})", describe(mask)),
            mask => format!("{mask:?}"),
        }
    }
}

/// One sequence's slice of a flat `Batch`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Sequence {
    /// Number of appended tokens for this sequence.
    #[pyo3(get)]
    len: usize,
    /// Positions the sequence already holds in the caches.
    #[pyo3(get)]
    past: usize,
    /// The entries the sequence reads and writes of each cache of the call, in order.
    #[pyo3(get)]
    cache: Vec<Py<Table>>,
    /// In-step attention visibility mask for this sequence's appended rows.
    #[pyo3(get)]
    mask: Py<Mask>,
    /// The appended rows the call returns.
    #[pyo3(get)]
    keep: Kept,
    /// Optional LoRA adapter this sequence runs with.
    #[pyo3(get)]
    adapter: Option<Py<Adapter>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Sequence {
    /// Build one sequence slice of `len` tokens after `past` cached ones, which reads and writes
    /// the entries `cache` names, a `Table` for each cache of the call. `mask` is causal unless
    /// given.
    ///
    /// Raises:
    ///     TypeError: `adapter` is not in `device.Dram`.
    ///     ValueError: `keep` is a range with a step other than 1 or a negative bound.
    #[new]
    #[pyo3(
        signature = (len, past, cache, *, mask=None, keep=Kept(decoder::Keep::Last), adapter=None),
        text_signature = "(len, past, cache, *, mask=None, keep=..., adapter=None)"
    )]
    fn new(
        py: Python<'_>,
        len: usize,
        past: usize,
        cache: Vec<Py<Table>>,
        mask: Option<Py<Mask>>,
        keep: Kept,
        #[gen_stub(override_type(type_repr = "furiosa_opt_models.Adapter[furiosa_opt_models.device.Dram] | None", imports = ("furiosa_opt_models",)))]
        adapter: Option<Py<Adapter>>,
    ) -> PyResult<Self> {
        if let Some(adapter) = &adapter {
            adapter.get().as_device()?;
        }
        let mask = match mask {
            Some(mask) => mask,
            None => Py::new(py, Mask::causal())?,
        };
        Ok(Self {
            len,
            past,
            cache,
            mask,
            keep,
            adapter,
        })
    }

    fn __repr__(&self) -> String {
        let tables: Vec<_> = (self.cache.iter())
            .map(|table| table.get().__repr__())
            .collect();
        format!(
            "Sequence(len={}, past={}, cache=[{}], mask={}, keep={}, adapter={})",
            self.len,
            self.past,
            tables.join(", "),
            self.mask.get().__repr__(),
            self.keep.describe(),
            optional(self.adapter.as_ref().map(|_| "<Adapter>"))
        )
    }
}

impl Sequence {
    /// This sequence as a call reads it.
    fn read(&self) -> Result<decoder::Sequence, Error> {
        Ok(decoder::Sequence {
            len: NonZeroUsize::new(self.len)
                .ok_or_else(|| models::Error::InvalidInput("request has no tokens".into()))?,
            past: self.past,
            cache: (self.cache.iter())
                .map(|table| table.get().into())
                .collect(),
            mask: self.mask.get().0.clone(),
            keep: self.keep.0.clone(),
            adapter: (self.adapter.as_ref())
                .map(|adapter| adapter.get().as_device())
                .transpose()?,
        })
    }
}

/// Flat call batch pairing shared input and positions with per-sequence metadata.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "furiosa_opt_models.decoder")]
pub(crate) struct Batch {
    /// Flat input across all appended tokens in this step.
    #[pyo3(get)]
    input: Py<Input>,
    /// Position specification across all appended tokens in this step.
    #[pyo3(get)]
    position: Py<Position>,
    /// Per-sequence slices whose lengths sum to the batch token count.
    #[pyo3(get)]
    sequences: Vec<Py<Sequence>>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Batch {
    /// Build a flat batch from `input`, per-sequence `sequences`, and optional `position`.
    #[new]
    #[pyo3(signature = (input, sequences, *, position=None))]
    fn new(
        py: Python<'_>,
        input: Py<Input>,
        sequences: Vec<Py<Sequence>>,
        position: Option<Py<Position>>,
    ) -> PyResult<Self> {
        let position = match position {
            Some(position) => position,
            None => Py::new(py, Position::sequential())?,
        };
        Ok(Self {
            input,
            position,
            sequences,
        })
    }

    fn __repr__(&self) -> String {
        let sequences: Vec<_> = (self.sequences.iter())
            .map(|sequence| sequence.get().__repr__())
            .collect();
        format!(
            "Batch(input={}, sequences=[{}], position={})",
            self.input.get().__repr__(),
            sequences.join(", "),
            self.position.get().__repr__()
        )
    }
}

/// The appended rows of a request that a call returns; `range(a, b)` returns rows `a` to `b - 1`.
#[gen_stub_pyclass_enum]
#[pyclass(
    frozen,
    eq,
    eq_int,
    rename_all = "SCREAMING_SNAKE_CASE",
    module = "furiosa_opt_models.decoder"
)]
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Keep {
    /// None of them; the call only writes their keys and values.
    None,
    /// The last one.
    Last,
    /// All of them, in position order.
    All,
}

/// A `Keep`, or the `range` of the rows a request keeps.
#[derive(Clone, PartialEq)]
struct Kept(decoder::Keep);

impl Kept {
    fn describe(&self) -> String {
        match &self.0 {
            decoder::Keep::None => "Keep.NONE".to_owned(),
            decoder::Keep::Last => "Keep.LAST".to_owned(),
            decoder::Keep::All => "Keep.ALL".to_owned(),
            decoder::Keep::Range(rows) => format!("range({}, {})", rows.start, rows.end),
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for Kept {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        let Ok(rows) = object.cast::<PyRange>() else {
            return Ok(Self(match *object.extract::<PyRef<'py, Keep>>()? {
                Keep::None => decoder::Keep::None,
                Keep::Last => decoder::Keep::Last,
                Keep::All => decoder::Keep::All,
            }));
        };
        let row = |bound: isize| usize::try_from(bound).ok();
        match (rows.step()?, row(rows.start()?), row(rows.stop()?)) {
            (1, Some(start), Some(stop)) => Ok(Self(decoder::Keep::Range(start..stop))),
            _ => Err(PyValueError::new_err(
                "kept rows are a range of consecutive rows",
            )),
        }
    }
}

impl<'py> IntoPyObject<'py> for Kept {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0 {
            decoder::Keep::None => Keep::None.into_bound_py_any(py),
            decoder::Keep::Last => Keep::Last.into_bound_py_any(py),
            decoder::Keep::All => Keep::All.into_bound_py_any(py),
            decoder::Keep::Range(rows) => {
                PyRange::new(py, rows.start.try_into()?, rows.end.try_into()?).map(Bound::into_any)
            }
        }
    }
}

impl PyStubType for Kept {
    fn type_output() -> TypeInfo {
        TypeInfo::unqualified("Keep | range")
    }
}

/// Capabilities and compiled limits of a `Decoder` or a `CausalLM`.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(PartialEq)]
pub(crate) struct Spec(pub(super) decoder::Spec);

#[gen_stub_pymethods]
#[pymethods]
impl Spec {
    /// The upstream architecture name the model implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.0.kv_cache)
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.window
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self) -> usize {
        self.0.rows
    }

    /// Multi-row requests per call, or `None` when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.prompt_slots
    }

    /// The caches the calls take, in order.
    #[getter]
    fn cache(&self) -> Vec<cache::Spec> {
        self.0.cache.iter().cloned().map(Into::into).collect()
    }

    /// What LoRA adapters one call may run, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterLimits> {
        self.0.adapters.map(AdapterLimits)
    }

    fn __repr__(&self) -> PyResult<String> {
        let cache: Vec<_> = self.cache().iter().map(cache::Spec::__repr__).collect();
        Ok(format!(
            "Spec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             window={}, rows={}, prompt_slots={}, cache=[{}], adapters={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            cache.join(", "),
            optional(self.adapters().map(|adapters| adapters.__repr__())),
        ))
    }
}

/// Capabilities and compiled limits of a `Classifier`, and its labels.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(PartialEq)]
pub(crate) struct ClassifierSpec(pub(super) decoder::ClassifierSpec);

#[gen_stub_pymethods]
#[pymethods]
impl ClassifierSpec {
    /// The upstream architecture name the model implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.0.architecture
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.0.size
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.0.precision)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.0.kv_cache)
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.0.chips
    }

    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.0.window
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self) -> usize {
        self.0.rows
    }

    /// Multi-row requests per call, or `None` when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.0.prompt_slots
    }

    /// The caches the calls take, in order.
    #[getter]
    fn cache(&self) -> Vec<cache::Spec> {
        self.0.cache.iter().cloned().map(Into::into).collect()
    }

    /// What LoRA adapters one call may run, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterLimits> {
        self.0.adapters.map(AdapterLimits)
    }

    /// Labels each kept row is scored on.
    #[getter]
    fn num_labels(&self) -> usize {
        self.0.num_labels
    }

    fn __repr__(&self) -> PyResult<String> {
        let cache: Vec<_> = self.cache().iter().map(cache::Spec::__repr__).collect();
        Ok(format!(
            "ClassifierSpec(architecture='{}', size='{}', precision='{}', kv_cache='{}', chips={}, \
             window={}, rows={}, prompt_slots={}, cache=[{}], adapters={}, num_labels={})",
            self.0.architecture,
            self.0.size,
            self.precision().name()?,
            self.kv_cache().name()?,
            self.0.chips,
            self.0.window,
            self.0.rows,
            optional(self.0.prompt_slots),
            cache.join(", "),
            optional(self.adapters().map(|adapters| adapters.__repr__())),
            self.0.num_labels
        ))
    }
}

/// What LoRA adapters one call of a decoder may run.
#[gen_stub_pyclass]
#[pyclass(frozen, eq, module = "furiosa_opt_models.decoder")]
#[derive(PartialEq)]
pub(crate) struct AdapterLimits(decoder::AdapterLimits);

#[gen_stub_pymethods]
#[pymethods]
impl AdapterLimits {
    /// Distinct adapters one call runs at most.
    #[getter]
    fn slots(&self) -> usize {
        self.0.slots
    }

    /// The largest rank of an adapter.
    #[getter]
    fn rank(&self) -> usize {
        self.0.rank
    }

    fn __repr__(&self) -> String {
        format!(
            "AdapterLimits(slots={}, rank={})",
            self.0.slots, self.0.rank
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::PyTypeError;
    use pyo3::types::PyDict;

    /// Kept rows read as a `Keep` or as a range of consecutive rows; a range with another step or
    /// a negative bound is refused with `ValueError`, and another value with `TypeError`.
    #[test]
    fn reads_kept_rows_as_a_keep_or_a_range() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            scope.set_item("Keep", py.get_type::<Keep>()).unwrap();
            let keep = |code: &std::ffi::CStr| {
                (py.eval(code, Some(&scope), None).unwrap())
                    .extract::<Kept>()
                    .map(|Kept(keep)| keep)
            };
            assert_eq!(keep(c"Keep.LAST").unwrap(), decoder::Keep::Last);
            assert_eq!(keep(c"range(1, 3)").unwrap(), decoder::Keep::Range(1..3));
            for refused in [c"range(0, 4, 2)", c"range(-1, 2)", c"range(0, -1)"] {
                let error = keep(refused).unwrap_err();
                assert!(error.is_instance_of::<PyValueError>(py), "{refused:?}");
                let reason = error.value(py).to_string();
                assert_eq!(reason, "kept rows are a range of consecutive rows");
            }
            let error = keep(c"5").unwrap_err();
            assert!(error.is_instance_of::<PyTypeError>(py), "{error}");
            let reason = error.value(py).to_string();
            assert_eq!(reason, "'int' object cannot be cast as 'Keep'");
        });
    }

    /// Batch token IDs are one-dimensional I32 tensors on a device and embeddings two-dimensional
    /// BF16 ones; another rank or dtype is refused with `ValueError` and why, and a host tensor
    /// with `TypeError`.
    #[test]
    fn takes_device_tensors_of_each_operand() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
tensor = lambda shape, dtype: engine.Tensor.empty(shape, dtype, device=device)
ids = tensor([2], 'int32')
sequence = decoder.Sequence(2, 0, [decoder.cache.Table.paged([0])])
decoder.Batch(decoder.Input.ids(tensor([2], 'int32')), [sequence])
mixed = decoder.Input.mixed(ids, [(1, tensor([1, 4], 'bfloat16'))])
assert repr(mixed) == 'Input.mixed(<I32 [2]>, [(1, <BF16 [1, 4]>)])', mixed
host = engine.Tensor([1, 2])
for call in (
    lambda: decoder.Input.ids(host),
    lambda: decoder.Input.embeddings(host),
    lambda: decoder.Input.mixed(ids, [(0, host)]),
    lambda: decoder.Position.explicit(host),
    lambda: decoder.Mask.custom(host),
):
    try:
        call()
    except TypeError:
        pass
    else:
        raise AssertionError('a host tensor operand must be refused with TypeError')
tokens = 'tokens are one-dimensional I32 IDs'
embeddings = 'embeddings are two-dimensional BF16 rows'
for take, shape, dtype, reason in (
    (decoder.Input.ids, [1, 2], 'int32', tokens),
    (decoder.Input.ids, [2], 'int64', tokens),
    (decoder.Input.embeddings, [2], 'bfloat16', embeddings),
    (decoder.Input.embeddings, [1, 2], 'float16', embeddings),
    (lambda rows: decoder.Input.mixed(ids, [(0, rows)]), [2], 'int32', embeddings),
):
    try:
        take(tensor(shape, dtype))
    except ValueError as error:
        assert str(error) == reason, (shape, dtype, error)
    else:
        raise AssertionError(f'{shape} {dtype} must be refused')
",
        );
    }

    /// Batches print as the calls that build them. One equals only itself, as do the parts that hold
    /// device tensors: equal addresses on two devices name different values.
    #[test]
    fn prints_batches_and_compares_them_by_identity() {
        crate::tensor::tests::run_on_device(
            c"
decoder = engine.decoder
ids = engine.Tensor.empty([2], 'int32', device=device)
sequence = decoder.Sequence(2, 3, [decoder.cache.Table.paged([0, 1])])
batch = decoder.Batch(decoder.Input.ids(ids), [sequence])
for one, other in (
    (batch, decoder.Batch(batch.input, [sequence])),
    (decoder.Input.ids(ids), decoder.Input.ids(ids)),
    (decoder.Position.explicit(ids), decoder.Position.explicit(ids)),
    (decoder.Mask.custom(ids), decoder.Mask.custom(ids)),
):
    assert one == one and one != other, one
assert repr(batch) == (
    'Batch(input=Input.ids(<I32 [2]>), sequences=[Sequence(len=2, '
    'past=3, cache=[Table.paged([0, 1])], mask=Mask.causal(), keep=Keep.LAST, '
    'adapter=None)], position=Position.sequential())'
), batch
",
        );
    }
}
