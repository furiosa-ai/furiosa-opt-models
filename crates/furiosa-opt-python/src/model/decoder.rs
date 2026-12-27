//! Decoder roots (`Decoder`, `CausalLM`): models that run batches on a cache.

use super::{CausalModel, Checkpoint, DecoderModel, Load, ModelMemory, Updates};
use crate::Error;
use crate::decoder::{self, AdapterSpec, Batch, Cache, CacheSpec, OpenAdapter, Output, Run};
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models as models;
use furiosa_opt_std::prelude::Device as NpuDevice;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::ops::Range;
use std::sync::Arc;

/// The engine root behind a Python `Decoder`, which opens a checkpoint of any output.
pub(super) enum AnyDecoder<M> {
    Hidden(models::Decoder<M>),
    Causal(models::CausalLM<M>),
    Score(models::Classifier<M>),
}

/// Evaluates `$use` with the engine root of `$any` bound to `$root`.
macro_rules! with_root {
    ($any:expr, $root:ident => $use:expr) => {
        match $any {
            AnyDecoder::Hidden($root) => $use,
            AnyDecoder::Causal($root) => $use,
            AnyDecoder::Score($root) => $use,
        }
    };
}

/// [`with_root`] for a `$next` that loads the same root in another memory.
macro_rules! map_root {
    ($any:expr, $root:ident => $next:expr) => {
        match $any {
            AnyDecoder::Hidden($root) => $next.map(AnyDecoder::Hidden),
            AnyDecoder::Causal($root) => $next.map(AnyDecoder::Causal),
            AnyDecoder::Score($root) => $next.map(AnyDecoder::Score),
        }
    };
}

impl AnyDecoder<models::host::Storage> {
    /// Open the root whose output `checkpoint`'s architecture returns.
    fn from_checkpoint(
        checkpoint: &models::Checkpoint,
        options: models::decoder::Options,
    ) -> Load<Self> {
        // A root refuses a checkpoint of another output by this name, and by no other.
        let another = |error: &models::Error| match error {
            models::Error::Unsupported { name, .. } => name == "kind",
            _ => false,
        };
        match models::CausalLM::<models::host::Storage>::from_checkpoint(
            checkpoint,
            options.clone(),
        ) {
            Err(error) if another(&error) => {}
            opened => return opened.map(Self::Causal),
        }
        match models::Classifier::<models::host::Storage>::from_checkpoint(
            checkpoint,
            options.clone(),
        ) {
            Err(error) if another(&error) => {}
            opened => return opened.map(Self::Score),
        }
        models::Decoder::<models::host::Storage>::from_checkpoint(checkpoint, options)
            .map(Self::Hidden)
    }

    pub(super) fn to_host(&self) -> Load<AnyDecoder<models::host::Dram>> {
        map_root!(self, root => root.to_host())
    }

    pub(super) fn to_device(
        &self,
        device: &mut NpuDevice,
    ) -> Load<AnyDecoder<models::device::Dram>> {
        map_root!(self, root => root.to_device(device))
    }
}

impl<M> AnyDecoder<M> {
    pub(super) fn spec(&self) -> &models::decoder::Spec {
        with_root!(self, root => root.spec())
    }

    fn output(&self) -> Output {
        match self {
            Self::Hidden(_) => Output::Hidden,
            Self::Causal(_) => Output::Tokens,
            Self::Score(_) => Output::Scores,
        }
    }

    fn num_labels(&self) -> Option<usize> {
        match self {
            Self::Score(root) => Some(root.num_labels()),
            Self::Hidden(_) | Self::Causal(_) => None,
        }
    }
}

impl AnyDecoder<models::host::Dram> {
    pub(super) fn to_device(
        &self,
        device: &mut NpuDevice,
    ) -> Load<AnyDecoder<models::device::Dram>> {
        map_root!(self, root => root.to_device(device))
    }

    pub(super) fn replace(&self, updates: &Updates) -> Load<Self> {
        map_root!(self, root => root.replace(updates))
    }

    pub(super) fn overwrite(&mut self, updates: &Updates) -> Load<()> {
        with_root!(self, root => root.overwrite(updates))
    }
}

impl AnyDecoder<models::device::Dram> {
    pub(super) fn to_host(&self, device: &mut NpuDevice) -> Load<AnyDecoder<models::host::Dram>> {
        map_root!(self, root => root.to_host(device))
    }

    pub(super) fn replace(&self, device: &mut NpuDevice, updates: &Updates) -> Load<Self> {
        map_root!(self, root => root.replace(device, updates))
    }

    pub(super) fn overwrite(&mut self, device: &mut NpuDevice, updates: &Updates) -> Load<()> {
        with_root!(self, root => root.overwrite(device, updates))
    }
}

impl Run for AnyDecoder<models::device::Dram> {
    async fn run(
        &self,
        device: &mut NpuDevice,
        cache: &models::decoder::Cache,
        batch: &models::decoder::Batch,
    ) -> Load<models::Tensor> {
        with_root!(self, root => root.forward(device, cache, batch).await)
    }
}

/// Opens adapters for the root that `checkpoint` and `options` selected, `None` if its `spec` runs
/// none. It keeps a root without weights, so an `AdapterSpec` holds none of its model's memory.
pub(super) fn adapter_source(
    checkpoint: &models::Checkpoint,
    options: models::decoder::Options,
    spec: &models::decoder::Spec,
) -> Result<Option<OpenAdapter>, Error> {
    if spec.limits.adapters == 0 {
        return Ok(None);
    }
    // Selection reads the config and a score head's label count; the other tensors' names only pick
    // the prefix weights load under, which no adapter reads.
    let heads = checkpoint
        .tensors
        .iter()
        .filter(|(name, _)| name.ends_with("score.weight"))
        .map(|(name, head)| (name.clone(), head.detach()))
        .collect();
    let bare = models::Checkpoint {
        config: checkpoint.config.clone(),
        tensors: heads,
    };
    let root = AnyDecoder::from_checkpoint(&bare, options)?;
    let open: OpenAdapter = Arc::new(
        move |adapter: &models::Checkpoint| with_root!(&root, root => root.adapter(adapter)),
    );
    Ok(Some(open))
}

/// Decoder root (`Decoder[Storage]`, `Decoder[Host]`, or `Decoder[Hbm]`): validates config in
/// `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`, and serves requests
/// via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Decoder {
    model: ModelMemory<DecoderModel>,
    adapters: Option<OpenAdapter>,
}

#[gen_stub_pymethods]
#[pymethods]
impl Decoder {
    /// Select and validate a decoder implementation from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "Decoder[Storage]"))]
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
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let opts = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let inner = AnyDecoder::from_checkpoint(&checkpoint.0, opts.clone())?;
        let adapters = adapter_source(&checkpoint.0, opts, inner.spec())?;
        Ok(Self {
            model: ModelMemory::Storage(inner),
            adapters,
        })
    }

    /// The upstream architecture name the decoder implements.
    #[getter]
    fn architecture(&self, py: Python<'_>) -> &'static str {
        self.model.with_config(py, |config| config.architecture)
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self, py: Python<'_>) -> &'static str {
        self.model.with_config(py, |config| config.size)
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self, py: Python<'_>) -> Element {
        self.model
            .with_config(py, |config| Element(config.precision))
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.chips)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self, py: Python<'_>) -> Element {
        self.model
            .with_config(py, |config| Element(config.kv_cache))
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self, py: Python<'_>) -> CacheSpec {
        self.model.with_config(py, CacheSpec::of)
    }

    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.limits.window)
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.limits.rows)
    }

    /// Multi-row requests per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self, py: Python<'_>) -> Option<usize> {
        self.model
            .with_config(py, |config| config.limits.prompt_slots)
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self, py: Python<'_>) -> Output {
        with_model!(self.model, py, model => model.output())
    }

    /// Number of score labels when this decoder has a sequence score head, or None.
    #[getter]
    fn num_labels(&self, py: Python<'_>) -> Option<usize> {
        with_model!(self.model, py, model => model.num_labels())
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        self.adapters.clone().map(AdapterSpec)
    }

    /// Stage this decoder's weights from `Storage` or download them from `Hbm` into host memory.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.to_host(py)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Load this decoder's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This decoder is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.to_hbm(py, device)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Build a new decoder in the same memory replacing leaves present in `delta` and sharing
    /// untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Decoder[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.replace(py, delta)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Overwrite this decoder's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This decoder is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.model.overwrite(py, delta)
    }

    /// The rows `batch` keeps, in sequence order and then position order, as `output` names them:
    /// one-dimensional I32 token IDs, `[rows, hidden]` BF16 hidden values or `[rows, 256]` FP32
    /// score storage, whose first `num_labels` columns are the labels and whose remaining columns
    /// are unspecified. They are returned once the device accepted the call; reading them waits for
    /// it. Each sequence binds its own LoRA adapter via `Sequence.adapter`.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.model.hbm()?;
        decoder::forward_with(py, inner, context, cache, batch)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}

/// Causal language model root (`CausalLM[Storage]`, `CausalLM[Host]`, or `CausalLM[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and serves batches via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct CausalLM {
    model: ModelMemory<CausalModel>,
    adapters: Option<OpenAdapter>,
}

#[gen_stub_pymethods]
#[pymethods]
impl CausalLM {
    /// Select and validate a causal language model from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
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
    #[staticmethod]
    #[gen_stub(override_return_type(type_repr = "CausalLM[Storage]"))]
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
    fn open(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
    ) -> Result<Self, Error> {
        let opts = decoder_options(
            chips,
            kv_cache,
            architecture,
            layers,
            batch_invariant,
            quantization,
            adapters,
        )?;
        let inner = models::CausalLM::<models::host::Storage>::from_checkpoint(
            &checkpoint.0,
            opts.clone(),
        )?;
        let adapters = adapter_source(&checkpoint.0, opts, inner.spec())?;
        Ok(Self {
            model: ModelMemory::Storage(inner),
            adapters,
        })
    }

    /// The upstream architecture name the causal language model implements.
    #[getter]
    fn architecture(&self, py: Python<'_>) -> &'static str {
        self.model.with_config(py, |config| config.architecture)
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self, py: Python<'_>) -> &'static str {
        self.model.with_config(py, |config| config.size)
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self, py: Python<'_>) -> Element {
        self.model
            .with_config(py, |config| Element(config.precision))
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.chips)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self, py: Python<'_>) -> Element {
        self.model
            .with_config(py, |config| Element(config.kv_cache))
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self, py: Python<'_>) -> CacheSpec {
        self.model.with_config(py, CacheSpec::of)
    }

    /// Positions a sequence reaches at most: the context the model attends.
    #[getter]
    fn window(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.limits.window)
    }

    /// Rows of one call at most, across its sequences.
    #[getter]
    fn rows(&self, py: Python<'_>) -> usize {
        self.model.with_config(py, |config| config.limits.rows)
    }

    /// Multi-row sequences per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self, py: Python<'_>) -> Option<usize> {
        self.model
            .with_config(py, |config| config.limits.prompt_slots)
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self) -> Output {
        Output::Tokens
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        self.adapters.clone().map(AdapterSpec)
    }

    /// Stage this causal language model's weights from `Storage` or download them from `Hbm` into
    /// host memory.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.to_host(py)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Load this causal language model's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This causal language model is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.to_hbm(py, device)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Build a new causal language model in the same memory replacing leaves present in `delta` and
    /// sharing untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "CausalLM[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        Ok(Self {
            model: self.model.replace(py, delta)?,
            adapters: self.adapters.clone(),
        })
    }

    /// Overwrite this causal language model's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This causal language model is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.model.overwrite(py, delta)
    }

    /// Run `batch` on `cache`, returning kept greedy token IDs once the device accepted the call;
    /// reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This causal language model is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.model.hbm()?;
        decoder::forward_with(py, inner, context, cache, batch)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}

pub(super) fn decoder_options(
    chips: Option<usize>,
    kv_cache: Option<Element>,
    architecture: Option<String>,
    layers: Option<&Bound<'_, PyRange>>,
    batch_invariant: bool,
    quantization: Option<String>,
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
    if let Some(name) = quantization {
        opts = opts.quantization(name.parse()?);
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
