//! Decoder roots (`Decoder` and, in modules of their own, `CausalLM` and `Classifier`), and what
//! their calls take, as a framework builds it.
//!
//! - A root's `metadata(sequences, caches)` packs a call on the host alone: one `Sequence` per
//!   sequence of a step, which names its `past` cached tokens and a `Table` for each cache. The
//!   `to_device` of that `Metadata` places it in one transfer.
//! - A root's `forward(device, input, metadata, caches)` takes the token IDs of the call's rows as
//!   an `Input` and returns the rows the sequences keep. It waits for no transfer, so a framework
//!   prepares a step while the device runs the one before it.
//! - A root's `spec` is a `Spec`: its architecture, precision and the limits of a call, with a
//!   `cache.Spec` for each cache its calls take. The submodule `cache` holds those caches.

use super::{ModelMemory, Updates};
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models::{self as models, decoder};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pyclass_enum, gen_stub_pymethods};

mod adapter;
pub(crate) mod cache;
mod causal;
mod classifier;
mod input;
mod metadata;
mod partition;
mod sequence;
mod spec;

pub(crate) use adapter::Adapter;
pub(crate) use cache::Cache;
pub(crate) use causal::CausalLM;
pub(crate) use classifier::Classifier;
use input::Input;
pub(crate) use metadata::Metadata;
pub(crate) use partition::ranges;
pub(crate) use sequence::{Keep, Sequence};
use sequence::{Mask, Position};
use spec::AdapterLimits;
pub(crate) use spec::Spec;

pyo3_stub_gen::reexport_module_members!("furiosa_opt_models.decoder" from "furiosa_opt_models.decoder.cache"; "Cache");

/// Adds the classes of a call, the spec classes and `Cache` to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    input::register(module)?;
    module.add_class::<Metadata>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<Input>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Spec>()?;
    module.add_class::<AdapterLimits>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// Compose the existing host packing and asynchronous placement of a decoder call.
pub(crate) fn prepare_paged(
    py: Python<'_>,
    model: &Bound<'_, PyAny>,
    device: &Device,
    sequences: &[decoder::Sequence],
    caches: &[PyRef<'_, Cache>],
) -> Result<Metadata, Error> {
    let packed = if let Ok(model) = model.extract::<PyRef<'_, CausalLM>>() {
        Metadata::pack_sequences(py, model.0.placed()?, sequences, caches)?
    } else if let Ok(model) = model.extract::<PyRef<'_, Classifier>>() {
        Metadata::pack_sequences(py, model.0.placed()?, sequences, caches)?
    } else if let Ok(model) = model.extract::<PyRef<'_, Decoder>>() {
        Metadata::pack_sequences(py, model.0.placed()?, sequences, caches)?
    } else {
        return Err(pyo3::exceptions::PyTypeError::new_err(
            "expected a Decoder, CausalLM or Classifier in device.Dram",
        )
        .into());
    };
    packed.to_device(py, device)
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
            Quantization::Fp8PerTensor => Self::Fp8Tensor,
            Quantization::Fp8PerChannel => Self::Fp8Channel,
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
    ///     ValueError: The config names no architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The checkpoint does not serve hidden states, or the registry
    ///         refuses the architecture or a requested option.
    #[new]
    #[gen_stub(override_return_type(type_repr = "Decoder[host.Storage]"))]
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
        let model = models::Decoder::<models::host::Storage>::new(&checkpoint.0, options)?;
        Ok(Self(ModelMemory::stored("decoder", model)))
    }

    /// Capabilities and compiled limits of this decoder.
    #[getter]
    fn spec(&self, py: Python<'_>) -> Spec {
        match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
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
        let adapter = match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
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

    /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on the host
    /// alone: another call may run on the device meanwhile.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `device.Dram`.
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
    /// on the `caches` it was packed on, returning the kept rows' hidden values, `[rows, hidden]`
    /// BF16 in sequence order and then position order, once the device accepted the call; reading
    /// them waits for it.
    ///
    /// Raises:
    ///     TypeError: This decoder is not in `device.Dram`, or `metadata` is not.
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

fn decoder_options(
    chips: Option<usize>,
    kv_cache: Option<Element>,
    architecture: Option<String>,
    batch_invariant: bool,
    quantization: Option<Quantization>,
    adapters: bool,
) -> decoder::Options {
    let mut opts = decoder::Options::new();
    if let Some(chips) = chips {
        opts = opts.chips(chips);
    }
    if let Some(dtype) = kv_cache {
        opts = opts.kv_cache(dtype.0);
    }
    if let Some(name) = architecture {
        opts = opts.architecture(name);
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
    opts
}

fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| value.to_string())
}
