//! Decoder roots (`Decoder`, `CausalLM` and `Classifier`), and what their calls take, as a framework
//! builds it.
//!
//! - A root's `metadata(sequences, caches)` packs a call on the host alone: one `Sequence` per
//!   sequence of a step, which names its `past` cached tokens and a `Table` for each cache. The
//!   `to_device` of that `Metadata` places it in one transfer.
//! - A root's `forward(device, input, metadata, caches)` takes the token IDs of the call's rows as
//!   an `Input` and returns the rows the sequences keep. It waits for no transfer, so a framework
//!   prepares a step while the device runs the one before it.
//! - A call may exceed the rows, multi-row requests and adapters that `spec` lists: `metadata` splits
//!   it into parts, which one `forward` runs in order. When the last part returns no row, `forward`
//!   waits for it, since no result would tell when its cache writes end.
//! - A root's `spec` is a `Spec`: its architecture, precision and the limits of a call, with a
//!   `cache.Spec` for each cache its calls take. The submodule `cache` holds those caches.

use super::InMemory;
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models::{self as models, decoder};
use pyo3::prelude::*;
use pyo3::types::PyModule;
use pyo3_stub_gen::derive::gen_stub_pyclass_enum;

mod adapter;
pub(crate) mod cache;
mod input;
mod metadata;
mod sequence;
mod spec;

pub(crate) use adapter::Adapter;
pub(crate) use cache::Cache;
use input::Input;
use metadata::Metadata;
use sequence::{Keep, Mask, Position, Sampling, Sequence};
use spec::{AdapterLimits, Spec};

pyo3_stub_gen::reexport_module_members!("furiosa_opt_models.decoder" from "furiosa_opt_models.decoder.cache"; "Cache");

root! {
    /// Base model root in the memory its type names, whose calls return hidden values.
    Decoder: "decoder" {
        /// Select and validate a model from `checkpoint`'s config and options, reading no parameters
        /// and opening no device.
        ///
        /// Raises:
        ///     ValueError: The config names no architecture, no listed model serves the checkpoint, or
        ///         an option value is invalid.
        ///     NotImplementedError: The checkpoint serves another root, or the registry refuses the
        ///         architecture or a requested option.
        #[new]
        #[expect(clippy::too_many_arguments, reason = "Python names each argument")]
        #[pyo3(signature = (
            checkpoint,
            *,
            chips=None,
            kv_cache=None,
            architecture=None,
            batch_invariant=false,
            quantization=None,
            adapters=false,
            rows=None,
        ))]
        fn new(
            checkpoint: Checkpoint,
            chips: Option<usize>,
            kv_cache: Option<Element>,
            architecture: Option<String>,
            batch_invariant: bool,
            quantization: Option<Quantization>,
            adapters: bool,
            rows: Option<usize>,
        ) -> Result<Self, Error> {
            let options = options(
                chips, kv_cache, architecture, batch_invariant, quantization, adapters, rows,
            );
            Ok(Self(InMemory::Storage(models::Decoder::new(&checkpoint.0, options)?)))
        }

        /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on the
        /// host alone: another call may run on the device meanwhile.
        ///
        /// The sequences may hold more rows, multi-row requests and adapters than `spec` lists, and
        /// read what the ones before them write: the call then runs in several parts, in their order.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`.
        ///     ValueError: The sequences break a rule of the call, or one reaches past `spec.window`.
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
            Metadata::pack(py, self.0.placed("decoder")?, &sequences, &caches)
        }

        /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and on
        /// the `caches` it was packed on, returning the kept rows' hidden values, `[rows, hidden]` BF16
        /// in sequence order and then position order, once the device accepted every part of the call;
        /// reading them waits for it. A last part that returns no row ends before this returns.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`, or `metadata` is not.
        ///     ValueError: The input or the caches do not fit the metadata, no copy filled the
        ///         metadata, a token ID is outside the vocabulary, or the model, a cache or a tensor
        ///         lies on another device.
        ///     NotImplementedError: The input is one the model does not serve.
        ///     RuntimeError: The device refuses the call.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn forward(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            metadata.run(py, self.0.placed("decoder")?, device, input, caches)
        }

        /// Alias for `forward`.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn __call__(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            self.forward(py, device, input, metadata, caches)
        }

        /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
        /// an adapter this model's calls run with.
        ///
        /// Raises:
        ///     ValueError: The configuration is malformed.
        ///     NotImplementedError: This model runs no adapters, or the configuration asks for an
        ///         update no term holds, such as DoRA, a bias or a rank past `spec.adapters.rank`.
        #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
        fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
            let adapter = match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
            Ok(Adapter::stored(adapter?))
        }

        /// Capabilities and compiled limits of this model, and the labels of a classifier.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
        }
    }
}

root! {
    /// Causal language model root in the memory its type names, whose calls return greedy token IDs.
    CausalLM: "causal language model" {
        /// Select and validate a model from `checkpoint`'s config and options, reading no parameters
        /// and opening no device.
        ///
        /// Raises:
        ///     ValueError: The config names no architecture, no listed model serves the checkpoint, or
        ///         an option value is invalid.
        ///     NotImplementedError: The checkpoint serves another root, or the registry refuses the
        ///         architecture or a requested option.
        #[new]
        #[expect(clippy::too_many_arguments, reason = "Python names each argument")]
        #[pyo3(signature = (
            checkpoint,
            *,
            chips=None,
            kv_cache=None,
            architecture=None,
            batch_invariant=false,
            quantization=None,
            adapters=false,
            rows=None,
        ))]
        fn new(
            checkpoint: Checkpoint,
            chips: Option<usize>,
            kv_cache: Option<Element>,
            architecture: Option<String>,
            batch_invariant: bool,
            quantization: Option<Quantization>,
            adapters: bool,
            rows: Option<usize>,
        ) -> Result<Self, Error> {
            let options = options(
                chips, kv_cache, architecture, batch_invariant, quantization, adapters, rows,
            );
            Ok(Self(InMemory::Storage(models::CausalLM::new(&checkpoint.0, options)?)))
        }

        /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on the
        /// host alone: another call may run on the device meanwhile.
        ///
        /// The sequences may hold more rows, multi-row requests and adapters than `spec` lists, and
        /// read what the ones before them write: the call then runs in several parts, in their order.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`.
        ///     ValueError: The sequences break a rule of the call, or one reaches past `spec.window`.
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
            Metadata::pack(py, self.0.placed("causal language model")?, &sequences, &caches)
        }

        /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and on
        /// the `caches` it was packed on, returning the kept rows' greedy token IDs, one-dimensional I32
        /// in sequence order and then position order, once the device accepted every part of the call;
        /// reading them waits for it. A last part that returns no row ends before this returns.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`, or `metadata` is not.
        ///     ValueError: The input or the caches do not fit the metadata, no copy filled the
        ///         metadata, a token ID is outside the vocabulary, or the model, a cache or a tensor
        ///         lies on another device.
        ///     NotImplementedError: The input is one the model does not serve.
        ///     RuntimeError: The device refuses the call.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn forward(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            metadata.run(py, self.0.placed("causal language model")?, device, input, caches)
        }

        /// Alias for `forward`.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn __call__(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            self.forward(py, device, input, metadata, caches)
        }

        /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
        /// an adapter this model's calls run with.
        ///
        /// Raises:
        ///     ValueError: The configuration is malformed.
        ///     NotImplementedError: This model runs no adapters, or the configuration asks for an
        ///         update no term holds, such as DoRA, a bias or a rank past `spec.adapters.rank`.
        #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
        fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
            let adapter = match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
            Ok(Adapter::stored(adapter?))
        }

        /// Capabilities and compiled limits of this model, and the labels of a classifier.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
        }
    }
}

root! {
    /// Sequence classifier root in the memory its type names, whose calls return scores.
    Classifier: "sequence classifier" {
        /// Select and validate a model from `checkpoint`'s config and options, reading no parameters
        /// and opening no device.
        ///
        /// Raises:
        ///     ValueError: The config names no architecture, no listed model serves the checkpoint, or
        ///         an option value is invalid.
        ///     NotImplementedError: The checkpoint serves another root, or the registry refuses the
        ///         architecture or a requested option.
        #[new]
        #[expect(clippy::too_many_arguments, reason = "Python names each argument")]
        #[pyo3(signature = (
            checkpoint,
            *,
            chips=None,
            kv_cache=None,
            architecture=None,
            batch_invariant=false,
            quantization=None,
            adapters=false,
            rows=None,
        ))]
        fn new(
            checkpoint: Checkpoint,
            chips: Option<usize>,
            kv_cache: Option<Element>,
            architecture: Option<String>,
            batch_invariant: bool,
            quantization: Option<Quantization>,
            adapters: bool,
            rows: Option<usize>,
        ) -> Result<Self, Error> {
            let options = options(
                chips, kv_cache, architecture, batch_invariant, quantization, adapters, rows,
            );
            Ok(Self(InMemory::Storage(models::Classifier::new(&checkpoint.0, options)?)))
        }

        /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on the
        /// host alone: another call may run on the device meanwhile.
        ///
        /// The sequences may hold more rows, multi-row requests and adapters than `spec` lists, and
        /// read what the ones before them write: the call then runs in several parts, in their order.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`.
        ///     ValueError: The sequences break a rule of the call, or one reaches past `spec.window`.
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
            Metadata::pack(py, self.0.placed("sequence classifier")?, &sequences, &caches)
        }

        /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and on
        /// the `caches` it was packed on, returning `[rows, columns]` FP32 scores of the kept rows with
        /// the label columns first once the device accepted every part of the call; reading them waits
        /// for it. A last part that returns no row ends before this returns.
        ///
        /// Raises:
        ///     TypeError: This model is not in `device.Dram`, or `metadata` is not.
        ///     ValueError: The input or the caches do not fit the metadata, no copy filled the
        ///         metadata, a token ID is outside the vocabulary, or the model, a cache or a tensor
        ///         lies on another device.
        ///     NotImplementedError: The input is one the model does not serve.
        ///     RuntimeError: The device refuses the call.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn forward(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            metadata.run(py, self.0.placed("sequence classifier")?, device, input, caches)
        }

        /// Alias for `forward`.
        #[gen_stub(override_return_type(type_repr = "Tensor[device.Dram]"))]
        fn __call__(
            &self,
            py: Python<'_>,
            device: &Device,
            input: &Input,
            #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
            metadata: &Metadata,
            #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
            caches: Vec<PyRefMut<'_, Cache>>,
        ) -> Result<Tensor, Error> {
            self.forward(py, device, input, metadata, caches)
        }

        /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its `adapter_config.json`, as
        /// an adapter this model's calls run with.
        ///
        /// Raises:
        ///     ValueError: The configuration is malformed.
        ///     NotImplementedError: This model runs no adapters, or the configuration asks for an
        ///         update no term holds, such as DoRA, a bias or a rank past `spec.adapters.rank`.
        #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
        fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
            let adapter = match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
            Ok(Adapter::stored(adapter?))
        }

        /// Capabilities and compiled limits of this model, and the labels of a classifier.
        #[getter]
        fn spec(&self, py: Python<'_>) -> Spec {
            match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
        }
    }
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
    Fp8Tensor,
    /// One scale per output channel.
    Fp8Channel,
}

impl From<Quantization> for models::Quantization {
    fn from(quantization: Quantization) -> Self {
        match quantization {
            Quantization::Fp8Tensor => Self::Fp8Tensor,
            Quantization::Fp8Channel => Self::Fp8Channel,
        }
    }
}

/// Adds the classes of a call, the spec classes and `Cache` to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Metadata>()?;
    module.add_class::<Sequence>()?;
    module.add_class::<Input>()?;
    module.add_class::<Position>()?;
    module.add_class::<Mask>()?;
    module.add_class::<Keep>()?;
    module.add_class::<Sampling>()?;
    module.add_class::<Spec>()?;
    module.add_class::<AdapterLimits>()?;
    module.add_class::<Cache>()?;
    Ok(())
}

/// The options of a root that its keyword arguments name.
fn options(
    chips: Option<usize>,
    kv_cache: Option<Element>,
    architecture: Option<String>,
    batch_invariant: bool,
    quantization: Option<Quantization>,
    adapters: bool,
    rows: Option<usize>,
) -> decoder::Options {
    let mut options = decoder::Options::new();
    if let Some(chips) = chips {
        options = options.chips(chips);
    }
    if let Some(Element(dtype)) = kv_cache {
        options = options.kv_cache(dtype);
    }
    if let Some(name) = architecture {
        options = options.architecture(name);
    }
    if batch_invariant {
        options = options.batch_invariant();
    }
    if let Some(quantization) = quantization {
        options = options.quantization(quantization.into());
    }
    if adapters {
        options = options.adapters();
    }
    if let Some(rows) = rows {
        options = options.rows(rows);
    }
    options
}

/// `value` as Python prints it.
fn optional(value: Option<impl ToString>) -> String {
    value.map_or_else(|| "None".to_owned(), |value| value.to_string())
}
