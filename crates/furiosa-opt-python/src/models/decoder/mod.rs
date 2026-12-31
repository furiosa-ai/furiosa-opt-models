//! Decoder roots (`Decoder`, `CausalLM` and `Classifier`), and what their calls take, as a framework
//! builds it.
//!
//! - A root's `metadata(sequences, caches)` packs a call on the host alone: one `Sequence` per
//!   sequence of a step, which names its `past` cached tokens and a `Table` for each cache. The
//!   `to_device` of that `Metadata` places it in one transfer.
//! - A root's `forward(device, input, metadata, caches)` takes the token IDs of the call's rows as
//!   an `Input` and returns the rows the sequences keep. It waits for no transfer, so a framework
//!   prepares a step while the device runs the one before it.
//! - A root's `spec` is a `Spec`: its architecture, precision and the limits of a call, with a
//!   `cache.Spec` for each cache its calls take. The submodule `cache` holds those caches.

use super::ModelMemory;
use crate::Error;
use crate::checkpoint::Checkpoint;
use crate::tensor::{Element, Tensor};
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
use sequence::{Keep, Mask, Position, Sequence};
use spec::{AdapterLimits, Spec};

pyo3_stub_gen::reexport_module_members!("furiosa_opt_models.decoder" from "furiosa_opt_models.decoder.cache"; "Cache");

/// Adds the classes of a call, the spec classes and `Cache` to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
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

/// A decoder root, whose calls return what `$run` says.
macro_rules! decoder {
    ($(#[$meta:meta])* $class:ident: $kind:literal, $(#[$run:meta])*) => {
        root! {
            $(#[$meta])*
            $class {
                /// Select and validate a model from `checkpoint`'s config and options, reading no
                /// weights and opening no device.
                ///
                /// Raises:
                ///     ValueError: The config names no architecture, no listed model serves the
                ///         checkpoint, or an option value is invalid.
                ///     NotImplementedError: The checkpoint serves another root, or the registry
                ///         refuses the architecture or a requested option.
                #[new]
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
                    let model = models::$class::<models::host::Storage>::new(&checkpoint.0, options)?;
                    Ok(Self(ModelMemory::stored($kind, model)))
                }

                /// Capabilities and compiled limits of this model, and the labels of a classifier.
                #[getter]
                fn spec(&self, py: Python<'_>) -> Spec {
                    match_memory!(self.0.read(py), model => Spec(model.spec().clone()))
                }

                /// Validate `checkpoint`, a PEFT LoRA checkpoint whose config is its
                /// `adapter_config.json`, as an adapter this model's calls run with.
                ///
                /// Raises:
                ///     ValueError: The configuration is malformed.
                ///     NotImplementedError: This model runs no adapters, or the configuration asks for
                ///         an update no term holds, such as DoRA, a bias or a rank past
                ///         `spec.adapters.rank`.
                #[gen_stub(override_return_type(type_repr = "Adapter[host.Storage]"))]
                fn adapter(&self, py: Python<'_>, checkpoint: Checkpoint) -> Result<Adapter, Error> {
                    let adapter =
                        match_memory!(self.0.read(py), model => model.adapter(&checkpoint.0));
                    Ok(Adapter::stored(adapter?))
                }

                /// Pack the call of `sequences` on `caches`, one for each of `spec.cache` in order, on
                /// the host alone: another call may run on the device meanwhile.
                ///
                /// Raises:
                ///     TypeError: This model is not in `device.Dram`.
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
            }
            $(#[$run])*
            ///
            /// Raises:
            ///     TypeError: This model is not in `device.Dram`, or `metadata` is not.
            ///     ValueError: The input or the caches do not fit the metadata, or the model, a cache
            ///         or a tensor lies on another device.
            ///     NotImplementedError: The input is one the model does not serve.
            ///     RuntimeError: The device refuses the call.
            fn forward(
                self, py, device, input, metadata, caches;
                input: &Input,
                #[gen_stub(override_type(type_repr = "decoder.Metadata[device.Dram]"))]
                metadata: &Metadata,
                #[gen_stub(override_type(type_repr = "collections.abc.Sequence[decoder.Cache]", imports = ("collections.abc",)))]
                caches: Vec<PyRefMut<'_, Cache>>,
            ) -> { Result<Tensor, Error> } as [type_repr = "Tensor[device.Dram]"] {
                metadata.run(py, self.0.placed()?, device, input, caches)
            }
        }
    };
}

decoder! {
    /// Base model root in the memory its type names, whose calls return hidden values.
    Decoder: "decoder",
    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the `caches` it was packed on, returning the kept rows' hidden values, `[rows, hidden]`
    /// BF16 in sequence order and then position order, once the device accepted the call; reading
    /// them waits for it.
}

decoder! {
    /// Causal language model root in the memory its type names, whose calls return greedy token IDs.
    CausalLM: "causal language model",
    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the `caches` it was packed on, returning the kept rows' greedy token IDs, one-dimensional
    /// I32 in sequence order and then position order, once the device accepted the call; reading
    /// them waits for it.
}

decoder! {
    /// Sequence classifier root in the memory its type names, whose calls return scores.
    Classifier: "sequence classifier",
    /// Run the call `metadata` describes on `input`, which holds its sequences' rows in turn, and
    /// on the `caches` it was packed on, returning `[rows, columns]` FP32 scores of the kept rows
    /// with the label columns first once the device accepted the call; reading them waits for it.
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
