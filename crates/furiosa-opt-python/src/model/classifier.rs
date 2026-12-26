//! Sequence classifier root (`Classifier`): a decoder that scores batches on a cache.

use super::decoder::decoder_options;
use super::{Checkpoint, ClassifierModel, ModelMemory};
use crate::Error;
use crate::decoder::{self, AdapterSpec, Batch, Cache, CacheSpec, Output};
use crate::tensor::{Device, Element, Tensor};
use furiosa_opt_models as models;
use pyo3::prelude::*;
use pyo3::types::PyRange;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

/// Sequence classifier root (`Classifier[Storage]`, `Classifier[Host]`, or `Classifier[Hbm]`):
/// validates config in `Storage`, stages weights in `Host`, loads weights via `to_hbm(device)`,
/// and scores batches via `forward` or `__call__` in `Hbm`.
#[gen_stub_pyclass]
#[pyclass(frozen, generic, module = "engine")]
pub(crate) struct Classifier(ModelMemory<ClassifierModel>);

#[gen_stub_pymethods]
#[pymethods]
impl Classifier {
    /// Select and validate a sequence classifier from `checkpoint`'s config and options in
    /// `Storage`, reading no weights and opening no device.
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
    #[gen_stub(override_return_type(type_repr = "Classifier[Storage]"))]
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
        let inner = models::Classifier::<models::Storage>::open(&checkpoint.0, opts)?;
        Ok(Self(ModelMemory::Storage(inner)))
    }

    /// The upstream architecture name the sequence classifier implements.
    #[getter]
    fn architecture(&self, py: Python<'_>) -> &'static str {
        self.0.with_config(py, |config| config.architecture)
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self, py: Python<'_>) -> &'static str {
        self.0.with_config(py, |config| config.size)
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self, py: Python<'_>) -> Element {
        self.0.with_config(py, |config| Element(config.precision))
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.chips)
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self, py: Python<'_>) -> Element {
        self.0.with_config(py, |config| Element(config.kv_cache))
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self, py: Python<'_>) -> CacheSpec {
        self.0.with_config(py, CacheSpec::of)
    }

    /// Positions a sequence reaches at most: the context the model attends.
    #[getter]
    fn window(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.limits.window)
    }

    /// Rows of one call at most, across its sequences.
    #[getter]
    fn rows(&self, py: Python<'_>) -> usize {
        self.0.with_config(py, |config| config.limits.rows)
    }

    /// Multi-row sequences per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self, py: Python<'_>) -> Option<usize> {
        self.0.with_config(py, |config| config.limits.prompt_slots)
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self, py: Python<'_>) -> Output {
        self.0.with_config(py, |config| config.output.into())
    }

    /// Number of score labels.
    #[getter]
    fn num_labels(&self, py: Python<'_>) -> usize {
        self.0
            .with_config(py, |config| config.num_labels)
            .expect("classifier has num_labels")
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self, py: Python<'_>) -> Option<AdapterSpec> {
        self.0.adapters(py)
    }

    /// Stage this sequence classifier's weights from `Storage` or download them from `Hbm` into
    /// host memory.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in `Host`.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[Host]"))]
    fn to_host(&self, py: Python<'_>) -> Result<Self, Error> {
        self.0.to_host(py).map(Self)
    }

    /// Load this sequence classifier's weights from `Storage` or `Host` into HBM of `device`.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is already in HBM.
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[Hbm]"))]
    fn to_hbm(&self, py: Python<'_>, device: &Device) -> Result<Self, Error> {
        self.0.to_hbm(py, device).map(Self)
    }

    /// Build a new sequence classifier in the same memory replacing leaves present in `delta` and
    /// sharing untouched leaves zero-copy.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed or incomplete.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "Classifier[_M]"))]
    fn replace(&self, py: Python<'_>, delta: &Checkpoint) -> Result<Self, Error> {
        self.0.replace(py, delta).map(Self)
    }

    /// Overwrite this sequence classifier's weights in place from `delta`.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is in `Storage`; load to `Host` or `Hbm` first.
    ///     ValueError: A delta tensor is malformed, incomplete, or shared with another handle.
    ///     RuntimeError: The device fails.
    fn overwrite(&self, py: Python<'_>, delta: &Checkpoint) -> Result<(), Error> {
        self.0.overwrite(py, delta)
    }

    /// Run `batch` on `cache`, returning `[rows, columns]` FP32 scores with the label columns
    /// first once the device accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     TypeError: This sequence classifier is not in `Hbm`; call `to_hbm(device)` first.
    ///     ValueError: The batch breaks a rule of the call, exceeds `AdapterSpec.SLOTS` distinct
    ///         adapters, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: The batch asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn forward(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        let (inner, context) = self.0.hbm()?;
        decoder::forward_with(py, inner, context, cache, batch, models::Classifier::model)
    }

    /// Alias for `forward(cache, batch)`.
    #[gen_stub(override_return_type(type_repr = "Tensor[Hbm]"))]
    fn __call__(&self, py: Python<'_>, cache: &Cache, batch: &Batch) -> Result<Tensor, Error> {
        self.forward(py, cache, batch)
    }
}
