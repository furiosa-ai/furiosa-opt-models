//! Checkpoints, stateless executables (`Decoder`, `Encoder`), and device `Weights`.
//!
//! A framework opens a `Checkpoint`, constructs a stateless `Decoder` or `Encoder` from config and
//! keyword options without a device (refused choices raise before any weight is read), then calls
//! `load(checkpoint, device)` to load `Weights` into HBM and borrows those weights on each call.

use super::decoder::{
    self, Adapter, AdapterSpec, Cache, CacheSpec, Output, Request, ScheduledInputRowTuple,
    ScheduledSequenceTuple, TokenFramingTuple,
};
use super::encoder::{Audio, Image};
use super::tensor::{Device, Element, HbmTensor};
use super::{Context, Error, Shared};
use furiosa_opt_engine as engine;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyAny, PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, PoisonError};

pub(super) mod minimax_h3;

/// The tensors of a checkpoint directory, mapped or read into host memory, and the config of its
/// model.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Checkpoint(pub(super) engine::Checkpoint);

#[gen_stub_pymethods]
#[pymethods]
impl Checkpoint {
    /// Map the checkpoint's indexed weights and configuration at `path`, including pipeline
    /// components, with `config` as the model's config when it is given.
    ///
    /// Raises:
    ///     ValueError: The config or a file is malformed, or two files hold one tensor.
    ///     OSError: A file cannot be read.
    #[new]
    #[pyo3(signature = (path, config=None))]
    fn new(
        py: Python<'_>,
        path: PathBuf,
        #[gen_stub(override_type(type_repr = "dict[str, typing.Any] | None", imports = ("typing",)))]
        config: Option<&Bound<'_, PyAny>>,
    ) -> Result<Self, Error> {
        // Python's `json` spells an infinite float as a bare `Infinity`, as the reader expects.
        let config = match config {
            Some(config) => {
                let text: String = py
                    .import("json")?
                    .call_method1("dumps", (config,))?
                    .extract()?;
                let parsed = engine::Checkpoint::parse_config(text.as_bytes());
                Some(parsed.map_err(|error| PyValueError::new_err(format!("config: {error}")))?)
            }
            None => None,
        };
        Ok(Self(py.detach(|| engine::Checkpoint::new(path, config))?))
    }

    /// This checkpoint with every tensor copied into host memory, where neither the page cache's
    /// eviction nor a later change to its files reaches them.
    fn read(&self, py: Python<'_>) -> Self {
        Self(py.detach(|| self.0.read()))
    }
}

/// Model weights loaded into HBM on a `Device`; dropping frees their device storage.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(crate) struct Weights {
    pub(crate) inner: Arc<engine::Weights>,
    pub(crate) context: Shared,
}

/// A stateless decoder executable selected from a checkpoint's config: what its calls hold and
/// return, the adapters they run with, `load` for HBM `Weights`, and `forward` on a cache.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Decoder {
    inner: engine::Decoder,
}

#[gen_stub_pymethods]
#[pymethods]
impl Decoder {
    /// Select and validate a decoder implementation from `checkpoint`'s config and options,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed model serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture or a requested option.
    #[expect(
        clippy::too_many_arguments,
        reason = "Each decoder option has its own Python keyword."
    )]
    #[new]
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
        output=None,
    ))]
    fn new(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        kv_cache: Option<Element>,
        architecture: Option<String>,
        #[gen_stub(override_type(type_repr = "range | None"))] layers: Option<&Bound<'_, PyRange>>,
        batch_invariant: bool,
        quantization: Option<String>,
        adapters: bool,
        output: Option<Output>,
    ) -> Result<Self, Error> {
        let mut opts = engine::decoder::Options::new();
        if let Some(chips) = chips {
            opts = opts.chips(chips)?;
        }
        if let Some(dtype) = kv_cache {
            opts = opts.kv_cache(dtype.0);
        }
        if let Some(name) = architecture {
            opts = opts.architecture(&name)?;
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
        if let Some(output) = output {
            opts = opts.output(output.into());
        }
        let inner = engine::Decoder::new(&checkpoint.0, opts)?;
        Ok(Self { inner })
    }

    /// The upstream architecture name the decoder implements.
    #[getter]
    fn architecture(&self) -> &'static str {
        self.inner.architecture()
    }

    /// The checkpoint's size, as the hub spells it, such as `0.6B`.
    #[getter]
    fn size(&self) -> &'static str {
        self.inner.size()
    }

    /// The dtype of the projection weights.
    #[getter]
    fn precision(&self) -> Element {
        Element(self.inner.precision())
    }

    /// The chips the model runs on.
    #[getter]
    fn chips(&self) -> usize {
        self.inner.chips()
    }

    /// The dtype the cache stores keys and values in.
    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.inner.kv_cache())
    }

    /// The cache the model's calls read.
    #[getter]
    fn cache(&self) -> CacheSpec {
        CacheSpec::of(&self.inner)
    }

    /// Positions a request reaches at most: the context the model attends.
    #[getter]
    fn window(&self) -> usize {
        self.inner.limits().window
    }

    /// Rows of one call at most, across its requests.
    #[getter]
    fn rows(&self) -> usize {
        self.inner.limits().rows
    }

    /// Multi-row requests per call, or None when only the row budget applies.
    #[getter]
    fn prompt_slots(&self) -> Option<usize> {
        self.inner.limits().prompt_slots
    }

    /// What a call returns of each kept row.
    #[getter]
    fn output(&self) -> Output {
        self.inner.output().into()
    }

    /// The LoRA adapters the model's calls run with, or `None` for a model that runs none.
    #[getter]
    fn adapters(&self) -> Option<AdapterSpec> {
        AdapterSpec::of(&self.inner)
    }

    /// Load this decoder's weights strictly from `checkpoint` into HBM of `device`.
    ///
    /// Raises:
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    fn load(
        &self,
        py: Python<'_>,
        checkpoint: &Checkpoint,
        device: &Device,
    ) -> Result<Weights, Error> {
        let inner = py.detach(|| {
            let mut context = device.0.lock().unwrap_or_else(PoisonError::into_inner);
            self.inner.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Weights {
            inner: Arc::new(inner),
            context: device.0.clone(),
        })
    }

    /// The rows `requests` keep, in request order and then position order, as `output` names
    /// them: one-dimensional I32 token IDs, `[rows, hidden]` BF16 hidden values or
    /// `[rows, columns]` FP32 scores with the label columns first. They are returned once the
    /// device accepted the call; reading them waits for it. A request with an `adapter` runs with
    /// that slot of `adapters`, a list of at most `AdapterSpec.SLOTS`.
    ///
    /// Raises:
    ///     ValueError: A request breaks a rule of the call, names an empty slot, `weights` were
    ///         loaded for another model, or a cache, tensor or adapter lies on another device.
    ///     NotImplementedError: A request asks for what the model does not serve.
    ///     RuntimeError: The device refuses the call.
    #[pyo3(signature = (weights, cache, requests, adapters=None))]
    fn forward(
        &self,
        py: Python<'_>,
        weights: &Weights,
        cache: &Cache,
        requests: Vec<PyRef<'_, Request>>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[decoder.Adapter | None] | None",
            imports = ("collections.abc",)
        ))]
        adapters: Option<Vec<Option<PyRef<'_, Adapter>>>>,
    ) -> Result<Py<HbmTensor>, Error> {
        decoder::forward(
            py,
            &self.inner,
            weights,
            cache,
            requests,
            adapters.unwrap_or_default(),
        )
    }
    /// Plan one frontend batch, split it by decoder row and prompt-slot limits, and submit all
    /// slices in one Python/Rust call. Each `scheduled_row` names a local sequence index, position,
    /// chunk-final marker, token-source index and source row. Each `sequence_input` names its cache
    /// blocks and adapter slot. Device token sources must already contain nonnegative I32 IDs
    /// below the model vocabulary; the engine does not read their values before launch. Optional
    /// host token IDs are validated and uploaded in this call;
    /// their source index follows `token_sources`. Optional framing is checked before submission.
    /// Each result exposes its `submission`, half-open `input_rows` range and indexes of retained
    /// output rows in the original frontend batch.
    #[pyo3(signature = (weights, *, token_sources, scheduled_rows, sequence_inputs, keep_all_rows, cache, host_token_ids=None, vocabulary_size=None, token_framing=None, adapters=None))]
    #[gen_stub(override_return_type(type_repr = "list[decoder.ScheduledBatchResult]"))]
    fn forward_scheduled_batch(
        &self,
        py: Python<'_>,
        weights: &Weights,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[HbmTensor | decoder.Submission]",
            imports = ("collections.abc",)
        ))]
        token_sources: Vec<Py<PyAny>>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[furiosa_opt_engine.frontend.ScheduledInputRow]",
            imports = ("collections.abc", "furiosa_opt_engine.frontend")
        ))]
        scheduled_rows: Vec<ScheduledInputRowTuple>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[furiosa_opt_engine.frontend.ScheduledSequence]",
            imports = ("collections.abc", "furiosa_opt_engine.frontend")
        ))]
        sequence_inputs: Vec<ScheduledSequenceTuple>,
        keep_all_rows: bool,
        cache: &decoder::Cache,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int] | None", imports = ("collections.abc",)))]
        host_token_ids: Option<Vec<i64>>,
        vocabulary_size: Option<usize>,
        #[gen_stub(override_type(
            type_repr = "furiosa_opt_engine.frontend.TokenFraming | None",
            imports = ("furiosa_opt_engine.frontend",)
        ))]
        token_framing: Option<TokenFramingTuple>,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[decoder.Adapter | None] | None",
            imports = ("collections.abc",)
        ))]
        adapters: Option<Vec<Option<PyRef<'_, decoder::Adapter>>>>,
    ) -> Result<Vec<Py<decoder::ScheduledBatchResult>>, Error> {
        decoder::forward_scheduled_batch(
            py,
            &self.inner,
            weights,
            &weights.context,
            cache,
            token_sources,
            scheduled_rows,
            sequence_inputs,
            keep_all_rows,
            host_token_ids,
            vocabulary_size,
            token_framing,
            adapters.unwrap_or_default(),
        )
    }
}

/// A stateless media encoder executable selected from a checkpoint's config: `load` for HBM
/// `Weights`, and each supported modality mapped to rows of the model's output width.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Encoder {
    inner: engine::Encoder,
}

#[gen_stub_pymethods]
#[pymethods]
impl Encoder {
    /// Select and validate a media encoder implementation from `checkpoint`'s config and options,
    /// reading no weights and opening no device.
    ///
    /// Raises:
    ///     ValueError: The config names no listed architecture, no listed encoder serves the
    ///         checkpoint, or an option value is invalid.
    ///     NotImplementedError: The registry refuses the architecture or a requested option.
    #[new]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn new(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let mut opts = engine::encoder::Options::new();
        if let Some(chips) = chips {
            opts = opts.chips(chips)?;
        }
        if let Some(name) = architecture {
            opts = opts.architecture(&name)?;
        }
        let inner = engine::Encoder::new(&checkpoint.0, opts)?;
        Ok(Self { inner })
    }

    /// The number of BF16 values in each image or video patch row, if this model embeds vision.
    #[getter]
    fn vision_input_width(&self) -> Option<usize> {
        self.inner.vision_input_width()
    }

    /// The number of BF16 values in each audio frame, if this model embeds audio.
    #[getter]
    fn audio_input_width(&self) -> Option<usize> {
        self.inner.audio_input_width()
    }

    /// The number of BF16 values in each output row.
    #[getter]
    fn output_width(&self) -> usize {
        self.inner.output_width()
    }

    /// Load this encoder's weights strictly from `checkpoint` into HBM of `device`.
    ///
    /// Raises:
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    fn load(
        &self,
        py: Python<'_>,
        checkpoint: &Checkpoint,
        device: &Device,
    ) -> Result<Weights, Error> {
        let inner = py.detach(|| {
            let mut context = device.0.lock().unwrap_or_else(PoisonError::into_inner);
            self.inner.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Weights {
            inner: Arc::new(inner),
            context: device.0.clone(),
        })
    }

    /// The rows of each of `images`, `[patches, width]` BF16 in order, returned once the device
    /// accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     ValueError: A patch is not of the model's features, a position is outside those the
    ///         model places, `weights` were loaded for another model, or a tensor lies on another
    ///         device.
    ///     NotImplementedError: This model does not embed vision.
    ///     RuntimeError: The device refuses the call.
    fn vision(
        &self,
        py: Python<'_>,
        weights: &Weights,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Image]", imports = ("collections.abc",)))]
        images: Vec<PyRef<'_, Image>>,
    ) -> Result<Vec<HbmTensor>, Error> {
        let images = (images.iter())
            .map(|image| image.on(&weights.context))
            .collect::<Result<Vec<_>, Error>>()?;
        let rows = py.detach(|| {
            let mut shared = weights
                .context
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.inner.vision(device, &weights.inner, &images))
        })?;
        Ok(Self::tensors(rows, &weights.context))
    }

    /// The rows of each of `clips`, `[frames, width]` BF16 in order, returned once the device
    /// accepted the call; reading them waits for it.
    ///
    /// Raises:
    ///     ValueError: A frame is not of the model's samples, `weights` were loaded for another
    ///         model, or a tensor lies on another device.
    ///     NotImplementedError: This model does not embed audio.
    ///     RuntimeError: The device refuses the call.
    fn audio(
        &self,
        py: Python<'_>,
        weights: &Weights,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[encoder.Audio]", imports = ("collections.abc",)))]
        clips: Vec<PyRef<'_, Audio>>,
    ) -> Result<Vec<HbmTensor>, Error> {
        let clips = (clips.iter())
            .map(|clip| clip.on(&weights.context))
            .collect::<Result<Vec<_>, Error>>()?;
        let rows = py.detach(|| {
            let mut shared = weights
                .context
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.inner.audio(device, &weights.inner, &clips))
        })?;
        Ok(Self::tensors(rows, &weights.context))
    }
}

impl Encoder {
    /// Each of a call's `rows` as a tensor on the device of `context`.
    fn tensors(rows: Vec<engine::decoder::HbmTensor>, context: &Shared) -> Vec<HbmTensor> {
        (rows.into_iter())
            .map(|rows| HbmTensor {
                buffer: rows.buffer,
                shape: rows.shape,
                dtype: rows.dtype,
                context: context.clone(),
                completion: None,
            })
            .collect()
    }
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

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyDict;

    /// A config that Python's `json` writes with a `NaN` is refused with `ValueError` and where it
    /// stops parsing, and loaded layers are a range of consecutive ones: another step or a negative
    /// bound is refused with `ValueError`.
    #[test]
    fn refuses_configs_and_layers_it_cannot_read() {
        Python::initialize();
        Python::attach(|py| {
            let scope = PyDict::new(py);
            let classes = [
                ("Checkpoint", py.get_type::<Checkpoint>()),
                ("Decoder", py.get_type::<Decoder>()),
            ];
            for (name, class) in classes {
                scope.set_item(name, class).unwrap();
            }
            let code = c"
checkpoint = Checkpoint('.', {
    'architectures': ['Qwen3ForCausalLM'],
    'hidden_size': 1024,
    'intermediate_size': 3072,
    'num_hidden_layers': 28,
    'num_attention_heads': 16,
    'num_key_value_heads': 8,
    'head_dim': 128,
    'vocab_size': 151936,
    'rms_norm_eps': 1e-6,
    'max_position_embeddings': 40960,
    'rope_scaling': None,
    'rope_theta': 1000000,
    'tie_word_embeddings': True,
    'use_sliding_window': False,
    'attention_bias': False,
})
cases = (
    (lambda: Checkpoint('.', {'a': float('nan')}), 'config: expected value at line 1 column 7'),
    (lambda: Decoder(checkpoint, layers=range(0, 4, 2)), 'layers are a range of consecutive layers'),
    (lambda: Decoder(checkpoint, layers=range(-1, 2)), 'layers are a range of consecutive layers'),
    (lambda: Decoder(checkpoint, layers=range(0, -1)), 'layers are a range of consecutive layers'),
)
for refused, reason in cases:
    try:
        refused()
    except ValueError as error:
        assert str(error) == reason, error
    else:
        raise AssertionError(reason)
Decoder(checkpoint)
try:
    Decoder(checkpoint, layers=range(2, 4))
except NotImplementedError as error:
    assert str(error) == 'layers: unsupported, every implementation loads whole', error
else:
    raise AssertionError('partial layer loading must be refused as unsupported')
";
            py.run(code, Some(&scope), None).unwrap();
        });
    }
}
