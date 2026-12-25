//! Checkpoints, stateless executables (`Decoder`, `Encoder`), and device `Weights`.
//!
//! A framework opens a `Checkpoint`, constructs a stateless `Decoder` or `Encoder` from config and
//! keyword options without a device (refused choices raise before any weight is read), then calls
//! `load(checkpoint, device)` to load `Weights` into HBM and borrows those weights on each call.

use super::decoder::{self, Adapter, AdapterSpec, Cache, CacheSpec, Output, Request};
use super::encoder::{Audio, Image};
use super::tensor::{Device, Element, HbmTensor};
use super::{Context, Error, Shared};
use furiosa_opt_engine as engine;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyRange, PyRangeMethods};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::{Arc, PoisonError};

pub(super) mod minimax_h3;
pub(super) mod qwen3_tts;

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
    pub(crate) inner: Arc<engine::Decoder>,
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
        let inner = Arc::new(engine::Decoder::new(&checkpoint.0, opts)?);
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

    /// Number of score labels of `weights`, loaded by this decoder's `load`, or `None` when it has
    /// no sequence score head: the count is the loaded head's, as the config alone does not say it.
    ///
    /// Raises:
    ///     ValueError: `weights` were loaded for another model.
    fn num_labels(&self, weights: &Weights) -> Result<Option<usize>, Error> {
        Ok(self.inner.num_labels(&weights.inner)?)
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
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            self.inner.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Weights {
            inner: Arc::new(inner),
            context: device.shared.clone(),
        })
    }

    /// The rows `requests` keep, in request order and then position order, as `output` names
    /// them: one-dimensional I32 token IDs, `[rows, hidden]` BF16 hidden values or
    /// `[rows, 256]` FP32 score storage, whose first `num_labels` columns are the labels and whose
    /// remaining columns are unspecified. They are returned once the device accepted the call;
    /// reading them waits for it. A request with an `adapter` runs with that slot of `adapters`, a
    /// list of at most `AdapterSpec.SLOTS`.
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
    ) -> Result<HbmTensor, Error> {
        decoder::forward(
            py,
            &self.inner,
            weights,
            cache,
            requests,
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
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            self.inner.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Weights {
            inner: Arc::new(inner),
            context: device.shared.clone(),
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
                opaque: rows.opaque,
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

/// A stateless speech decoder executable selected from a checkpoint's config: `load` for HBM
/// `Weights`, and `decode`/`decode_batch` turning codec frames into 24 kHz FP32 waveform samples.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine")]
pub(super) struct Vocoder {
    inner: engine::Vocoder,
}

#[gen_stub_pymethods]
#[pymethods]
impl Vocoder {
    /// Select and validate a speech decoder implementation from `checkpoint`'s config and options,
    /// reading no weights and opening no device.
    #[new]
    #[pyo3(signature = (checkpoint, *, chips=None, architecture=None))]
    fn new(
        checkpoint: &Checkpoint,
        chips: Option<usize>,
        architecture: Option<String>,
    ) -> Result<Self, Error> {
        let mut opts = engine::speech::Options::new();
        if let Some(chips) = chips {
            opts = opts.chips(chips)?;
        }
        if let Some(name) = architecture {
            opts = opts.architecture(&name)?;
        }
        let inner = engine::Vocoder::new(&checkpoint.0, opts)?;
        Ok(Self { inner })
    }

    #[getter]
    fn architecture(&self) -> &'static str {
        self.inner.architecture()
    }

    #[getter]
    fn size(&self) -> &'static str {
        self.inner.size()
    }

    #[getter]
    fn precision(&self) -> Element {
        Element(self.inner.precision())
    }

    #[getter]
    fn chips(&self) -> usize {
        self.inner.chips()
    }

    /// The codebooks of a frame.
    #[getter]
    fn groups(&self) -> usize {
        self.inner.groups()
    }

    /// The entries of each codebook.
    #[getter]
    fn entries(&self) -> usize {
        self.inner.entries()
    }

    /// The samples a frame decodes into.
    #[getter]
    fn samples(&self) -> usize {
        self.inner.samples()
    }

    /// The samples a second holds.
    #[getter]
    fn rate(&self) -> usize {
        self.inner.rate()
    }

    /// Load this vocoder's weights strictly from `checkpoint` into HBM of `device`.
    fn load(
        &self,
        py: Python<'_>,
        checkpoint: &Checkpoint,
        device: &Device,
    ) -> Result<Weights, Error> {
        let inner = py.detach(|| {
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            self.inner.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Weights {
            inner: Arc::new(inner),
            context: device.shared.clone(),
        })
    }

    /// The samples of `codes`, one row of `groups` codebook entries a frame, as FP32 at `rate`:
    /// `samples` a frame, returned on the host once the device decoded them.
    #[pyo3(signature = (weights, codes, *, context = 0))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn decode(
        &self,
        py: Python<'_>,
        weights: &Weights,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        codes: Vec<Vec<i32>>,
        context: usize,
    ) -> Result<Py<PyAny>, Error> {
        let groups = self.inner.groups();
        if codes.iter().any(|frame| frame.len() != groups) {
            return Err(
                PyValueError::new_err(format!("a frame holds {groups} codebook entries")).into(),
            );
        }
        let flat: Vec<i32> = codes.into_iter().flatten().collect();
        let samples = py.detach(|| {
            let mut shared = weights
                .context
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(
                self.inner
                    .decode_context(device, &weights.inner, &flat, context),
            )
        })?;
        Ok(numpy::IntoPyArray::into_pyarray(samples, py)
            .into_any()
            .unbind())
    }

    /// Decodes a batch of `(codes, context)` clips, packing eligible <=64-frame pairs into shared
    /// `PreTransformer2x64` + upsample passes to halve front-end overhead per clip.
    #[gen_stub(override_return_type(type_repr = "list[numpy.typing.NDArray[numpy.float32]]", imports = ("numpy", "numpy.typing")))]
    fn decode_batch(
        &self,
        py: Python<'_>,
        weights: &Weights,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[collections.abc.Sequence[collections.abc.Sequence[int]], int]]", imports = ("collections.abc",)))]
        items: Vec<(Vec<Vec<i32>>, usize)>,
    ) -> Result<Vec<Py<PyAny>>, Error> {
        let groups = self.inner.groups();
        let mut flats: Vec<(Vec<i32>, usize)> = Vec::with_capacity(items.len());
        for (codes, context) in items {
            if codes.iter().any(|frame| frame.len() != groups) {
                return Err(PyValueError::new_err(format!(
                    "a frame holds {groups} codebook entries"
                ))
                .into());
            }
            flats.push((codes.into_iter().flatten().collect(), context));
        }
        let waves = py.detach(|| {
            let refs: Vec<(&[i32], usize)> = flats
                .iter()
                .map(|(flat, ctx)| (flat.as_slice(), *ctx))
                .collect();
            let mut shared = weights
                .context
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.inner.decode_batch(device, &weights.inner, &refs))
        })?;
        Ok(waves
            .into_iter()
            .map(|samples| {
                numpy::IntoPyArray::into_pyarray(samples, py)
                    .into_any()
                    .unbind()
            })
            .collect())
    }
}
