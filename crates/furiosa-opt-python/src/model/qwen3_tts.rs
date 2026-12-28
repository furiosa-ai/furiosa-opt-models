//! The Qwen3-TTS classes: `PreparedFrames`, `Speaker`, `SpeakerEncoder`, and `SpeechEncoder`.
//! The speech tokenizer's decoder loads as an `engine.Vocoder` of the `Qwen3TTSCode2Wav`
//! architecture.

use super::{Checkpoint, Decoder, Weights};
use crate::decoder::{Adapter, Cache, CacheSpec, Output, Request};
use crate::tensor::{Device, Element, HbmTensor};
use crate::{Context, Error, Shared};
use furiosa_opt_engine as engine;
use furiosa_opt_engine::decoder::{self, Speaking};
use furiosa_opt_engine::speech::encoder as encoding;
use furiosa_opt_engine::speech::speaker as speaking;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::speaker;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::{self, codec};
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::{AxisName, HbmBuffer};
use numpy::PyArrayMethods;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyType};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::io;
use std::sync::{Arc, PoisonError};

/// Adds the Qwen3-TTS classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedFrames>()?;
    module.add_class::<Speaker>()?;
    module.add_class::<SpeakerEncoder>()?;
    module.add_class::<SpeechEncoder>()
}

/// Per-call talker hidden state returned by `Speaker.forward` and consumed once by `Speaker.frames`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct PreparedFrames {
    inner: Arc<decoder::PreparedFrames>,
    context: Shared,
}

/// vLLM-Omni's `Qwen3TTSTalkerForConditionalGeneration`, loaded on a device: the talker, its
/// codec head and its code predictor, and the tables and projection its input rows read. A call
/// returns each kept row's FP32 scores of its frame's first entry, `[rows, 3328]`, together with
/// its typed `PreparedFrames` state; every input row is an override the caller builds with `text`,
/// `codec`, `add` and `frame_rows`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct Speaker {
    decoder: Arc<engine::Decoder>,
    weights: Arc<engine::Weights>,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl Speaker {
    /// Load Qwen3-TTS's talker and code predictor from `checkpoint` onto `device`.
    #[new]
    fn new(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let opts =
            decoder::Options::new().architecture("Qwen3TTSTalkerForConditionalGeneration")?;
        let dec = engine::Decoder::new(&checkpoint.0, opts)?;
        let weights = py.detach(|| {
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            dec.load(&mut context.device, &checkpoint.0)
        })?;
        Ok(Self {
            decoder: Arc::new(dec),
            weights: Arc::new(weights),
            context: device.shared.clone(),
        })
    }

    /// Wrap an already loaded `Qwen3TTSTalkerForConditionalGeneration` `decoder` and its `weights`.
    #[classmethod]
    fn from_loaded(
        _cls: &Bound<'_, PyType>,
        decoder: &Decoder,
        weights: &Weights,
    ) -> Result<Self, Error> {
        let _ = Speaking::from_weights(&weights.inner)?;
        Ok(Self {
            decoder: decoder.inner.clone(),
            weights: weights.inner.clone(),
            context: weights.context.clone(),
        })
    }

    #[getter]
    fn architecture(&self) -> &'static str {
        self.decoder.architecture()
    }

    #[getter]
    fn size(&self) -> &'static str {
        self.decoder.size()
    }

    #[getter]
    fn precision(&self) -> Element {
        Element(self.decoder.precision())
    }

    #[getter]
    fn chips(&self) -> usize {
        self.decoder.chips()
    }

    #[getter]
    fn kv_cache(&self) -> Element {
        Element(self.decoder.kv_cache())
    }

    #[getter]
    fn cache(&self) -> CacheSpec {
        CacheSpec::of(&self.decoder)
    }

    #[getter]
    fn window(&self) -> usize {
        self.decoder.limits().window
    }

    #[getter]
    fn rows(&self) -> usize {
        self.decoder.limits().rows
    }

    #[getter]
    fn output(&self) -> Output {
        self.decoder.output().into()
    }

    /// Run `requests` on `cache` using this speaker's loaded weights, returning `(scores, prepared)`.
    #[pyo3(signature = (requests, cache, adapters=None))]
    fn forward(
        &self,
        py: Python<'_>,
        requests: Vec<PyRef<'_, Request>>,
        cache: &Cache,
        #[gen_stub(override_type(
            type_repr = "collections.abc.Sequence[decoder.Adapter | None] | None",
            imports = ("collections.abc",)
        ))]
        adapters: Option<Vec<Option<PyRef<'_, Adapter>>>>,
    ) -> Result<(HbmTensor, PreparedFrames), Error> {
        if !Arc::ptr_eq(&cache.context, &self.context) {
            return Err(PyValueError::new_err("the cache lies on another device").into());
        }
        if adapters
            .as_ref()
            .is_some_and(|list| list.iter().any(Option::is_some))
        {
            return Err(PyValueError::new_err("Qwen3-TTS speaker takes no adapter").into());
        }
        let speaking = Speaking::from_weights(&self.weights)?;
        let requests = (requests.iter())
            .map(|request| request.on(&self.context))
            .collect::<Result<Vec<_>, Error>>()?;
        let tiling = self.decoder.tiling();
        let output = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.forward(device, &cache.inner, &requests, tiling))
        })?;
        let scores = HbmTensor {
            buffer: output.scores.buffer,
            shape: output.scores.shape,
            dtype: output.scores.dtype,
            context: self.context.clone(),
        };
        let prepared = PreparedFrames {
            inner: Arc::new(output.prepared),
            context: self.context.clone(),
        };
        Ok((scores, prepared))
    }

    /// The frames belonging to `prepared` whose first entries are `firsts`, one each in kept order:
    /// `[rows, 16]` I32 on the host, the other fifteen entries drawn from the code
    /// predictor's FP32 scores, the predictor fed the row's hidden values and the entries before.
    /// A draw is the first highest at `temperature` 0, else from the softmax over `temperature`
    /// of the `top_k` highest (all at 0) and of those the fewest whose mass reaches `top_p`; each
    /// row draws from its seed of `seeds`. A call's frames are given once.
    ///
    /// Raises:
    ///     ValueError: `prepared` does not belong to this speaker, its frame state was already
    ///         consumed, `firsts` or `seeds` has another count than its kept rows, or a first
    ///         entry or sampling parameter is out of range.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (prepared, firsts, seeds, temperature = 0.0, top_k = 0, top_p = 1.0))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn frames(
        &self,
        py: Python<'_>,
        prepared: PyRef<'_, PreparedFrames>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        firsts: Vec<i32>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        seeds: Vec<u64>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        if !Arc::ptr_eq(&prepared.context, &self.context) {
            return Err(PyValueError::new_err("prepared frames lie on another device").into());
        }
        let sampling = decoder::Sampling::new(temperature, top_k, top_p)?;
        let prepared = prepared.inner.clone();
        let frames = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.frames(device, &prepared, &firsts, sampling, &seeds))
        })?;
        let rows = frames.len();
        let flat: Vec<i32> = frames.into_iter().flatten().collect();
        let array = numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::front::GROUPS])?;
        Ok(array.into_any().unbind())
    }

    /// The talker's input rows after `frames`, one a frame: its sixteen entries' table rows summed
    /// in FP32 and rounded once to BF16, then the BF16 text row of `texts` at its index added, as
    /// Transformers sums them; `[rows, 2048]` BF16. At most 16 frames.
    ///
    /// Raises:
    ///     ValueError: The counts differ or exceed 16, an entry lies outside its codebook, or a
    ///         text row is not one BF16 row of 2048 on this device.
    ///     RuntimeError: The device fails.
    fn frame_rows(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        frames: Vec<Vec<i32>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.HbmTensor]", imports = ("collections.abc",)))]
        texts: Vec<PyRef<'_, HbmTensor>>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let frames = (frames.into_iter())
            .map(|frame| {
                <[i32; codec::front::GROUPS]>::try_from(frame).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "a frame holds sixteen entries")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let texts = (texts.iter())
            .map(|text| row(text, &self.context))
            .collect::<Result<Vec<_>, _>>()?;
        run(py, &self.context, async |device| {
            speaking.rows(device, &frames, &texts).await?.try_into()
        })
    }

    /// The talker's text rows of the text token IDs `ids`: `text_embedding`, then
    /// `text_projection`, `[rows, 2048]` BF16.
    ///
    /// Raises:
    ///     ValueError: An ID lies outside the text table.
    ///     RuntimeError: The device fails.
    fn text(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        ids: Vec<i32>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run(py, &self.context, async |device| {
            speaking.text(device, &ids).await?.try_into()
        })
    }

    /// The talker's codec table rows of `ids`, which a prompt's control rows read: `[rows, 2048]`
    /// BF16.
    ///
    /// Raises:
    ///     ValueError: An ID lies outside the talker's 3072 rows.
    ///     RuntimeError: The device fails.
    fn codec(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        ids: Vec<i32>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run(py, &self.context, async |device| {
            speaking.codec(device, &ids).await?.try_into()
        })
    }

    /// The rows of `pairs`, each the BF16 sum of its two rows, `None` zero, as Transformers adds a
    /// prompt's text and codec rows: `[rows, 2048]` BF16. A row is one BF16 row of 2048 on this
    /// device, as `text` and `codec` rows index.
    ///
    /// Raises:
    ///     ValueError: A row is not one BF16 row of 2048 on this device.
    ///     RuntimeError: The device fails.
    fn add(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[engine.HbmTensor | None, engine.HbmTensor | None]]", imports = ("collections.abc",)))]
        pairs: Vec<(Option<PyRef<'_, HbmTensor>>, Option<PyRef<'_, HbmTensor>>)>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let side = |tensor: &Option<PyRef<'_, HbmTensor>>| {
            tensor
                .as_ref()
                .map(|tensor| row(tensor, &self.context))
                .transpose()
        };
        let pairs = (pairs.iter())
            .map(|(left, right)| Ok((side(left)?, side(right)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        run(py, &self.context, async |device| {
            speaking.add(device, &pairs).await?.try_into()
        })
    }
}

/// The storage of `tensor`, one BF16 row of the talker's width on the device of `context`.
fn row(tensor: &HbmTensor, context: &Shared) -> Result<HbmBuffer, Error> {
    let width = qwen3_tts::Text::SIZE;
    let one = matches!(tensor.shape[..], [w] | [1, w] if w == width);
    if !Arc::ptr_eq(&tensor.context, context) {
        return Err(PyValueError::new_err("a row lies on another device").into());
    }
    if !one || tensor.dtype != Dtype::BF16 {
        return Err(PyValueError::new_err("a row is one BF16 row of 2048").into());
    }
    Ok(tensor.buffer.alias(..width * 2).map_err(Error::from)?)
}

/// `work` on the device of `context`, without the GIL, as a tensor on that device.
fn run(
    py: Python<'_>,
    context: &Shared,
    work: impl AsyncFnOnce(&mut furiosa_opt_std::prelude::Device) -> io::Result<decoder::HbmTensor>
    + Send,
) -> Result<HbmTensor, Error> {
    let rows = py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(work(device))
    })?;
    Ok(HbmTensor {
        buffer: rows.buffer,
        shape: rows.shape,
        dtype: rows.dtype,
        context: context.clone(),
    })
}

/// The speaker encoder of a Qwen3-TTS Base checkpoint, the ECAPA-TDNN under `speaker_encoder`,
/// loaded on a device: its calls turn a reference clip's mel frames into the speaker embedding a
/// talker's prompt reads.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeakerEncoder {
    encoder: speaker::SpeakerEncoder,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl SpeakerEncoder {
    /// The encoder under `speaker_encoder` of `checkpoint`, loaded strictly into HBM of `device`;
    /// the talker is not read.
    ///
    /// Raises:
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[new]
    fn new(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let encoder = py.detach(|| {
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            checkpoint
                .0
                .load::<speaker::SpeakerEncoder>(&mut context.device)
        })?;
        Ok(Self {
            encoder,
            context: device.shared.clone(),
        })
    }

    /// The speaker embedding of a clip's `mels`, `[frames, 128]` FP32 log-mel frames of 24 kHz
    /// audio as qwen-tts computes them: `[1, 2048]` BF16 on the device, the talker's row of the
    /// speaker. The encoder runs in BF16 as Transformers runs it, its statistics in FP32.
    ///
    /// Raises:
    ///     ValueError: `mels` is not `[frames, 128]`, or holds fewer than 5 or more than 2048
    ///         frames, 21.8 s.
    ///     RuntimeError: The device fails.
    fn embed(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        mels: numpy::PyReadonlyArray2<'_, f32>,
    ) -> Result<HbmTensor, Error> {
        let view = mels.as_array();
        if view.ncols() != speaker::Mel::SIZE {
            return Err(PyValueError::new_err("a mel frame holds 128 bins").into());
        }
        let values: Vec<f32> = view.iter().copied().collect();
        let embedding = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking::embed(device, &self.encoder, &values))
        })?;
        Ok(HbmTensor {
            buffer: embedding,
            shape: vec![1, speaker::Embedding::SIZE],
            dtype: Dtype::BF16,
            context: self.context.clone(),
        })
    }
}

/// The encoder of a Qwen3-TTS checkpoint's 12 Hz `speech_tokenizer`, loaded on a device: its calls
/// turn a reference clip's 24 kHz samples into the codec frames an in-context clone reads.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeechEncoder {
    encoder: codec::encoder::Encoder,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl SpeechEncoder {
    /// The encoder in the `speech_tokenizer` folder of `checkpoint`, loaded strictly into HBM of
    /// `device`; the tokenizer's decoder is not read.
    ///
    /// Raises:
    ///     ValueError: A tensor is missing, unexpected or malformed.
    ///     RuntimeError: The device fails.
    #[new]
    fn new(py: Python<'_>, checkpoint: &Checkpoint, device: &Device) -> Result<Self, Error> {
        let folder = checkpoint.0.folder("speech_tokenizer")?;
        let encoder = py.detach(|| {
            let mut context = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            folder.load::<codec::encoder::Encoder>(&mut context.device)
        })?;
        Ok(Self {
            encoder,
            context: device.shared.clone(),
        })
    }

    /// The codec frames of `samples`, a 24 kHz clip in [-1, 1] of up to 30.72 s: `[frames, 16]`
    /// I32, `ceil(samples / 1920)` frames, as Transformers' encode returns them. The device runs
    /// every layer, the codebooks' scores and the residuals; the host picks each code.
    ///
    /// Raises:
    ///     ValueError: `samples` is empty or longer than 737280 samples.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn encode(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        samples: numpy::PyReadonlyArray1<'_, f32>,
    ) -> Result<Py<PyAny>, Error> {
        let slice = samples.as_slice()?;
        let frames = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(encoding::encode(device, &self.encoder, slice))
        })?;
        let rows = frames.len();
        let flat: Vec<i32> = frames.into_iter().flatten().collect();
        let array = numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::front::GROUPS])?;
        Ok(array.into_any().unbind())
    }
}
