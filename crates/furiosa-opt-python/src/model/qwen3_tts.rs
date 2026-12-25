//! The Qwen3-TTS classes: `ForConditionalGeneration`, the talker, a `Decoder` whose calls return
//! each kept row's greedy first codebook entry, every input row an override the caller sums;
//! `Speaker`, the talker and its code predictor, a `Decoder` whose calls return each kept row's
//! scores of its frame's first entry, and whose methods give the frames of the entries the caller
//! picked and the talker's input rows; `SpeakerEncoder`, whose calls turn a reference clip's mel
//! frames into its speaker embedding; and `SpeechEncoder`, the speech tokenizer's encoder, whose
//! calls turn a reference clip into its codec frames. The speech tokenizer's decoder loads as an
//! `engine.Vocoder` of the `Qwen3TTSCode2Wav` architecture.

use super::{Checkpoint, Decoder, Weights};
use crate::decoder::{self as py_decoder, Adapter, Cache, CacheSpec, Output, Request};
use crate::tensor::{Device, Element, HbmTensor};
use crate::{Context, Error, Shared};
use furiosa_opt_engine as engine;
use furiosa_opt_engine::decoder::{self, PreparedFrames, Speaking};
use furiosa_opt_engine::speech::encoder as encoding;
use furiosa_opt_engine::speech::speaker as speaking;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::speaker;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::{self, codec, pe4};
use furiosa_opt_models::tensor::memory::Dtype;
use furiosa_opt_std::prelude::{AxisName, HbmBuffer};
use numpy::{PyArrayMethods, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyModule, PyType};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::io;
use std::sync::{Arc, PoisonError};

/// Adds the Qwen3-TTS classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Speaker>()?;
    module.add_class::<SpeakerEncoder>()?;
    module.add_class::<SpeechEncoder>()
}

/// vLLM-Omni's `Qwen3TTSTalkerForConditionalGeneration`, loaded on a device: the talker, its
/// codec head and its code predictor, and the tables and projection its input rows read. A call
/// returns each kept row's FP32 scores of its frame's first entry, `[rows, 3328]`, the suppressed
/// control rows and the compiled rows past the 3072 lowest; every input row is an override the
/// caller builds with `text`, `codec`, `add` and `frame_rows`.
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

    /// Run `requests` on `cache` using this speaker's loaded weights.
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
    ) -> Result<HbmTensor, Error> {
        py_decoder::forward_raw(
            py,
            &self.decoder,
            &self.weights,
            &self.context,
            cache,
            requests,
            adapters.unwrap_or_default(),
        )
    }
    /// The frames belonging to `scores` whose first entries are `firsts`, one each in kept order:
    /// `[rows, 16]` I32 on the host, the other fifteen entries drawn from the code
    /// predictor's FP32 scores, the predictor fed the row's hidden values and the entries before.
    /// A draw is the first highest at `temperature` 0, else from the softmax over `temperature`
    /// of the `top_k` highest (all at 0) and of those the fewest whose mass reaches `top_p`; each
    /// row draws from its seed of `seeds`. A call's frames are given once.
    ///
    /// Raises:
    ///     ValueError: `scores` is not a score tensor from this speaker, its frame state was
    ///         already consumed, or `firsts` or `seeds` has another count than its kept rows.
    ///     RuntimeError: The device fails.
    #[pyo3(signature = (scores, firsts, seeds, temperature = 0.0, top_k = 0, top_p = 1.0))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn frames(
        &self,
        py: Python<'_>,
        scores: PyRef<'_, HbmTensor>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        firsts: Vec<i32>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        seeds: Vec<u64>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        if !Arc::ptr_eq(&scores.context, &self.context) {
            return Err(PyValueError::new_err("scores lie on another device").into());
        }
        let prepared: Arc<PreparedFrames> = scores
            .opaque
            .as_ref()
            .and_then(|state| state.clone().downcast().ok())
            .ok_or_else(|| PyValueError::new_err("scores have no talker frame state"))?;
        let sampling = decoder::Sampling::new(temperature, top_k, top_p)?;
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

    /// Exact FP64 batched first-codebook top-k sampler matching `Sampler.first`.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn sample_first_batch(
        scores: PyReadonlyArray2<'_, f32>,
        uniforms: Vec<f64>,
        seen: Vec<Vec<usize>>,
        mask_eos: Vec<bool>,
        include_eos: Vec<bool>,
        eos_id: usize,
        temperature: f64,
        top_k: usize,
        repetition_penalty: f64,
    ) -> Result<Vec<i32>, Error> {
        let view = scores.as_array();
        let (b, cols) = view.dim();
        let rows_n = qwen3_tts::Talked::SIZE;
        if cols < rows_n
            || uniforms.len() != b
            || seen.len() != b
            || mask_eos.len() != b
            || include_eos.len() != b
            || eos_id >= rows_n
            || top_k == 0
            || top_k >= rows_n
            || temperature <= 0.0
        {
            return Err(PyValueError::new_err("invalid sample_first_batch inputs").into());
        }
        let mut out = Vec::with_capacity(b);
        let mut logits = [0.0f64; qwen3_tts::Talked::SIZE];
        let mut scratch = [0.0f64; qwen3_tts::Talked::SIZE];
        let mut cands: Vec<usize> = Vec::with_capacity(top_k + 8);
        let mut probs: Vec<f64> = Vec::with_capacity(top_k + 8);
        let k_pos = rows_n - top_k;
        for idx in 0..b {
            let row = view.row(idx);
            for c in 0..rows_n {
                logits[c] = row[c] as f64;
            }
            if mask_eos[idx] {
                logits[eos_id] = f64::NEG_INFINITY;
            }
            if repetition_penalty != 1.0 {
                for &tok in &seen[idx] {
                    if tok < rows_n {
                        let v = logits[tok];
                        logits[tok] = if v > 0.0 {
                            v / repetition_penalty
                        } else {
                            v * repetition_penalty
                        };
                    }
                }
            }
            for v in &mut logits {
                *v /= temperature;
            }
            scratch.copy_from_slice(&logits);
            let (_, nth, _) = scratch.select_nth_unstable_by(k_pos, |a, b| a.total_cmp(b));
            let threshold = *nth;
            cands.clear();
            let mut max_v = f64::NEG_INFINITY;
            let force_eos = include_eos[idx] && logits[eos_id].is_finite();
            for (c, &v) in logits.iter().enumerate() {
                if v >= threshold || (force_eos && c == eos_id) {
                    cands.push(c);
                    if v > max_v {
                        max_v = v;
                    }
                }
            }
            probs.clear();
            let mut sum = 0.0f64;
            for &c in &cands {
                let p = (logits[c] - max_v).exp();
                probs.push(p);
                sum += p;
            }
            let u = uniforms[idx];
            let mut acc = 0.0f64;
            let mut pick = cands.len() - 1;
            for (i, &p) in probs.iter().enumerate() {
                acc += p / sum;
                if acc > u {
                    pick = i;
                    break;
                }
            }
            out.push(cands[pick] as i32);
        }
        Ok(out)
    }

    /// The frames of the last fast_decode / fast_prefill_head / fast_mixed_step call.
    #[pyo3(signature = (firsts, seeds, temperature = 0.0, top_k = 0, top_p = 1.0))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn fast_frames(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        firsts: Vec<i32>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        seeds: Vec<u64>,
        temperature: f32,
        top_k: usize,
        top_p: f32,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let sampling = decoder::Sampling::new(temperature, top_k, top_p)?;
        let frames = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.frames_from_last(device, &firsts, sampling, &seeds))
        })?;
        let rows = frames.len();
        let flat: Vec<i32> = frames.into_iter().flatten().collect();
        let array = numpy::PyArray1::from_vec(py, flat)
            .reshape([rows, furiosa_opt_models::tensor::axis::Sixteen::SIZE])?;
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

    /// Copies `prefix` (`[M, 2048]` BF16) in one bulk device copy into `output[0..M]` and sums
    /// `tail_pairs` into `output[M..]`, returning `[M + len(tail_pairs), 2048]` BF16.
    fn add_with_prefix(
        &self,
        py: Python<'_>,
        prefix: PyRef<'_, HbmTensor>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[engine.HbmTensor | None, engine.HbmTensor | None]]", imports = ("collections.abc",)))]
        tail_pairs: Vec<(Option<PyRef<'_, HbmTensor>>, Option<PyRef<'_, HbmTensor>>)>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        if !Arc::ptr_eq(&prefix.context, &self.context) {
            return Err(PyValueError::new_err("prefix lies on another device").into());
        }
        let prefix_rows = match prefix.shape[..] {
            [w] if w == width => 1,
            [m, w] if w == width => m,
            _ => return Err(PyValueError::new_err("prefix must be [M, 2048] BF16").into()),
        };
        if prefix.dtype != Dtype::BF16 {
            return Err(PyValueError::new_err("prefix must be [M, 2048] BF16").into());
        }
        let prefix_buf = prefix
            .buffer
            .alias(..prefix_rows * width * 2)
            .map_err(Error::from)?;
        let side = |tensor: &Option<PyRef<'_, HbmTensor>>| {
            tensor
                .as_ref()
                .map(|tensor| row(tensor, &self.context))
                .transpose()
        };
        let tail_pairs = (tail_pairs.iter())
            .map(|(left, right)| Ok((side(left)?, side(right)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        run(py, &self.context, async |device| {
            speaking
                .add_with_prefix(device, &prefix_buf, prefix_rows, &tail_pairs)
                .await?
                .try_into()
        })
    }

    /// Prefill `rows` (`[N, 2048]` BF16) into dense `FastTalker` KV slot `slot` (0..64) starting
    /// at `start_pos`.
    fn fast_prefill(
        &self,
        py: Python<'_>,
        slot: usize,
        start_pos: usize,
        rows: PyRef<'_, HbmTensor>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        if !Arc::ptr_eq(&rows.context, &self.context) {
            return Err(PyValueError::new_err("rows lie on another device").into());
        }
        if rows.dtype != Dtype::BF16 || rows.shape.len() != 2 || rows.shape[1] != width {
            return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
        }
        let count = rows.shape[0];
        let buf = rows
            .buffer
            .alias(..count * width * 2)
            .map_err(Error::from)?;
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.fast_prefill(device, slot, start_pos, &buf, count))
        })?;
        Ok(())
    }

    /// Batched prefill of `(slot, start_pos, rows)` items into dense `FastTalker` KV, greedily
    /// packing 64-token blocks into 256/128/64-row launches sharing one weight pass.
    fn fast_prefill_batch(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor]]", imports = ("collections.abc",)))]
        items: Vec<(usize, usize, PyRef<'_, HbmTensor>)>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        let mut owned: Vec<(usize, usize, HbmBuffer, usize)> = Vec::with_capacity(items.len());
        for (slot, start_pos, rows) in items {
            if !Arc::ptr_eq(&rows.context, &self.context) {
                return Err(PyValueError::new_err("rows lie on another device").into());
            }
            if rows.dtype != Dtype::BF16 || rows.shape.len() != 2 || rows.shape[1] != width {
                return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
            }
            let count = rows.shape[0];
            let buf = rows
                .buffer
                .alias(..count * width * 2)
                .map_err(Error::from)?;
            owned.push((slot, start_pos, buf, count));
        }
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let refs: Vec<(usize, usize, &HbmBuffer, usize)> =
                owned.iter().map(|(s, p, b, c)| (*s, *p, b, *c)).collect();
            runtime.block_on(speaking.fast_prefill_batch(device, &refs))
        })?;
        Ok(())
    }

    /// Dense `FastTalker` slot capacity (`32` on 4-PE half-chip, `64` on 8-PE full-chip).
    #[getter]
    fn max_slots(&self) -> Result<usize, Error> {
        Ok(Speaking::from_weights(&self.weights)?.max_slots())
    }

    /// Decode one step across up to 64 active `slots` at `positions` with 1-row BF16 `rows`,
    /// saving hidden states for `frames()` and returning `[len(slots), 3072]` FP32 scores.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn fast_decode(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        slots: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        positions: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.HbmTensor]", imports = ("collections.abc",)))]
        rows: Vec<PyRef<'_, HbmTensor>>,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let bufs = rows
            .iter()
            .map(|t| row(t, &self.context))
            .collect::<Result<Vec<_>, _>>()?;
        let count = slots.len();
        let scores = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.fast_decode(device, &slots, &positions, &bufs))
        })?;
        let array =
            numpy::PyArray1::from_vec(py, scores).reshape([count, qwen3_tts::Talked::SIZE])?;
        Ok(array.into_any().unbind())
    }

    /// Fused prefill + codec head: prefills `(slot, start_pos, rows, keep_last)` items into dense
    /// `FastTalker` KV, saving kept rows' hidden states for `frames()` and returning
    /// `[num_kept, 3072]` FP32 scores without a second 28-layer decode pass.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn fast_prefill_head(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor, bool]]", imports = ("collections.abc",)))]
        items: Vec<(usize, usize, PyRef<'_, HbmTensor>, bool)>,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        let mut owned: Vec<(usize, usize, HbmBuffer, usize, bool)> =
            Vec::with_capacity(items.len());
        let mut num_kept = 0usize;
        for (slot, start_pos, rows, keep_last) in items {
            if !Arc::ptr_eq(&rows.context, &self.context) {
                return Err(PyValueError::new_err("rows lie on another device").into());
            }
            if rows.dtype != Dtype::BF16 || rows.shape.len() != 2 || rows.shape[1] != width {
                return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
            }
            let count = rows.shape[0];
            if keep_last && count > 0 {
                num_kept += 1;
            }
            let buf = rows
                .buffer
                .alias(..count * width * 2)
                .map_err(Error::from)?;
            owned.push((slot, start_pos, buf, count, keep_last));
        }
        let scores = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let refs: Vec<(usize, usize, &HbmBuffer, usize, bool)> = owned
                .iter()
                .map(|(s, p, b, c, k)| (*s, *p, b, *c, *k))
                .collect();
            runtime.block_on(speaking.fast_prefill_head(device, &refs))
        })?;
        let array =
            numpy::PyArray1::from_vec(py, scores).reshape([num_kept, qwen3_tts::Talked::SIZE])?;
        Ok(array.into_any().unbind())
    }

    /// Fused mixed prefill + decode step: packs prefill `(slot, start_pos, rows)` items and
    /// active decode `(slots, positions, rows)` into one 28-layer BF16 weight pass, saving
    /// decode hidden states for `frames()` and returning `[len(slots), 3072]` FP32 scores.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn fast_mixed_step(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor]]", imports = ("collections.abc",)))]
        prefill_items: Vec<(usize, usize, PyRef<'_, HbmTensor>)>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        decode_slots: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        decode_positions: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.HbmTensor]", imports = ("collections.abc",)))]
        decode_rows: Vec<PyRef<'_, HbmTensor>>,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        let mut pf_owned: Vec<(usize, usize, HbmBuffer, usize)> =
            Vec::with_capacity(prefill_items.len());
        for (slot, start_pos, rows) in prefill_items {
            if !Arc::ptr_eq(&rows.context, &self.context) {
                return Err(PyValueError::new_err("rows lie on another device").into());
            }
            if rows.dtype != Dtype::BF16 || rows.shape.len() != 2 || rows.shape[1] != width {
                return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
            }
            let count = rows.shape[0];
            let buf = rows
                .buffer
                .alias(..count * width * 2)
                .map_err(Error::from)?;
            pf_owned.push((slot, start_pos, buf, count));
        }
        let dec_bufs = decode_rows
            .iter()
            .map(|t| row(t, &self.context))
            .collect::<Result<Vec<_>, _>>()?;
        let dec_count = decode_slots.len();
        let scores = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let pf_refs: Vec<(usize, usize, &HbmBuffer, usize)> = pf_owned
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            runtime.block_on(speaking.fast_mixed_step(
                device,
                &pf_refs,
                &decode_slots,
                &decode_positions,
                &dec_bufs,
            ))
        })?;
        let array =
            numpy::PyArray1::from_vec(py, scores).reshape([dec_count, qwen3_tts::Talked::SIZE])?;
        Ok(array.into_any().unbind())
    }

    /// Zeroes the on-device first-codebook repetition-penalty `seen_mask` rows for `slots` (`0..32`).
    fn reset_first_seen_pe4(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        slots: Vec<usize>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.reset_first_seen_pe4(device, &slots))
        })?;
        Ok(())
    }

    /// Overwrites on-device first-codebook repetition-penalty `seen_mask` rows for `(slot, tokens)`.
    fn sync_first_seen_pe4(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, collections.abc.Sequence[int]]]", imports = ("collections.abc",)))]
        slot_tokens: Vec<(usize, Vec<usize>)>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(speaking.sync_first_seen_pe4(device, &slot_tokens))
        })?;
        Ok(())
    }

    /// PR-4 zero-intermediate-host-sync 4-PE chained step: runs Talker (decode or mixed prefill +
    /// decode) -> on-device `FirstSamplerPe4` (with `mask_eos`, repetition penalty, greedy/Top-K
    /// Gumbel-Max, and in-place `seen_mask` update) -> `FastPredictorPe4Launch` ->
    /// `FrameRowsPe4FromCodes` (writing next decode input rows directly into persistent staging),
    /// returning `[len(decode_slots), 16]` frames from ONE 2 KB host readback.
    #[pyo3(signature = (
        prefill_items,
        decode_slots,
        decode_positions,
        override_rows,
        next_texts,
        reset_seen_slots,
        mask_eos,
        first_seeds,
        pred_seeds,
        eos_id = 2150,
        first_temperature = 0.9,
        first_top_k = 50,
        repetition_penalty = 1.05,
        subtalker_temperature = 0.9,
        subtalker_top_k = 50,
        subtalker_top_p = 1.0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn fast_step_pe4(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor]]", imports = ("collections.abc",)))]
        prefill_items: Vec<(usize, usize, PyRef<'_, HbmTensor>)>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        decode_slots: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        decode_positions: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, engine.HbmTensor]]", imports = ("collections.abc",)))]
        override_rows: Vec<(usize, PyRef<'_, HbmTensor>)>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.HbmTensor]", imports = ("collections.abc",)))]
        next_texts: Vec<PyRef<'_, HbmTensor>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        reset_seen_slots: Vec<usize>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[bool]", imports = ("collections.abc",)))]
        mask_eos: Vec<bool>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        first_seeds: Vec<u64>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        pred_seeds: Vec<u64>,
        eos_id: usize,
        first_temperature: f64,
        first_top_k: usize,
        repetition_penalty: f64,
        subtalker_temperature: f64,
        subtalker_top_k: usize,
        subtalker_top_p: f64,
    ) -> Result<Vec<Vec<i32>>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let width = qwen3_tts::Text::SIZE;
        let mut pf_owned: Vec<(usize, usize, HbmBuffer, usize)> =
            Vec::with_capacity(prefill_items.len());
        for (slot, start_pos, rows) in prefill_items {
            if !Arc::ptr_eq(&rows.context, &self.context) {
                return Err(PyValueError::new_err("rows lie on another device").into());
            }
            if rows.dtype != Dtype::BF16 || rows.shape.len() != 2 || rows.shape[1] != width {
                return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
            }
            let count = rows.shape[0];
            let buf = rows
                .buffer
                .alias(..count * width * 2)
                .map_err(Error::from)?;
            pf_owned.push((slot, start_pos, buf, count));
        }
        let overrides: Vec<(usize, HbmBuffer)> = override_rows
            .iter()
            .map(|(s, t)| Ok((*s, row(t, &self.context)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let texts: Vec<HbmBuffer> = next_texts
            .iter()
            .map(|t| row(t, &self.context))
            .collect::<Result<Vec<_>, Error>>()?;
        let sub_sampling = decoder::Sampling::new(
            subtalker_temperature as f32,
            subtalker_top_k,
            subtalker_top_p as f32,
        )?;
        let frames = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            let pf_refs: Vec<(usize, usize, &HbmBuffer, usize)> = pf_owned
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            runtime.block_on(speaking.fast_step_pe4(
                device,
                &pf_refs,
                &decode_slots,
                &decode_positions,
                &overrides,
                &texts,
                &reset_seen_slots,
                &mask_eos,
                &first_seeds,
                &pred_seeds,
                eos_id,
                first_temperature as f32,
                first_top_k,
                repetition_penalty as f32,
                sub_sampling,
            ))
        })?;
        Ok(frames.into_iter().map(|f| f.to_vec()).collect())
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
        opaque: rows.opaque,
    })
}

enum LoadedSpeaker {
    Pe8(Box<speaker::SpeakerEncoder>),
    Pe4(Box<pe4::speaker::SpeakerEncoderPe4>),
}

/// The speaker encoder of a Qwen3-TTS Base checkpoint, the ECAPA-TDNN under `speaker_encoder`,
/// loaded on a device: its calls turn a reference clip's mel frames into the speaker embedding a
/// talker's prompt reads.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeakerEncoder {
    encoder: LoadedSpeaker,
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
            if context.device.topology().pes == 4 {
                checkpoint
                    .0
                    .load::<pe4::speaker::SpeakerEncoderPe4>(&mut context.device)
                    .map(|enc| LoadedSpeaker::Pe4(Box::new(enc)))
            } else {
                checkpoint
                    .0
                    .load::<speaker::SpeakerEncoder>(&mut context.device)
                    .map(|enc| LoadedSpeaker::Pe8(Box::new(enc)))
            }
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
        let owned: Vec<f32>;
        let values: &[f32] = match view.as_slice() {
            Some(slice) => slice,
            None => {
                owned = view.iter().copied().collect();
                &owned
            }
        };
        let embedding = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            match &self.encoder {
                LoadedSpeaker::Pe8(enc) => runtime.block_on(speaking::embed(device, enc, values)),
                LoadedSpeaker::Pe4(enc) => {
                    runtime.block_on(speaking::embed_pe4(device, enc, values))
                }
            }
        })?;
        Ok(HbmTensor {
            buffer: embedding,
            shape: vec![1, speaker::Embedding::SIZE],
            dtype: Dtype::BF16,
            context: self.context.clone(),
            opaque: None,
        })
    }
}

enum LoadedSpeech {
    Pe8(Box<codec::encoder::Encoder>),
    Pe4(Box<pe4::mimi::MimiPe4>),
}

/// The encoder of a Qwen3-TTS checkpoint's 12 Hz `speech_tokenizer`, loaded on a device: its calls
/// turn a reference clip's 24 kHz samples into the codec frames an in-context clone reads.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeechEncoder {
    encoder: LoadedSpeech,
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
            if context.device.topology().pes == 4 {
                folder
                    .load::<pe4::mimi::MimiPe4>(&mut context.device)
                    .map(|m| LoadedSpeech::Pe4(Box::new(m)))
            } else {
                folder
                    .load::<codec::encoder::Encoder>(&mut context.device)
                    .map(|e| LoadedSpeech::Pe8(Box::new(e)))
            }
        })?;
        Ok(Self {
            encoder,
            context: device.shared.clone(),
        })
    }

    /// The codec frames of `samples`, a 24 kHz clip in [-1, 1] of up to 30.72 s (10.24 s on 4-PE):
    /// `[frames, 16]` I32, `ceil(samples / 1920)` frames, as Transformers' encode returns them.
    ///
    /// Raises:
    ///     ValueError: `samples` is empty or longer than the device's max span.
    ///     RuntimeError: The device fails.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn encode(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        samples: numpy::PyReadonlyArray1<'_, f32>,
    ) -> Result<Py<PyAny>, Error> {
        let samples: Vec<f32> = samples.as_array().iter().copied().collect();
        let frames = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            match &self.encoder {
                LoadedSpeech::Pe4(m) => runtime.block_on(encoding::encode_pe4(device, m, &samples)),
                LoadedSpeech::Pe8(e) => runtime.block_on(encoding::encode(device, e, &samples)),
            }
        })?;
        let rows = frames.len();
        let flat: Vec<i32> = frames.into_iter().flatten().collect();
        let array = numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::encoder::GROUPS])?;
        Ok(array.into_any().unbind())
    }

    /// The downsampled 12.5 Hz latents of `samples`: `[frames, 512]` FP32.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn latents(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        samples: numpy::PyReadonlyArray1<'_, f32>,
    ) -> Result<Py<PyAny>, Error> {
        let samples: Vec<f32> = samples.as_array().iter().copied().collect();
        let (rows, flat) = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            match &self.encoder {
                LoadedSpeech::Pe4(m) => {
                    runtime.block_on(encoding::latents_pe4(device, m, &samples))
                }
                LoadedSpeech::Pe8(e) => runtime.block_on(encoding::latents(device, e, &samples)),
            }
        })?;
        let array =
            numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::encoder::HiddenOut::SIZE])?;
        Ok(array.into_any().unbind())
    }
}
