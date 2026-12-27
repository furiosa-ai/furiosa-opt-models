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
/// codec head and its code predictor, and the tables and projection its input rows read.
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

    /// Dense 4-PE talker slot capacity (`32` on 4-PE half-chip, `0` on 8-PE paged fallback).
    #[getter]
    fn max_slots(&self) -> Result<usize, Error> {
        Ok(Speaking::from_weights(&self.weights)?.max_slots())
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
        let output = run_async(py, &self.context, async |device| {
            speaking
                .forward(device, &cache.inner, &requests, tiling)
                .await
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
    /// `[rows, 16]` I32 on the host.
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
        let frames = run_async(py, &self.context, async |device| {
            speaking
                .frames(device, &prepared, &firsts, sampling, &seeds)
                .await
        })?;
        frames_to_numpy(py, frames)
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

    /// The frames of the last `fast_decode` / `fast_prefill_head` / `fast_mixed_step` call.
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
        let frames = run_async(py, &self.context, async |device| {
            speaking
                .frames_from_last(device, &firsts, sampling, &seeds)
                .await
        })?;
        frames_to_numpy(py, frames)
    }

    /// The rows the talker reads after `frames`: each frame's sixteen codebook rows summed in
    /// FP32 and rounded once, plus its text row of `texts`, `[rows, 2048]` BF16.
    fn frame_rows(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[collections.abc.Sequence[int]]", imports = ("collections.abc",)))]
        frames: Vec<Vec<i32>>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[engine.HbmTensor]", imports = ("collections.abc",)))]
        texts: Vec<PyRef<'_, HbmTensor>>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let frames: Vec<[i32; codec::front::GROUPS]> = frames
            .into_iter()
            .map(|frame| {
                <[i32; codec::front::GROUPS]>::try_from(frame).map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidInput, "a frame holds sixteen entries")
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let texts = texts
            .iter()
            .map(|text| row(text, &self.context))
            .collect::<Result<Vec<_>, _>>()?;
        run_tensor(py, &self.context, async |device| {
            speaking.rows(device, &frames, &texts).await?.try_into()
        })
    }

    /// The talker's text rows of `ids`: `text_embedding` then `text_projection`, `[rows, 2048]` BF16.
    fn text(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        ids: Vec<i32>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run_tensor(py, &self.context, async |device| {
            speaking.text(device, &ids).await?.try_into()
        })
    }

    /// The talker's codec table rows of `ids`: `[rows, 2048]` BF16.
    fn codec(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        ids: Vec<i32>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run_tensor(py, &self.context, async |device| {
            speaking.codec(device, &ids).await?.try_into()
        })
    }

    /// The rows of `pairs`, each the BF16 sum of its two rows (`None` zero): `[rows, 2048]` BF16.
    fn add(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[engine.HbmTensor | None, engine.HbmTensor | None]]", imports = ("collections.abc",)))]
        pairs: Vec<(Option<PyRef<'_, HbmTensor>>, Option<PyRef<'_, HbmTensor>>)>,
    ) -> Result<HbmTensor, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let pairs = unpack_pairs(&pairs, &self.context)?;
        run_tensor(py, &self.context, async |device| {
            speaking.add(device, &pairs).await?.try_into()
        })
    }

    /// Copies `prefix` (`[M, 2048]` BF16) into `output[0..M]` and sums `tail_pairs` into
    /// `output[M..]`, returning `[M + len(tail_pairs), 2048]` BF16.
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
        let tail_pairs = unpack_pairs(&tail_pairs, &self.context)?;
        run_tensor(py, &self.context, async |device| {
            speaking
                .add_with_prefix(device, &prefix_buf, prefix_rows, &tail_pairs)
                .await?
                .try_into()
        })
    }

    /// Batched 4-PE prefill of `(slot, start_pos, rows)` items into dense `TalkKvPe4`.
    fn fast_prefill_batch(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor]]", imports = ("collections.abc",)))]
        items: Vec<(usize, usize, PyRef<'_, HbmTensor>)>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let owned = unpack_pf_items(items, &self.context)?;
        run_async(py, &self.context, async |device| {
            let refs: Vec<_> = owned.iter().map(|(s, p, b, c)| (*s, *p, b, *c)).collect();
            speaking.fast_prefill_batch(device, &refs).await
        })
    }

    /// Decode one step across up to 32 active 4-PE `slots` at `positions` with 1-row BF16 `rows`,
    /// saving hidden states for `fast_frames()` and returning `[len(slots), 3072]` FP32 scores.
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
        let scores = run_async(py, &self.context, async |device| {
            speaking
                .fast_decode(device, &slots, &positions, &bufs)
                .await
        })?;
        scores_to_numpy(py, scores, count)
    }

    /// Fused 4-PE prefill + codec head: prefills `(slot, start_pos, rows, keep_last)` items into
    /// dense `TalkKvPe4`, saving kept rows' hidden states for `fast_frames()` and returning
    /// `[num_kept, 3072]` FP32 scores.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
    fn fast_prefill_head(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, int, engine.HbmTensor, bool]]", imports = ("collections.abc",)))]
        items: Vec<(usize, usize, PyRef<'_, HbmTensor>, bool)>,
    ) -> Result<Py<PyAny>, Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        let mut owned = Vec::with_capacity(items.len());
        let mut num_kept = 0usize;
        for (slot, start_pos, rows, keep_last) in items {
            let (buf, count) = rows_2d(&rows, &self.context)?;
            if keep_last && count > 0 {
                num_kept += 1;
            }
            owned.push((slot, start_pos, buf, count, keep_last));
        }
        let scores = run_async(py, &self.context, async |device| {
            let refs: Vec<_> = owned
                .iter()
                .map(|(s, p, b, c, k)| (*s, *p, b, *c, *k))
                .collect();
            speaking.fast_prefill_head(device, &refs).await
        })?;
        scores_to_numpy(py, scores, num_kept)
    }

    /// Fused 4-PE mixed prefill + decode step: packs prefill `(slot, start_pos, rows)` items and
    /// active decode `(slots, positions, rows)` into one 28-layer BF16 weight pass, saving decode
    /// hidden states for `fast_frames()` and returning `[len(slots), 3072]` FP32 scores.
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
        let pf_owned = unpack_pf_items(prefill_items, &self.context)?;
        let dec_bufs = decode_rows
            .iter()
            .map(|t| row(t, &self.context))
            .collect::<Result<Vec<_>, _>>()?;
        let dec_count = decode_slots.len();
        let scores = run_async(py, &self.context, async |device| {
            let pf_refs: Vec<_> = pf_owned
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            speaking
                .fast_mixed_step(
                    device,
                    &pf_refs,
                    &decode_slots,
                    &decode_positions,
                    &dec_bufs,
                )
                .await
        })?;
        scores_to_numpy(py, scores, dec_count)
    }

    /// Zeroes the on-device first-codebook repetition-penalty `seen_mask` rows for `slots` (`0..32`).
    fn reset_first_seen_pe4(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[int]", imports = ("collections.abc",)))]
        slots: Vec<usize>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run_async(py, &self.context, async |device| {
            speaking.reset_first_seen_pe4(device, &slots).await
        })
    }

    /// Overwrites on-device first-codebook repetition-penalty `seen_mask` rows for `(slot, tokens)`.
    fn sync_first_seen_pe4(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "collections.abc.Sequence[tuple[int, collections.abc.Sequence[int]]]", imports = ("collections.abc",)))]
        slot_tokens: Vec<(usize, Vec<usize>)>,
    ) -> Result<(), Error> {
        let speaking = Speaking::from_weights(&self.weights)?;
        run_async(py, &self.context, async |device| {
            speaking.sync_first_seen_pe4(device, &slot_tokens).await
        })
    }

    /// Zero-intermediate-host-sync 4-PE step: chains Talker -> FirstSamplerPe4 ->
    /// FastPredictorPe4Launch -> 2 KB PDMA readback -> async FrameRowsPe4FromCodes.
    #[allow(clippy::too_many_arguments)]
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
        let pf_owned = unpack_pf_items(prefill_items, &self.context)?;
        let overrides = override_rows
            .iter()
            .map(|(s, t)| Ok((*s, row(t, &self.context)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        let texts = next_texts
            .iter()
            .map(|t| row(t, &self.context))
            .collect::<Result<Vec<_>, Error>>()?;
        let sub_sampling = decoder::Sampling::new(
            subtalker_temperature as f32,
            subtalker_top_k,
            subtalker_top_p as f32,
        )?;
        let frames = run_async(py, &self.context, async |device| {
            let pf_refs: Vec<_> = pf_owned
                .iter()
                .map(|(s, p, b, c)| (*s, *p, b, *c))
                .collect();
            speaking
                .fast_step_pe4(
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
                )
                .await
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

/// Validate a 2D `[N, 2048]` BF16 tensor on `context` and return its aliased buffer and row count.
fn rows_2d(tensor: &HbmTensor, context: &Shared) -> Result<(HbmBuffer, usize), Error> {
    let width = qwen3_tts::Text::SIZE;
    if !Arc::ptr_eq(&tensor.context, context) {
        return Err(PyValueError::new_err("rows lie on another device").into());
    }
    if tensor.dtype != Dtype::BF16 || tensor.shape.len() != 2 || tensor.shape[1] != width {
        return Err(PyValueError::new_err("rows must be [N, 2048] BF16").into());
    }
    let count = tensor.shape[0];
    let buf = tensor
        .buffer
        .alias(..count * width * 2)
        .map_err(Error::from)?;
    Ok((buf, count))
}

fn unpack_pf_items(
    items: Vec<(usize, usize, PyRef<'_, HbmTensor>)>,
    context: &Shared,
) -> Result<Vec<(usize, usize, HbmBuffer, usize)>, Error> {
    items
        .into_iter()
        .map(|(slot, start_pos, rows)| {
            let (buf, count) = rows_2d(&rows, context)?;
            Ok((slot, start_pos, buf, count))
        })
        .collect()
}

fn unpack_pairs(
    pairs: &[(Option<PyRef<'_, HbmTensor>>, Option<PyRef<'_, HbmTensor>>)],
    context: &Shared,
) -> Result<Vec<(Option<HbmBuffer>, Option<HbmBuffer>)>, Error> {
    let side = |t: &Option<PyRef<'_, HbmTensor>>| t.as_ref().map(|t| row(t, context)).transpose();
    pairs
        .iter()
        .map(|(l, r)| Ok((side(l)?, side(r)?)))
        .collect()
}

fn frames_to_numpy(
    py: Python<'_>,
    frames: Vec<[i32; codec::front::GROUPS]>,
) -> Result<Py<PyAny>, Error> {
    let rows = frames.len();
    let flat: Vec<i32> = frames.into_iter().flatten().collect();
    let array = numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::front::GROUPS])?;
    Ok(array.into_any().unbind())
}

fn scores_to_numpy(py: Python<'_>, scores: Vec<f32>, rows: usize) -> Result<Py<PyAny>, Error> {
    let array = numpy::PyArray1::from_vec(py, scores).reshape([rows, qwen3_tts::Talked::SIZE])?;
    Ok(array.into_any().unbind())
}

fn run_async<T: Send>(
    py: Python<'_>,
    context: &Shared,
    work: impl AsyncFnOnce(&mut furiosa_opt_std::prelude::Device) -> io::Result<T> + Send,
) -> Result<T, Error> {
    py.detach(|| {
        let mut shared = context.lock().unwrap_or_else(PoisonError::into_inner);
        let Context { device, runtime } = &mut *shared;
        runtime.block_on(work(device))
    })
    .map_err(Error::from)
}

fn run_tensor(
    py: Python<'_>,
    context: &Shared,
    work: impl AsyncFnOnce(&mut furiosa_opt_std::prelude::Device) -> io::Result<decoder::HbmTensor>
    + Send,
) -> Result<HbmTensor, Error> {
    let rows = run_async(py, context, work)?;
    Ok(HbmTensor {
        buffer: rows.buffer,
        shape: rows.shape,
        dtype: rows.dtype,
        context: context.clone(),
    })
}

enum LoadedSpeaker {
    Pe8(Box<speaker::SpeakerEncoder>),
    Pe4(Box<pe4::speaker::SpeakerEncoderPe4>),
}

/// The speaker encoder of a Qwen3-TTS Base checkpoint, the ECAPA-TDNN under `speaker_encoder`.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeakerEncoder {
    encoder: LoadedSpeaker,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl SpeakerEncoder {
    /// Load `speaker_encoder` from `checkpoint` strictly into HBM of `device`.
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

    /// The speaker embedding of `mels` (`[frames, 128]` FP32): `[1, 2048]` BF16 on device.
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
        let embedding = run_async(py, &self.context, async |device| match &self.encoder {
            LoadedSpeaker::Pe8(enc) => speaking::embed(device, enc, values).await,
            LoadedSpeaker::Pe4(enc) => speaking::embed_pe4(device, enc, values).await,
        })?;
        Ok(HbmTensor {
            buffer: embedding,
            shape: vec![1, speaker::Embedding::SIZE],
            dtype: Dtype::BF16,
            context: self.context.clone(),
        })
    }
}

enum LoadedSpeech {
    Pe8(Box<codec::encoder::Encoder>),
    Pe4(Box<pe4::mimi::MimiPe4>),
}

/// The encoder of a Qwen3-TTS checkpoint's 12 Hz `speech_tokenizer`, loaded on a device.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_tts")]
pub(super) struct SpeechEncoder {
    encoder: LoadedSpeech,
    context: Shared,
}

#[gen_stub_pymethods]
#[pymethods]
impl SpeechEncoder {
    /// Load `speech_tokenizer` encoder from `checkpoint` strictly into HBM of `device`.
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

    /// The codec frames of `samples` (24 kHz clip in [-1, 1]): `[frames, 16]` I32.
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.int32]", imports = ("numpy", "numpy.typing")))]
    fn encode(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[numpy.float32]", imports = ("numpy", "numpy.typing")))]
        samples: numpy::PyReadonlyArray1<'_, f32>,
    ) -> Result<Py<PyAny>, Error> {
        let samples: Vec<f32> = samples.as_array().iter().copied().collect();
        let frames = run_async(py, &self.context, async |device| match &self.encoder {
            LoadedSpeech::Pe4(m) => encoding::encode_pe4(device, m, &samples).await,
            LoadedSpeech::Pe8(e) => encoding::encode(device, e, &samples).await,
        })?;
        frames_to_numpy(py, frames)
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
        let (rows, flat) = run_async(py, &self.context, async |device| match &self.encoder {
            LoadedSpeech::Pe4(m) => encoding::latents_pe4(device, m, &samples).await,
            LoadedSpeech::Pe8(e) => encoding::latents(device, e, &samples).await,
        })?;
        let array =
            numpy::PyArray1::from_vec(py, flat).reshape([rows, codec::encoder::HiddenOut::SIZE])?;
        Ok(array.into_any().unbind())
    }
}
