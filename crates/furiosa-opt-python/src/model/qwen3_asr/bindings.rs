//! PyO3 class definitions and method bindings for `furiosa_opt_engine.qwen3_asr`.

use super::mel::{NativeWhisperMel, PreparedMelBuf};
use super::{ASR_MAX_BATCH, AudioSpan, HIDDEN_ROW_BYTES, PendingPrefillClip, SlotAudio};
use crate::tensor::Device;
use crate::{Context, Error, Shared};
use furiosa_opt_engine::vision_language::fast_asr_decoder::{
    ASR_AUDIO_BUF_CAP, FastAsrDecoderEngine,
};
use furiosa_opt_engine::vision_language::fast_asr_encoder::{
    AudioClipInput, FastAsrEncoder, WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS,
};
use furiosa_opt_models::load::Checkpoint as ModelCheckpoint;
use furiosa_opt_std::prelude::bf16;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Rust-owned contiguous `[feat_len, 128]` BF16 mel frames (zero copy when passed to `FastAsr`).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(crate) struct PreparedMel {
    pub(super) inner: PreparedMelBuf,
}

#[gen_stub_pymethods]
#[pymethods]
impl PreparedMel {
    #[getter]
    fn feat_len(&self) -> usize {
        self.inner.feat_len
    }

    /// Construct from a contiguous `[T, 128]` uint16 BF16 numpy array (fallback interoperability).
    #[staticmethod]
    fn from_u16_array(arr: PyReadonlyArray2<'_, u16>, feat_len: usize) -> PyResult<Self> {
        let shape = arr.shape();
        if shape.len() != 2 || shape[1] != 128 || shape[0] < feat_len {
            return Err(PyValueError::new_err(format!(
                "mel shape {:?} incompatible with feat_len {}",
                shape, feat_len
            )));
        }
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("mel array must be C-contiguous"))?;
        let count = feat_len * 128;
        // SAFETY: `bf16` is `#[repr(transparent)]` over `u16`.
        let bf16_slice =
            unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<bf16>(), count) };
        Ok(Self {
            inner: PreparedMelBuf {
                data: Arc::new(bf16_slice.to_vec()),
                feat_len,
            },
        })
    }

    /// Transpose a contiguous `[128, T]` float32 numpy array (vLLM `input_audio_features`)
    /// directly into contiguous `[feat_len, 128]` BF16 with the GIL released.
    #[staticmethod]
    fn from_f32_ct(
        py: Python<'_>,
        arr: PyReadonlyArray2<'_, f32>,
        feat_len: usize,
    ) -> PyResult<Self> {
        let shape = arr.shape();
        if shape.len() != 2 || shape[0] != 128 || shape[1] < feat_len {
            return Err(PyValueError::new_err(format!(
                "mel shape {:?} incompatible with [128, >= {}]",
                shape, feat_len
            )));
        }
        let cols = shape[1];
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("mel array must be C-contiguous"))?;
        let data = py.detach(|| {
            let mut out = vec![bf16::from_bits(0); feat_len * 128];
            for m in 0..128 {
                let src_row = &slice[m * cols..m * cols + feat_len];
                for (t, &val) in src_row.iter().enumerate() {
                    out[t * 128 + m] = bf16::from_f32(val);
                }
            }
            out
        });
        Ok(Self {
            inner: PreparedMelBuf {
                data: Arc::new(data),
                feat_len,
            },
        })
    }

    /// Transpose a contiguous `[128, T]` uint16 BF16 numpy array directly into contiguous
    /// `[feat_len, 128]` BF16 with the GIL released.
    #[staticmethod]
    fn from_bf16_u16_ct(
        py: Python<'_>,
        arr: PyReadonlyArray2<'_, u16>,
        feat_len: usize,
    ) -> PyResult<Self> {
        let shape = arr.shape();
        if shape.len() != 2 || shape[0] != 128 || shape[1] < feat_len {
            return Err(PyValueError::new_err(format!(
                "mel shape {:?} incompatible with [128, >= {}]",
                shape, feat_len
            )));
        }
        let cols = shape[1];
        let slice = arr
            .as_slice()
            .map_err(|_| PyValueError::new_err("mel array must be C-contiguous"))?;
        let data = py.detach(|| {
            let mut out = vec![bf16::from_bits(0); feat_len * 128];
            for m in 0..128 {
                let src_row = &slice[m * cols..m * cols + feat_len];
                for (t, &bits) in src_row.iter().enumerate() {
                    out[t * 128 + m] = bf16::from_bits(bits);
                }
            }
            out
        });
        Ok(Self {
            inner: PreparedMelBuf {
                data: Arc::new(data),
                feat_len,
            },
        })
    }

    /// Return a copy of the `[feat_len, 128]` BF16 frames as a uint16 numpy array.
    fn to_u16_array<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<u16>>> {
        let bits: Vec<u16> = self.inner.data.iter().map(|v| v.to_bits()).collect();
        PyArray1::from_vec(py, bits).reshape([self.inner.feat_len, 128])
    }
}

/// Zero-GIL pure-Rust Whisper 128-mel BF16 STFT extractor + fast 16 kHz PCM16 WAV parser.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(crate) struct RustMelExtractor {
    inner: NativeWhisperMel,
}

#[gen_stub_pymethods]
#[pymethods]
impl RustMelExtractor {
    /// Initialize from HuggingFace `feature_extractor.mel_filters.T` (`[128, 201]` f32).
    #[new]
    fn new(mel_filters_t: PyReadonlyArray2<'_, f32>) -> PyResult<Self> {
        let shape = mel_filters_t.shape();
        if shape != [128, 201] {
            return Err(PyValueError::new_err(format!(
                "expected mel_filters_t shape [128, 201], got {:?}",
                shape
            )));
        }
        let slice = mel_filters_t
            .as_slice()
            .map_err(|_| PyValueError::new_err("mel_filters_t must be C-contiguous"))?;
        let inner = NativeWhisperMel::new(slice).map_err(PyValueError::new_err)?;
        Ok(Self { inner })
    }

    /// Fast-path decode 16 kHz mono/stereo PCM16 WAV bytes and extract BF16 mel frames with the
    /// Python GIL released. Returns `None` if `raw_bytes` is not 16 kHz PCM16 WAV.
    fn extract_wav(
        &self,
        py: Python<'_>,
        raw_bytes: &Bound<'_, PyBytes>,
    ) -> PyResult<Option<(PreparedMel, usize, f64)>> {
        let raw = raw_bytes.as_bytes();
        let res = py.detach(|| {
            let (wav, dur) = NativeWhisperMel::try_decode_pcm16_wav_16k(raw)?;
            let mel = self.inner.extract_f32(&wav);
            let feat_len = mel.feat_len;
            Some((mel, feat_len, dur))
        });
        Ok(res.map(|(mel, fl, dur)| (PreparedMel { inner: mel }, fl, dur)))
    }

    /// Extract BF16 mel frames from a contiguous mono 16 kHz `float32` numpy array (GIL released).
    fn extract_f32(
        &self,
        py: Python<'_>,
        wav_f32: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<(PreparedMel, usize)> {
        let slice = wav_f32
            .as_slice()
            .map_err(|_| PyValueError::new_err("wav_f32 must be C-contiguous"))?;
        let mel = py.detach(|| self.inner.extract_f32(slice));
        let fl = mel.feat_len;
        Ok((PreparedMel { inner: mel }, fl))
    }

    /// Extract Whisper 128-mel BF16 features directly as a `[128, T]` uint16 numpy array (GIL
    /// released) for zero-copy handoff into vLLM's multimodal pipeline.
    fn extract_f32_ct_u16<'py>(
        &self,
        py: Python<'py>,
        samples: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<(Bound<'py, PyArray2<u16>>, usize)> {
        let slice = samples
            .as_slice()
            .map_err(|_| PyValueError::new_err("samples must be C-contiguous"))?;
        let (bits, feat_len) = py.detach(|| self.inner.extract_f32_ct_u16(slice));
        let arr = PyArray1::from_vec(py, bits).reshape([128, feat_len])?;
        Ok((arr, feat_len))
    }
}

/// Opaque handle to one clip's on-device HBM audio embeddings (`[num_rows, 2048]` BF16) that
/// vLLM's multimodal cache can retain and re-bind to slots with zero copy.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(crate) struct EncodedAudio {
    inner: AudioSpan,
}

#[gen_stub_pymethods]
#[pymethods]
impl EncodedAudio {
    #[getter]
    fn num_rows(&self) -> usize {
        self.inner.num_rows
    }

    #[getter]
    fn nbytes(&self) -> usize {
        self.inner.num_rows * HIDDEN_ROW_BYTES
    }
}

/// 8-PE fused Qwen3-ASR 1.7B engine (`FastAsrEncoder` + `FastAsrDecoderEngine`) with zero-host
/// audio embedding splicing, stateful on-device chunked prefill, fused mixed prefill+decode
/// single-launch, explicit-step vLLM scheduling, and fused 151,936 LM head + greedy argmax.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(crate) struct FastAsr {
    pub(super) encoder: FastAsrEncoder,
    pub(super) decoder: FastAsrDecoderEngine,
    pub(super) context: Shared,
    pub(super) pending_prefills: Mutex<VecDeque<PendingPrefillClip>>,
    pub(super) slot_audio: Mutex<Vec<Option<SlotAudio>>>,
    pub(super) next_buf_id: AtomicU64,
}

#[gen_stub_pymethods]
#[pymethods]
impl FastAsr {
    /// Load `FastAsrEncoder` and `FastAsrDecoderEngine` from `checkpoint_dir` onto `device`.
    #[new]
    fn new(py: Python<'_>, checkpoint_dir: PathBuf, device: &Device) -> Result<Self, Error> {
        let (encoder, decoder) = py.detach(|| -> Result<_, Error> {
            let mut shared = device.shared.lock().unwrap_or_else(PoisonError::into_inner);
            let Context {
                device: dev,
                runtime,
            } = &mut *shared;
            let ckpt = ModelCheckpoint::new(checkpoint_dir.clone(), None)?;
            let encoder = FastAsrEncoder::load(&ckpt, dev)?;
            let decoder = runtime.block_on(FastAsrDecoderEngine::load(dev, &checkpoint_dir))?;
            Ok((encoder, decoder))
        })?;
        Ok(Self {
            encoder,
            decoder,
            context: device.shared.clone(),
            pending_prefills: Mutex::new(VecDeque::new()),
            slot_audio: Mutex::new((0..ASR_MAX_BATCH).map(|_| None).collect()),
            next_buf_id: AtomicU64::new(1),
        })
    }

    #[getter]
    fn max_batch(&self) -> usize {
        ASR_MAX_BATCH
    }

    /// True if any encoded clip still has remaining prefill chunks queued on device.
    fn has_pending_prefill(&self) -> bool {
        !self
            .pending_prefills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Zero-initialize the dense KV cache on device and drop any pending prefill chunks and
    /// per-slot audio buffers.
    fn reset_kv(&self, py: Python<'_>) -> Result<(), Error> {
        self.pending_prefills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        self.slot_audio
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .fill_with(|| None);
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.decoder.reset_kv(device))
        })?;
        Ok(())
    }

    /// Batch-encode `mels` on device into per-slot persistent HBM buffers (splitting into `<= 8`-
    /// window encoder launches automatically when needed) and return each clip's `audio_rows`.
    ///
    /// Existing audio buffers on any mentioned slot are replaced before appending that slot's
    /// clip(s) from this call.
    fn encode_slots(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        mels: Vec<PyRef<'_, PreparedMel>>,
    ) -> PyResult<Vec<usize>> {
        if slots.len() != mels.len() {
            return Err(PyValueError::new_err(
                "slots and mels must have equal length",
            ));
        }
        for &slot in &slots {
            if slot >= ASR_MAX_BATCH {
                return Err(PyValueError::new_err(format!(
                    "slot {slot} >= {ASR_MAX_BATCH}"
                )));
            }
        }
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        let owned_mels: Vec<PreparedMelBuf> = mels.iter().map(|m| m.inner.clone()).collect();
        let rows = py
            .detach(|| -> io::Result<Vec<usize>> {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                let encoded = runtime.block_on(async {
                    let clip_inputs: Vec<AudioClipInput<'_>> = owned_mels
                        .iter()
                        .map(|m| AudioClipInput {
                            mel_frames_bf16: &m.data,
                            feat_len: m.feat_len,
                        })
                        .collect();
                    self.encoder
                        .encode_batch_direct(device, &clip_inputs, ASR_AUDIO_BUF_CAP)
                        .await
                })?;

                let buf = Arc::new(encoded.embeddings);
                let buf_id = self.next_buf_id.fetch_add(1, Ordering::Relaxed);
                let window_stride = if encoded.window_strided {
                    Some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS))
                } else {
                    None
                };
                let mut slot_audio = self
                    .slot_audio
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                for &s in &slots {
                    slot_audio[s] = None;
                }
                for (i, &s) in slots.iter().enumerate() {
                    let span = AudioSpan {
                        audio_buf: Arc::clone(&buf),
                        buf_id,
                        audio_base: encoded.clip_offsets[i],
                        num_rows: encoded.clip_rows[i],
                        window_stride,
                    };
                    match &mut slot_audio[s] {
                        Some(entry) => {
                            entry.total_rows += span.num_rows;
                            entry.spans.push(span);
                        }
                        None => {
                            let total_rows = span.num_rows;
                            slot_audio[s] = Some(SlotAudio {
                                spans: vec![span],
                                total_rows,
                                consumed: 0,
                            });
                        }
                    }
                }
                Ok(encoded.clip_rows)
            })
            .map_err(Error::from)?;
        Ok(rows)
    }

    /// Return zero-copy handles to the encoded audio clip(s) currently bound to `slot` so vLLM
    /// can cache them across requests.
    fn get_slot_audio(&self, slot: usize) -> PyResult<Vec<EncodedAudio>> {
        if slot >= ASR_MAX_BATCH {
            return Err(PyValueError::new_err(format!(
                "slot {slot} >= {ASR_MAX_BATCH}"
            )));
        }
        let slot_audio = self
            .slot_audio
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        Ok(slot_audio[slot]
            .as_ref()
            .map(|entry| {
                entry
                    .spans
                    .iter()
                    .cloned()
                    .map(|inner| EncodedAudio { inner })
                    .collect()
            })
            .unwrap_or_default())
    }

    /// Bind previously cached `EncodedAudio` handle(s) to `slot` with zero copy, resetting that
    /// slot's audio consumption cursor to 0 and returning total bound audio rows.
    fn set_slot_audio(&self, slot: usize, audios: Vec<PyRef<'_, EncodedAudio>>) -> PyResult<usize> {
        if slot >= ASR_MAX_BATCH {
            return Err(PyValueError::new_err(format!(
                "slot {slot} >= {ASR_MAX_BATCH}"
            )));
        }
        let spans: Vec<AudioSpan> = audios.iter().map(|a| a.inner.clone()).collect();
        let total_rows: usize = spans.iter().map(|s| s.num_rows).sum();
        let mut slot_audio = self
            .slot_audio
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        slot_audio[slot] = if spans.is_empty() {
            None
        } else {
            Some(SlotAudio {
                spans,
                total_rows,
                consumed: 0,
            })
        };
        Ok(total_rows)
    }

    /// Drop per-slot audio buffers/state for finished requests.
    fn free_slots(&self, slots: Vec<usize>) -> PyResult<()> {
        for &slot in &slots {
            if slot >= ASR_MAX_BATCH {
                return Err(PyValueError::new_err(format!(
                    "slot {slot} >= {ASR_MAX_BATCH}"
                )));
            }
        }
        let mut slot_audio = self
            .slot_audio
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for slot in slots {
            slot_audio[slot] = None;
        }
        Ok(())
    }

    /// Execute one explicit vLLM scheduler step given 64-row-aligned `prefill_chunks` of the form
    /// `(slot, start_pos, token_ids, has_audio, emit_token)` plus active decode
    /// `(dec_slots, dec_token_ids, dec_positions)`.
    ///
    /// Automatically chooses `FastAsrMixedLaunch`, `FastAsrPrefillLaunch`, or
    /// `FastAsrDecodeLaunch`, splitting cleanly across launches if total aligned rows exceed
    /// 704 (mixed) / 768 (prefill), emits exceed 16 (prefill) / `64 - len(dec_slots)` (mixed),
    /// or staged audio rows exceed `ASR_AUDIO_BUF_CAP - 1` (511).
    ///
    /// Returns `(dec_next_tokens, prefill_emits: list[tuple[slot, token_id]])` in input order.
    #[pyo3(signature = (prefill_chunks, dec_slots, dec_token_ids, dec_positions))]
    fn vllm_step(
        &self,
        py: Python<'_>,
        prefill_chunks: Vec<(usize, usize, Vec<i32>, bool, bool)>,
        dec_slots: Vec<usize>,
        dec_token_ids: Vec<i32>,
        dec_positions: Vec<usize>,
    ) -> PyResult<(Vec<i32>, Vec<(usize, i32)>)> {
        self.vllm_step_inner(py, prefill_chunks, dec_slots, dec_token_ids, dec_positions)
    }

    /// Unified fused scheduler step supporting:
    ///   - encoding `new_slots`/`new_mels` on device into persistent HBM buffers,
    ///   - bounded 64-row-aligned chunked prefill up to `prefill_row_budget` rows,
    ///   - fused `FastAsrMixedLaunch` when both prefill chunks and `dec_slots` are active,
    ///   - pure `FastAsrPrefillLaunch` when `dec_slots` is empty (minimum cold TTFT),
    ///   - pure `FastAsrDecodeLaunch` when no prefill work is queued.
    ///
    /// Returns `(dec_next_tokens, completed_prefills: Vec<(slot, step0_tok)>, has_more_prefill)`.
    #[pyo3(signature = (new_slots, new_mels, new_prefix_ids, new_suffix_ids, dec_slots, dec_token_ids, dec_positions, prefill_row_budget))]
    #[allow(clippy::too_many_arguments)]
    fn mixed_step(
        &self,
        py: Python<'_>,
        new_slots: Vec<usize>,
        new_mels: Vec<PyRef<'_, PreparedMel>>,
        new_prefix_ids: Vec<Vec<i32>>,
        new_suffix_ids: Vec<Vec<i32>>,
        dec_slots: Vec<usize>,
        dec_token_ids: Vec<i32>,
        dec_positions: Vec<usize>,
        prefill_row_budget: usize,
    ) -> PyResult<(Vec<i32>, Vec<(usize, i32)>, bool)> {
        self.mixed_step_inner(
            py,
            new_slots,
            new_mels,
            new_prefix_ids,
            new_suffix_ids,
            dec_slots,
            dec_token_ids,
            dec_positions,
            prefill_row_budget,
        )
    }

    /// Legacy standalone encode + prefill (retained for backwards compatibility).
    #[pyo3(signature = (slots, mels_u16, feat_lens, prefix_ids, suffix_ids))]
    fn encode_and_prefill(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        mels_u16: Vec<PyReadonlyArray2<'_, u16>>,
        feat_lens: Vec<usize>,
        prefix_ids: Vec<Vec<i32>>,
        suffix_ids: Vec<Vec<i32>>,
    ) -> PyResult<Vec<i32>> {
        self.encode_and_prefill_inner(py, slots, mels_u16, feat_lens, prefix_ids, suffix_ids)
    }

    /// Run one wave-sliced 28-layer decode step + fused 151,936 LM head & greedy argmax.
    fn decode_step(
        &self,
        py: Python<'_>,
        slots: Vec<usize>,
        token_ids: Vec<i32>,
        positions: Vec<usize>,
    ) -> Result<Vec<i32>, Error> {
        let next = py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(
                self.decoder
                    .decode_step(device, &slots, &positions, &token_ids),
            )
        })?;
        Ok(next)
    }
}
