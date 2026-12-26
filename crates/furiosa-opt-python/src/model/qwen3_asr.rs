//! The Qwen3-ASR classes: `ForConditionalGeneration` (generic vLLM `Decoder`), `PreparedMel`,
//! `RustMelExtractor` (zero-GIL pure-Rust PCM16 WAV + Whisper 128-mel STFT extractor), and
//! `FastAsr` (8-PE fused single-launch `FastAsrEncoder` + `FastAsrDecoderEngine` supporting
//! standalone prefill/decode AND fused `FastAsrMixedLaunch` chunked prefill + active decode).

use super::asr_mel_rs::{NativeWhisperMel, PreparedMelBuf};
use crate::tensor::Device;
use crate::{Context, Error, Shared};
use furiosa_opt_engine::vision_language::fast_asr_decoder::{
    ASR_AUDIO_BUF_CAP, ASR_MAX_PREFILL_ROWS, AUDIO_PAD_TOKEN_ID, FastAsrDecoderEngine, PrefillClip,
};
use furiosa_opt_engine::vision_language::fast_asr_encoder::{
    AudioClipInput, FastAsrEncoder, WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS,
};
use furiosa_opt_models::load::Checkpoint as ModelCheckpoint;
use furiosa_opt_std::prelude::{HbmBuffer, bf16};
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyModule};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};
use std::collections::VecDeque;
use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

/// Adds the Qwen3-ASR classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedMel>()?;
    module.add_class::<RustMelExtractor>()?;
    module.add_class::<FastAsr>()
}

/// Rust-owned contiguous `[feat_len, 128]` BF16 mel frames (zero copy when passed to `FastAsr`).
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(super) struct PreparedMel {
    inner: PreparedMelBuf,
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
}

/// Zero-GIL pure-Rust Whisper 128-mel BF16 STFT extractor + fast 16 kHz PCM16 WAV parser.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(super) struct RustMelExtractor {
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
}

struct PendingPrefillClip {
    slot: usize,
    full_tokens: Vec<i32>,
    next_pos: usize,
    audio_buf: Arc<HbmBuffer>,
    buf_id: u64,
    audio_base: usize,
    audio_consumed: usize,
    window_stride: Option<(usize, usize)>,
}

/// 8-PE fused Qwen3-ASR 1.7B engine (`FastAsrEncoder` + `FastAsrDecoderEngine`) with zero-host
/// audio embedding splicing, stateful on-device chunked prefill, fused mixed prefill+decode
/// single-launch, and fused 151,936 LM head + greedy argmax.
#[gen_stub_pyclass]
#[pyclass(frozen, module = "engine.qwen3_asr")]
pub(super) struct FastAsr {
    encoder: FastAsrEncoder,
    decoder: FastAsrDecoderEngine,
    context: Shared,
    pending_prefills: Mutex<VecDeque<PendingPrefillClip>>,
    next_buf_id: AtomicU64,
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
            next_buf_id: AtomicU64::new(1),
        })
    }

    #[getter]
    fn max_batch(&self) -> usize {
        64
    }

    /// True if any encoded clip still has remaining prefill chunks queued on device.
    fn has_pending_prefill(&self) -> bool {
        !self
            .pending_prefills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_empty()
    }

    /// Zero-initialize the dense KV cache on device and drop any pending prefill chunks.
    fn reset_kv(&self, py: Python<'_>) -> Result<(), Error> {
        self.pending_prefills
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        py.detach(|| {
            let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
            let Context { device, runtime } = &mut *shared;
            runtime.block_on(self.decoder.reset_kv(device))
        })?;
        Ok(())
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
        let n_new = new_slots.len();
        if new_mels.len() != n_new || new_prefix_ids.len() != n_new || new_suffix_ids.len() != n_new
        {
            return Err(PyValueError::new_err(
                "new_slots, new_mels, new_prefix_ids, and new_suffix_ids must have equal length",
            ));
        }
        if dec_slots.len() != dec_token_ids.len() || dec_slots.len() != dec_positions.len() {
            return Err(PyValueError::new_err(
                "dec_slots, dec_token_ids, and dec_positions must have equal length",
            ));
        }
        // Zero-copy Arc clone of Rust-owned mel buffers under GIL.
        let owned_mels: Vec<PreparedMelBuf> = new_mels.iter().map(|m| m.inner.clone()).collect();

        let res = py
            .detach(|| -> io::Result<(Vec<i32>, Vec<(usize, i32)>, bool)> {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                let mut pending = self
                    .pending_prefills
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);

                runtime.block_on(async {
                    // 1. Encode newly admitted clips once into on-device HBM.
                    if n_new > 0 {
                        let clip_inputs: Vec<AudioClipInput<'_>> = owned_mels
                            .iter()
                            .map(|m| AudioClipInput {
                                mel_frames_bf16: &m.data,
                                feat_len: m.feat_len,
                            })
                            .collect();
                        let encoded = self
                            .encoder
                            .encode_batch_direct(device, &clip_inputs, ASR_AUDIO_BUF_CAP)
                            .await?;
                        let buf = Arc::new(encoded.embeddings);
                        let buf_id = self.next_buf_id.fetch_add(1, Ordering::Relaxed);
                        let window_stride = if encoded.window_strided {
                            Some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS))
                        } else {
                            None
                        };
                        for i in 0..n_new {
                            let arows = encoded.clip_rows[i];
                            let aoff = encoded.clip_offsets[i];
                            let mut full = Vec::with_capacity(
                                new_prefix_ids[i].len() + arows + new_suffix_ids[i].len(),
                            );
                            full.extend_from_slice(&new_prefix_ids[i]);
                            full.resize(full.len() + arows, AUDIO_PAD_TOKEN_ID);
                            full.extend_from_slice(&new_suffix_ids[i]);
                            pending.push_back(PendingPrefillClip {
                                slot: new_slots[i],
                                full_tokens: full,
                                next_pos: 0,
                                audio_buf: Arc::clone(&buf),
                                buf_id,
                                audio_base: aoff,
                                audio_consumed: 0,
                                window_stride,
                            });
                        }
                    }

                    // 2. Fast path: pure decode when no prefill work is queued.
                    if pending.is_empty() {
                        if dec_slots.is_empty() {
                            return Ok((Vec::new(), Vec::new(), false));
                        }
                        let dec = self
                            .decoder
                            .decode_step(device, &dec_slots, &dec_positions, &dec_token_ids)
                            .await?;
                        return Ok((dec, Vec::new(), false));
                    }

                    // 3. Slice bounded 64-row-aligned prefill chunks sharing the front HBM buffer.
                    let has_dec = !dec_slots.is_empty();
                    let raw_cap = if has_dec {
                        prefill_row_budget.min(704)
                    } else {
                        prefill_row_budget.min(ASR_MAX_PREFILL_ROWS)
                    };
                    let max_pf_rows = ((raw_cap / 64).max(1)) * 64;
                    let max_emits = if has_dec {
                        64usize.saturating_sub(dec_slots.len())
                    } else {
                        16
                    };

                    struct SelectedChunk {
                        slot: usize,
                        start_pos: usize,
                        tokens: Vec<i32>,
                        audio_range: (usize, usize, usize),
                        emit_token: bool,
                    }

                    let anchor_buf = Arc::clone(&pending[0].audio_buf);
                    let anchor_buf_id = pending[0].buf_id;
                    let anchor_stride = pending[0].window_stride;

                    let mut selected: Vec<SelectedChunk> = Vec::new();
                    let mut used_aligned = 0usize;
                    let mut used_emits = 0usize;
                    let mut direct_ok = true;
                    let mut used_audio_staging = 0usize;

                    while let Some(front) = pending.front() {
                        if front.buf_id != anchor_buf_id {
                            break;
                        }
                        let rem = front.full_tokens.len() - front.next_pos;
                        let rem_aligned = rem.next_multiple_of(64);
                        let budget_left = max_pf_rows - used_aligned;
                        if rem_aligned <= budget_left {
                            if used_emits + 1 > max_emits && !selected.is_empty() {
                                break;
                            }
                            let slice = front.full_tokens[front.next_pos..].to_vec();
                            let audio_in_slice =
                                slice.iter().filter(|&&t| t == AUDIO_PAD_TOKEN_ID).count();
                            let audio_range = if audio_in_slice > 0 {
                                (front.audio_base, front.audio_consumed, audio_in_slice)
                            } else {
                                (0, 0, 0)
                            };
                            let range_fits = if audio_in_slice == 0 {
                                true
                            } else {
                                let max_k = front.audio_consumed + audio_in_slice - 1;
                                let max_row = match anchor_stride {
                                    Some((lw, sw)) => {
                                        front.audio_base + (max_k / lw) * sw + (max_k % lw)
                                    }
                                    None => front.audio_base + max_k,
                                };
                                max_row < ASR_AUDIO_BUF_CAP
                            };
                            let next_direct = direct_ok && range_fits;
                            if !selected.is_empty()
                                && !next_direct
                                && used_audio_staging + audio_in_slice > ASR_AUDIO_BUF_CAP - 1
                            {
                                break;
                            }
                            let clip = pending.pop_front().unwrap();
                            selected.push(SelectedChunk {
                                slot: clip.slot,
                                start_pos: clip.next_pos,
                                tokens: slice,
                                audio_range,
                                emit_token: true,
                            });
                            used_aligned += rem_aligned;
                            used_emits += 1;
                            direct_ok = next_direct;
                            used_audio_staging += audio_in_slice;
                        } else if selected.is_empty() {
                            // Single clip larger than `max_pf_rows`: take one exact 64-aligned chunk!
                            let front_mut = pending.front_mut().unwrap();
                            let take = max_pf_rows;
                            let end = front_mut.next_pos + take;
                            let slice = front_mut.full_tokens[front_mut.next_pos..end].to_vec();
                            let audio_in_slice =
                                slice.iter().filter(|&&t| t == AUDIO_PAD_TOKEN_ID).count();
                            let audio_range = if audio_in_slice > 0 {
                                (
                                    front_mut.audio_base,
                                    front_mut.audio_consumed,
                                    audio_in_slice,
                                )
                            } else {
                                (0, 0, 0)
                            };
                            let range_fits = if audio_in_slice == 0 {
                                true
                            } else {
                                let max_k = front_mut.audio_consumed + audio_in_slice - 1;
                                let max_row = match anchor_stride {
                                    Some((lw, sw)) => {
                                        front_mut.audio_base + (max_k / lw) * sw + (max_k % lw)
                                    }
                                    None => front_mut.audio_base + max_k,
                                };
                                max_row < ASR_AUDIO_BUF_CAP
                            };
                            let start_pos = front_mut.next_pos;
                            let slot = front_mut.slot;
                            front_mut.next_pos = end;
                            front_mut.audio_consumed += audio_in_slice;
                            selected.push(SelectedChunk {
                                slot,
                                start_pos,
                                tokens: slice,
                                audio_range,
                                emit_token: false,
                            });
                            used_aligned += take;
                            direct_ok = range_fits;
                            break;
                        } else {
                            break;
                        }
                    }

                    // Sort for G=4 quad / G=2 pair boundary alignment.
                    let mut order: Vec<usize> = (0..selected.len()).collect();
                    order.sort_by_key(|&i| {
                        let c = &selected[i];
                        let blks = c.tokens.len().div_ceil(64);
                        (c.start_pos > 0, blks % 4 != 0, blks % 2 != 0, i)
                    });

                    const HIDDEN_ROW_BYTES: usize = 2048 * size_of::<bf16>();
                    let (dec_out, pf_out) = if direct_ok {
                        let ranges: Vec<(usize, usize, usize)> =
                            order.iter().map(|&i| selected[i].audio_range).collect();
                        let pf_clips: Vec<PrefillClip<'_>> = order
                            .iter()
                            .map(|&i| {
                                let c = &selected[i];
                                PrefillClip::new(c.slot, c.start_pos, &c.tokens, None, c.emit_token)
                            })
                            .collect();
                        if has_dec {
                            let r_launch = FastAsrDecoderEngine::pick_mixed_rows(used_aligned)?;
                            self.decoder
                                .mixed_step_direct_strided_with_rows(
                                    device,
                                    &pf_clips,
                                    Some((&*anchor_buf, &ranges[..], anchor_stride)),
                                    &dec_slots,
                                    &dec_positions,
                                    &dec_token_ids,
                                    r_launch,
                                )
                                .await?
                        } else {
                            let r_launch = FastAsrDecoderEngine::pick_prefill_rows(used_aligned)?;
                            let pf = self
                                .decoder
                                .prefill_packed_direct_strided_with_rows(
                                    device,
                                    &pf_clips,
                                    Some((&*anchor_buf, &ranges[..], anchor_stride)),
                                    r_launch,
                                )
                                .await?;
                            (Vec::new(), pf)
                        }
                    } else {
                        let mut sub_bufs: Vec<Option<(HbmBuffer, usize)>> =
                            Vec::with_capacity(order.len());
                        for &i in &order {
                            let (abase, aoff_in_clip, alen) = selected[i].audio_range;
                            if alen > 0 {
                                let start_b = (abase + aoff_in_clip) * HIDDEN_ROW_BYTES;
                                let end_b = (abase + aoff_in_clip + alen) * HIDDEN_ROW_BYTES;
                                let sub =
                                    anchor_buf.alias(start_b..end_b).map_err(io::Error::other)?;
                                sub_bufs.push(Some((sub, alen)));
                            } else {
                                sub_bufs.push(None);
                            }
                        }
                        let pf_clips: Vec<PrefillClip<'_>> = order
                            .iter()
                            .enumerate()
                            .map(|(gi, &i)| {
                                let c = &selected[i];
                                PrefillClip::new(
                                    c.slot,
                                    c.start_pos,
                                    &c.tokens,
                                    sub_bufs[gi].as_ref().map(|(b, r)| (b, *r)),
                                    c.emit_token,
                                )
                            })
                            .collect();
                        if has_dec {
                            let r_launch = FastAsrDecoderEngine::pick_mixed_rows(used_aligned)?;
                            self.decoder
                                .mixed_step_direct_strided_with_rows(
                                    device,
                                    &pf_clips,
                                    None,
                                    &dec_slots,
                                    &dec_positions,
                                    &dec_token_ids,
                                    r_launch,
                                )
                                .await?
                        } else {
                            let r_launch = FastAsrDecoderEngine::pick_prefill_rows(used_aligned)?;
                            let pf = self
                                .decoder
                                .prefill_packed_with_rows(device, &pf_clips, r_launch)
                                .await?;
                            (Vec::new(), pf)
                        }
                    };

                    let mut completed: Vec<(usize, i32)> = Vec::with_capacity(pf_out.len());
                    let mut emit_cursor = 0usize;
                    for &i in &order {
                        if selected[i].emit_token {
                            completed.push((selected[i].slot, pf_out[emit_cursor]));
                            emit_cursor += 1;
                        }
                    }
                    Ok((dec_out, completed, !pending.is_empty()))
                })
            })
            .map_err(Error::from)?;
        Ok(res)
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
        let n = slots.len();
        if mels_u16.len() != n
            || feat_lens.len() != n
            || prefix_ids.len() != n
            || suffix_ids.len() != n
        {
            return Err(PyValueError::new_err(
                "slots, mels_u16, feat_lens, prefix_ids, and suffix_ids must have equal length",
            ));
        }
        if n == 0 {
            return Ok(Vec::new());
        }

        let mut owned_mels: Vec<Vec<bf16>> = Vec::with_capacity(n);
        for (i, arr) in mels_u16.iter().enumerate() {
            let shape = arr.shape();
            if shape.len() != 2 || shape[1] != 128 || shape[0] < feat_lens[i] {
                return Err(PyValueError::new_err(format!(
                    "mel[{i}] shape {:?} incompatible with feat_len {}",
                    shape, feat_lens[i]
                )));
            }
            let slice = arr
                .as_slice()
                .map_err(|_| PyValueError::new_err(format!("mel[{i}] must be C-contiguous")))?;
            let count = feat_lens[i] * 128;
            let bf16_slice =
                unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<bf16>(), count) };
            owned_mels.push(bf16_slice.to_vec());
        }

        let tokens = py
            .detach(|| -> io::Result<Vec<i32>> {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                runtime.block_on(async {
                    let clip_inputs: Vec<AudioClipInput<'_>> = owned_mels
                        .iter()
                        .zip(&feat_lens)
                        .map(|(buf, &fl)| AudioClipInput {
                            mel_frames_bf16: buf,
                            feat_len: fl,
                        })
                        .collect();
                    let encoded = self
                        .encoder
                        .encode_batch_direct(device, &clip_inputs, ASR_AUDIO_BUF_CAP)
                        .await?;

                    struct ChunkSpec {
                        orig_clip_idx: usize,
                        slot: usize,
                        start_pos: usize,
                        tokens: Vec<i32>,
                        audio_range: (usize, usize, usize),
                        emit_token: bool,
                    }
                    const HIDDEN_ROW_BYTES: usize = 2048 * size_of::<bf16>();
                    let direct_buf_ok = encoded.total_rows > 0;
                    let window_stride = if encoded.window_strided {
                        Some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS))
                    } else {
                        None
                    };
                    let mut chunks: Vec<ChunkSpec> = Vec::with_capacity(n);
                    for i in 0..n {
                        let arows = encoded.clip_rows[i];
                        let aoff = encoded.clip_offsets[i];
                        let mut full =
                            Vec::with_capacity(prefix_ids[i].len() + arows + suffix_ids[i].len());
                        full.extend_from_slice(&prefix_ids[i]);
                        full.resize(full.len() + arows, AUDIO_PAD_TOKEN_ID);
                        full.extend_from_slice(&suffix_ids[i]);

                        let mut pos = 0usize;
                        let mut consumed_audio = 0usize;
                        while pos < full.len() {
                            let end = (pos + ASR_MAX_PREFILL_ROWS).min(full.len());
                            let slice = full[pos..end].to_vec();
                            let audio_in_slice =
                                slice.iter().filter(|&&t| t == AUDIO_PAD_TOKEN_ID).count();
                            let audio_range = if audio_in_slice > 0 {
                                (aoff, consumed_audio, audio_in_slice)
                            } else {
                                (0, 0, 0)
                            };
                            chunks.push(ChunkSpec {
                                orig_clip_idx: i,
                                slot: slots[i],
                                start_pos: pos,
                                tokens: slice,
                                audio_range,
                                emit_token: end == full.len(),
                            });
                            consumed_audio += audio_in_slice;
                            pos = end;
                        }
                    }

                    let mut out_tokens = vec![0i32; n];
                    let mut idx = 0usize;
                    while idx < chunks.len() {
                        let mut group_aligned_rows = 0usize;
                        let mut group_emits = 0usize;
                        let mut group_audio = 0usize;
                        let mut group_direct_ok = direct_buf_ok;
                        let start = idx;
                        while idx < chunks.len() {
                            let c = &chunks[idx];
                            let next_aligned =
                                group_aligned_rows + c.tokens.len().next_multiple_of(64);
                            let next_emits = group_emits + usize::from(c.emit_token);
                            let (abase, aoff_in_clip, alen) = c.audio_range;
                            let range_fits_direct = if alen == 0 {
                                true
                            } else {
                                let max_k = aoff_in_clip + alen - 1;
                                let max_row = match window_stride {
                                    Some((lw, sw)) => abase + (max_k / lw) * sw + (max_k % lw),
                                    None => abase + max_k,
                                };
                                max_row < ASR_AUDIO_BUF_CAP
                            };
                            let next_direct_ok = group_direct_ok && range_fits_direct;
                            let next_audio = group_audio + alen;
                            if idx > start
                                && (next_aligned > ASR_MAX_PREFILL_ROWS
                                    || next_emits > 16
                                    || (!next_direct_ok && next_audio > ASR_AUDIO_BUF_CAP - 1))
                            {
                                break;
                            }
                            group_aligned_rows = next_aligned;
                            group_emits = next_emits;
                            group_audio = next_audio;
                            group_direct_ok = next_direct_ok;
                            idx += 1;
                        }

                        let mut order: Vec<usize> = (start..idx).collect();
                        order.sort_by_key(|&ci| {
                            let c = &chunks[ci];
                            let blks = c.tokens.len().div_ceil(64);
                            (c.start_pos > 0, blks % 4 != 0, blks % 2 != 0, ci)
                        });
                        let r_launch = FastAsrDecoderEngine::pick_prefill_rows(group_aligned_rows)?;

                        let got = if group_direct_ok {
                            let ranges: Vec<(usize, usize, usize)> =
                                order.iter().map(|&ci| chunks[ci].audio_range).collect();
                            let prefill_clips: Vec<PrefillClip<'_>> = order
                                .iter()
                                .map(|&ci| {
                                    let c = &chunks[ci];
                                    PrefillClip::new(
                                        c.slot,
                                        c.start_pos,
                                        &c.tokens,
                                        None,
                                        c.emit_token,
                                    )
                                })
                                .collect();
                            self.decoder
                                .prefill_packed_direct_strided_with_rows(
                                    device,
                                    &prefill_clips,
                                    Some((&encoded.embeddings, &ranges[..], window_stride)),
                                    r_launch,
                                )
                                .await?
                        } else {
                            let mut sub_bufs: Vec<Option<(HbmBuffer, usize)>> =
                                Vec::with_capacity(order.len());
                            for &ci in &order {
                                let (abase, aoff_in_clip, alen) = chunks[ci].audio_range;
                                if alen > 0 {
                                    let start_b = (abase + aoff_in_clip) * HIDDEN_ROW_BYTES;
                                    let end_b = (abase + aoff_in_clip + alen) * HIDDEN_ROW_BYTES;
                                    let sub = encoded
                                        .embeddings
                                        .alias(start_b..end_b)
                                        .map_err(io::Error::other)?;
                                    sub_bufs.push(Some((sub, alen)));
                                } else {
                                    sub_bufs.push(None);
                                }
                            }
                            let prefill_clips: Vec<PrefillClip<'_>> = order
                                .iter()
                                .enumerate()
                                .map(|(gi, &ci)| {
                                    let c = &chunks[ci];
                                    PrefillClip::new(
                                        c.slot,
                                        c.start_pos,
                                        &c.tokens,
                                        sub_bufs[gi].as_ref().map(|(b, r)| (b, *r)),
                                        c.emit_token,
                                    )
                                })
                                .collect();
                            self.decoder
                                .prefill_packed_with_rows(device, &prefill_clips, r_launch)
                                .await?
                        };

                        let mut emit_cursor = 0usize;
                        for &ci in &order {
                            if chunks[ci].emit_token {
                                out_tokens[chunks[ci].orig_clip_idx] = got[emit_cursor];
                                emit_cursor += 1;
                            }
                        }
                    }
                    Ok(out_tokens)
                })
            })
            .map_err(Error::from)?;
        Ok(tokens)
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
