//! The Qwen3-ASR classes: `PreparedMel`, `RustMelExtractor` (zero-GIL pure-Rust PCM16 WAV +
//! Whisper 128-mel STFT extractor), `EncodedAudio`, and `FastAsr` (8-PE fused single-launch
//! `FastAsrEncoder` + `FastAsrDecoderEngine` supporting standalone prefill/decode, fused
//! `FastAsrMixedLaunch` chunked prefill + active decode, and explicit-step vLLM execution).

use crate::{Context, Error};
use furiosa_opt_engine::vision_language::fast_asr_decoder::{
    ASR_AUDIO_BUF_CAP, ASR_MAX_PREFILL_ROWS, AUDIO_PAD_TOKEN_ID, FastAsrDecoderEngine, PrefillClip,
};
use furiosa_opt_engine::vision_language::fast_asr_encoder::{
    AudioClipInput, WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS,
};
use furiosa_opt_models::ops::index::copy as ops_copy;
use furiosa_opt_std::prelude::{Device as OptDevice, HbmBuffer, bf16};
use numpy::{PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;
use std::io;
use std::sync::{Arc, PoisonError};

pub(super) use bindings::{EncodedAudio, FastAsr, PreparedMel, RustMelExtractor};

mod bindings;
mod mel;
mod step;

pub(super) const ASR_MAX_BATCH: usize = 64;
pub(super) const ASR_MAX_MIXED_PREFILL_ROWS: usize = 704;
pub(super) const HIDDEN_ROW_BYTES: usize = 2048 * size_of::<bf16>();

pub(super) type DirectSlice<'a> = (
    &'a HbmBuffer,
    &'a [(usize, usize, usize)],
    Option<(usize, usize)>,
);

#[derive(Clone)]
pub(super) struct AudioSpan {
    pub(super) audio_buf: Arc<HbmBuffer>,
    pub(super) buf_id: u64,
    pub(super) audio_base: usize,
    pub(super) num_rows: usize,
    pub(super) window_stride: Option<(usize, usize)>,
}

pub(super) struct SlotAudio {
    pub(super) spans: Vec<AudioSpan>,
    pub(super) total_rows: usize,
    pub(super) consumed: usize,
}

pub(super) struct DirectAudioRef {
    pub(super) buf: Arc<HbmBuffer>,
    pub(super) buf_id: u64,
    pub(super) base: usize,
    pub(super) local_off: usize,
    pub(super) len: usize,
    pub(super) stride: Option<(usize, usize)>,
}

pub(super) struct PendingPrefillClip {
    pub(super) slot: usize,
    pub(super) full_tokens: Vec<i32>,
    pub(super) next_pos: usize,
    pub(super) audio_buf: Arc<HbmBuffer>,
    pub(super) buf_id: u64,
    pub(super) audio_base: usize,
    pub(super) audio_consumed: usize,
    pub(super) window_stride: Option<(usize, usize)>,
}

pub(super) struct PreparedChunk {
    pub(super) slot: usize,
    pub(super) start_pos: usize,
    pub(super) tokens: Vec<i32>,
    pub(super) audio_spans: Option<(Vec<AudioSpan>, usize, usize)>,
    pub(super) direct_ref: Option<DirectAudioRef>,
    pub(super) emit_idx: Option<usize>,
}

struct LegacyChunkSpec {
    orig_clip_idx: usize,
    slot: usize,
    start_pos: usize,
    tokens: Vec<i32>,
    audio_range: (usize, usize, usize),
    emit_token: bool,
}

impl FastAsr {
    #[allow(clippy::too_many_arguments)]
    pub(super) async fn dispatch_group(
        &self,
        device: &mut OptDevice,
        pf_clips: &[PrefillClip<'_>],
        direct: Option<DirectSlice<'_>>,
        aligned_rows: usize,
        use_mixed: bool,
        dec_slots: &[usize],
        dec_positions: &[usize],
        dec_token_ids: &[i32],
    ) -> io::Result<(Vec<i32>, Vec<i32>)> {
        if use_mixed {
            let r_launch = FastAsrDecoderEngine::pick_mixed_rows(aligned_rows)?;
            self.decoder
                .mixed_step_direct_strided_with_rows(
                    device,
                    pf_clips,
                    direct,
                    dec_slots,
                    dec_positions,
                    dec_token_ids,
                    r_launch,
                )
                .await
        } else {
            let r_launch = FastAsrDecoderEngine::pick_prefill_rows(aligned_rows)?;
            let pf = match direct {
                Some(_) => {
                    self.decoder
                        .prefill_packed_direct_strided_with_rows(device, pf_clips, direct, r_launch)
                        .await?
                }
                None => {
                    self.decoder
                        .prefill_packed_with_rows(device, pf_clips, r_launch)
                        .await?
                }
            };
            Ok((Vec::new(), pf))
        }
    }

    pub(super) fn encode_and_prefill_inner(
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
            // SAFETY: `bf16` is `#[repr(transparent)]` over `u16`.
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

                    let direct_buf_ok = encoded.total_rows > 0;
                    let window_stride = if encoded.window_strided {
                        Some((WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS))
                    } else {
                        None
                    };
                    let mut chunks: Vec<LegacyChunkSpec> = Vec::with_capacity(n);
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
                            chunks.push(LegacyChunkSpec {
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
                            let range_fits =
                                range_fits_direct(abase, aoff_in_clip, alen, window_stride);
                            let next_direct_ok = group_direct_ok && range_fits;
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
                            (
                                c.start_pos > 0,
                                !blks.is_multiple_of(4),
                                !blks.is_multiple_of(2),
                                ci,
                            )
                        });

                        let (_, got) = if group_direct_ok {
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
                            self.dispatch_group(
                                device,
                                &prefill_clips,
                                Some((&encoded.embeddings, &ranges[..], window_stride)),
                                group_aligned_rows,
                                false,
                                &[],
                                &[],
                                &[],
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
                            self.dispatch_group(
                                device,
                                &prefill_clips,
                                None,
                                group_aligned_rows,
                                false,
                                &[],
                                &[],
                                &[],
                            )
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

    pub(super) fn prepare_vllm_chunks(
        &self,
        prefill_chunks: Vec<(usize, usize, Vec<i32>, bool, bool)>,
        dec_active: &[bool; ASR_MAX_BATCH],
        has_dec: bool,
    ) -> PyResult<(Vec<PreparedChunk>, usize)> {
        let max_sub_rows = if has_dec {
            ASR_MAX_MIXED_PREFILL_ROWS
        } else {
            ASR_MAX_PREFILL_ROWS
        };
        let mut prepared: Vec<PreparedChunk> = Vec::with_capacity(prefill_chunks.len());
        let mut total_emits = 0usize;

        let mut slot_audio = self
            .slot_audio
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut next_consumed: [Option<usize>; ASR_MAX_BATCH] = [None; ASR_MAX_BATCH];

        for (slot, start_pos, token_ids, has_audio, emit_token) in prefill_chunks {
            if slot >= ASR_MAX_BATCH {
                return Err(PyValueError::new_err(format!(
                    "prefill slot {slot} >= {ASR_MAX_BATCH}"
                )));
            }
            if dec_active[slot] {
                return Err(PyValueError::new_err(format!(
                    "slot {slot} is active in both decode and prefill"
                )));
            }
            if start_pos % 64 != 0 {
                return Err(PyValueError::new_err(format!(
                    "prefill start_pos ({start_pos}) must be a multiple of 64"
                )));
            }
            if token_ids.is_empty() {
                if emit_token {
                    return Err(PyValueError::new_err(format!(
                        "slot {slot} has emit_token=True with empty token_ids"
                    )));
                }
                continue;
            }

            let emit_slot_idx = if emit_token {
                let idx = total_emits;
                total_emits += 1;
                Some(idx)
            } else {
                None
            };

            let mut cur_consumed = if has_audio {
                if start_pos == 0 {
                    0usize
                } else if let Some(c) = next_consumed[slot] {
                    c
                } else {
                    slot_audio[slot].as_ref().map_or(0, |sa| sa.consumed)
                }
            } else {
                0usize
            };

            let mut off = 0usize;
            while off < token_ids.len() {
                let rem = token_ids.len() - off;
                let mut take = rem.min(max_sub_rows);
                if has_audio {
                    let audio_count = token_ids[off..off + take]
                        .iter()
                        .filter(|&&t| t == AUDIO_PAD_TOKEN_ID)
                        .count();
                    if audio_count > ASR_AUDIO_BUF_CAP - 1 {
                        let mut blk_end = 0usize;
                        let mut blk_audio = 0usize;
                        while blk_end + 64 <= take {
                            let step_audio = token_ids[off + blk_end..off + blk_end + 64]
                                .iter()
                                .filter(|&&t| t == AUDIO_PAD_TOKEN_ID)
                                .count();
                            if blk_audio + step_audio > ASR_AUDIO_BUF_CAP - 1 {
                                break;
                            }
                            blk_end += 64;
                            blk_audio += step_audio;
                        }
                        take = blk_end;
                    }
                }
                if take < rem {
                    take = (take / 64) * 64;
                }
                let slice = token_ids[off..off + take].to_vec();
                let is_last = off + take == token_ids.len();
                let audio_in_slice = if has_audio {
                    slice.iter().filter(|&&t| t == AUDIO_PAD_TOKEN_ID).count()
                } else {
                    0
                };

                let (audio_spans, direct_ref) = if audio_in_slice > 0 {
                    let entry = slot_audio[slot].as_ref().ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "slot {slot} has has_audio=True with {audio_in_slice} audio tokens but no encoded audio"
                        ))
                    })?;
                    if cur_consumed + audio_in_slice > entry.total_rows {
                        return Err(PyValueError::new_err(format!(
                            "slot {slot} audio rows exhausted: need {}..{}, have {}",
                            cur_consumed,
                            cur_consumed + audio_in_slice,
                            entry.total_rows
                        )));
                    }
                    let dref = find_direct_audio_ref(&entry.spans, cur_consumed, audio_in_slice);
                    let spans_tuple = (entry.spans.clone(), cur_consumed, audio_in_slice);
                    cur_consumed += audio_in_slice;
                    (Some(spans_tuple), dref)
                } else {
                    (None, None)
                };

                prepared.push(PreparedChunk {
                    slot,
                    start_pos: start_pos + off,
                    tokens: slice,
                    audio_spans,
                    direct_ref,
                    emit_idx: if is_last { emit_slot_idx } else { None },
                });
                off += take;
            }

            if has_audio {
                next_consumed[slot] = Some(cur_consumed);
            }
        }

        for (slot, consumed_opt) in next_consumed.into_iter().enumerate() {
            if let (Some(consumed), Some(entry)) = (consumed_opt, slot_audio[slot].as_mut()) {
                entry.consumed = consumed;
            }
        }
        Ok((prepared, total_emits))
    }
}

/// Adds the Qwen3-ASR classes to `module`.
pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<PreparedMel>()?;
    module.add_class::<RustMelExtractor>()?;
    module.add_class::<EncodedAudio>()?;
    module.add_class::<FastAsr>()
}

/// Whether `len` audio rows starting at `off` inside a clip at `base` stay within the direct
/// `ASR_AUDIO_BUF_CAP` addressable range.
pub(super) fn range_fits_direct(
    base: usize,
    off: usize,
    len: usize,
    stride: Option<(usize, usize)>,
) -> bool {
    if len == 0 {
        return true;
    }
    let max_k = off + len - 1;
    let max_row = match stride {
        Some((lw, sw)) => base + (max_k / lw) * sw + (max_k % lw),
        None => base + max_k,
    };
    max_row < ASR_AUDIO_BUF_CAP
}

/// If `offset..offset + len` lies inside a single `AudioSpan` with `max_row < ASR_AUDIO_BUF_CAP`,
/// return a zero-copy direct reference to that span's HBM buffer.
pub(super) fn find_direct_audio_ref(
    spans: &[AudioSpan],
    offset: usize,
    len: usize,
) -> Option<DirectAudioRef> {
    if len == 0 {
        return None;
    }
    let mut cursor = 0usize;
    for span in spans {
        let end = cursor + span.num_rows;
        if offset >= cursor && offset + len <= end {
            let local_off = offset - cursor;
            if range_fits_direct(span.audio_base, local_off, len, span.window_stride) {
                return Some(DirectAudioRef {
                    buf: Arc::clone(&span.audio_buf),
                    buf_id: span.buf_id,
                    base: span.audio_base,
                    local_off,
                    len,
                    stride: span.window_stride,
                });
            }
            return None;
        }
        cursor = end;
    }
    None
}

/// Return a contiguous `[len, 2048]` BF16 HBM buffer covering `offset..offset + len` across
/// `spans`, aliasing with zero copy whenever the requested range is already contiguous.
pub(super) fn materialize_audio_spans(
    device: &mut OptDevice,
    spans: &[AudioSpan],
    offset: usize,
    len: usize,
) -> io::Result<HbmBuffer> {
    let mut ranges: Vec<(&HbmBuffer, usize, usize)> = Vec::new();
    let mut remaining = len;
    let mut cur_off = offset;
    let mut span_start = 0usize;

    for span in spans {
        if remaining == 0 {
            break;
        }
        let span_end = span_start + span.num_rows;
        if cur_off < span_end {
            let local_start = cur_off - span_start;
            let take = remaining.min(span_end - cur_off);
            match span.window_stride {
                None => {
                    ranges.push((&*span.audio_buf, span.audio_base + local_start, take));
                }
                Some((lw, sw)) => {
                    let mut k = local_start;
                    let k_end = local_start + take;
                    while k < k_end {
                        let win = k / lw;
                        let in_win = k % lw;
                        let piece = (k_end - k).min(lw - in_win);
                        ranges.push((&*span.audio_buf, span.audio_base + win * sw + in_win, piece));
                        k += piece;
                    }
                }
            }
            cur_off += take;
            remaining -= take;
        }
        span_start = span_end;
    }

    if remaining != 0 || ranges.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("audio span range {offset}..{} out of bounds", offset + len),
        ));
    }

    if ranges.len() == 1 {
        let (buf, row0, nrows) = ranges[0];
        return buf
            .alias(row0 * HIDDEN_ROW_BYTES..(row0 + nrows) * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other);
    }

    let dst = HbmBuffer::alloc(device, len * HIDDEN_ROW_BYTES).map_err(io::Error::other)?;
    let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(ranges.len());
    let mut dst_row = 0usize;
    for (buf, row0, nrows) in ranges {
        let src = buf
            .alias(row0 * HIDDEN_ROW_BYTES..(row0 + nrows) * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        let dst_slice = dst
            .alias(dst_row * HIDDEN_ROW_BYTES..(dst_row + nrows) * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        copies.push((src, dst_slice));
        dst_row += nrows;
    }
    ops_copy(device, copies.iter_mut().map(|(s, d)| (&*s, d)))?;
    Ok(dst)
}
