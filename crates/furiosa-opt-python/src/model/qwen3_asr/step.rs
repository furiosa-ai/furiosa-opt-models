//! Chunked prefill and fused mixed prefill+decode step execution (`vllm_step`, `mixed_step`) for
//! [`FastAsr`].

use super::bindings::{FastAsr, PreparedMel};
use super::mel::PreparedMelBuf;
use super::{
    ASR_MAX_BATCH, ASR_MAX_MIXED_PREFILL_ROWS, AudioSpan, PendingPrefillClip,
    materialize_audio_spans, range_fits_direct,
};
use crate::{Context, Error};
use furiosa_opt_engine::vision_language::fast_asr_decoder::{
    ASR_AUDIO_BUF_CAP, ASR_MAX_PREFILL_ROWS, AUDIO_PAD_TOKEN_ID, PrefillClip,
};
use furiosa_opt_engine::vision_language::fast_asr_encoder::{
    AudioClipInput, WINDOW_LIVE_ROWS, WINDOW_STRIDE_ROWS,
};
use furiosa_opt_std::prelude::HbmBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::io;
use std::sync::atomic::Ordering;
use std::sync::{Arc, PoisonError};

type StepOutput = (Vec<i32>, Vec<(usize, i32)>);
type MixedStepOutput = (Vec<i32>, Vec<(usize, i32)>, bool);

struct SelectedChunk {
    slot: usize,
    start_pos: usize,
    tokens: Vec<i32>,
    audio_range: (usize, usize, usize),
    emit_token: bool,
}

impl FastAsr {
    pub(super) fn vllm_step_inner(
        &self,
        py: Python<'_>,
        prefill_chunks: Vec<(usize, usize, Vec<i32>, bool, bool)>,
        dec_slots: Vec<usize>,
        dec_token_ids: Vec<i32>,
        dec_positions: Vec<usize>,
    ) -> PyResult<StepOutput> {
        let n_dec = dec_slots.len();
        if n_dec != dec_token_ids.len() || n_dec != dec_positions.len() {
            return Err(PyValueError::new_err(
                "dec_slots, dec_token_ids, and dec_positions must have equal length",
            ));
        }
        if n_dec > ASR_MAX_BATCH {
            return Err(PyValueError::new_err(format!(
                "dec_slots length {n_dec} > {ASR_MAX_BATCH}"
            )));
        }
        let mut dec_active = [false; ASR_MAX_BATCH];
        for &s in &dec_slots {
            if s >= ASR_MAX_BATCH {
                return Err(PyValueError::new_err(format!(
                    "decode slot {s} >= {ASR_MAX_BATCH}"
                )));
            }
            if dec_active[s] {
                return Err(PyValueError::new_err(format!("duplicate decode slot {s}")));
            }
            dec_active[s] = true;
        }

        if prefill_chunks.is_empty() {
            return self.run_pure_decode(py, &dec_slots, &dec_positions, &dec_token_ids);
        }

        let (prepared, total_emits) =
            self.prepare_vllm_chunks(prefill_chunks, &dec_active, !dec_slots.is_empty())?;
        if prepared.is_empty() {
            return self.run_pure_decode(py, &dec_slots, &dec_positions, &dec_token_ids);
        }

        let res = py
            .detach(|| -> io::Result<StepOutput> {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                runtime.block_on(async {
                    let mut dec_pending = !dec_slots.is_empty();
                    let mut dec_out = Vec::new();
                    let mut emitted_out = vec![(0usize, 0i32); total_emits];

                    let mut idx = 0usize;
                    while idx < prepared.len() {
                        let use_mixed = dec_pending;
                        let max_rows = if use_mixed {
                            ASR_MAX_MIXED_PREFILL_ROWS
                        } else {
                            ASR_MAX_PREFILL_ROWS
                        };
                        let max_emits = if use_mixed {
                            ASR_MAX_BATCH.saturating_sub(dec_slots.len())
                        } else {
                            16
                        };

                        let start = idx;
                        let mut group_aligned_rows = 0usize;
                        let mut group_emits = 0usize;
                        let mut group_audio = 0usize;
                        let mut group_slots = [false; ASR_MAX_BATCH];
                        let mut group_direct_ok = true;
                        let mut group_anchor_buf_id: Option<u64> = None;

                        while idx < prepared.len() {
                            let c = &prepared[idx];
                            let c_aligned = c.tokens.len().next_multiple_of(64);
                            let c_emit = usize::from(c.emit_idx.is_some());
                            let c_audio = c.audio_spans.as_ref().map_or(0, |(_, _, l)| *l);
                            let (next_direct_ok, next_anchor_id) = if c_audio == 0 {
                                (group_direct_ok, group_anchor_buf_id)
                            } else if !group_direct_ok {
                                (false, group_anchor_buf_id)
                            } else if let Some(ref dref) = c.direct_ref {
                                match group_anchor_buf_id {
                                    None => (true, Some(dref.buf_id)),
                                    Some(id) if id == dref.buf_id => (true, Some(id)),
                                    Some(_) => (false, group_anchor_buf_id),
                                }
                            } else {
                                (false, group_anchor_buf_id)
                            };

                            if idx > start
                                && (group_slots[c.slot]
                                    || group_aligned_rows + c_aligned > max_rows
                                    || group_emits + c_emit > max_emits
                                    || (!next_direct_ok
                                        && group_audio + c_audio > ASR_AUDIO_BUF_CAP - 1))
                            {
                                break;
                            }

                            group_slots[c.slot] = true;
                            group_aligned_rows += c_aligned;
                            group_emits += c_emit;
                            group_audio += c_audio;
                            group_direct_ok = next_direct_ok;
                            group_anchor_buf_id = next_anchor_id;
                            idx += 1;
                        }

                        let mut order: Vec<usize> = (start..idx).collect();
                        order.sort_by_key(|&ci| {
                            let c = &prepared[ci];
                            let blks = c.tokens.len().div_ceil(64);
                            (c.start_pos > 0, blks % 4 != 0, blks % 2 != 0, ci)
                        });

                        let (d_out, pf_out) = if group_audio > 0 && group_direct_ok {
                            let anchor = order
                                .iter()
                                .find_map(|&ci| prepared[ci].direct_ref.as_ref())
                                .ok_or_else(|| {
                                    io::Error::other(
                                        "group_audio > 0 without direct audio reference",
                                    )
                                })?;
                            let ranges: Vec<(usize, usize, usize)> = order
                                .iter()
                                .map(|&ci| match prepared[ci].direct_ref.as_ref() {
                                    Some(d) => (d.base, d.local_off, d.len),
                                    None => (0, 0, 0),
                                })
                                .collect();
                            let pf_clips: Vec<PrefillClip<'_>> = order
                                .iter()
                                .map(|&ci| {
                                    let c = &prepared[ci];
                                    PrefillClip::new(
                                        c.slot,
                                        c.start_pos,
                                        &c.tokens,
                                        None,
                                        c.emit_idx.is_some(),
                                    )
                                })
                                .collect();
                            self.dispatch_group(
                                device,
                                &pf_clips,
                                Some((&*anchor.buf, &ranges[..], anchor.stride)),
                                group_aligned_rows,
                                use_mixed,
                                &dec_slots,
                                &dec_positions,
                                &dec_token_ids,
                            )
                            .await?
                        } else {
                            let mut sub_bufs: Vec<Option<(HbmBuffer, usize)>> =
                                Vec::with_capacity(order.len());
                            for &ci in &order {
                                if let Some((ref spans, off, len)) = prepared[ci].audio_spans {
                                    let buf = materialize_audio_spans(device, spans, off, len)?;
                                    sub_bufs.push(Some((buf, len)));
                                } else {
                                    sub_bufs.push(None);
                                }
                            }
                            let pf_clips: Vec<PrefillClip<'_>> = order
                                .iter()
                                .enumerate()
                                .map(|(gi, &ci)| {
                                    let c = &prepared[ci];
                                    PrefillClip::new(
                                        c.slot,
                                        c.start_pos,
                                        &c.tokens,
                                        sub_bufs[gi].as_ref().map(|(b, r)| (b, *r)),
                                        c.emit_idx.is_some(),
                                    )
                                })
                                .collect();
                            self.dispatch_group(
                                device,
                                &pf_clips,
                                None,
                                group_aligned_rows,
                                use_mixed,
                                &dec_slots,
                                &dec_positions,
                                &dec_token_ids,
                            )
                            .await?
                        };
                        if use_mixed {
                            dec_out = d_out;
                            dec_pending = false;
                        }

                        let mut emit_cursor = 0usize;
                        for &ci in &order {
                            if let Some(eidx) = prepared[ci].emit_idx {
                                emitted_out[eidx] = (prepared[ci].slot, pf_out[emit_cursor]);
                                emit_cursor += 1;
                            }
                        }
                    }

                    Ok((dec_out, emitted_out))
                })
            })
            .map_err(Error::from)?;
        Ok(res)
    }

    fn run_pure_decode(
        &self,
        py: Python<'_>,
        dec_slots: &[usize],
        dec_positions: &[usize],
        dec_token_ids: &[i32],
    ) -> PyResult<StepOutput> {
        if dec_slots.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let dec = py
            .detach(|| {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                runtime.block_on(self.decoder.decode_step(
                    device,
                    dec_slots,
                    dec_positions,
                    dec_token_ids,
                ))
            })
            .map_err(Error::from)?;
        Ok((dec, Vec::new()))
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn mixed_step_inner(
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
    ) -> PyResult<MixedStepOutput> {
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
        let owned_mels: Vec<PreparedMelBuf> = new_mels.iter().map(|m| m.inner.clone()).collect();

        let res = py
            .detach(|| -> io::Result<MixedStepOutput> {
                let mut shared = self.context.lock().unwrap_or_else(PoisonError::into_inner);
                let Context { device, runtime } = &mut *shared;
                let mut pending = self
                    .pending_prefills
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);

                runtime.block_on(async {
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

                    let Some(first_pending) = pending.front() else {
                        if dec_slots.is_empty() {
                            return Ok((Vec::new(), Vec::new(), false));
                        }
                        let dec = self
                            .decoder
                            .decode_step(device, &dec_slots, &dec_positions, &dec_token_ids)
                            .await?;
                        return Ok((dec, Vec::new(), false));
                    };

                    let has_dec = !dec_slots.is_empty();
                    let raw_cap = if has_dec {
                        prefill_row_budget.min(ASR_MAX_MIXED_PREFILL_ROWS)
                    } else {
                        prefill_row_budget.min(ASR_MAX_PREFILL_ROWS)
                    };
                    let max_pf_rows = ((raw_cap / 64).max(1)) * 64;
                    let max_emits = if has_dec {
                        ASR_MAX_BATCH.saturating_sub(dec_slots.len())
                    } else {
                        16
                    };

                    let anchor_buf = Arc::clone(&first_pending.audio_buf);
                    let anchor_buf_id = first_pending.buf_id;
                    let anchor_stride = first_pending.window_stride;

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
                            let range_fits = range_fits_direct(
                                front.audio_base,
                                front.audio_consumed,
                                audio_in_slice,
                                anchor_stride,
                            );
                            let next_direct = direct_ok && range_fits;
                            if !selected.is_empty()
                                && !next_direct
                                && used_audio_staging + audio_in_slice > ASR_AUDIO_BUF_CAP - 1
                            {
                                break;
                            }
                            let Some(clip) = pending.pop_front() else {
                                break;
                            };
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
                            let Some(front_mut) = pending.front_mut() else {
                                break;
                            };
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
                            let range_fits = range_fits_direct(
                                front_mut.audio_base,
                                front_mut.audio_consumed,
                                audio_in_slice,
                                anchor_stride,
                            );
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

                    let mut order: Vec<usize> = (0..selected.len()).collect();
                    order.sort_by_key(|&i| {
                        let c = &selected[i];
                        let blks = c.tokens.len().div_ceil(64);
                        (
                            c.start_pos > 0,
                            !blks.is_multiple_of(4),
                            !blks.is_multiple_of(2),
                            i,
                        )
                    });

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
                        self.dispatch_group(
                            device,
                            &pf_clips,
                            Some((&*anchor_buf, &ranges[..], anchor_stride)),
                            used_aligned,
                            has_dec,
                            &dec_slots,
                            &dec_positions,
                            &dec_token_ids,
                        )
                        .await?
                    } else {
                        let mut sub_bufs: Vec<Option<(HbmBuffer, usize)>> =
                            Vec::with_capacity(order.len());
                        for &i in &order {
                            let (abase, aoff_in_clip, alen) = selected[i].audio_range;
                            if alen > 0 {
                                let span = AudioSpan {
                                    audio_buf: Arc::clone(&anchor_buf),
                                    buf_id: anchor_buf_id,
                                    audio_base: abase,
                                    num_rows: aoff_in_clip + alen,
                                    window_stride: anchor_stride,
                                };
                                let sub =
                                    materialize_audio_spans(device, &[span], aoff_in_clip, alen)?;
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
                        self.dispatch_group(
                            device,
                            &pf_clips,
                            None,
                            used_aligned,
                            has_dec,
                            &dec_slots,
                            &dec_positions,
                            &dec_token_ids,
                        )
                        .await?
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
}
