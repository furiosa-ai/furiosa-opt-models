//! Slot, block, audio-staging, and KV-offset planning helpers for [`super::FastAsrDecoderEngine`].

use std::io;

use furiosa_opt_models::models::vision_language::qwen3_asr::fast_decoder::{
    AsrAudioBufCap, AsrBatch, AsrKvCap, AsrKvChunk, AsrKvHeads, AsrPrefill64, MaxAsrKvChunks,
    PrefillShape,
};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use super::{
    CHUNK_BYTES, DirectAudio, HEAD_BYTES, HIDDEN_ROW_BYTES, PrefillClip, ROPE_ROW_BYTES, SINK_POS,
};

pub(super) type AudioSliceSpec = (usize, usize, usize, Option<(usize, usize)>);
pub(super) type ScalarTensor = HbmTensor<i32, Chip, m![1]>;

/// Host-precomputed block metadata and pre-aliased scalar tensors for `FastAsrPrefillLaunch`.
pub(super) struct PrefillBlockPlan {
    pub(super) slot_ts_vec: Vec<ScalarTensor>,
    pub(super) chunk_ts_vec: Vec<ScalarTensor>,
    pub(super) aligned_chunk_ts_vec: Vec<ScalarTensor>,
    pub(super) pair_slot_ts_vec: Vec<ScalarTensor>,
    pub(super) quad_slot_ts_vec: Vec<ScalarTensor>,
    pub(super) mixed_slot_a_ts_vec: Vec<ScalarTensor>,
    pub(super) mixed_slot_b_ts_vec: Vec<ScalarTensor>,
    pub(super) mixed_chunk_a_ts_vec: Vec<ScalarTensor>,
    pub(super) mixed_chunk_b_ts_vec: Vec<ScalarTensor>,
    pub(super) mixed_is_b: Vec<f32>,
    pub(super) kv_writes_flat: Vec<i32>,
    pub(super) mixed_reads_flat: Vec<i32>,
    pub(super) kv_read_idx: Vec<Option<usize>>,
}

/// Host-precomputed block slot and aligned-chunk scalar tensors for `FastAsrMixedLaunch`.
pub(super) struct MixedBlockPlan {
    pub(super) slot_ts_vec: Vec<ScalarTensor>,
    pub(super) aligned_chunk_ts_vec: Vec<ScalarTensor>,
}

/// Mutable row buffers filled per clip before packing into a single PDMA metadata upload.
pub(super) struct ClipRowBuffers<'a> {
    pub(super) token_ids: &'a mut [i32],
    pub(super) positions: &'a mut [i32],
    pub(super) rope_offsets: &'a mut [i32],
    pub(super) row_slots: &'a mut [usize],
    pub(super) audio_offsets: &'a mut [i32],
}

/// Alias one pre-uploaded scalar constant in `0..=64`.
pub(super) fn scalar_tensor(scalars: &[HbmBuffer], value: usize) -> io::Result<ScalarTensor> {
    let buf = scalars.get(value).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "scalar constant {value} out of pre-uploaded range 0..{}",
                scalars.len()
            ),
        )
    })?;
    alias::<i32, Chip, m![1]>(buf, ..)
}

/// Resolve one clip's audio embedding source (direct HBM or queued copy into `audio_staging`).
pub(super) fn resolve_clip_audio(
    audio_staging: &HbmBuffer,
    direct_audio: Option<DirectAudio<'_>>,
    ci: usize,
    clip: &PrefillClip<'_>,
    next_audio_row: &mut usize,
    audio_copies: &mut Vec<(HbmBuffer, HbmBuffer)>,
) -> io::Result<Option<AudioSliceSpec>> {
    let invalid = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);
    if let Some((_, ranges, stride_opt)) = direct_audio {
        let &(base, clip_off, num_rows) = ranges.get(ci).ok_or_else(|| {
            invalid(format!(
                "direct_audio clip index {ci} out of bounds (len {})",
                ranges.len()
            ))
        })?;
        if num_rows == 0 {
            return Ok(None);
        }
        let max_k = clip_off + num_rows - 1;
        let max_row = match stride_opt {
            Some((live_w, stride_w)) => base + (max_k / live_w) * stride_w + (max_k % live_w),
            None => base + max_k,
        };
        if max_row >= AsrAudioBufCap::SIZE {
            return Err(invalid(format!(
                "direct audio max_row {max_row} exceeds audio cap {}",
                AsrAudioBufCap::SIZE
            )));
        }
        Ok(Some((base, clip_off, num_rows, stride_opt)))
    } else if let Some((buf, num_rows)) = clip.audio_embeds {
        if num_rows == 0 {
            return Ok(None);
        }
        if *next_audio_row + num_rows > AsrAudioBufCap::SIZE {
            return Err(invalid(format!(
                "total packed audio rows {} exceeds audio staging cap {}",
                *next_audio_row + num_rows - 1,
                AsrAudioBufCap::SIZE - 1
            )));
        }
        let src = buf
            .alias(..num_rows * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        let dst = audio_staging
            .alias(
                *next_audio_row * HIDDEN_ROW_BYTES..(*next_audio_row + num_rows) * HIDDEN_ROW_BYTES,
            )
            .map_err(io::Error::other)?;
        audio_copies.push((src, dst));
        let base = *next_audio_row;
        *next_audio_row += num_rows;
        Ok(Some((base, 0usize, num_rows, None)))
    } else {
        Ok(None)
    }
}

/// Fill token, position, RoPE, slot, and on-device audio-offset rows for one clip starting at
/// `cursor`.
pub(super) fn fill_clip_rows(
    clip: &PrefillClip<'_>,
    cursor: usize,
    clip_audio_base: Option<AudioSliceSpec>,
    bufs: &mut ClipRowBuffers<'_>,
) -> io::Result<()> {
    let mut audio_seen = 0usize;
    for (i, &tok) in clip.token_ids.iter().enumerate() {
        let r = cursor + i;
        let pos = clip.start_pos + i;
        bufs.token_ids[r] = tok;
        bufs.positions[r] = pos as i32;
        bufs.rope_offsets[r] = (pos * ROPE_ROW_BYTES) as i32;
        bufs.row_slots[r] = clip.slot;
        if tok == clip.audio_placeholder_id
            && let Some((base, clip_off, num_rows, stride_opt)) = clip_audio_base
        {
            if audio_seen >= num_rows {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("more audio placeholders than audio_embeds rows ({num_rows})"),
                ));
            }
            let k = clip_off + audio_seen;
            let row_idx = match stride_opt {
                Some((live_w, stride_w)) => base + (k / live_w) * stride_w + (k % live_w),
                None => base + k,
            };
            bufs.audio_offsets[r] = row_idx as i32;
            audio_seen += 1;
        }
    }
    Ok(())
}

/// Build per-64-row-block KV write offsets, homogeneous vs mixed flags, aligned-chunk hints,
/// active chunk counts, superblock pair/quad group flags, and (only for mixed blocks) per-row KV
/// read chunk offsets for `FastAsrPrefillLaunch`.
pub(super) fn plan_prefill_blocks<R: PrefillShape>(
    scalars: &[HbmBuffer],
    row_slots: &[usize],
    positions: &[i32],
) -> io::Result<PrefillBlockPlan> {
    let mut block_slots = Vec::with_capacity(R::BLOCKS);
    let mut block_chunks = Vec::with_capacity(R::BLOCKS);
    let mut block_aligned_chunks = Vec::with_capacity(R::BLOCKS);
    let mut slot_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut chunk_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut aligned_chunk_ts_vec = Vec::with_capacity(R::BLOCKS + 2);
    let mut mixed_slot_a_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut mixed_slot_b_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut mixed_chunk_a_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut mixed_chunk_b_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut mixed_is_b = vec![0.0f32; R::SIZE];

    let kv_block_elems = AsrKvHeads::SIZE * AsrPrefill64::SIZE;
    let mut kv_writes_flat: Vec<i32> = Vec::with_capacity(R::BLOCKS * kv_block_elems);
    let mut mixed_reads_flat: Vec<i32> = Vec::new();
    let mut kv_read_idx: Vec<Option<usize>> = Vec::with_capacity(R::BLOCKS * MaxAsrKvChunks::SIZE);

    let mut prev_slot = 0usize;
    let mut prev_chunks = 1usize;
    let mut prev_aligned_chunk = MaxAsrKvChunks::SIZE;

    for b in 0..R::BLOCKS {
        let base_r = b * AsrPrefill64::SIZE;
        let mut single_slot: Option<usize> = None;
        let mut second_slot: Option<usize> = None;
        let mut more_than_two = false;
        let mut is_mixed = false;
        let mut max_pos = 0usize;
        let mut max_pos_a = 0usize;
        let mut max_pos_b = 0usize;
        for r in 0..AsrPrefill64::SIZE {
            let s = row_slots[base_r + r];
            if s != usize::MAX {
                let p = positions[base_r + r] as usize;
                max_pos = max_pos.max(p);
                match (single_slot, second_slot) {
                    (None, _) => {
                        single_slot = Some(s);
                        max_pos_a = max_pos_a.max(p);
                    }
                    (Some(sa), _) if sa == s => {
                        max_pos_a = max_pos_a.max(p);
                    }
                    (Some(_), None) => {
                        is_mixed = true;
                        second_slot = Some(s);
                        max_pos_b = max_pos_b.max(p);
                    }
                    (Some(_), Some(sb)) if sb == s => {
                        max_pos_b = max_pos_b.max(p);
                    }
                    _ => {
                        is_mixed = true;
                        more_than_two = true;
                    }
                }
            }
        }
        let (is_two_slot_mixed, ms_a, ms_b, mc_a, mc_b) = if is_mixed && !more_than_two {
            if let (Some(sa), Some(sb)) = (single_slot, second_slot) {
                for r in 0..AsrPrefill64::SIZE {
                    if row_slots[base_r + r] == sb {
                        mixed_is_b[base_r + r] = 1.0f32;
                    }
                }
                (
                    true,
                    sa,
                    sb,
                    (max_pos_a + 1).div_ceil(AsrKvChunk::SIZE).max(1),
                    (max_pos_b + 1).div_ceil(AsrKvChunk::SIZE).max(1),
                )
            } else {
                (false, 0, AsrBatch::SIZE, 1, 1)
            }
        } else {
            (false, 0, AsrBatch::SIZE, 1, 1)
        };
        mixed_slot_a_ts_vec.push(scalar_tensor(scalars, ms_a)?);
        mixed_slot_b_ts_vec.push(scalar_tensor(scalars, ms_b)?);
        mixed_chunk_a_ts_vec.push(scalar_tensor(scalars, mc_a)?);
        mixed_chunk_b_ts_vec.push(scalar_tensor(scalars, mc_b)?);

        let (block_slot_val, active_chunks) = if is_mixed {
            (
                AsrBatch::SIZE,
                (max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1),
            )
        } else if let Some(s) = single_slot {
            let ac = (max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1);
            prev_slot = s;
            prev_chunks = ac;
            (s, ac)
        } else {
            // 100%-padding trailing block: carry forward the preceding slot & active_chunks so
            // trailing pad blocks cleanly join `G=2`/`G=4` homogeneous superblocks and keep
            // `chunk_ts[b0 + G - 1] == max(active_chunks)`.
            (prev_slot, prev_chunks)
        };

        let mut aligned_chunk = MaxAsrKvChunks::SIZE; // 16 => scatter fallback
        if !is_mixed && block_slot_val < AsrBatch::SIZE {
            if single_slot.is_some() {
                // Allow aligned chunk write even when trailing rows of this block are padding
                // (`row_slots == usize::MAX`), as long as valid rows form a contiguous prefix
                // `0..valid_len` with `positions[base_r + r] == p0 + r` (`p0 % 64 == 0`).
                let p0 = positions[base_r] as usize;
                if row_slots[base_r] != usize::MAX && p0.is_multiple_of(AsrKvChunk::SIZE) {
                    let c = p0 / AsrKvChunk::SIZE;
                    if c < MaxAsrKvChunks::SIZE {
                        let mut ok = true;
                        let mut seen_pad = false;
                        for r in 0..AsrPrefill64::SIZE {
                            if row_slots[base_r + r] == usize::MAX {
                                seen_pad = true;
                            } else if seen_pad || positions[base_r + r] as usize != p0 + r {
                                ok = false;
                                break;
                            }
                        }
                        if ok {
                            aligned_chunk = c;
                        }
                    }
                }
            } else if b > 0 && prev_aligned_chunk + 1 < MaxAsrKvChunks::SIZE - 1 {
                // 100%-padding trailing block carrying forward `prev_slot`: chain onto the next
                // unused chunk (< 15) so `meta.all_aligned` stays true without touching SINK_POS.
                aligned_chunk = prev_aligned_chunk + 1;
            }
        }
        prev_aligned_chunk = aligned_chunk;

        block_slots.push(block_slot_val);
        block_chunks.push(active_chunks);
        block_aligned_chunks.push(aligned_chunk);
        slot_ts_vec.push(scalar_tensor(scalars, block_slot_val)?);
        chunk_ts_vec.push(scalar_tensor(scalars, active_chunks)?);
        aligned_chunk_ts_vec.push(scalar_tensor(scalars, aligned_chunk)?);

        for h in 0..AsrKvHeads::SIZE {
            for r in 0..AsrPrefill64::SIZE {
                let s = row_slots[base_r + r];
                let (dst_slot, dst_pos) = if s != usize::MAX {
                    (s, positions[base_r + r] as usize)
                } else {
                    (single_slot.unwrap_or(prev_slot), SINK_POS)
                };
                kv_writes_flat.push(
                    (((h * AsrBatch::SIZE + dst_slot) * AsrKvCap::SIZE + dst_pos) * HEAD_BYTES)
                        as i32,
                );
            }
        }

        for c in 0..MaxAsrKvChunks::SIZE {
            if is_mixed && !is_two_slot_mixed && c < active_chunks {
                let idx = mixed_reads_flat.len() / kv_block_elems;
                for h in 0..AsrKvHeads::SIZE {
                    for r in 0..AsrPrefill64::SIZE {
                        let s = row_slots[base_r + r];
                        let src_slot = if s != usize::MAX { s } else { 0 };
                        mixed_reads_flat.push(
                            (((h * AsrBatch::SIZE + src_slot) * MaxAsrKvChunks::SIZE + c)
                                * CHUNK_BYTES) as i32,
                        );
                    }
                }
                kv_read_idx.push(Some(idx));
            } else {
                kv_read_idx.push(None);
            }
        }
    }

    // Precompute homogeneous pair (`G=2`) and quad (`G=4`) superblock slot flags using
    // pre-uploaded scalars (ZERO extra PDMA).
    let mut pair_slots = Vec::with_capacity(R::BLOCKS / 2);
    let mut pair_slot_ts_vec = Vec::with_capacity((R::BLOCKS / 2).max(1));
    for p in 0..R::BLOCKS / 2 {
        let s0 = block_slots[2 * p];
        let s1 = block_slots[2 * p + 1];
        let ps =
            if s0 < AsrBatch::SIZE && s0 == s1 && block_chunks[2 * p + 1] >= block_chunks[2 * p] {
                s0
            } else {
                AsrBatch::SIZE
            };
        pair_slots.push(ps);
        pair_slot_ts_vec.push(scalar_tensor(scalars, ps)?);
    }
    if pair_slot_ts_vec.is_empty() {
        pair_slot_ts_vec.push(scalar_tensor(scalars, AsrBatch::SIZE)?);
    }

    let mut quad_slot_ts_vec = Vec::with_capacity(3);
    let quad_starts: &[usize] = match R::BLOCKS {
        4 => &[0],
        6 => &[2],
        8 => &[0, 4],
        10 => &[0, 4],
        12 => &[0, 4, 8],
        _ => &[],
    };
    let mut quad_ok_mask = 0usize;
    for (qi, &b0) in quad_starts.iter().enumerate() {
        let s0 = block_slots[b0];
        let c_last = block_chunks[b0 + 3];
        let ok = s0 < AsrBatch::SIZE
            && block_slots[b0 + 1] == s0
            && block_slots[b0 + 2] == s0
            && block_slots[b0 + 3] == s0
            && c_last >= block_chunks[b0]
            && c_last >= block_chunks[b0 + 1]
            && c_last >= block_chunks[b0 + 2];
        if ok && qi < 2 {
            quad_ok_mask |= 1usize << (4 + qi);
        }
        let qs = if ok { s0 } else { AsrBatch::SIZE };
        quad_slot_ts_vec.push(scalar_tensor(scalars, qs)?);
    }
    if quad_slot_ts_vec.is_empty() {
        quad_slot_ts_vec.push(scalar_tensor(scalars, AsrBatch::SIZE)?);
    }

    // Append 2 host-precomputed scalars onto `aligned_chunk_ts_vec` using pre-uploaded
    // `scalars` (ZERO extra PDMA, ZERO runtime `if` chains in NPU MIR, only 1 SPM slot!):
    // - `[R::BLOCKS]`: `aligned_base` (`0..=15` if all `R::BLOCKS` contiguous on `slots[0]`, else `16`)
    // - `[R::BLOCKS + 1]`: bit-packed `flags`
    let all_aligned = block_slots[0] < AsrBatch::SIZE
        && block_aligned_chunks[0] + R::BLOCKS <= MaxAsrKvChunks::SIZE
        && (1..R::BLOCKS).all(|b| {
            block_slots[b] == block_slots[0]
                && block_aligned_chunks[b] == block_aligned_chunks[0] + b
        });
    let aligned_base = if all_aligned {
        block_aligned_chunks[0]
    } else {
        MaxAsrKvChunks::SIZE
    };
    let mut pair_kv_ok_mask = 0usize;
    let mut all_pairs_ok = true;
    for p in 0..R::BLOCKS / 2 {
        let s0 = block_slots[2 * p];
        let s1 = block_slots[2 * p + 1];
        let ac0 = block_aligned_chunks[2 * p];
        let ac1 = block_aligned_chunks[2 * p + 1];
        let ok = s0 < AsrBatch::SIZE
            && s0 == s1
            && ac0 < MaxAsrKvChunks::SIZE
            && ac0 % 2 == 0
            && ac1 == ac0 + 1;
        if ok {
            pair_kv_ok_mask |= 1usize << p;
        } else {
            all_pairs_ok = false;
        }
    }
    let flags = if R::BLOCKS >= 10 {
        let all_pairs_bad = usize::from(!all_pairs_ok);
        let first3_bad = usize::from(!(0..3).all(|p| pair_slots[p] < AsrBatch::SIZE));
        let tail_bad = usize::from(!(3..R::BLOCKS / 2).all(|p| pair_slots[p] < AsrBatch::SIZE));
        all_pairs_bad | (first3_bad << 1) | (tail_bad << 2)
    } else {
        pair_kv_ok_mask | quad_ok_mask
    };
    aligned_chunk_ts_vec.push(scalar_tensor(scalars, aligned_base)?);
    aligned_chunk_ts_vec.push(scalar_tensor(scalars, flags)?);

    Ok(PrefillBlockPlan {
        slot_ts_vec,
        chunk_ts_vec,
        aligned_chunk_ts_vec,
        pair_slot_ts_vec,
        quad_slot_ts_vec,
        mixed_slot_a_ts_vec,
        mixed_slot_b_ts_vec,
        mixed_chunk_a_ts_vec,
        mixed_chunk_b_ts_vec,
        mixed_is_b,
        kv_writes_flat,
        mixed_reads_flat,
        kv_read_idx,
    })
}

/// Build prefill block slot/aligned-chunk scalars and pair/quad flags for `FastAsrMixedLaunch`.
pub(super) fn plan_mixed_blocks<R: PrefillShape>(
    scalars: &[HbmBuffer],
    row_slots: &[usize],
    positions: &[i32],
) -> io::Result<MixedBlockPlan> {
    let pf_blocks = R::BLOCKS - 1;
    let mut block_slots = vec![AsrBatch::SIZE; R::BLOCKS];
    let mut block_aligned_chunks = vec![MaxAsrKvChunks::SIZE; R::BLOCKS];
    for b in 0..pf_blocks {
        let base_r = b * AsrPrefill64::SIZE;
        let s = row_slots[base_r];
        if s != usize::MAX {
            let p0 = positions[base_r] as usize;
            block_slots[b] = s;
            block_aligned_chunks[b] = p0 / AsrKvChunk::SIZE;
        }
    }

    let mut pair_kv_flags = 0usize;
    let mut pair_attn_flags = 0usize;
    for p in 0..(pf_blocks / 2) {
        let b0 = 2 * p;
        let s0 = block_slots[b0];
        let s1 = block_slots[b0 + 1];
        let ac0 = block_aligned_chunks[b0];
        let ac1 = block_aligned_chunks[b0 + 1];
        if s0 < AsrBatch::SIZE && s0 == s1 && ac1 >= ac0 {
            pair_attn_flags |= 1usize << p;
            if ac0 < MaxAsrKvChunks::SIZE && ac0 % 2 == 0 && ac1 == ac0 + 1 {
                pair_kv_flags |= 1usize << p;
            }
        }
    }

    let mut quad_flags = 0usize;
    if pf_blocks >= 5 {
        let s0 = block_slots[0];
        if s0 < AsrBatch::SIZE
            && block_slots[1] == s0
            && block_slots[2] == s0
            && block_slots[3] == s0
            && block_aligned_chunks[3] >= block_aligned_chunks[0]
            && block_aligned_chunks[3] >= block_aligned_chunks[1]
            && block_aligned_chunks[3] >= block_aligned_chunks[2]
        {
            quad_flags |= 1;
        }
    }

    let mut slot_ts_vec = Vec::with_capacity(R::BLOCKS);
    let mut aligned_chunk_ts_vec = Vec::with_capacity(R::BLOCKS + 3);
    for b in 0..R::BLOCKS {
        slot_ts_vec.push(scalar_tensor(scalars, block_slots[b])?);
        aligned_chunk_ts_vec.push(scalar_tensor(scalars, block_aligned_chunks[b])?);
    }
    aligned_chunk_ts_vec.push(scalar_tensor(scalars, pair_kv_flags)?);
    aligned_chunk_ts_vec.push(scalar_tensor(scalars, pair_attn_flags)?);
    aligned_chunk_ts_vec.push(scalar_tensor(scalars, quad_flags)?);

    Ok(MixedBlockPlan {
        slot_ts_vec,
        aligned_chunk_ts_vec,
    })
}

/// Build per-wave active chunk-count scalar tensors for `decode_step` and `mixed_step_impl`.
pub(super) fn build_wave_chunk_scalars(
    scalars: &[HbmBuffer],
    active: &[bool; AsrBatch::SIZE],
    positions: &[i32],
    pos_base: usize,
    waves: usize,
) -> io::Result<Vec<ScalarTensor>> {
    let mut out = Vec::with_capacity(waves);
    for w in 0..waves {
        let mut has_active = false;
        let mut w_max_pos = 0usize;
        for lane in 0..8 {
            let s = w * 8 + lane;
            if active[s] {
                has_active = true;
                w_max_pos = w_max_pos.max(positions[pos_base + s] as usize);
            }
        }
        let wc = if has_active {
            (w_max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1)
        } else {
            0
        };
        out.push(scalar_tensor(scalars, wc)?);
    }
    Ok(out)
}

/// Build `[AsrKvHeads, AsrBatch]` byte offsets for decode KV scatter writes (routing inactive slots
/// to `SINK_POS`).
pub(super) fn build_decode_kv_offsets(
    active: &[bool; AsrBatch::SIZE],
    positions: &[i32],
    pos_base: usize,
) -> Vec<i32> {
    let mut kv_off = vec![0i32; AsrKvHeads::SIZE * AsrBatch::SIZE];
    for h in 0..AsrKvHeads::SIZE {
        for s in 0..AsrBatch::SIZE {
            let p = if active[s] {
                positions[pos_base + s] as usize
            } else {
                SINK_POS
            };
            kv_off[h * AsrBatch::SIZE + s] =
                (((h * AsrBatch::SIZE + s) * AsrKvCap::SIZE + p) * HEAD_BYTES) as i32;
        }
    }
    kv_off
}

/// Decode little-endian `i32` at slot `idx` from raw host bytes without panicking.
pub(super) fn read_i32_le(raw: &[u8], idx: usize) -> io::Result<i32> {
    let start = idx * 4;
    let slice = raw.get(start..start + 4).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("token buffer too short for index {idx} (len {})", raw.len()),
        )
    })?;
    Ok(i32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}
