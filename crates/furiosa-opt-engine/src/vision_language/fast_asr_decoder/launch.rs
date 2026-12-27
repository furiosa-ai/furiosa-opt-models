//! Device launch execution for [`FastAsrDecoderEngine`]:
//! - `prefill_impl` (`FastAsrPrefillLaunch`)
//! - `mixed_step_impl` (`FastAsrMixedLaunch`)

use std::io;
use std::marker::PhantomData;

use furiosa_opt_models::models::vision_language::qwen3_asr::fast_decoder::{
    AsrAudioBufCap, AsrBatch, AsrHidden, AsrKvChunk, AsrKvHeads, AsrPrefill64, FastAsrMixedLaunch,
    FastAsrPrefillLaunch, MaxAsrKvChunks, PrefillKeep, PrefillShape,
};
use furiosa_opt_models::ops::index::copy as ops_copy;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use crate::AsyncModule;
use crate::function::{Function, forward};

use super::slots::{
    ClipRowBuffers, build_decode_kv_offsets, build_wave_chunk_scalars, fill_clip_rows,
    plan_mixed_blocks, plan_prefill_blocks, read_i32_le, resolve_clip_audio, scalar_tensor,
};
use super::{
    DirectAudio, FastAsrDecoderEngine, HIDDEN_ROW_BYTES, PrefillClip, ROPE_ROW_BYTES, SINK_POS,
};

impl FastAsrDecoderEngine {
    pub(super) async fn prefill_impl<R: PrefillShape + Send + Sync>(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<DirectAudio<'_>>,
    ) -> io::Result<Vec<i32>> {
        let other = io::Error::other;
        let invalid = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);

        let total_rows: usize = clips.iter().map(|c| c.token_ids.len()).sum();
        if total_rows == 0 {
            return Ok(Vec::new());
        }
        if total_rows > R::SIZE {
            return Err(invalid(format!(
                "packed prefill has {total_rows} rows, exceeds launch size {}",
                R::SIZE
            )));
        }

        // Copy all clips' on-device audio embeddings into `audio_staging` starting at row 1 (row 0
        // stays permanently zeroed as the safe dummy row for non-audio tokens).
        let mut token_ids = vec![0i32; R::SIZE];
        let mut audio_offsets = vec![-1i32; R::SIZE];
        let mut positions = vec![0i32; R::SIZE];
        let mut rope_offsets = vec![0i32; R::SIZE];
        let mut row_slots = vec![usize::MAX; R::SIZE];
        let mut keep_row_offsets = [0i32; PrefillKeep::SIZE];
        let mut keep_count = 0usize;

        let aligned_rows: usize = clips
            .iter()
            .map(|c| c.token_ids.len().next_multiple_of(AsrPrefill64::SIZE))
            .sum();
        if R::BLOCKS >= 10 {
            if aligned_rows > R::SIZE {
                return Err(invalid(format!(
                    "R={} requires 64-row block-aligned clips (aligned_rows={} > {})",
                    R::SIZE,
                    aligned_rows,
                    R::SIZE
                )));
            }
            for clip in clips {
                if clip.start_pos % AsrPrefill64::SIZE != 0 {
                    return Err(invalid(format!(
                        "R={} requires start_pos ({}) to be a multiple of 64",
                        R::SIZE,
                        clip.start_pos
                    )));
                }
            }
        }
        let align_clips = clips.len() > 1 && aligned_rows <= R::SIZE;

        if let Some((_, ranges, _)) = direct_audio
            && ranges.len() != clips.len()
        {
            return Err(invalid(format!(
                "direct_audio ranges len {} != clips len {}",
                ranges.len(),
                clips.len()
            )));
        }

        let mut next_audio_row = 1usize;
        let mut audio_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::new();
        let mut cursor = 0usize;

        for (ci, clip) in clips.iter().enumerate() {
            if align_clips {
                cursor = cursor.next_multiple_of(AsrPrefill64::SIZE);
            }
            if clip.slot >= AsrBatch::SIZE {
                return Err(invalid(format!("slot {} >= 64", clip.slot)));
            }
            if clip.start_pos + clip.token_ids.len() > SINK_POS {
                return Err(invalid(format!(
                    "clip end pos {} exceeds max usable KV pos {}",
                    clip.start_pos + clip.token_ids.len(),
                    SINK_POS
                )));
            }
            let clip_audio_base = resolve_clip_audio(
                &self.audio_staging,
                direct_audio,
                ci,
                clip,
                &mut next_audio_row,
                &mut audio_copies,
            )?;
            fill_clip_rows(
                clip,
                cursor,
                clip_audio_base,
                &mut ClipRowBuffers {
                    token_ids: &mut token_ids,
                    positions: &mut positions,
                    rope_offsets: &mut rope_offsets,
                    row_slots: &mut row_slots,
                    audio_offsets: &mut audio_offsets,
                },
            )?;
            if clip.emit_token {
                if clip.token_ids.is_empty() {
                    return Err(invalid("cannot emit token for empty clip".into()));
                }
                if keep_count >= PrefillKeep::SIZE {
                    return Err(invalid(format!(
                        "more than {} clips requesting step-0 tokens in one prefill",
                        PrefillKeep::SIZE
                    )));
                }
                let final_row = cursor + clip.token_ids.len() - 1;
                keep_row_offsets[keep_count] = (final_row * HIDDEN_ROW_BYTES) as i32;
                keep_count += 1;
            }
            cursor += clip.token_ids.len();
        }
        if !audio_copies.is_empty() {
            ops_copy(
                device,
                audio_copies.iter_mut().map(|(from, to)| (&*from, to)),
            )?;
        }

        let plan = plan_prefill_blocks::<R>(&self.scalars, &row_slots, &positions)?;

        // Pack ALL metadata (`token_ids`, `audio_offsets`, `positions`, `rope_offsets`,
        // `mixed_is_b`, `kv_writes[0..BLOCKS]`, mixed `kv_read_offsets`, and `keep_row_offsets`)
        // into ONE single PDMA host->HBM upload (zero extra PCIe roundtrips, 256B-aligned sections).
        let kv_block_bytes = AsrKvHeads::SIZE * AsrPrefill64::SIZE * 4;
        let r_bytes = R::SIZE * 4;
        let kv_writes_total_bytes = R::BLOCKS * kv_block_bytes;
        let mixed_reads_total_bytes = plan.mixed_reads_flat.len() * 4;
        let keep_bytes = PrefillKeep::SIZE * 4;
        let mut packed_meta = Vec::with_capacity(
            5 * r_bytes + kv_writes_total_bytes + mixed_reads_total_bytes + keep_bytes,
        );
        for slice in [
            &token_ids[..],
            &audio_offsets[..],
            &positions[..],
            &rope_offsets[..],
        ] {
            for &v in slice {
                packed_meta.extend_from_slice(&v.to_le_bytes());
            }
        }
        for &v in &plan.mixed_is_b {
            packed_meta.extend_from_slice(&v.to_le_bytes());
        }
        for slice in [
            &plan.kv_writes_flat[..],
            &plan.mixed_reads_flat[..],
            &keep_row_offsets[..],
        ] {
            for &v in slice {
                packed_meta.extend_from_slice(&v.to_le_bytes());
            }
        }
        let meta_buf = HostBufferSlice::from(&packed_meta[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let token_ids_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, 0..r_bytes)?;
        let audio_offsets_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, r_bytes..2 * r_bytes)?;
        let positions_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, 2 * r_bytes..3 * r_bytes)?;
        let rope_offsets_t: HbmTensor<i32, Chip, m![R]> =
            alias(&meta_buf, 3 * r_bytes..4 * r_bytes)?;
        let mixed_is_b_t: HbmTensor<f32, Chip, m![R]> = alias(&meta_buf, 4 * r_bytes..5 * r_bytes)?;
        let writes_base = 5 * r_bytes;
        let mut kv_writes_vec = Vec::with_capacity(R::BLOCKS);
        for b in 0..R::BLOCKS {
            let start = writes_base + b * kv_block_bytes;
            kv_writes_vec.push(alias::<i32, Chip, m![AsrKvHeads, AsrPrefill64]>(
                &meta_buf,
                start..start + kv_block_bytes,
            )?);
        }
        let reads_base = writes_base + kv_writes_total_bytes;
        let mut kv_read_vec = Vec::with_capacity(R::BLOCKS * MaxAsrKvChunks::SIZE);
        for idx_opt in plan.kv_read_idx {
            if let Some(idx) = idx_opt {
                let start = reads_base + idx * kv_block_bytes;
                kv_read_vec.push(alias::<i32, Chip, m![AsrKvHeads, AsrPrefill64]>(
                    &meta_buf,
                    start..start + kv_block_bytes,
                )?);
            } else {
                kv_read_vec.push(alias::<i32, Chip, m![AsrKvHeads, AsrPrefill64]>(
                    &self.zero_read_offsets,
                    ..,
                )?);
            }
        }
        let keep_base = reads_base + mixed_reads_total_bytes;
        let keep_row_offsets_t: HbmTensor<i32, Chip, m![PrefillKeep]> =
            alias(&meta_buf, keep_base..keep_base + keep_bytes)?;
        let audio_embeds_t: HbmTensor<bf16, Chip, m![AsrAudioBufCap, AsrHidden]> =
            if let Some((direct_buf, _, _)) = direct_audio {
                alias(direct_buf, ..AsrAudioBufCap::SIZE * HIDDEN_ROW_BYTES)?
            } else {
                alias(&self.audio_staging, ..)?
            };
        let kv_writes_s = Slice::from(kv_writes_vec);
        let slot_ts_s = Slice::from(plan.slot_ts_vec);
        let chunk_ts_s = Slice::from(plan.chunk_ts_vec);
        let kv_read_s = Slice::from(kv_read_vec);
        let aligned_chunk_ts_s = Slice::from(plan.aligned_chunk_ts_vec);
        let pair_slot_ts_s = Slice::from(plan.pair_slot_ts_vec);
        let quad_slot_ts_s = Slice::from(plan.quad_slot_ts_vec);
        let mixed_slot_a_ts_s = Slice::from(plan.mixed_slot_a_ts_vec);
        let mixed_slot_b_ts_s = Slice::from(plan.mixed_slot_b_ts_vec);
        let mixed_chunk_a_ts_s = Slice::from(plan.mixed_chunk_a_ts_vec);
        let mixed_chunk_b_ts_s = Slice::from(plan.mixed_chunk_b_ts_vec);

        let keep_waves = if keep_count == 0 {
            0
        } else if keep_count <= 8 {
            1
        } else {
            2
        };
        let keep_waves_t = scalar_tensor(&self.scalars, keep_waves)?;

        let launch = FastAsrPrefillLaunch::<R> {
            model: &self.model,
            _rows: PhantomData,
        };
        let out_keep = {
            let mut kv_guard = self
                .kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            Function::new(&launch, forward)
                .forward(
                    device,
                    (),
                    &mut *kv_guard,
                    (
                        &token_ids_t,
                        &audio_embeds_t,
                        &audio_offsets_t,
                        &positions_t,
                        &rope_offsets_t,
                        &kv_writes_s,
                        &slot_ts_s,
                        &chunk_ts_s,
                        &kv_read_s,
                        &aligned_chunk_ts_s,
                        &pair_slot_ts_s,
                        &quad_slot_ts_s,
                        &mixed_slot_a_ts_s,
                        &mixed_slot_b_ts_s,
                        &mixed_chunk_a_ts_s,
                        &mixed_chunk_b_ts_s,
                        &mixed_is_b_t,
                        &keep_row_offsets_t,
                        &keep_waves_t,
                    ),
                )
                .await?
        };

        if keep_count == 0 {
            return Ok(Vec::new());
        }
        let mut raw = vec![0u8; PrefillKeep::SIZE * 4];
        out_keep
            .into_buffer()
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut tokens = Vec::with_capacity(keep_count);
        for i in 0..keep_count {
            tokens.push(read_i32_le(&raw, i)?);
        }
        Ok(tokens)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) async fn mixed_step_impl<R: PrefillShape + Sync + Send, const WAVES: usize>(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<DirectAudio<'_>>,
        dec_slots: &[usize],
        dec_positions: &[usize],
        dec_token_ids: &[i32],
    ) -> io::Result<(Vec<i32>, Vec<i32>)> {
        let invalid = |msg: String| io::Error::new(io::ErrorKind::InvalidInput, msg);
        let other = io::Error::other;

        let n_dec = dec_slots.len();
        if n_dec != dec_positions.len() || n_dec != dec_token_ids.len() || n_dec > AsrBatch::SIZE {
            return Err(invalid(
                "dec_slots, dec_positions, dec_token_ids length mismatch".into(),
            ));
        }
        if let Some((_, ranges, _)) = direct_audio
            && ranges.len() != clips.len()
        {
            return Err(invalid(
                "direct_audio ranges length must match clips length".into(),
            ));
        }

        let pf_blocks = R::BLOCKS - 1;
        let pf_cap_rows = pf_blocks * AsrPrefill64::SIZE;

        let mut token_ids = vec![0i32; R::SIZE];
        let mut audio_offsets = vec![-1i32; R::SIZE];
        let mut positions = vec![0i32; R::SIZE];
        let mut rope_offsets = vec![0i32; R::SIZE];
        let mut row_slots = vec![usize::MAX; pf_cap_rows];
        let mut pf_emit_rows: Vec<usize> = Vec::with_capacity(clips.len());

        let mut dec_active = [false; AsrBatch::SIZE];
        let mut dec_max_pos = 0usize;
        let dec_row_base = pf_cap_rows;
        for i in 0..n_dec {
            let s = dec_slots[i];
            let p = dec_positions[i];
            if s >= AsrBatch::SIZE || p >= SINK_POS {
                return Err(invalid(format!(
                    "decode slot {s} >= 64 or pos {p} >= {SINK_POS}"
                )));
            }
            if dec_active[s] {
                return Err(invalid(format!("duplicate decode slot {s}")));
            }
            dec_active[s] = true;
            let r = dec_row_base + s;
            token_ids[r] = dec_token_ids[i];
            positions[r] = p as i32;
            rope_offsets[r] = (p * ROPE_ROW_BYTES) as i32;
            dec_max_pos = dec_max_pos.max(p);
        }

        let mut cursor = 0usize;
        let mut next_audio_row = 1usize;
        let mut audio_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::new();

        for (ci, clip) in clips.iter().enumerate() {
            if clip.token_ids.is_empty() {
                continue;
            }
            if clip.slot >= AsrBatch::SIZE {
                return Err(invalid(format!("prefill slot {} >= 64", clip.slot)));
            }
            if dec_active[clip.slot] {
                return Err(invalid(format!(
                    "slot {} is active in both decode and prefill",
                    clip.slot
                )));
            }
            if clip.start_pos % AsrKvChunk::SIZE != 0 {
                return Err(invalid(format!(
                    "mixed prefill requires start_pos % 64 == 0 (got {})",
                    clip.start_pos
                )));
            }
            if clip.start_pos + clip.token_ids.len() > SINK_POS {
                return Err(invalid(format!(
                    "prefill end pos {} exceeds {SINK_POS}",
                    clip.start_pos + clip.token_ids.len()
                )));
            }
            cursor = cursor.next_multiple_of(AsrPrefill64::SIZE);
            if cursor + clip.token_ids.len() > pf_cap_rows {
                return Err(invalid(format!(
                    "prefill rows {} exceed mixed prefill capacity {}",
                    cursor + clip.token_ids.len(),
                    pf_cap_rows
                )));
            }

            let clip_audio_base = resolve_clip_audio(
                &self.audio_staging,
                direct_audio,
                ci,
                clip,
                &mut next_audio_row,
                &mut audio_copies,
            )?;
            fill_clip_rows(
                clip,
                cursor,
                clip_audio_base,
                &mut ClipRowBuffers {
                    token_ids: &mut token_ids,
                    positions: &mut positions,
                    rope_offsets: &mut rope_offsets,
                    row_slots: &mut row_slots,
                    audio_offsets: &mut audio_offsets,
                },
            )?;
            if clip.emit_token {
                pf_emit_rows.push(cursor + clip.token_ids.len() - 1);
            }
            cursor += clip.token_ids.len();
        }
        if !audio_copies.is_empty() {
            ops_copy(
                device,
                audio_copies.iter_mut().map(|(from, to)| (&*from, to)),
            )?;
        }

        let n_pf_emit = pf_emit_rows.len();
        let n_lm_total = n_dec + n_pf_emit;
        if n_lm_total > AsrBatch::SIZE {
            return Err(invalid(format!(
                "decode ({n_dec}) + prefill emits ({n_pf_emit}) exceeds 64"
            )));
        }

        let block_plan = plan_mixed_blocks::<R>(&self.scalars, &row_slots, &positions)?;
        let dec_active_chunks = (dec_max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1);
        let dec_wave_chunks_vec =
            build_wave_chunk_scalars(&self.scalars, &dec_active, &positions, dec_row_base, WAVES)?;
        let dec_kv_off = build_decode_kv_offsets(&dec_active, &positions, dec_row_base);

        let mut lm_row_offsets = vec![0i32; AsrBatch::SIZE];
        for (i, &s) in dec_slots.iter().enumerate() {
            lm_row_offsets[i] = ((dec_row_base + s) * HIDDEN_ROW_BYTES) as i32;
        }
        for (j, &row) in pf_emit_rows.iter().enumerate() {
            lm_row_offsets[n_dec + j] = (row * HIDDEN_ROW_BYTES) as i32;
        }
        let lm_waves = if n_lm_total <= 8 {
            1
        } else if n_lm_total <= 16 {
            2
        } else if n_lm_total <= 32 {
            4
        } else {
            8
        };

        let r_bytes = R::SIZE * 4;
        let kv_off_bytes = AsrKvHeads::SIZE * AsrBatch::SIZE * 4;
        let lm_off_bytes = AsrBatch::SIZE * 4;
        let mut packed: Vec<u8> = Vec::with_capacity(4 * r_bytes + kv_off_bytes + lm_off_bytes);
        for slice in [
            &token_ids[..],
            &audio_offsets[..],
            &positions[..],
            &rope_offsets[..],
            &dec_kv_off[..],
            &lm_row_offsets[..],
        ] {
            for &v in slice {
                packed.extend_from_slice(&v.to_le_bytes());
            }
        }
        let meta_buf = HostBufferSlice::from(&packed[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;

        let token_ids_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, 0..r_bytes)?;
        let audio_offsets_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, r_bytes..2 * r_bytes)?;
        let positions_t: HbmTensor<i32, Chip, m![R]> = alias(&meta_buf, 2 * r_bytes..3 * r_bytes)?;
        let dec_pos_start = 2 * r_bytes + dec_row_base * 4;
        let dec_positions_t: HbmTensor<i32, Chip, m![AsrBatch]> =
            alias(&meta_buf, dec_pos_start..dec_pos_start + AsrBatch::SIZE * 4)?;
        let rope_offsets_t: HbmTensor<i32, Chip, m![R]> =
            alias(&meta_buf, 3 * r_bytes..4 * r_bytes)?;
        let dec_kv_off_t: HbmTensor<i32, Chip, m![AsrKvHeads, AsrBatch]> =
            alias(&meta_buf, 4 * r_bytes..4 * r_bytes + kv_off_bytes)?;
        let lm_row_offsets_t: HbmTensor<i32, Chip, m![AsrBatch]> = alias(
            &meta_buf,
            4 * r_bytes + kv_off_bytes..4 * r_bytes + kv_off_bytes + lm_off_bytes,
        )?;

        let audio_embeds_t: HbmTensor<bf16, Chip, m![AsrAudioBufCap, AsrHidden]> =
            if let Some((direct_buf, _, _)) = direct_audio {
                alias(direct_buf, ..AsrAudioBufCap::SIZE * HIDDEN_ROW_BYTES)?
            } else {
                alias(&self.audio_staging, ..)?
            };

        let pf_slot_s = Slice::from(block_plan.slot_ts_vec);
        let pf_aligned_s = Slice::from(block_plan.aligned_chunk_ts_vec);
        let dec_active_chunks_t = scalar_tensor(&self.scalars, dec_active_chunks)?;
        let dec_wave_chunks_s = Slice::from(dec_wave_chunks_vec);
        let lm_waves_t = scalar_tensor(&self.scalars, lm_waves)?;

        let out_tokens_t = {
            let mut kv_guard = self
                .kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let launch = FastAsrMixedLaunch::<R, WAVES> {
                model: &self.model,
                _rows: PhantomData,
            };
            Function::new(&launch, forward)
                .forward(
                    device,
                    (),
                    &mut *kv_guard,
                    (
                        &token_ids_t,
                        &audio_embeds_t,
                        &audio_offsets_t,
                        &positions_t,
                        &rope_offsets_t,
                        &dec_positions_t,
                        &pf_slot_s,
                        &pf_aligned_s,
                        &dec_kv_off_t,
                        &dec_active_chunks_t,
                        &dec_wave_chunks_s,
                        &lm_row_offsets_t,
                        &lm_waves_t,
                    ),
                )
                .await?
        };

        let mut raw = vec![0u8; AsrBatch::SIZE * 4];
        out_tokens_t
            .into_buffer()
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut dec_out = Vec::with_capacity(n_dec);
        for i in 0..n_dec {
            dec_out.push(read_i32_le(&raw, i)?);
        }
        let mut pf_out = Vec::with_capacity(n_pf_emit);
        for j in 0..n_pf_emit {
            pf_out.push(read_i32_le(&raw, n_dec + j)?);
        }
        Ok((dec_out, pf_out))
    }
}
