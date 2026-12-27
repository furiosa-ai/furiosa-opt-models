//! Zero-intermediate-host-sync 4-PE decode step (`fast_step_pe4`) and on-device
//! first-token / code-predictor sampling state management for [`Speaking`].

use super::fast_pe4::{
    append_decode_kv_offsets, append_pf_block_kv_offsets, append_pred_uniforms, fill_pf_pos_rope,
    split_pf_blocks,
};
use super::sampling::{Draws, Sampling, mix_seed_i32};
use super::*;

impl Speaking {
    pub(super) async fn ensure_pred_sampling(
        &self,
        device: &mut Device,
        sampling: Sampling,
    ) -> io::Result<()> {
        let greedy = sampling.temperature <= 0.0;
        let samp_key = (
            sampling.temperature.to_bits(),
            sampling.top_k,
            sampling.top_p.to_bits(),
        );
        if self
            .pred_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|c| c.key)
            == Some(samp_key)
        {
            return Ok(());
        }
        let inv_temp_val: f32 = if greedy {
            1.0
        } else {
            1.0 / sampling.temperature
        };
        let top_p_val: f32 = if greedy {
            1.0
        } else {
            sampling.top_p.clamp(1e-6, 1.0)
        };
        let k_limit = if greedy {
            1
        } else if sampling.top_k == 0 || sampling.top_k >= TopK50::SIZE {
            TopK50::SIZE
        } else {
            sampling.top_k
        };
        let k_steps_val: i32 = if greedy { 1 } else { k_limit as i32 };
        let apply_top_p_val: i32 = if !greedy && top_p_val < 1.0 { 1 } else { 0 };
        let mut k_mask_bytes = Vec::with_capacity(TopK50::SIZE * 8 * 4);
        for k in 0..TopK50::SIZE {
            push_f32_rep8(&mut k_mask_bytes, if k < k_limit { 1.0 } else { 0.0 });
        }
        let built = CachedSampling {
            key: samp_key,
            inv_temp: alias(
                &upload_bytes(device, &inv_temp_val.to_le_bytes()).await?,
                ..,
            )?,
            top_p: alias(&upload_bytes(device, &top_p_val.to_le_bytes()).await?, ..)?,
            k_steps: alias(&upload_bytes(device, &k_steps_val.to_le_bytes()).await?, ..)?,
            apply_top_p: alias(
                &upload_bytes(device, &apply_top_p_val.to_le_bytes()).await?,
                ..,
            )?,
            k_mask: alias(&upload_bytes(device, &k_mask_bytes).await?, ..)?,
            live_waves: {
                let mut raw = Vec::with_capacity(16);
                push_i32s(&mut raw, &[1, 2, 3, 4]);
                let buf = upload_bytes(device, &raw).await?;
                [
                    alias(&buf, 0..4)?,
                    alias(&buf, 4..8)?,
                    alias(&buf, 8..12)?,
                    alias(&buf, 12..16)?,
                ]
            },
        };
        *self
            .pred_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(built);
        Ok(())
    }

    async fn ensure_first_sampler_state(
        &self,
        device: &mut Device,
    ) -> io::Result<&FirstSamplerState> {
        if let Some(state) = self.first_sampler_state.get() {
            return Ok(state);
        }
        let vocab = Talked::SIZE;
        let mut ranks_bytes = Vec::with_capacity(vocab * 4);
        let mut salts_bytes = Vec::with_capacity(vocab * 4);
        let mut salt_state: u64 = 0x517C_C1B7_2722_0A95;
        for v in 0..vocab {
            ranks_bytes.extend_from_slice(&(((vocab - 1 - v) as i32) & 0xfff).to_le_bytes());
            salt_state = salt_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = salt_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            salts_bytes.extend_from_slice(&((z & 0xffff_ffff) as u32 as i32).to_le_bytes());
        }
        let built = FirstSamplerState {
            ranks: alias(&upload_bytes(device, &ranks_bytes).await?, ..)?,
            salts: alias(&upload_bytes(device, &salts_bytes).await?, ..)?,
            seen_mask: upload_bytes(device, &vec![0u8; TalkBatch32::SIZE * vocab * 2]).await?,
            zero_seen_row: upload_bytes(device, &vec![0u8; vocab * 2]).await?,
            eos_one_hot: Mutex::new(None),
        };
        Ok(self.first_sampler_state.get_or_init(|| built))
    }

    async fn ensure_eos_one_hot(
        &self,
        device: &mut Device,
        state: &FirstSamplerState,
        eos_id: usize,
    ) -> io::Result<HbmTensor<bf16, Chip, m![Talked]>> {
        if let Some(buf) = state
            .eos_one_hot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .and_then(|(id, buf)| (*id == eos_id).then(|| buf.alias(..)))
        {
            let buf = buf.map_err(io::Error::other)?;
            return alias(&buf, ..);
        }
        let mut raw = vec![0u8; Talked::SIZE * 2];
        let one = bf16::from_f32(1.0).to_bits().to_le_bytes();
        raw[eos_id * 2] = one[0];
        raw[eos_id * 2 + 1] = one[1];
        let buf = upload_bytes(device, &raw).await?;
        let out = alias(&buf, ..)?;
        *state
            .eos_one_hot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some((eos_id, buf));
        Ok(out)
    }

    async fn ensure_first_sampling(
        &self,
        device: &mut Device,
        temperature: f32,
        top_k: usize,
        repetition_penalty: f32,
    ) -> io::Result<()> {
        let greedy = temperature <= 0.0 || top_k == 1;
        let k_steps_val: i32 = if greedy {
            1
        } else if top_k == 0 || top_k >= Talked::SIZE {
            Talked::SIZE as i32
        } else {
            top_k as i32
        };
        let key = (
            if greedy { 0.0f32 } else { temperature }.to_bits(),
            k_steps_val as usize,
            repetition_penalty.to_bits(),
        );
        if self
            .first_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
            .map(|c| c.key)
            == Some(key)
        {
            return Ok(());
        }
        let inv_temp_val: f32 = if greedy { 1.0 } else { 1.0 / temperature };
        let rp = f64::from(repetition_penalty);
        let rp_pos_val: f32 = if repetition_penalty == 1.0 {
            0.0
        } else {
            (1.0 / rp - 1.0) as f32
        };
        let rp_neg_val: f32 = if repetition_penalty == 1.0 {
            0.0
        } else {
            (rp - 1.0) as f32
        };
        let max_lt_val: i32 = (Talked::SIZE as i32) - k_steps_val;

        let mut packed = Vec::with_capacity(4 * 32 + 4);
        push_f32_rep8(&mut packed, inv_temp_val);
        push_f32_rep8(&mut packed, rp_pos_val);
        push_f32_rep8(&mut packed, rp_neg_val);
        push_i32_rep8(&mut packed, max_lt_val);
        packed.extend_from_slice(&k_steps_val.to_le_bytes());

        let buf = upload_bytes(device, &packed).await?;
        *self
            .first_sampling
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(CachedFirstSampling {
            key,
            inv_temp: alias(&buf, 0..32)?,
            rp_pos_delta: alias(&buf, 32..64)?,
            rp_neg_delta: alias(&buf, 64..96)?,
            max_lt: alias(&buf, 96..128)?,
            k_steps: alias(&buf, 128..132)?,
        });
        Ok(())
    }

    async fn ensure_frame_rows_codes_state(
        &self,
        device: &mut Device,
    ) -> io::Result<&FrameRowsCodesState> {
        if let Some(state) = self.frame_rows_codes_state.get() {
            return Ok(state);
        }
        let mut bases_bytes = Vec::with_capacity(Sixteen::SIZE * 8 * 4);
        let mut max_bytes = Vec::with_capacity(Sixteen::SIZE * 8 * 4);
        for group in 0..Sixteen::SIZE {
            let base = qwen3_tts::codec_row(group) as i32;
            let max_code = if group == 0 {
                (Talked::SIZE - 1) as i32
            } else {
                (qwen3_tts::Codebook::SIZE - 1) as i32
            };
            push_i32_rep8(&mut bases_bytes, base);
            push_i32_rep8(&mut max_bytes, max_code);
        }
        let built = FrameRowsCodesState {
            group_bases: alias(&upload_bytes(device, &bases_bytes).await?, ..)?,
            group_max: alias(&upload_bytes(device, &max_bytes).await?, ..)?,
        };
        Ok(self.frame_rows_codes_state.get_or_init(|| built))
    }

    pub(super) async fn ensure_step_scratch_pe4(
        &self,
        device: &mut Device,
    ) -> io::Result<&StepScratchPe4> {
        if let Some(scratch) = self.step_scratch.get() {
            return Ok(scratch);
        }
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let built = StepScratchPe4 {
            h_norm: HbmBuffer::alloc(device, TalkBatch32::SIZE * row_bytes)
                .map_err(io::Error::other)?,
            logits: upload_bytes(device, &vec![0u8; TalkBatch32::SIZE * Talked::SIZE * 2]).await?,
            codes_2k: upload_bytes(device, &vec![0u8; Sixteen::SIZE * TalkBatch32::SIZE * 4])
                .await?,
            next_texts: upload_bytes(device, &vec![0u8; TalkBatch32::SIZE * row_bytes]).await?,
        };
        Ok(self.step_scratch.get_or_init(|| built))
    }

    /// Zeroes the on-device first-codebook repetition-penalty `seen_mask` rows for `slots` (`0..32`).
    pub async fn reset_first_seen_pe4(
        &self,
        device: &mut Device,
        slots: &[usize],
    ) -> io::Result<()> {
        if !self.is_pe4() {
            return Err(unsupported(
                "reset_first_seen_pe4 is only supported on 4-PE half-chip",
            ));
        }
        if slots.is_empty() {
            return Ok(());
        }
        for &s in slots {
            if s >= TalkBatch32::SIZE {
                return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
            }
        }
        let other = io::Error::other;
        let state = self.ensure_first_sampler_state(device).await?;
        let seen_row_bytes = Talked::SIZE * 2;
        let mut copies: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(slots.len());
        for &s in slots {
            copies.push((
                &state.zero_seen_row,
                state
                    .seen_mask
                    .alias(s * seen_row_bytes..(s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, copies.iter_mut().map(|(from, to)| (*from, to)))?;
        Ok(())
    }

    /// Overwrites on-device first-codebook repetition-penalty `seen_mask` rows for `(slot, tokens)`
    /// (`slot` in `0..32`, each `tok < 3072` marked `1.0`, others `0.0`).
    pub async fn sync_first_seen_pe4(
        &self,
        device: &mut Device,
        slot_tokens: &[(usize, Vec<usize>)],
    ) -> io::Result<()> {
        if !self.is_pe4() {
            return Err(unsupported(
                "sync_first_seen_pe4 is only supported on 4-PE half-chip",
            ));
        }
        if slot_tokens.is_empty() {
            return Ok(());
        }
        for (s, _) in slot_tokens {
            if *s >= TalkBatch32::SIZE {
                return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
            }
        }
        let other = io::Error::other;
        let state = self.ensure_first_sampler_state(device).await?;
        let vocab = Talked::SIZE;
        let seen_row_bytes = vocab * 2;
        let one = bf16::from_f32(1.0).to_bits().to_le_bytes();
        let mut host = vec![0u8; slot_tokens.len() * seen_row_bytes];
        for (i, (_, toks)) in slot_tokens.iter().enumerate() {
            let base = i * seen_row_bytes;
            for &tok in toks {
                if tok < vocab {
                    host[base + tok * 2] = one[0];
                    host[base + tok * 2 + 1] = one[1];
                }
            }
        }
        let uploaded = upload_bytes(device, &host).await?;
        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(slot_tokens.len());
        for (i, (s, _)) in slot_tokens.iter().enumerate() {
            copies.push((
                uploaded
                    .alias(i * seen_row_bytes..(i + 1) * seen_row_bytes)
                    .map_err(other)?,
                state
                    .seen_mask
                    .alias(*s * seen_row_bytes..(*s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        Ok(())
    }

    /// Zero-intermediate-host-sync 4-PE step: chains `FastTalkerPe4(Decode|Mixed)Launch` ->
    /// `FirstSamplerPe4` (repetition penalty, EOS mask, top-k + Gumbel-Max, in-place `seen_mask`
    /// update) -> `FastPredictorPe4Launch` -> single 2 KB PDMA readback -> asynchronous
    /// `FrameRowsPe4FromCodes` into `talk_mixed_staging[0..32]` for the next step.
    #[allow(clippy::too_many_arguments)]
    pub async fn fast_step_pe4(
        &self,
        device: &mut Device,
        prefill_items: &[(usize, usize, &HbmBuffer, usize)],
        decode_slots: &[usize],
        decode_positions: &[usize],
        override_rows: &[(usize, HbmBuffer)],
        next_texts: &[HbmBuffer],
        reset_seen_slots: &[usize],
        mask_eos: &[bool],
        first_seeds: &[u64],
        pred_seeds: &[u64],
        eos_id: usize,
        first_temperature: f32,
        first_top_k: usize,
        repetition_penalty: f32,
        subtalker_sampling: Sampling,
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let fast_talker = self.require_fast_talker_pe4()?;
        let SpeakerPredictor::Pe4(fast_pred) = &self.predictor else {
            return Err(unsupported("fast_step_pe4 requires 4-PE fast predictor"));
        };

        let other = io::Error::other;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let count = decode_slots.len();
        if count > TalkBatch32::SIZE
            || decode_positions.len() != count
            || next_texts.len() != count
            || mask_eos.len() != count
            || first_seeds.len() != count
            || pred_seeds.len() != count
        {
            return Err(invalid(
                "decode_slots, decode_positions, next_texts, mask_eos, first_seeds, and pred_seeds must match and have len <= 32",
            ));
        }
        if eos_id >= Talked::SIZE {
            return Err(invalid("eos_id must be < 3072"));
        }
        if !(repetition_penalty.is_finite() && repetition_penalty > 0.0) {
            return Err(invalid("repetition_penalty must be finite and > 0.0"));
        }
        if override_rows.iter().any(|&(s, _)| s >= TalkBatch32::SIZE) {
            return Err(invalid("override_rows slot must be in 0..32"));
        }
        if reset_seen_slots.iter().any(|&s| s >= TalkBatch32::SIZE) {
            return Err(invalid("reset_seen_slots entry must be in 0..32"));
        }

        if count == 0 {
            if !prefill_items.is_empty() {
                self.fast_prefill_batch_pe4(device, fast_talker, prefill_items)
                    .await?;
            }
            if !reset_seen_slots.is_empty() {
                self.reset_first_seen_pe4(device, reset_seen_slots).await?;
            }
            return Ok(Vec::new());
        }

        let pf_flagged: Vec<(usize, usize, &HbmBuffer, usize, bool)> = prefill_items
            .iter()
            .map(|&(s, p, b, c)| (s, p, b, c, false))
            .collect();
        let (blocks, _) = split_pf_blocks(&pf_flagged)?;
        let mixed_start = blocks.len().saturating_sub(MAX_MIXED_PF_BLOCKS);
        self.drain_leading_pf_blocks(device, fast_talker, &blocks[..mixed_start], row_bytes)
            .await?;
        let pf_grp = &blocks[mixed_start..];
        let p_take = pf_grp.len();
        let total_rows = (1 + p_take) * PrefillQBatch32::SIZE;

        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let projected_table = self.ensure_projected_table(device)?;
        self.ensure_pred_sampling(device, subtalker_sampling)
            .await?;
        self.ensure_first_sampling(device, first_temperature, first_top_k, repetition_penalty)
            .await?;
        let first_state = self.ensure_first_sampler_state(device).await?;
        let eos_oh_t = self.ensure_eos_one_hot(device, first_state, eos_id).await?;
        let frows_state = self.ensure_frame_rows_codes_state(device).await?;
        let scratch = self.ensure_step_scratch_pe4(device).await?;
        let mixed_staging = ensure_zero_buf(
            &self.talk_mixed_staging,
            device,
            PrefillRows192::SIZE * row_bytes,
        )
        .await?;

        let mut active_slot = [false; TalkBatch32::SIZE];
        let mut slot_mask_eos = [false; TalkBatch32::SIZE];
        let mut slot_first_seed = [0u64; TalkBatch32::SIZE];
        let mut slot_draws: [Draws; TalkBatch32::SIZE] = std::array::from_fn(|_| Draws(0));
        let mut pos_vec = vec![0i32; total_rows];
        let mut rope_vec = vec![0i32; total_rows];
        let mut max_pos = 0usize;
        let mut max_slot = 0usize;
        for i in 0..count {
            let s = decode_slots[i];
            let p = decode_positions[i];
            if s >= TalkBatch32::SIZE || p >= SINK_POS_PE4 {
                return Err(invalid("slot >= 32 or pos >= 2303"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate decode slot in fast_step_pe4"));
            }
            active_slot[s] = true;
            slot_mask_eos[s] = mask_eos[i];
            slot_first_seed[s] = first_seeds[i];
            slot_draws[s] = Draws(pred_seeds[i]);
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * ROPE_ROW_BYTES) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
        }
        let dec_active_chunks = (max_pos + 1).div_ceil(KvChunkPe4::SIZE).max(1);
        let dec_active_waves = (max_slot / 8) + 1;

        // Pack ALL per-step metadata into ONE contiguous 32-byte-aligned PDMA upload BEFORE
        // submitting `ops_copy` so host packing + PDMA overlap with the previous step's async
        // `FrameRowsPe4FromCodes` launch.
        let kv_block_bytes = TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        let pos_bytes_len = total_rows * size_of::<i32>();
        let slot_vec8_bytes = TalkBatch32::SIZE * 8 * size_of::<f32>();
        let pred_u_bytes = Steps15::SIZE * PredBatch32::SIZE * size_of::<f32>();
        let pred_u8_bytes = pred_u_bytes * 8;
        let mut packed_meta = Vec::with_capacity(
            (1 + p_take) * kv_block_bytes
                + 2 * pos_bytes_len
                + 3 * slot_vec8_bytes
                + pred_u_bytes
                + pred_u8_bytes,
        );

        append_decode_kv_offsets(&mut packed_meta, &active_slot, &pos_vec);
        let mut pf_slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        let mut pf_chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(p_take);
        for (pi, blk) in pf_grp.iter().enumerate() {
            fill_pf_pos_rope(&mut pos_vec, &mut rope_vec, pi + 1, blk);
            append_pf_block_kv_offsets(&mut packed_meta, blk);
            pf_slot_ts.push(alias(&scalars[blk.slot], ..)?);
            let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
            pf_chunk_ts.push(alias(&scalars[chunks], ..)?);
        }
        push_i32s(&mut packed_meta, &pos_vec);
        push_i32s(&mut packed_meta, &rope_vec);
        for s in 0..TalkBatch32::SIZE {
            push_f32_rep8(&mut packed_meta, if slot_mask_eos[s] { -1e20 } else { 0.0 });
        }
        for s in 0..TalkBatch32::SIZE {
            push_f32_rep8(&mut packed_meta, if active_slot[s] { 1.0 } else { 0.0 });
        }
        for s in 0..TalkBatch32::SIZE {
            push_i32_rep8(&mut packed_meta, mix_seed_i32(slot_first_seed[s]));
        }
        append_pred_uniforms(
            &mut packed_meta,
            subtalker_sampling.temperature <= 0.0,
            |s| active_slot[s].then(|| (slot_draws[s].uniform() as f32).min(0.9999999f32)),
        );
        let meta_buf = upload_bytes(device, &packed_meta).await?;

        // Single batched D2D staging copy (override_rows, prefill blocks, next_texts, reset_seen).
        let seen_row_bytes = Talked::SIZE * 2;
        let mut copies: Vec<(HbmBuffer, HbmBuffer)> =
            Vec::with_capacity(override_rows.len() + p_take + count + reset_seen_slots.len());
        for (slot, buf) in override_rows {
            copies.push((
                buf.alias(..row_bytes).map_err(other)?,
                mixed_staging
                    .alias(slot * row_bytes..(slot + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        for (pi, blk) in pf_grp.iter().enumerate() {
            let dst_base = (pi + 1) * PrefillQBatch32::SIZE * row_bytes;
            copies.push((
                blk.src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?,
                mixed_staging
                    .alias(dst_base..dst_base + blk.len * row_bytes)
                    .map_err(other)?,
            ));
        }
        for (i, &s) in decode_slots.iter().enumerate() {
            copies.push((
                next_texts[i].alias(..row_bytes).map_err(other)?,
                scratch
                    .next_texts
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        for &s in reset_seen_slots {
            copies.push((
                first_state
                    .zero_seen_row
                    .alias(..seen_row_bytes)
                    .map_err(other)?,
                first_state
                    .seen_mask
                    .alias(s * seen_row_bytes..(s + 1) * seen_row_bytes)
                    .map_err(other)?,
            ));
        }
        if !copies.is_empty() {
            ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        }

        let dec_kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]> =
            alias(&meta_buf, 0..kv_block_bytes)?;
        let pf_kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>> = (0
            ..p_take)
            .map(|pi| {
                let lo = (pi + 1) * kv_block_bytes;
                alias(&meta_buf, lo..lo + kv_block_bytes)
            })
            .collect::<io::Result<_>>()?;
        let pos_off = (1 + p_take) * kv_block_bytes;
        let rope_off = pos_off + pos_bytes_len;
        let eos_bias_off = rope_off + pos_bytes_len;
        let slot_active_off = eos_bias_off + slot_vec8_bytes;
        let first_seeds_off = slot_active_off + slot_vec8_bytes;
        let pred_u_off = first_seeds_off + slot_vec8_bytes;
        let pred_u8_off = pred_u_off + pred_u_bytes;

        let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
        let rope_buf = meta_buf.alias(rope_off..eos_bias_off).map_err(other)?;
        let eos_bias_t: HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]> =
            alias(&meta_buf, eos_bias_off..slot_active_off)?;
        let slot_active_t: HbmTensor<f32, Chip, m![TalkBatch32, 1 # 8]> =
            alias(&meta_buf, slot_active_off..first_seeds_off)?;
        let first_seeds_t: HbmTensor<i32, Chip, m![TalkBatch32, FirstLanes8]> =
            alias(&meta_buf, first_seeds_off..pred_u_off)?;
        let pred_u_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32]> =
            alias(&meta_buf, pred_u_off..pred_u8_off)?;
        let pred_u8_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32, PredLanes8]> =
            alias(&meta_buf, pred_u8_off..pred_u8_off + pred_u8_bytes)?;
        let dec_chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_chunks], ..)?;
        let dec_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_waves], ..)?;

        // Launch 1: Talker (pure decode or mixed prefill + decode) -> (scratch.h_norm, scratch.logits)
        self.launch_talker_pe4_into(
            device,
            fast_talker,
            mixed_staging,
            &pos_buf,
            &rope_buf,
            &dec_kv_off_t,
            &dec_chunks_t,
            &dec_waves_t,
            pf_grp,
            pf_kv_writes,
            pf_slot_ts,
            pf_chunk_ts,
            scalars,
            scratch,
            row_bytes,
        )?;

        // Launch 2: On-device FirstSamplerPe4 (updates seen_mask in place, writes codes_2k[0..128])
        let first_bytes = TalkBatch32::SIZE * size_of::<i32>();
        let codes_total_bytes = Sixteen::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        {
            let fs_guard = self
                .first_sampling
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let fs = fs_guard
                .as_ref()
                .ok_or_else(|| io::Error::other("pe4 first_sampling state not initialized"))?;
            let logits_in: HbmTensor<bf16, Chip, m![TalkBatch32, Talked]> =
                alias(&scratch.logits, ..)?;
            let mut seen_t: HbmTensor<bf16, Chip, m![TalkBatch32, Talked]> =
                alias(&first_state.seen_mask, ..)?;
            let mut firsts_out: HbmTensor<i32, Chip, m![TalkBatch32]> =
                alias(&scratch.codes_2k, 0..first_bytes)?;
            let op = qwen3_tts::pe4::ops::FirstSamplerPe4 {
                ranks: &first_state.ranks,
                salts: &first_state.salts,
                eos_one_hot: &eos_oh_t,
            };
            Function::new(&op, forward_pe4).forward_into(
                device,
                (),
                &mut seen_t,
                (
                    &logits_in,
                    &eos_bias_t,
                    &slot_active_t,
                    &fs.inv_temp,
                    &fs.rp_pos_delta,
                    &fs.rp_neg_delta,
                    &fs.k_steps,
                    &fs.max_lt,
                    &first_seeds_t,
                ),
                &mut firsts_out,
            )?;
        }

        // Launch 3: FastPredictorPe4Launch directly on slot-indexed scratch.h_norm & codes_2k
        {
            let ps_guard = self
                .pred_sampling
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let ps = ps_guard
                .as_ref()
                .ok_or_else(|| io::Error::other("pe4 pred_sampling state not initialized"))?;
            let h_in: HbmTensor<bf16, Chip, m![PredBatch32, Text]> = alias(&scratch.h_norm, ..)?;
            let firsts_in: HbmTensor<i32, Chip, m![PredBatch32]> =
                alias(&scratch.codes_2k, 0..first_bytes)?;
            let mut pred_out: HbmTensor<i32, Chip, m![Steps15, PredBatch32]> =
                alias(&scratch.codes_2k, first_bytes..codes_total_bytes)?;
            let launch = qwen3_tts::pe4::predictor::FastPredictorPe4Launch(fast_pred);
            Function::new(&launch, forward_pe4).forward_into(
                device,
                (),
                &mut (),
                (
                    projected_table,
                    &h_in,
                    &firsts_in,
                    &pred_u_t,
                    &ps.inv_temp,
                    &ps.top_p,
                    &ps.live_waves[dec_active_waves - 1],
                    &ps.k_steps,
                    &ps.apply_top_p,
                    &ps.k_mask,
                    &pred_u8_t,
                ),
                &mut pred_out,
            )?;
        }

        // Single 2 KB PDMA readback of contiguous [16, 32] i32 codes right after Predictor.
        let mut raw_codes = vec![0u8; codes_total_bytes];
        scratch
            .codes_2k
            .to_host(&mut device.pdma)
            .output(&mut raw_codes[..])
            .await
            .map_err(other)?;

        // Launch 4 (async, zero host wait): write next decode rows into mixed_staging[0..16|32].
        {
            let codes_in: HbmTensor<i32, Chip, m![Sixteen, TalkBatch32]> =
                alias(&scratch.codes_2k, ..)?;
            if dec_active_waves <= 2 {
                let texts_in: HbmTensor<bf16, Chip, m![Block, Text]> =
                    alias(&scratch.next_texts, ..Block::SIZE * row_bytes)?;
                let mut rows_out: HbmTensor<bf16, Chip, m![Block, Text]> =
                    alias(mixed_staging, ..Block::SIZE * row_bytes)?;
                let op = qwen3_tts::pe4::ops::FrameRowsPe4FromCodes16 {
                    codecs: &self.embeddings.codecs,
                    group_bases: &frows_state.group_bases,
                    group_max: &frows_state.group_max,
                };
                Function::new(&op, forward_pe4).forward_into(
                    device,
                    (),
                    &mut (),
                    (&codes_in, &texts_in),
                    &mut rows_out,
                )?;
            } else {
                let texts_in: HbmTensor<bf16, Chip, m![TalkBatch32, Text]> =
                    alias(&scratch.next_texts, ..)?;
                let mut rows_out: HbmTensor<bf16, Chip, m![TalkBatch32, Text]> =
                    alias(mixed_staging, ..TalkBatch32::SIZE * row_bytes)?;
                let op = qwen3_tts::pe4::ops::FrameRowsPe4FromCodes {
                    codecs: &self.embeddings.codecs,
                    group_bases: &frows_state.group_bases,
                    group_max: &frows_state.group_max,
                };
                Function::new(&op, forward_pe4).forward_into(
                    device,
                    (),
                    &mut (),
                    (&codes_in, &texts_in),
                    &mut rows_out,
                )?;
            }
        }

        let mut frames = Vec::with_capacity(count);
        for &s in decode_slots {
            let frame = std::array::from_fn(|group| {
                let off = (group * TalkBatch32::SIZE + s) * 4;
                i32::from_le_bytes([
                    raw_codes[off],
                    raw_codes[off + 1],
                    raw_codes[off + 2],
                    raw_codes[off + 3],
                ])
            });
            frames.push(frame);
        }
        Ok(frames)
    }
}
