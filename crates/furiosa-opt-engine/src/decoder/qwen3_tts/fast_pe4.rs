//! 4-PE half-chip Talker KV cache management, batched prefill, mixed decode+prefill,
//! and decode launches for [`Speaking`].

use super::*;

/// Split prefill items into at most 32-token blocks, validating 4-PE slot and KV bounds.
pub(super) fn split_pf_blocks<'a>(
    items: &[(usize, usize, &'a HbmBuffer, usize, bool)],
) -> io::Result<(Vec<PfBlock<'a>>, usize)> {
    let mut blocks = Vec::new();
    let mut num_kept = 0usize;
    for &(slot, start_pos, rows_buf, row_count, keep_last) in items {
        if slot >= TalkBatch32::SIZE {
            return Err(invalid("slot must be in 0..32 on 4-PE half-chip"));
        }
        if row_count == 0 {
            if keep_last {
                return Err(invalid("keep_last requires row_count > 0"));
            }
            continue;
        }
        if start_pos + row_count >= TalkKvCapPe4::SIZE {
            return Err(invalid("prefill exceeds dense KV capacity 2303"));
        }
        let out_idx = if keep_last {
            let idx = num_kept;
            num_kept += 1;
            if num_kept > TalkBatch32::SIZE {
                return Err(invalid("at most 32 kept rows in fast_prefill_head on 4-PE"));
            }
            Some(idx)
        } else {
            None
        };
        let mut off = 0usize;
        while off < row_count {
            let len = (row_count - off).min(PrefillQBatch32::SIZE);
            let is_last_block = off + len == row_count;
            blocks.push(PfBlock {
                slot,
                base_pos: start_pos + off,
                src: rows_buf,
                offset_rows: off,
                len,
                keep_out_idx: if is_last_block { out_idx } else { None },
            });
            off += len;
        }
    }
    Ok((blocks, num_kept))
}

pub(super) fn append_decode_kv_offsets(
    dst: &mut Vec<u8>,
    active_slot: &[bool; TalkBatch32::SIZE],
    pos_vec: &[i32],
) {
    for h in 0..TalkKvHeadsPe4::SIZE {
        for s in 0..TalkBatch32::SIZE {
            let p = if active_slot[s] {
                pos_vec[s] as usize
            } else {
                SINK_POS_PE4
            };
            let off = (((h * TalkBatch32::SIZE + s) * TalkKvCapPe4::SIZE + p) * HEAD_BYTES) as i32;
            dst.extend_from_slice(&off.to_le_bytes());
        }
    }
}

pub(super) fn append_pf_block_kv_offsets(dst: &mut Vec<u8>, blk: &PfBlock<'_>) {
    for h in 0..TalkKvHeadsPe4::SIZE {
        let head_base = (h * TalkBatch32::SIZE + blk.slot) * TalkKvCapPe4::SIZE;
        for i in 0..PrefillQBatch32::SIZE {
            let p = if i < blk.len {
                blk.base_pos + i
            } else {
                SINK_POS_PE4
            };
            let off = ((head_base + p) * HEAD_BYTES) as i32;
            dst.extend_from_slice(&off.to_le_bytes());
        }
    }
}

pub(super) fn fill_pf_pos_rope(
    pos_vec: &mut [i32],
    rope_vec: &mut [i32],
    tile: usize,
    blk: &PfBlock<'_>,
) {
    for i in 0..PrefillQBatch32::SIZE {
        let p = if i < blk.len {
            blk.base_pos + i
        } else {
            blk.base_pos
        };
        pos_vec[tile * PrefillQBatch32::SIZE + i] = p as i32;
        rope_vec[tile * PrefillQBatch32::SIZE + i] = (p * ROPE_ROW_BYTES) as i32;
    }
}

/// Append `[15, 32]` uniform draws and their 8-lane `[15, 32, 8]` copies into `dst`.
pub(super) fn append_pred_uniforms(
    dst: &mut Vec<u8>,
    greedy: bool,
    mut next_u: impl FnMut(usize) -> Option<f32>,
) {
    let u_start = dst.len();
    for _step in 0..Steps15::SIZE {
        for i in 0..PredBatch32::SIZE {
            let u: f32 = if greedy {
                -1.0
            } else {
                next_u(i).unwrap_or(0.0)
            };
            dst.extend_from_slice(&u.to_le_bytes());
        }
    }
    for idx in 0..(Steps15::SIZE * PredBatch32::SIZE) {
        let b = [
            dst[u_start + idx * 4],
            dst[u_start + idx * 4 + 1],
            dst[u_start + idx * 4 + 2],
            dst[u_start + idx * 4 + 3],
        ];
        for _ in 0..8 {
            dst.extend_from_slice(&b);
        }
    }
}

impl Speaking {
    pub(super) async fn ensure_talk_kv(&self, device: &mut Device) -> io::Result<()> {
        if self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .is_some()
        {
            return Ok(());
        }
        let other = io::Error::other;
        let layer_bytes =
            TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * TalkKvCapPe4::SIZE * TalkHead::SIZE * 2;
        let zero_chunk_bytes = vec![0u8; KvChunkPe4::SIZE * TalkHead::SIZE * 2];
        let zero_chunk_t: HbmTensor<bf16, Chip, m![KvChunkPe4, TalkHead]> =
            alias(&upload_bytes(device, &zero_chunk_bytes).await?, ..)?;
        let zero_fn = Function::new(qwen3_tts::pe4::talker::ZeroTalkKvPe4Layer, forward_pe4);
        let n_layers = qwen3_tts::pe4::talker::TalkLayers::SIZE;
        let mut ks = Vec::with_capacity(n_layers);
        let mut vs = Vec::with_capacity(n_layers);
        for _ in 0..n_layers {
            let kb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
            let vb = HbmBuffer::alloc(device, layer_bytes).map_err(other)?;
            let mut kt: HbmTensor<
                bf16,
                Chip,
                m![
                    TalkKvHeadsPe4,
                    TalkBatch32,
                    MaxKvChunksPe4,
                    KvChunkPe4,
                    TalkHead
                ],
            > = alias(&kb, ..)?;
            let mut vt: HbmTensor<
                bf16,
                Chip,
                m![
                    TalkKvHeadsPe4,
                    TalkBatch32,
                    MaxKvChunksPe4,
                    KvChunkPe4,
                    TalkHead
                ],
            > = alias(&vb, ..)?;
            zero_fn.forward(device, (), &mut kt, &zero_chunk_t).await?;
            zero_fn.forward(device, (), &mut vt, &zero_chunk_t).await?;
            ks.push(kt);
            vs.push(vt);
        }
        *self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(TalkKvPe4 {
            k: Slice::from(ks),
            v: Slice::from(vs),
        });
        Ok(())
    }

    pub(super) async fn ensure_talk_i32_scalars(
        &self,
        device: &mut Device,
    ) -> io::Result<&[HbmBuffer]> {
        if let Some(scalars) = self.talk_i32_scalars.get() {
            return Ok(scalars.as_slice());
        }
        let max_val = TalkBatch32::SIZE.max(MaxKvChunksPe4::SIZE);
        let mut scalars = Vec::with_capacity(max_val + 1);
        for v in 0..=max_val {
            scalars.push(upload_bytes(device, &(v as i32).to_le_bytes()).await?);
        }
        Ok(self.talk_i32_scalars.get_or_init(|| scalars).as_slice())
    }

    pub(super) async fn drain_leading_pf_blocks(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        blocks: &[PfBlock<'_>],
        row_bytes: usize,
    ) -> io::Result<()> {
        if blocks.is_empty() {
            return Ok(());
        }
        let other = io::Error::other;
        let mut prefix_bufs: Vec<(usize, usize, HbmBuffer, usize)> =
            Vec::with_capacity(blocks.len());
        for blk in blocks {
            let sub = blk
                .src
                .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                .map_err(other)?;
            prefix_bufs.push((blk.slot, blk.base_pos, sub, blk.len));
        }
        let prefix_refs: Vec<(usize, usize, &HbmBuffer, usize)> = prefix_bufs
            .iter()
            .map(|(s, p, b, c)| (*s, *p, b, *c))
            .collect();
        self.fast_prefill_batch_pe4(device, fast_talker, &prefix_refs)
            .await
    }

    async fn save_hidden_and_download_scores(
        &self,
        device: &mut Device,
        h_buf: &HbmBuffer,
        logits_buf: &HbmBuffer,
        slots: &[usize],
        active_waves: usize,
        row_bytes: usize,
    ) -> io::Result<Vec<f32>> {
        let other = io::Error::other;
        let count = slots.len();
        let hidden_out = ensure_zero_buf(
            &self.talk_hidden_staging,
            device,
            TalkBatch32::SIZE * row_bytes,
        )
        .await?;
        let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (i, &s) in slots.iter().enumerate() {
            h_copies.push((
                h_buf
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
                hidden_out
                    .alias(i * row_bytes..(i + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..count)?;
        *self
            .last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);

        let vocab = Talked::SIZE;
        let dl_bytes = active_waves * 8 * vocab * 2;
        let mut raw = vec![0u8; dl_bytes];
        logits_buf
            .alias(..dl_bytes)
            .map_err(other)?
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut scores = Vec::with_capacity(count * vocab);
        for &s in slots {
            let base = s * vocab * 2;
            for v in 0..vocab {
                let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                scores.push(bf16::from_bits(bits).to_f32());
            }
        }
        Ok(scores)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn launch_talker_pe4_into(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        staging: &HbmBuffer,
        pos_buf: &HbmBuffer,
        rope_buf: &HbmBuffer,
        dec_kv_off_t: &HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]>,
        dec_chunks_t: &HbmTensor<i32, Chip, m![1]>,
        dec_waves_t: &HbmTensor<i32, Chip, m![1]>,
        pf_grp: &[PfBlock<'_>],
        pf_kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>>,
        pf_slot_ts: Vec<HbmTensor<i32, Chip, m![1]>>,
        pf_chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>>,
        scalars: &[HbmBuffer],
        scratch: &StepScratchPe4,
        row_bytes: usize,
    ) -> io::Result<()> {
        let mut kv_guard = self
            .talk_kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let kv = kv_guard
            .as_mut()
            .ok_or_else(|| io::Error::other("pe4 talk_kv not initialized"))?;
        let mut talker_out: (
            HbmTensor<bf16, Chip, m![TalkBatch32, TalkHiddenPe4]>,
            HbmTensor<bf16, Chip, m![TalkBatch32, Talked]>,
        ) = (alias(&scratch.h_norm, ..)?, alias(&scratch.logits, ..)?);
        let p_take = pf_grp.len();
        if p_take == 0 {
            let input_t: HbmTensor<bf16, Chip, m![TalkBatch32, TalkHiddenPe4]> =
                alias(staging, ..TalkBatch32::SIZE * row_bytes)?;
            let pos_t: HbmTensor<i32, Chip, m![TalkBatch32]> = alias(pos_buf, ..)?;
            let rope_t: HbmTensor<i32, Chip, m![TalkBatch32]> = alias(rope_buf, ..)?;
            let launch = qwen3_tts::pe4::talker::FastTalkerPe4DecodeLaunch { model: fast_talker };
            Function::new(&launch, forward_pe4).forward_into(
                device,
                (),
                kv,
                (
                    &input_t,
                    &pos_t,
                    &rope_t,
                    dec_kv_off_t,
                    dec_chunks_t,
                    dec_waves_t,
                ),
                &mut talker_out,
            )?;
            return Ok(());
        }
        let last_pf_waves = pf_grp.last().map_or(4, |b| b.len.div_ceil(8).clamp(1, 4));
        let last_pf_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[last_pf_waves], ..)?;
        let pf_kv_slice = Slice::from(pf_kv_writes);
        let pf_slot_slice = Slice::from(pf_slot_ts);
        let pf_chunk_slice = Slice::from(pf_chunk_ts);
        macro_rules! launch_mixed_into {
            ($rows_ty:ty) => {{
                let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                    alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(pos_buf, ..)?;
                let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(rope_buf, ..)?;
                let launch = qwen3_tts::pe4::talker::FastTalkerPe4MixedLaunch::<$rows_ty> {
                    model: fast_talker,
                    rows: PhantomData,
                };
                Function::new(&launch, forward_pe4).forward_into(
                    device,
                    (),
                    kv,
                    (
                        &input_t,
                        &pos_t,
                        &rope_t,
                        dec_kv_off_t,
                        dec_chunks_t,
                        dec_waves_t,
                        &pf_kv_slice,
                        &pf_slot_slice,
                        &pf_chunk_slice,
                        &last_pf_waves_t,
                    ),
                    &mut talker_out,
                )?;
            }};
        }
        match p_take {
            1 => launch_mixed_into!(PrefillRows64),
            2 => launch_mixed_into!(PrefillRows96),
            3 => launch_mixed_into!(PrefillRows128),
            _ => unreachable!(),
        }
        Ok(())
    }

    /// Batched 4-PE prefill of `(slot, start_pos, rows_buf, row_count)` items into dense `TalkKvPe4`.
    pub async fn fast_prefill_batch(
        &self,
        device: &mut Device,
        items: &[(usize, usize, &HbmBuffer, usize)],
    ) -> io::Result<()> {
        let fast_talker = self.require_fast_talker_pe4()?;
        self.fast_prefill_batch_pe4(device, fast_talker, items)
            .await
    }

    pub(super) async fn fast_prefill_batch_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        items: &[(usize, usize, &HbmBuffer, usize)],
    ) -> io::Result<()> {
        let with_flags: Vec<(usize, usize, &HbmBuffer, usize, bool)> = items
            .iter()
            .map(|&(s, p, b, c)| (s, p, b, c, false))
            .collect();
        let _ = self
            .fast_prefill_head_pe4(device, fast_talker, &with_flags)
            .await?;
        Ok(())
    }

    /// Prefill one or more prompts into dense `TalkKvPe4`, emitting step-0 normalized hidden
    /// states (saved to `self.last` for `frames_from_last`) and `[num_kept, 3072]` FP32 logits
    /// for every item with `keep_last == true` in one 28-layer pass on 4-PE.
    pub async fn fast_prefill_head(
        &self,
        device: &mut Device,
        items: &[(usize, usize, &HbmBuffer, usize, bool)],
    ) -> io::Result<Vec<f32>> {
        let fast_talker = self.require_fast_talker_pe4()?;
        self.fast_prefill_head_pe4(device, fast_talker, items).await
    }

    async fn fast_prefill_head_pe4(
        &self,
        device: &mut Device,
        fast_talker: &qwen3_tts::pe4::talker::FastTalkerPe4,
        items: &[(usize, usize, &HbmBuffer, usize, bool)],
    ) -> io::Result<Vec<f32>> {
        let other = io::Error::other;
        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let (blocks, num_kept) = split_pf_blocks(items)?;
        if blocks.is_empty() {
            return Ok(Vec::new());
        }

        self.ensure_talk_kv(device).await?;
        let scalars = self.ensure_talk_i32_scalars(device).await?;
        let staging = ensure_zero_buf(
            &self.talk_prefill_staging,
            device,
            PrefillRows192::SIZE * row_bytes,
        )
        .await?;
        let hidden_out = ensure_zero_buf(
            &self.talk_hidden_staging,
            device,
            TalkBatch32::SIZE * row_bytes,
        )
        .await?;

        let vocab = Talked::SIZE;
        let vocab_pad = qwen3_tts::pe4::talker::TalkedPad::SIZE;
        let mut scores = vec![0.0f32; num_kept * vocab];
        let kv_block_bytes = TalkKvHeadsPe4::SIZE * PrefillQBatch32::SIZE * size_of::<i32>();
        let head_off_bytes_len = TalkBatch32::SIZE * size_of::<i32>();

        let mut cursor = 0usize;
        while cursor < blocks.len() {
            let take = (blocks.len() - cursor).min(6);
            let grp = &blocks[cursor..cursor + take];
            let total_rows = take * PrefillQBatch32::SIZE;
            let pos_bytes_len = total_rows * size_of::<i32>();
            let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(take);
            let mut pos_vec = vec![0i32; total_rows];
            let mut rope_vec = vec![0i32; total_rows];
            let mut grp_kept: Vec<(usize, usize)> = Vec::new();
            let mut packed_meta =
                Vec::with_capacity(take * kv_block_bytes + 2 * pos_bytes_len + head_off_bytes_len);
            let mut slot_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(take);
            let mut chunk_ts: Vec<HbmTensor<i32, Chip, m![1]>> = Vec::with_capacity(take);

            for (bi, blk) in grp.iter().enumerate() {
                let src = blk
                    .src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?;
                let dst_base = bi * PrefillQBatch32::SIZE * row_bytes;
                let dst = staging
                    .alias(dst_base..dst_base + blk.len * row_bytes)
                    .map_err(other)?;
                copies.push((src, dst));
                fill_pf_pos_rope(&mut pos_vec, &mut rope_vec, bi, blk);
                if let Some(out_idx) = blk.keep_out_idx {
                    grp_kept.push((out_idx, bi * PrefillQBatch32::SIZE + blk.len - 1));
                }
                append_pf_block_kv_offsets(&mut packed_meta, blk);
                slot_ts.push(alias(&scalars[blk.slot], ..)?);
                let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
                chunk_ts.push(alias(&scalars[chunks], ..)?);
            }
            push_i32s(&mut packed_meta, &pos_vec);
            push_i32s(&mut packed_meta, &rope_vec);
            let has_head = !grp_kept.is_empty();
            if has_head {
                let mut head_offs = [0i32; TalkBatch32::SIZE];
                for (k, &(_, row_in_grp)) in grp_kept.iter().enumerate() {
                    head_offs[k] = (row_in_grp * row_bytes) as i32;
                }
                push_i32s(&mut packed_meta, &head_offs);
            }
            ops_copy(device, copies.iter_mut().map(|(s, d)| (&*s, d)))?;
            let meta_buf = upload_bytes(device, &packed_meta).await?;
            let kv_writes: Vec<HbmTensor<i32, Chip, m![TalkKvHeadsPe4, PrefillQBatch32]>> = (0
                ..take)
                .map(|bi| alias(&meta_buf, bi * kv_block_bytes..(bi + 1) * kv_block_bytes))
                .collect::<io::Result<_>>()?;
            let pos_off = take * kv_block_bytes;
            let rope_off = pos_off + pos_bytes_len;
            let head_off = rope_off + pos_bytes_len;
            let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
            let rope_buf = meta_buf.alias(rope_off..head_off).map_err(other)?;
            let kv_slice = Slice::from(kv_writes);
            let slot_slice = Slice::from(slot_ts);
            let chunk_slice = Slice::from(chunk_ts);
            let last_pf_waves = grp.last().map_or(4, |b| b.len.div_ceil(8).clamp(1, 4));
            let last_pf_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[last_pf_waves], ..)?;

            if !has_head {
                let mut kv_guard = self
                    .talk_kv
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let kv = kv_guard
                    .as_mut()
                    .ok_or_else(|| io::Error::other("pe4 talk_kv not initialized"))?;
                macro_rules! launch_pf {
                    ($rows_ty:ty) => {{
                        let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                            alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                        let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                        let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                        let launch = qwen3_tts::pe4::talker::FastTalkerPe4PrefillLaunch::<$rows_ty> {
                            model: fast_talker,
                            rows: PhantomData,
                        };
                        Function::new(&launch, forward_pe4)
                            .forward(
                                device,
                                (),
                                kv,
                                (
                                    &input_t,
                                    &pos_t,
                                    &rope_t,
                                    &kv_slice,
                                    &slot_slice,
                                    &chunk_slice,
                                    &last_pf_waves_t,
                                ),
                            )
                            .await?;
                    }};
                }
                match take {
                    6 => launch_pf!(PrefillRows192),
                    5 => launch_pf!(PrefillRows160),
                    4 => launch_pf!(PrefillRows128),
                    3 => launch_pf!(PrefillRows96),
                    2 => launch_pf!(PrefillRows64),
                    1 => launch_pf!(PrefillQBatch32),
                    _ => unreachable!(),
                }
            } else {
                let head_offs_t: HbmTensor<i32, Chip, m![TalkBatch32]> =
                    alias(&meta_buf, head_off..head_off + head_off_bytes_len)?;
                let head_waves = grp_kept.len().div_ceil(8).clamp(1, 4);
                let head_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[head_waves], ..)?;
                let (h_norm, logits) = {
                    let mut kv_guard = self
                        .talk_kv
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    let kv = kv_guard
                        .as_mut()
                        .ok_or_else(|| io::Error::other("pe4 talk_kv not initialized"))?;
                    macro_rules! launch_pf_head {
                        ($rows_ty:ty) => {{
                            let input_t: HbmTensor<bf16, Chip, m![$rows_ty, TalkHiddenPe4]> =
                                alias(staging, ..<$rows_ty>::SIZE * row_bytes)?;
                            let pos_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&pos_buf, ..)?;
                            let rope_t: HbmTensor<i32, Chip, m![$rows_ty]> = alias(&rope_buf, ..)?;
                            let launch = qwen3_tts::pe4::talker::FastTalkerPe4PrefillHeadLaunch::<
                                $rows_ty,
                            > {
                                model: fast_talker,
                                rows: PhantomData,
                            };
                            Function::new(&launch, forward_pe4)
                                .forward(
                                    device,
                                    (),
                                    kv,
                                    (
                                        &input_t,
                                        &pos_t,
                                        &rope_t,
                                        &kv_slice,
                                        &slot_slice,
                                        &chunk_slice,
                                        &head_offs_t,
                                        &head_waves_t,
                                        &last_pf_waves_t,
                                    ),
                                )
                                .await?
                        }};
                    }
                    match take {
                        6 => launch_pf_head!(PrefillRows192),
                        5 => launch_pf_head!(PrefillRows160),
                        4 => launch_pf_head!(PrefillRows128),
                        3 => launch_pf_head!(PrefillRows96),
                        2 => launch_pf_head!(PrefillRows64),
                        1 => launch_pf_head!(PrefillQBatch32),
                        _ => unreachable!(),
                    }
                };
                let h_buf = h_norm.into_buffer();
                let mut h_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(grp_kept.len());
                for (k, &(out_idx, _)) in grp_kept.iter().enumerate() {
                    h_copies.push((
                        h_buf
                            .alias(k * row_bytes..(k + 1) * row_bytes)
                            .map_err(other)?,
                        hidden_out
                            .alias(out_idx * row_bytes..(out_idx + 1) * row_bytes)
                            .map_err(other)?,
                    ));
                }
                ops_copy(device, h_copies.iter_mut().map(|(from, to)| (&*from, to)))?;

                let dl_bytes = head_waves * 8 * vocab_pad * 2;
                let mut raw = vec![0u8; dl_bytes];
                logits
                    .into_buffer()
                    .alias(..dl_bytes)
                    .map_err(other)?
                    .to_host(&mut device.pdma)
                    .output(&mut raw[..])
                    .await
                    .map_err(other)?;
                for (k, &(out_idx, _)) in grp_kept.iter().enumerate() {
                    let base = k * vocab_pad * 2;
                    let dst = &mut scores[out_idx * vocab..(out_idx + 1) * vocab];
                    for v in 0..vocab {
                        let bits = u16::from_le_bytes([raw[base + v * 2], raw[base + v * 2 + 1]]);
                        dst[v] = bf16::from_bits(bits).to_f32();
                    }
                }
            }
            cursor += take;
        }
        if num_kept > 0 {
            let saved = Rows::new(&hidden_out.alias(..).map_err(other)?, 0..num_kept)?;
            *self
                .last
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(saved);
        }
        Ok(scores)
    }

    /// Fused mixed prefill + decode step on 4-PE: packs up to 32 active decode rows and up to 96
    /// prefill rows into one 28-layer BF16 weight pass, saving active decode hidden states to
    /// `self.last` for `frames_from_last` and returning `[len(decode_slots), 3072]` FP32 scores.
    pub async fn fast_mixed_step(
        &self,
        device: &mut Device,
        prefill_items: &[(usize, usize, &HbmBuffer, usize)],
        decode_slots: &[usize],
        decode_positions: &[usize],
        decode_rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        let fast_talker = self.require_fast_talker_pe4()?;
        if decode_slots.is_empty() {
            if !prefill_items.is_empty() {
                self.fast_prefill_batch_pe4(device, fast_talker, prefill_items)
                    .await?;
            }
            return Ok(Vec::new());
        }
        let other = io::Error::other;
        let count = decode_slots.len();
        if count != decode_positions.len()
            || count != decode_rows.len()
            || count > TalkBatch32::SIZE
        {
            return Err(invalid(
                "decode slots, positions, and rows must match and have len <= 32 on 4-PE half-chip",
            ));
        }

        let row_bytes = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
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
        let scratch = self.ensure_step_scratch_pe4(device).await?;
        let staging = ensure_zero_buf(
            &self.talk_mixed_staging,
            device,
            PrefillRows192::SIZE * row_bytes,
        )
        .await?;

        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(count + p_take);
        let mut active_slot = [false; TalkBatch32::SIZE];
        let mut pos_vec = vec![0i32; total_rows];
        let mut rope_vec = vec![0i32; total_rows];
        let (mut max_pos, mut max_slot) = (0usize, 0usize);
        for i in 0..count {
            let (s, p) = (decode_slots[i], decode_positions[i]);
            if s >= TalkBatch32::SIZE || p >= SINK_POS_PE4 {
                return Err(invalid("slot >= 32 or pos >= 2303"));
            }
            active_slot[s] = true;
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * ROPE_ROW_BYTES) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
            copies.push((
                decode_rows[i].alias(..row_bytes).map_err(other)?,
                staging
                    .alias(s * row_bytes..(s + 1) * row_bytes)
                    .map_err(other)?,
            ));
        }
        let dec_active_chunks = (max_pos + 1).div_ceil(KvChunkPe4::SIZE).max(1);
        let dec_active_waves = (max_slot / 8) + 1;

        let kv_block_bytes = TalkKvHeadsPe4::SIZE * TalkBatch32::SIZE * size_of::<i32>();
        let pos_bytes_len = total_rows * size_of::<i32>();
        let mut packed_meta = Vec::with_capacity((1 + p_take) * kv_block_bytes + 2 * pos_bytes_len);
        append_decode_kv_offsets(&mut packed_meta, &active_slot, &pos_vec);

        let mut pf_slot_ts = Vec::with_capacity(p_take);
        let mut pf_chunk_ts = Vec::with_capacity(p_take);
        for (pi, blk) in pf_grp.iter().enumerate() {
            let tile = pi + 1;
            let dst_base = tile * PrefillQBatch32::SIZE * row_bytes;
            copies.push((
                blk.src
                    .alias(blk.offset_rows * row_bytes..(blk.offset_rows + blk.len) * row_bytes)
                    .map_err(other)?,
                staging
                    .alias(dst_base..dst_base + blk.len * row_bytes)
                    .map_err(other)?,
            ));
            fill_pf_pos_rope(&mut pos_vec, &mut rope_vec, tile, blk);
            append_pf_block_kv_offsets(&mut packed_meta, blk);
            pf_slot_ts.push(alias(&scalars[blk.slot], ..)?);
            let chunks = (blk.base_pos + blk.len).div_ceil(KvChunkPe4::SIZE).max(1);
            pf_chunk_ts.push(alias(&scalars[chunks], ..)?);
        }
        push_i32s(&mut packed_meta, &pos_vec);
        push_i32s(&mut packed_meta, &rope_vec);

        ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        let meta_buf = upload_bytes(device, &packed_meta).await?;
        let dec_kv_off_t: HbmTensor<i32, Chip, m![TalkKvHeadsPe4, TalkBatch32]> =
            alias(&meta_buf, 0..kv_block_bytes)?;
        let pf_kv_writes = (0..p_take)
            .map(|pi| {
                let lo = (pi + 1) * kv_block_bytes;
                alias(&meta_buf, lo..lo + kv_block_bytes)
            })
            .collect::<io::Result<Vec<_>>>()?;
        let pos_off = (1 + p_take) * kv_block_bytes;
        let rope_off = pos_off + pos_bytes_len;
        let pos_buf = meta_buf.alias(pos_off..rope_off).map_err(other)?;
        let rope_buf = meta_buf
            .alias(rope_off..rope_off + pos_bytes_len)
            .map_err(other)?;
        let dec_chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_chunks], ..)?;
        let dec_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&scalars[dec_active_waves], ..)?;

        self.launch_talker_pe4_into(
            device,
            fast_talker,
            staging,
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
        self.save_hidden_and_download_scores(
            device,
            &scratch.h_norm,
            &scratch.logits,
            decode_slots,
            dec_active_waves,
            row_bytes,
        )
        .await
    }

    /// Decode one step across up to 32 active streams on 4-PE via `FastTalkerPe4DecodeLaunch`,
    /// saving normalized hidden rows into `self.last` and returning `[count, 3072]` FP32 scores.
    pub async fn fast_decode(
        &self,
        device: &mut Device,
        slots: &[usize],
        positions: &[usize],
        rows: &[HbmBuffer],
    ) -> io::Result<Vec<f32>> {
        self.fast_mixed_step(device, &[], slots, positions, rows)
            .await
    }
}
