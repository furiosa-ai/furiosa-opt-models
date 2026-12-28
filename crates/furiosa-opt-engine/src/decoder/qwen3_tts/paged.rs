//! Paged 8-PE talker call, code-predictor frame generation, and embedding/row-sum helpers
//! for [`Speaking`].

use super::fast_pe4::append_pred_uniforms;
use super::sampling::{Draws, Sampling};
use super::*;
use crate::decoder::{Batch, Cache, Keep, Request, RowBytes, Rows};

pub(super) fn call_speaking_paged<'a>(
    paged: &'a PagedTalkerState,
    head_staging: &'a OnceLock<HbmBuffer>,
    masks_cell: &'a OnceLock<Masks<<Talker as Decode>::Windows>>,
    last: &'a Mutex<Option<Rows<bf16, Symbol<TalkerHidden>>>>,
    device: &'a mut Device,
    layers: &'a mut <TalkerBase as Model>::Layers,
    batch: Batch<'a, <TalkerBase as Model>::Adapter>,
    tiling: Tiling,
) -> impl Future<Output = io::Result<Rows<f32, m![TalkerVocabulary]>>> + Send + 'a {
    let talker = &paged.talker;
    let table = &paged.table;
    let head = &paged.head.head;
    async move {
        let other = io::Error::other;
        let first = qwen3_tts::Talked::SIZE;
        let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();
        let batch = batch
            .place(
                device,
                table,
                TablePlacement {
                    first: TableRow(first),
                    row_bytes: RowBytes(row),
                },
            )
            .await?;
        let masks = if let Some(masks) = masks_cell.get() {
            masks
        } else {
            let built = Masks::<<Talker as Decode>::Windows>::new(device).await?;
            masks_cell.get_or_init(|| built)
        };
        let hidden =
            crate::decoder::call_with_masks(talker, device, layers, batch, tiling, masks).await?;
        let count = hidden.len();
        let saved_buffer = hidden.buffer().alias(..).map_err(other)?;
        *last
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some(Rows::new(&saved_buffer, 0..count)?);
        if count == 0 {
            let empty = HbmBuffer::alloc(device, 4).map_err(other)?;
            return Rows::new(&empty, 0..0);
        }
        let storage = ensure_alloc_buf(head_staging, device, ProjectionRows::SIZE * row)?;
        let source = hidden.buffer().alias(..count * row).map_err(other)?;
        let mut target = storage.alias(..count * row).map_err(other)?;
        copy(device, [(&source, &mut target)])?;
        let hidden: HbmTensor<bf16, Chip, m![ProjectionRows, TalkerHidden]> = alias(storage, ..)?;
        let projection = Unrounded::<TalkerHidden, TalkerVocabulary, Chip, _, _>(
            Affine::new(&head.weight, &head.bias),
            PhantomData,
        );
        let scores: HbmTensor<f32, Chip, m![ProjectionRows, TalkerVocabulary]> =
            Function::new(&projection, forward)
                .forward(device, (), &mut (), &hidden)
                .await?;
        Rows::new(&scores.into_buffer(), 0..count)
    }
}

/// Build `[16, R]` group-major byte offsets for `FrameRows` / `FrameRowsPe4`.
pub(super) fn encode_frame_offsets(
    frames: &[[i32; Sixteen::SIZE]],
    stride: usize,
    row_bytes: usize,
) -> io::Result<Vec<u8>> {
    let mut offsets = vec![0i32; Sixteen::SIZE * stride];
    for (at, frame) in frames.iter().enumerate() {
        for (group, &code) in frame.iter().enumerate() {
            let limit = if group == 0 {
                Talked::SIZE
            } else {
                qwen3_tts::Codebook::SIZE
            };
            let code = usize::try_from(code)
                .ok()
                .filter(|&code| code < limit)
                .ok_or_else(|| invalid("an entry lies outside its codebook"))?;
            offsets[group * stride + at] =
                ((qwen3_tts::codec_row(group) + code) * row_bytes) as i32;
        }
    }
    Ok(offsets.iter().flat_map(|o| o.to_le_bytes()).collect())
}

impl Speaking {
    /// Whether this speaker was loaded for a 4-PE half-chip (`B = 32` dense slots).
    pub fn is_pe4(&self) -> bool {
        self.fast_talker.is_some()
    }

    /// Dense 4-PE talker slot capacity (`32` on 4-PE half-chip, `0` on 8-PE paged fallback).
    pub fn max_slots(&self) -> usize {
        if self.is_pe4() { TalkBatch32::SIZE } else { 0 }
    }

    pub(super) fn require_fast_talker_pe4(
        &self,
    ) -> io::Result<&qwen3_tts::pe4::talker::FastTalkerPe4> {
        self.fast_talker
            .as_deref()
            .ok_or_else(|| unsupported("dense fast talker is only supported on 4-PE half-chip"))
    }

    pub(super) fn ensure_projected_table(
        &self,
        device: &mut Device,
    ) -> io::Result<&HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]>> {
        if let Some(table) = self.projected_table.get() {
            return Ok(table);
        }
        let SpeakerPredictor::Pe4(pred) = &self.predictor else {
            return Err(unsupported(
                "projected predictor table is only supported on 4-PE half-chip",
            ));
        };
        let text_bytes = Rows::<bf16, Symbol<Text>>::bytes();
        let pred_width = Rows::<bf16, Symbol<PredHidden>>::bytes();
        let projected =
            HbmBuffer::alloc(device, ProjectedRows::SIZE * pred_width).map_err(io::Error::other)?;
        let op = qwen3_tts::pe4::predictor::ProjectTablePe4Launch(&pred.small_to_mtp_projection);
        let func = Function::new(&op, forward_pe4);
        for block in (0..ProjectedRows::SIZE).step_by(ProjectionRows::SIZE) {
            let input: HbmTensor<bf16, Chip, m![ProjectionRows, Text]> = alias(
                &self.codecs_buf,
                block * text_bytes..(block + ProjectionRows::SIZE) * text_bytes,
            )?;
            let mut output: HbmTensor<bf16, Chip, m![ProjectionRows, PredHidden]> = alias(
                &projected,
                block * pred_width..(block + ProjectionRows::SIZE) * pred_width,
            )?;
            func.forward_into(device, (), &mut (), &input, &mut output)?;
        }
        let table: HbmTensor<bf16, Chip, m![ProjectedRows, PredHidden]> = alias(&projected, ..)?;
        Ok(self.projected_table.get_or_init(|| table))
    }

    /// Validate counts, first-codebook bounds, and sampling parameters before consuming a stored
    /// hidden-row mutex so an invalid call never corrupts state.
    fn take_hidden(
        slot: &Mutex<Option<Rows<bf16, Symbol<TalkerHidden>>>>,
        missing: &str,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Rows<bf16, Symbol<TalkerHidden>>> {
        sampling.validate()?;
        for &first in firsts {
            Scoring::token(1, first)?;
        }
        let mut guard = slot
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let Some(rows) = guard.as_ref() else {
            return Err(invalid(missing));
        };
        let count = rows.len();
        if firsts.len() != count || seeds.len() != count {
            return Err(invalid("a first entry and a seed a kept row of the call"));
        }
        guard.take().ok_or_else(|| invalid(missing))
    }

    /// Validate speaker ownership, counts, first-codebook bounds, and sampling parameters before
    /// consuming `prepared`'s stored hidden rows so an invalid call never corrupts state.
    fn take_prepared(
        identity: &Arc<()>,
        prepared: &PreparedFrames,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Rows<bf16, Symbol<TalkerHidden>>> {
        if !Arc::ptr_eq(identity, &prepared.owner) {
            return Err(invalid("frames belong to another speaker"));
        }
        Self::take_hidden(
            &prepared.hidden,
            "frames follow their talker call",
            firsts,
            sampling,
            seeds,
        )
    }

    /// The frames of `prepared`'s kept rows whose first entries are `firsts`, in kept order:
    /// each row's sixteen entries, the other fifteen picked as `sampling` says from the code
    /// predictor's FP32 scores, the predictor fed the row's hidden values and the entries before,
    /// each row's draws from its seed of `seeds`. A call's frames are given once.
    pub async fn frames(
        &self,
        device: &mut Device,
        prepared: &PreparedFrames,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let hidden = Self::take_prepared(&self.identity, prepared, firsts, sampling, seeds)?;
        self.frames_from_hidden(device, hidden, firsts, sampling, seeds)
            .await
    }

    /// The frames of the last `fast_decode` / `fast_prefill_head` / `fast_mixed_step` call.
    pub async fn frames_from_last(
        &self,
        device: &mut Device,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let hidden = Self::take_hidden(
            &self.last,
            "frames follow a call of the talker",
            firsts,
            sampling,
            seeds,
        )?;
        self.frames_from_hidden(device, hidden, firsts, sampling, seeds)
            .await
    }

    async fn frames_from_hidden(
        &self,
        device: &mut Device,
        hidden: Rows<bf16, Symbol<TalkerHidden>>,
        firsts: &[i32],
        sampling: Sampling,
        seeds: &[u64],
    ) -> io::Result<Vec<[i32; Sixteen::SIZE]>> {
        let other = io::Error::other;
        let count = hidden.len();
        if firsts.len() != count || seeds.len() != count {
            return Err(invalid("a first entry and a seed a kept row of the call"));
        }
        let mut frames: Vec<[i32; Sixteen::SIZE]> = firsts
            .iter()
            .map(|&first| std::array::from_fn(|group| if group == 0 { first } else { 0 }))
            .collect();
        if count == 0 {
            return Ok(frames);
        }
        for &first in firsts {
            if !(0..Talked::SIZE as i32).contains(&first) {
                return Err(invalid("an entry lies outside its table"));
            }
        }
        let mut draws: Vec<Draws> = seeds.iter().map(|&seed| Draws(seed)).collect();
        let row = Rows::<bf16, Symbol<TalkerHidden>>::bytes();

        match &self.predictor {
            SpeakerPredictor::Paged(predictor) => {
                let limits = Scoring::limits(Tiling::Adaptive);
                let cache = Cache::new(device, &limits.cache, count)?;
                let entries = PredictorVocabulary::SIZE;
                let mut host = vec![0u8; count * entries * 4];
                for position in 1..=qwen3_tts::GROUPS {
                    let words: Vec<i32> = match position {
                        1 => firsts
                            .iter()
                            .enumerate()
                            .map(|(at, &first)| {
                                Ok([Scoring::given(2 * at) as i32, Scoring::token(1, first)?])
                            })
                            .collect::<io::Result<Vec<_>>>()?
                            .concat(),
                        _ => frames
                            .iter()
                            .map(|frame| Scoring::token(position, frame[position - 1]))
                            .collect::<io::Result<_>>()?,
                    };
                    let mut bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                    bytes.resize(bytes.len().max(limits.rows * size_of::<i32>()), 0);
                    let tokens = upload_bytes(device, &bytes).await?;
                    let requests = (0..count)
                        .map(|at| {
                            let (cached, tokens, overrides) = match position {
                                1 => (
                                    0,
                                    Rows::new(&tokens, 2 * at..2 * at + 2)?,
                                    vec![(
                                        0,
                                        hidden
                                            .buffer()
                                            .alias(at * row..(at + 1) * row)
                                            .map_err(other)?,
                                    )],
                                ),
                                _ => (position, Rows::new(&tokens, at..at + 1)?, Vec::new()),
                            };
                            Ok(Request {
                                rows: vec![vec![at as u32]],
                                cached,
                                tokens,
                                keep: Keep::Last,
                                adapter: None,
                                positions: None,
                                mask: None,
                                overrides,
                            })
                        })
                        .collect::<io::Result<Vec<_>>>()?;
                    let scores: Rows<f32, m![PredictorVocabulary]> =
                        AsyncModule::forward(predictor, device, (), &cache, &requests[..]).await?;
                    scores
                        .buffer()
                        .to_host(&mut device.pdma)
                        .output(&mut host[..])
                        .await
                        .map_err(other)?;
                    for (at, frame) in frames.iter_mut().enumerate() {
                        let row_scores: Vec<f32> = host[at * entries * 4..(at + 1) * entries * 4]
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .take(qwen3_tts::Codebook::SIZE)
                            .map(|&b| f32::from_le_bytes(b))
                            .collect();
                        frame[position] = sampling.pick(&row_scores, draws[at].uniform())? as i32;
                    }
                }
            }
            SpeakerPredictor::Pe4(pred) => {
                let projected_table = self.ensure_projected_table(device)?;
                self.ensure_pred_sampling(device, sampling).await?;
                let cached_guard = self
                    .pred_sampling
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let cached_samp = cached_guard.as_ref().ok_or_else(|| {
                    io::Error::other("pe4 predictor sampling cache not initialized")
                })?;
                let greedy = sampling.temperature <= 0.0;
                let launch = qwen3_tts::pe4::predictor::FastPredictorPe4Launch(pred);
                let func = Function::new(&launch, forward_pe4);
                let firsts_len = PredBatch32::SIZE * 4;
                let uniforms_len = Steps15::SIZE * PredBatch32::SIZE * 4;
                let uniforms8_len = uniforms_len * 8;
                let mut host_codes = vec![0u8; Steps15::SIZE * PredBatch32::SIZE * 4];
                let mut packed_host = Vec::with_capacity(firsts_len + uniforms_len + uniforms8_len);

                for offset in (0..count).step_by(PredBatch32::SIZE) {
                    let chunk_len = (count - offset).min(PredBatch32::SIZE);
                    let hidden_t: HbmTensor<bf16, Chip, m![PredBatch32, Text]> =
                        if chunk_len == PredBatch32::SIZE {
                            alias(
                                hidden.buffer(),
                                offset * row..(offset + PredBatch32::SIZE) * row,
                            )?
                        } else {
                            let staging = ensure_zero_buf(
                                &self.pred_hidden_staging,
                                device,
                                PredBatch32::SIZE * row,
                            )
                            .await?;
                            let src = hidden
                                .buffer()
                                .alias(offset * row..(offset + chunk_len) * row)
                                .map_err(other)?;
                            let mut dst = staging.alias(..chunk_len * row).map_err(other)?;
                            ops_copy(device, [(&src, &mut dst)])?;
                            alias(staging, ..PredBatch32::SIZE * row)?
                        };

                    packed_host.clear();
                    for i in 0..PredBatch32::SIZE {
                        let code = if i < chunk_len { firsts[offset + i] } else { 0 };
                        packed_host.extend_from_slice(&code.to_le_bytes());
                    }
                    append_pred_uniforms(&mut packed_host, greedy, |i| {
                        (i < chunk_len)
                            .then(|| (draws[offset + i].uniform() as f32).min(0.9999999f32))
                    });
                    let packed_buf = upload_bytes(device, &packed_host).await?;
                    let firsts_t: HbmTensor<i32, Chip, m![PredBatch32]> =
                        alias(&packed_buf, 0..firsts_len)?;
                    let uniforms_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32]> =
                        alias(&packed_buf, firsts_len..firsts_len + uniforms_len)?;
                    let uniforms8_t: HbmTensor<f32, Chip, m![Steps15, PredBatch32, PredLanes8]> =
                        alias(
                            &packed_buf,
                            firsts_len + uniforms_len..firsts_len + uniforms_len + uniforms8_len,
                        )?;

                    let wave_idx = (chunk_len.div_ceil(8).clamp(1, 4)) - 1;
                    let codes_out: HbmTensor<i32, Chip, m![Steps15, PredBatch32]> = func
                        .forward(
                            device,
                            (),
                            &mut (),
                            (
                                projected_table,
                                &hidden_t,
                                &firsts_t,
                                &uniforms_t,
                                &cached_samp.inv_temp,
                                &cached_samp.top_p,
                                &cached_samp.live_waves[wave_idx],
                                &cached_samp.k_steps,
                                &cached_samp.apply_top_p,
                                &cached_samp.k_mask,
                                &uniforms8_t,
                            ),
                        )
                        .await?;
                    codes_out
                        .into_buffer()
                        .to_host(&mut device.pdma)
                        .output(&mut host_codes[..])
                        .await
                        .map_err(other)?;

                    for step in 0..Steps15::SIZE {
                        let base = step * PredBatch32::SIZE * 4;
                        for i in 0..chunk_len {
                            let b = &host_codes[base + i * 4..base + (i + 1) * 4];
                            frames[offset + i][step + 1] =
                                i32::from_le_bytes([b[0], b[1], b[2], b[3]]);
                        }
                    }
                }
            }
        }
        Ok(frames)
    }

    /// The rows the talker reads after `frames`: each frame's sixteen table rows summed in FP32 and
    /// rounded once, then its text row of `texts` added, as Transformers sums them.
    pub async fn rows(
        &self,
        device: &mut Device,
        frames: &[[i32; Sixteen::SIZE]],
        texts: &[HbmBuffer],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let count = frames.len();
        if count > ProjectionRows::SIZE || texts.len() != count {
            return Err(invalid("rows of at most 128 frames, a text row each"));
        }
        if count == 0 {
            let empty = HbmBuffer::alloc(device, 4).map_err(other)?;
            return Rows::new(&empty, 0..0);
        }
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let text_buf = ensure_alloc_buf(&self.text_staging, device, ProjectionRows::SIZE * row)?;
        let mut text_pairs: Vec<(&HbmBuffer, HbmBuffer)> = Vec::with_capacity(count);
        for (at, source) in texts.iter().enumerate() {
            text_pairs.push((
                source,
                text_buf.alias(at * row..(at + 1) * row).map_err(other)?,
            ));
        }
        ops_copy(device, text_pairs.iter_mut().map(|(from, to)| (*from, to)))?;

        macro_rules! run_frame_rows {
            ($rows_ty:ty, $picks_ty:ty) => {{
                let bytes = encode_frame_offsets(frames, <$rows_ty>::SIZE, row)?;
                let offsets_t: HbmTensor<i32, Chip, m![$picks_ty]> =
                    alias(&upload_bytes(device, &bytes).await?, ..)?;
                let text_t: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> =
                    alias(text_buf, ..<$rows_ty>::SIZE * row)?;
                let out = if self.is_pe4() {
                    let op = qwen3_tts::pe4::ops::FrameRowsPe4::<$rows_ty, $picks_ty> {
                        codecs: &self.embeddings.codecs,
                        marker: PhantomData,
                    };
                    Function::new(op, forward_pe4)
                        .forward(device, (), &mut (), (&offsets_t, &text_t))
                        .await?
                } else {
                    let op = qwen3_tts::FrameRows::<$rows_ty, $picks_ty> {
                        codecs: &self.embeddings.codecs,
                        marker: PhantomData,
                    };
                    Function::new(op, forward)
                        .forward(device, (), &mut (), (&offsets_t, &text_t))
                        .await?
                };
                Rows::new(&out.into_buffer(), 0..count)
            }};
        }

        if count <= Block::SIZE {
            run_frame_rows!(Block, Picks16)
        } else if count <= TalkBatch32::SIZE && self.is_pe4() {
            let bytes = encode_frame_offsets(frames, TalkBatch32::SIZE, row)?;
            let offsets_t: HbmTensor<i32, Chip, m![Picks32]> =
                alias(&upload_bytes(device, &bytes).await?, ..)?;
            let text_t: HbmTensor<bf16, Chip, m![TalkBatch32, Spoken]> =
                alias(text_buf, ..TalkBatch32::SIZE * row)?;
            let op = qwen3_tts::pe4::ops::FrameRowsPe4::<TalkBatch32, Picks32> {
                codecs: &self.embeddings.codecs,
                marker: PhantomData,
            };
            let out = Function::new(op, forward_pe4)
                .forward(device, (), &mut (), (&offsets_t, &text_t))
                .await?;
            Rows::new(&out.into_buffer(), 0..count)
        } else {
            run_frame_rows!(ProjectionRows, Picks128)
        }
    }

    async fn ensure_add_buffers(
        &self,
        device: &mut Device,
    ) -> io::Result<(&HbmBuffer, &HbmBuffer, &HbmBuffer)> {
        let bytes = ProjectionRows::SIZE * Rows::<bf16, m![Spoken]>::bytes();
        let lhs = ensure_zero_buf(&self.add_lhs_buf, device, bytes).await?;
        let rhs = ensure_zero_buf(&self.add_rhs_buf, device, bytes).await?;
        let out = ensure_alloc_buf(&self.add_out_buf, device, bytes)?;
        Ok((lhs, rhs, out))
    }

    fn dispatch_add_chunk(
        &self,
        device: &mut Device,
        lhs_buf: &HbmBuffer,
        rhs_buf: &HbmBuffer,
        out_buf: &HbmBuffer,
        out_offset_bytes: usize,
        count: usize,
    ) -> io::Result<()> {
        let row = Rows::<bf16, m![Spoken]>::bytes();
        if self.is_pe4() {
            macro_rules! run_add_pe4 {
                ($rows_ty:ty) => {{
                    let bytes = <$rows_ty>::SIZE * row;
                    let lhs: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> = alias(lhs_buf, ..bytes)?;
                    let rhs: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> = alias(rhs_buf, ..bytes)?;
                    let mut dst: HbmTensor<bf16, Chip, m![$rows_ty, Spoken]> =
                        alias(out_buf, out_offset_bytes..out_offset_bytes + bytes)?;
                    Function::new(&qwen3_tts::pe4::ops::AddPe4, forward_pe4).forward_into(
                        device,
                        (),
                        &mut (),
                        (&lhs, &rhs),
                        &mut dst,
                    )?;
                }};
            }
            if count <= TalkBatch32::SIZE {
                run_add_pe4!(TalkBatch32);
            } else if count <= PrefillRows64::SIZE {
                run_add_pe4!(PrefillRows64);
            } else {
                run_add_pe4!(ProjectionRows);
            }
        } else {
            let bytes = ProjectionRows::SIZE * row;
            let lhs: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> = alias(lhs_buf, ..bytes)?;
            let rhs: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> = alias(rhs_buf, ..bytes)?;
            let mut dst: HbmTensor<bf16, Chip, m![ProjectionRows, Spoken]> =
                alias(out_buf, out_offset_bytes..out_offset_bytes + bytes)?;
            Function::new(&furiosa_opt_models::ops::pointwise::add::Add, forward).forward_into(
                device,
                (),
                &mut (),
                (&lhs, &rhs),
                &mut dst,
            )?;
        }
        Ok(())
    }

    async fn run_add_pairs(
        &self,
        device: &mut Device,
        prefix: Option<(&HbmBuffer, usize)>,
        pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let prefix_rows = prefix.map_or(0, |(_, n)| n);
        let total_rows = prefix_rows + pairs.len();
        if total_rows == 0 {
            let output = HbmBuffer::alloc(device, row).map_err(other)?;
            return Rows::new(&output, 0..0);
        }

        let mut sum_indices: Vec<usize> = Vec::new();
        let mut needs_zero = false;
        for (i, pair) in pairs.iter().enumerate() {
            match pair {
                (Some(_), Some(_)) => sum_indices.push(i),
                (None, None) => needs_zero = true,
                _ => {}
            }
        }

        let n_sum = sum_indices.len();
        let tier_for = |n: usize| -> usize {
            if !self.is_pe4() {
                ProjectionRows::SIZE
            } else if n <= TalkBatch32::SIZE {
                TalkBatch32::SIZE
            } else if n <= PrefillRows64::SIZE {
                PrefillRows64::SIZE
            } else {
                ProjectionRows::SIZE
            }
        };
        let direct_tail_sum =
            n_sum > 0 && n_sum <= ProjectionRows::SIZE && sum_indices[0] + n_sum == pairs.len();
        let alloc_rows = if direct_tail_sum {
            prefix_rows + sum_indices[0] + tier_for(n_sum)
        } else {
            total_rows
        };
        let output = HbmBuffer::alloc(device, alloc_rows * row).map_err(other)?;
        let zero_row = if needs_zero {
            Some(ensure_zero_buf(&self.zeros_tile, device, row).await?)
        } else {
            None
        };

        let mut copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(
            usize::from(prefix_rows > 0)
                + (pairs.len() - n_sum)
                + if direct_tail_sum { n_sum * 2 } else { 0 },
        );
        if let Some((pref_buf, pref_n)) = prefix
            && pref_n > 0
        {
            copies.push((
                pref_buf.alias(..pref_n * row).map_err(other)?,
                output.alias(..pref_n * row).map_err(other)?,
            ));
        }
        for (i, pair) in pairs.iter().enumerate() {
            let dst_off = (prefix_rows + i) * row;
            match pair {
                (Some(src), None) | (None, Some(src)) => copies.push((
                    src.alias(..row).map_err(other)?,
                    output.alias(dst_off..dst_off + row).map_err(other)?,
                )),
                (None, None) => copies.push((
                    zero_row
                        .ok_or_else(|| io::Error::other("zero_row buffer not initialized"))?
                        .alias(..row)
                        .map_err(other)?,
                    output.alias(dst_off..dst_off + row).map_err(other)?,
                )),
                (Some(_), Some(_)) => {}
            }
        }

        if n_sum == 0 {
            if !copies.is_empty() {
                ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            }
            return Rows::new(&output, 0..total_rows);
        }

        let (lhs_buf, rhs_buf, out_buf) = self.ensure_add_buffers(device).await?;
        let push_pair_copies =
            |dst: &mut Vec<(HbmBuffer, HbmBuffer)>, indices: &[usize]| -> io::Result<()> {
                for (j, &idx) in indices.iter().enumerate() {
                    let (Some(src0), Some(src1)) = (&pairs[idx].0, &pairs[idx].1) else {
                        unreachable!();
                    };
                    dst.push((
                        src0.alias(..row).map_err(other)?,
                        lhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                    ));
                    dst.push((
                        src1.alias(..row).map_err(other)?,
                        rhs_buf.alias(j * row..(j + 1) * row).map_err(other)?,
                    ));
                }
                Ok(())
            };

        if direct_tail_sum {
            let tail_start = prefix_rows + sum_indices[0];
            push_pair_copies(&mut copies, &sum_indices)?;
            ops_copy(device, copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            self.dispatch_add_chunk(device, lhs_buf, rhs_buf, &output, tail_start * row, n_sum)?;
            return Rows::new(&output, 0..total_rows);
        }

        for (chunk_idx, block) in sum_indices.chunks(ProjectionRows::SIZE).enumerate() {
            let mut in_copies = if chunk_idx == 0 {
                let mut merged = std::mem::take(&mut copies);
                merged.reserve(block.len() * 2);
                merged
            } else {
                Vec::with_capacity(block.len() * 2)
            };
            push_pair_copies(&mut in_copies, block)?;
            ops_copy(device, in_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
            self.dispatch_add_chunk(device, lhs_buf, rhs_buf, out_buf, 0, block.len())?;

            let mut out_copies: Vec<(HbmBuffer, HbmBuffer)> = Vec::new();
            let mut run_start = 0usize;
            while run_start < block.len() {
                let mut run_len = 1usize;
                while run_start + run_len < block.len()
                    && block[run_start + run_len] == block[run_start] + run_len
                {
                    run_len += 1;
                }
                let src_off = run_start * row;
                let dst_off = (prefix_rows + block[run_start]) * row;
                out_copies.push((
                    out_buf
                        .alias(src_off..src_off + run_len * row)
                        .map_err(other)?,
                    output
                        .alias(dst_off..dst_off + run_len * row)
                        .map_err(other)?,
                ));
                run_start += run_len;
            }
            ops_copy(device, out_copies.iter_mut().map(|(from, to)| (&*from, to)))?;
        }
        Rows::new(&output, 0..total_rows)
    }

    /// The rows of `pairs`, each the BF16 sum of its two rows, a missing one zero.
    pub async fn add(
        &self,
        device: &mut Device,
        pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        self.run_add_pairs(device, None, pairs).await
    }

    /// Copies `prefix` (`[prefix_rows, 2048]` BF16) in one bulk `ops_copy` into
    /// `output[0..prefix_rows]` and sums `tail_pairs` into `output[prefix_rows..]`.
    pub async fn add_with_prefix(
        &self,
        device: &mut Device,
        prefix: &HbmBuffer,
        prefix_rows: usize,
        tail_pairs: &[(Option<HbmBuffer>, Option<HbmBuffer>)],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        self.run_add_pairs(
            device,
            (prefix_rows > 0).then_some((prefix, prefix_rows)),
            tail_pairs,
        )
        .await
    }

    /// The talker's text rows of `ids`: `text_embedding`, then `text_projection`, a block at a time.
    pub async fn text(
        &self,
        device: &mut Device,
        ids: &[i32],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let embeddings = &self.embeddings;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let entry = Rows::<bf16, m![TtsTextWidth]>::bytes();
        let output = HbmBuffer::alloc(device, ids.len().max(1) * row).map_err(other)?;
        for (at, block) in ids.chunks(ProjectionRows::SIZE).enumerate() {
            let gathered = gather_rows_pe::<TtsTextVocabulary, TtsTextWidth, ProjectionRows>(
                device,
                &embeddings.text,
                block,
                entry,
                self.is_pe4(),
            )
            .await?;
            let projected = if self.is_pe4() {
                let proj = embeddings
                    .text_proj_pe4
                    .as_ref()
                    .ok_or_else(|| io::Error::other("pe4 text_proj weights not loaded"))?;
                Function::new(proj, forward_pe4)
                    .forward(device, (), &mut (), &gathered)
                    .await?
            } else {
                let fc1 = embeddings.fc1.as_ref().ok_or_else(|| {
                    io::Error::other("pe8 text projection fc1 weights not loaded")
                })?;
                let fc2 = embeddings.fc2.as_ref().ok_or_else(|| {
                    io::Error::other("pe8 text projection fc2 weights not loaded")
                })?;
                let inner: HbmTensor<bf16, Chip, m![ProjectionRows, TtsTextInner]> =
                    Function::new(fc1, forward)
                        .forward(device, (), &mut (), &gathered)
                        .await?;
                let inner = Function::new(
                    &furiosa_opt_models::ops::pointwise::activation::Silu,
                    forward,
                )
                .forward(device, (), &mut (), &inner)
                .await?;
                Function::new(fc2, forward)
                    .forward(device, (), &mut (), &inner)
                    .await?
            };
            let projected = projected.into_buffer();
            let source = projected.alias(..block.len() * row).map_err(other)?;
            let start = at * ProjectionRows::SIZE;
            let mut target = output
                .alias(start * row..(start + block.len()) * row)
                .map_err(other)?;
            ops_copy(device, [(&source, &mut target)])?;
        }
        Rows::new(&output, 0..ids.len())
    }

    /// The talker's codec table rows of `ids`, which a prompt's control rows read.
    pub async fn codec(
        &self,
        device: &mut Device,
        ids: &[i32],
    ) -> io::Result<Rows<bf16, m![Spoken]>> {
        let other = io::Error::other;
        let row = Rows::<bf16, m![Spoken]>::bytes();
        let output = HbmBuffer::alloc(device, ids.len().max(1) * row).map_err(other)?;
        for (at, block) in ids.chunks(Block::SIZE).enumerate() {
            if block
                .iter()
                .any(|&id| !(0..Talked::SIZE as i32).contains(&id))
            {
                return Err(invalid("a codec row outside the table"));
            }
            let gathered = gather_rows_pe::<TtsCodecRows, Spoken, Block>(
                device,
                &self.embeddings.codecs,
                block,
                row,
                self.is_pe4(),
            )
            .await?
            .into_buffer();
            let source = gathered.alias(..block.len() * row).map_err(other)?;
            let start = at * Block::SIZE;
            let mut target = output
                .alias(start * row..(start + block.len()) * row)
                .map_err(other)?;
            ops_copy(device, [(&source, &mut target)])?;
        }
        Rows::new(&output, 0..ids.len())
    }
}

/// Gather `ids` into a row tile on either 4-PE (`GatherPe4`) or 8-PE (`Gather`).
pub(super) async fn gather_rows_pe<
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Count: AxisName + Send + Sync,
>(
    device: &mut Device,
    table: &HbmTensor<bf16, Chip, m![R, W]>,
    ids: &[i32],
    bytes: usize,
    pe4: bool,
) -> io::Result<HbmTensor<bf16, Chip, m![Count, W]>> {
    if ids.len() > Count::SIZE {
        return Err(invalid("rows exceed the gathered row tile"));
    }
    let mut offsets = vec![0i32; Count::SIZE];
    for (at, &id) in ids.iter().enumerate() {
        let id = usize::try_from(id)
            .ok()
            .filter(|&id| id < R::SIZE)
            .ok_or_else(|| invalid("an ID outside the table"))?;
        offsets[at] = i32::try_from(id * bytes).map_err(io::Error::other)?;
    }
    let raw: Vec<u8> = offsets.iter().flat_map(|o| o.to_le_bytes()).collect();
    let offsets: HbmTensor<i32, Chip, m![Count]> = alias(&upload_bytes(device, &raw).await?, ..)?;
    if pe4 {
        Function::new(&qwen3_tts::pe4::ops::GatherPe4, forward_pe4)
            .forward(device, (), &mut (), (table, &offsets))
            .await
    } else {
        Function::new(&Gather, forward)
            .forward(device, (), &mut (), (table, &offsets))
            .await
    }
}

#[cfg(test)]
mod prepared_frames_tests {
    use super::{PreparedFrames, Sampling, Speaking};
    use std::sync::{Arc, Mutex};

    #[test]
    fn invalid_inputs_reject_before_consuming_prepared_frames() {
        let owner = Arc::new(());
        let other = Arc::new(());
        let prepared = PreparedFrames {
            hidden: Mutex::new(None),
            owner: owner.clone(),
        };
        assert!(Speaking::take_prepared(&other, &prepared, &[], Sampling::GREEDY, &[]).is_err());
        let err = Speaking::take_prepared(&owner, &prepared, &[3072], Sampling::GREEDY, &[1])
            .err()
            .unwrap();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let err = Speaking::take_prepared(&owner, &prepared, &[-1], Sampling::GREEDY, &[1])
            .err()
            .unwrap();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
        let bad_sampling = Sampling {
            temperature: -1.0,
            top_k: 0,
            top_p: 1.0,
        };
        let err = Speaking::take_prepared(&owner, &prepared, &[], bad_sampling, &[])
            .err()
            .unwrap();
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
    }
}
