//! High-level 8-PE engine wrapper for [`FastAsrDecoder`]:
//! - Loads `Qwen3-ASR-1.7B-hf` text decoder weights + tied `DualDenseLmHeadArgmax` once.
//! - Manages persistent `AsrKv` (`64` streams x `1024` positions = `7.0 GiB` HBM).
//! - Tightly packs multi-clip prefills (`R = 64, 128, 256, 512`) with on-device audio splicing
//!   (ZERO host roundtrip), hybrid homogeneous-broadcast / mixed-gather causal attention, multi-chunk
//!   continuation, and fused step-0 argmax.
//! - Runs wave-sliced (`B <= 8 / 16 / 32 / 64`) single-launch 28-layer decode + fused LM head &
//!   argmax returning ONLY `[B]` `i32` token IDs.

use std::io;
use std::marker::PhantomData;
use std::path::Path;
use std::sync::Mutex;

use furiosa_opt_models::load::{Checkpoint, Context, Load};
use furiosa_opt_models::models::decoder::attention::Head;
use furiosa_opt_models::models::vision_language::qwen3_asr::fast_decoder::{
    AsrAudioBufCap, AsrBatch, AsrHidden, AsrKv, AsrKvCap, AsrKvChunk, AsrKvHeads, AsrLayers,
    AsrPrefill64, AsrPrefill128, AsrPrefill256, AsrPrefill384, AsrPrefill512, AsrPrefill640,
    AsrPrefill768, FastAsrDecodeLaunch, FastAsrDecoder, FastAsrMixedLaunch, FastAsrPrefillLaunch,
    MaxAsrKvChunks, PrefillKeep, PrefillShape, ZeroAsrKvLayer,
};
use furiosa_opt_models::ops::index::copy as ops_copy;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use crate::AsyncModule;
use crate::function::{Function, forward};

/// Default Qwen3-ASR `<|audio_pad|>` placeholder token ID.
pub const AUDIO_PAD_TOKEN_ID: i32 = 151_676;

/// Maximum rows in the on-device audio embedding buffer (`AsrAudioBufCap`).
pub const ASR_AUDIO_BUF_CAP: usize = AsrAudioBufCap::SIZE;

/// Maximum rows in a single `FastAsrPrefillLaunch` call (`AsrPrefill768`).
pub const ASR_MAX_PREFILL_ROWS: usize = AsrPrefill768::SIZE;

const SINK_POS: usize = AsrKvCap::SIZE - 1;
const HEAD_BYTES: usize = Head::SIZE * size_of::<bf16>(); // 256 B
const CHUNK_BYTES: usize = AsrKvChunk::SIZE * HEAD_BYTES; // 16,384 B
const ROPE_ROW_BYTES: usize = 64 * size_of::<bf16>(); // 128 B
const HIDDEN_ROW_BYTES: usize = AsrHidden::SIZE * size_of::<bf16>(); // 4,096 B

/// One clip (or chunk of a long clip) to pack into a `FastAsrPrefillLaunch`.
pub struct PrefillClip<'a> {
    /// KV slot index in `0..64`.
    pub slot: usize,
    /// Starting KV position (`0` for the first chunk of a clip, `> 0` for continuation chunks).
    pub start_pos: usize,
    /// Prompt token IDs for this clip/chunk.
    pub token_ids: &'a [i32],
    /// Optional on-device `[num_audio_rows, 2048]` BF16 audio embeddings in HBM.
    /// Each occurrence of `audio_placeholder_id` in `token_ids` consumes the next row of this
    /// buffer (starting from `audio_start_row`) on device with ZERO host roundtrip.
    pub audio_embeds: Option<(&'a HbmBuffer, usize)>,
    /// Placeholder token ID replaced by `audio_embeds` rows (default [`AUDIO_PAD_TOKEN_ID`]).
    pub audio_placeholder_id: i32,
    /// Whether to run fused `final_norm + lm_head + argmax` on this clip's final row to produce a
    /// step-0 token ID. Set `false` for non-final chunks of a multi-chunk prompt.
    pub emit_token: bool,
}

impl<'a> PrefillClip<'a> {
    pub fn new(
        slot: usize,
        start_pos: usize,
        token_ids: &'a [i32],
        audio_embeds: Option<(&'a HbmBuffer, usize)>,
        emit_token: bool,
    ) -> Self {
        Self {
            slot,
            start_pos,
            token_ids,
            audio_embeds,
            audio_placeholder_id: AUDIO_PAD_TOKEN_ID,
            emit_token,
        }
    }
}

/// Persistent 8-PE Qwen3-ASR 1.7B fast decoder engine.
pub struct FastAsrDecoderEngine {
    pub model: FastAsrDecoder,
    kv: Mutex<AsrKv>,
    /// Reusable `[AsrAudioBufCap=512, 2048]` BF16 staging buffer; row 0 is permanently zeroed.
    audio_staging: HbmBuffer,
    /// Pre-uploaded scalar constants `0..=64` (slots, chunk counts, wave counts) to avoid per-step
    /// scalar PDMA roundtrips.
    scalars: Vec<HbmBuffer>,
    /// Pre-uploaded `[8, 64]` zero offset buffer reused for unused mixed-read slots.
    zero_read_offsets: HbmBuffer,
    /// Pre-uploaded zero `[64, 128]` chunk for fast KV zeroing.
    zero_kv_chunk: HbmTensor<bf16, Chip, m![AsrKvChunk, Head]>,
}

async fn upload_i32_buf(device: &mut Device, values: &[i32]) -> io::Result<HbmBuffer> {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)
}

impl FastAsrDecoderEngine {
    /// Load `FastAsrDecoder` weights from a HuggingFace Qwen3-ASR-1.7B-hf checkpoint directory,
    /// allocate the `7.0 GiB` dense chunked KV cache (`64 x 1024`), and zero-initialize it on
    /// device.
    pub async fn load(device: &mut Device, checkpoint_dir: impl AsRef<Path>) -> io::Result<Self> {
        let checkpoint = Checkpoint::new(checkpoint_dir.as_ref().to_path_buf(), None)
            .map_err(|e| io::Error::other(format!("open checkpoint: {e}")))?;
        let model = {
            let mut cx = Context::new(Some(&mut *device));
            FastAsrDecoder::load(&mut cx, &checkpoint)
                .map_err(|e| io::Error::other(format!("load FastAsrDecoder: {e}")))?
        };

        let zero_chunk_bytes = vec![0u8; AsrKvChunk::SIZE * HEAD_BYTES];
        let zero_kv_chunk: HbmTensor<bf16, Chip, m![AsrKvChunk, Head]> = alias(
            &HostBufferSlice::from(&zero_chunk_bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?,
            ..,
        )?;

        let layer_bytes = AsrKvHeads::SIZE
            * AsrBatch::SIZE
            * MaxAsrKvChunks::SIZE
            * AsrKvChunk::SIZE
            * HEAD_BYTES;
        let mut k_layers = Vec::with_capacity(AsrLayers::SIZE);
        let mut v_layers = Vec::with_capacity(AsrLayers::SIZE);
        for _ in 0..AsrLayers::SIZE {
            let mut k_t: HbmTensor<
                bf16,
                Chip,
                m![AsrKvHeads, AsrBatch, MaxAsrKvChunks, AsrKvChunk, Head],
            > = alias(
                &HbmBuffer::alloc(device, layer_bytes).map_err(io::Error::other)?,
                ..,
            )?;
            let mut v_t: HbmTensor<
                bf16,
                Chip,
                m![AsrKvHeads, AsrBatch, MaxAsrKvChunks, AsrKvChunk, Head],
            > = alias(
                &HbmBuffer::alloc(device, layer_bytes).map_err(io::Error::other)?,
                ..,
            )?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut k_t, &zero_kv_chunk)
                .await?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut v_t, &zero_kv_chunk)
                .await?;
            k_layers.push(k_t);
            v_layers.push(v_t);
        }
        let kv = AsrKv {
            k: Slice::from(k_layers),
            v: Slice::from(v_layers),
        };

        // Pre-allocate audio staging buffer (`512 * 4096 B = 2 MiB`) and zero row 0 once.
        let audio_staging = HbmBuffer::alloc(device, AsrAudioBufCap::SIZE * HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        let zero_row = HostBufferSlice::from(&vec![0u8; HIDDEN_ROW_BYTES][..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(io::Error::other)?;
        let mut row0 = audio_staging
            .alias(..HIDDEN_ROW_BYTES)
            .map_err(io::Error::other)?;
        ops_copy(device, [(&zero_row, &mut row0)])?;

        let mut scalars = Vec::with_capacity(65);
        for v in 0..=64i32 {
            scalars.push(upload_i32_buf(device, &[v]).await?);
        }
        let zero_read_offsets =
            upload_i32_buf(device, &vec![0i32; AsrKvHeads::SIZE * AsrPrefill64::SIZE]).await?;

        Ok(Self {
            model,
            kv: Mutex::new(kv),
            audio_staging,
            scalars,
            zero_read_offsets,
            zero_kv_chunk,
        })
    }

    /// Zero all 28 layers of `AsrKv` on device.
    pub async fn reset_kv(&self, device: &mut Device) -> io::Result<()> {
        let mut kv = self
            .kv
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for l in 0..AsrLayers::SIZE {
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut kv.k[l], &self.zero_kv_chunk)
                .await?;
            Function::new(&ZeroAsrKvLayer, forward)
                .forward(device, (), &mut kv.v[l], &self.zero_kv_chunk)
                .await?;
        }
        Ok(())
    }

    /// Pack 1 or more clips into the smallest supported `R in {64, 128, 256, 384, 512, 640, 768}`,
    /// assemble token + on-device audio embeddings, populate `AsrKv` with per-clip causal masking,
    /// and return step-0 token IDs for all clips with `emit_token == true` (in input order).
    pub async fn prefill_packed(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
    ) -> io::Result<Vec<i32>> {
        let total_rows: usize = clips.iter().map(|c| c.token_ids.len()).sum();
        let rows = Self::pick_prefill_rows(total_rows)?;
        self.prefill_packed_with_rows(device, clips, rows).await
    }

    pub fn pick_prefill_rows(rows_needed: usize) -> io::Result<usize> {
        if rows_needed <= 64 {
            Ok(64)
        } else if rows_needed <= 128 {
            Ok(128)
        } else if rows_needed <= 256 {
            Ok(256)
        } else if rows_needed <= 384 {
            Ok(384)
        } else if rows_needed <= 512 {
            Ok(512)
        } else if rows_needed <= 640 {
            Ok(640)
        } else if rows_needed <= 768 {
            Ok(768)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "total packed prefill rows {rows_needed} exceeds max 768; split across calls"
                ),
            ))
        }
    }

    /// Like [`Self::prefill_packed`], forcing a specific compiled launch width
    /// `R in {64, 128, 256, 384, 512, 640, 768}`.
    pub async fn prefill_packed_with_rows(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        forced_rows: usize,
    ) -> io::Result<Vec<i32>> {
        self.prefill_packed_direct_with_rows(device, clips, None, forced_rows)
            .await
    }

    /// Zero-copy direct-audio prefill: reads all audio rows directly from `direct_audio`
    /// (`&HbmBuffer` of `>= AsrAudioBufCap` finite BF16 rows, with per-clip `(start_row, num_rows)`
    /// contiguous slices in `clip_ranges`), completely eliminating `audio_staging` `ops_copy` launches!
    pub async fn prefill_packed_direct_with_rows(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<(&HbmBuffer, &[(usize, usize)])>,
        forced_rows: usize,
    ) -> io::Result<Vec<i32>> {
        let ranges3: Option<Vec<(usize, usize, usize)>> =
            direct_audio.map(|(_, rs)| rs.iter().map(|&(base, n)| (base, 0usize, n)).collect());
        let direct3 = match (direct_audio, ranges3.as_deref()) {
            (Some((buf, _)), Some(rs)) => Some((buf, rs, None)),
            _ => None,
        };
        self.prefill_packed_direct_strided_with_rows(device, clips, direct3, forced_rows)
            .await
    }

    /// Zero-copy direct-audio prefill supporting both contiguous (`window_stride = None`) and
    /// raw encoder window-strided (`window_stride = Some((104, 128))`) HBM buffers. Each clip entry
    /// is `(clip_base_row, audio_start_in_clip, num_rows)`.
    pub async fn prefill_packed_direct_strided_with_rows(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<(&HbmBuffer, &[(usize, usize, usize)], Option<(usize, usize)>)>,
        forced_rows: usize,
    ) -> io::Result<Vec<i32>> {
        match forced_rows {
            64 => {
                self.prefill_impl::<AsrPrefill64>(device, clips, direct_audio)
                    .await
            }
            128 => {
                self.prefill_impl::<AsrPrefill128>(device, clips, direct_audio)
                    .await
            }
            256 => {
                self.prefill_impl::<AsrPrefill256>(device, clips, direct_audio)
                    .await
            }
            384 => {
                self.prefill_impl::<AsrPrefill384>(device, clips, direct_audio)
                    .await
            }
            512 => {
                self.prefill_impl::<AsrPrefill512>(device, clips, direct_audio)
                    .await
            }
            640 => {
                self.prefill_impl::<AsrPrefill640>(device, clips, direct_audio)
                    .await
            }
            768 => {
                self.prefill_impl::<AsrPrefill768>(device, clips, direct_audio)
                    .await
            }
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "unsupported prefill row count {forced_rows}; expected 64, 128, 256, 384, 512, 640, or 768"
                ),
            )),
        }
    }

    async fn prefill_impl<R: PrefillShape + Send + Sync>(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<(&HbmBuffer, &[(usize, usize, usize)], Option<(usize, usize)>)>,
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
        let mut keep_row_offsets = vec![0i32; PrefillKeep::SIZE];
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

        if let Some((_, ranges, _)) = direct_audio {
            if ranges.len() != clips.len() {
                return Err(invalid(format!(
                    "direct_audio ranges len {} != clips len {}",
                    ranges.len(),
                    clips.len()
                )));
            }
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
            let clip_audio_base = if let Some((_, ranges, stride_opt)) = direct_audio {
                let (base, clip_off, num_rows) = ranges[ci];
                if num_rows > 0 {
                    let max_k = clip_off + num_rows - 1;
                    let max_row = match stride_opt {
                        Some((live_w, stride_w)) => {
                            base + (max_k / live_w) * stride_w + (max_k % live_w)
                        }
                        None => base + max_k,
                    };
                    if max_row >= AsrAudioBufCap::SIZE {
                        return Err(invalid(format!(
                            "direct audio max_row {} exceeds audio cap {}",
                            max_row,
                            AsrAudioBufCap::SIZE
                        )));
                    }
                    Some((base, clip_off, num_rows, stride_opt))
                } else {
                    None
                }
            } else if let Some((buf, num_rows)) = clip.audio_embeds {
                if num_rows > 0 {
                    if next_audio_row + num_rows > AsrAudioBufCap::SIZE {
                        return Err(invalid(format!(
                            "total packed audio rows {} exceeds audio staging cap {}",
                            next_audio_row + num_rows - 1,
                            AsrAudioBufCap::SIZE - 1
                        )));
                    }
                    let src = buf.alias(..num_rows * HIDDEN_ROW_BYTES).map_err(other)?;
                    let dst = self
                        .audio_staging
                        .alias(
                            next_audio_row * HIDDEN_ROW_BYTES
                                ..(next_audio_row + num_rows) * HIDDEN_ROW_BYTES,
                        )
                        .map_err(other)?;
                    audio_copies.push((src, dst));
                    let base = next_audio_row;
                    next_audio_row += num_rows;
                    Some((base, 0usize, num_rows, None))
                } else {
                    None
                }
            } else {
                None
            };

            let mut audio_seen = 0usize;
            for (i, &tok) in clip.token_ids.iter().enumerate() {
                let r = cursor + i;
                let pos = clip.start_pos + i;
                token_ids[r] = tok;
                positions[r] = pos as i32;
                rope_offsets[r] = (pos * ROPE_ROW_BYTES) as i32;
                row_slots[r] = clip.slot;
                if tok == clip.audio_placeholder_id {
                    if let Some((base, clip_off, num_rows, stride_opt)) = clip_audio_base {
                        if audio_seen >= num_rows {
                            return Err(invalid(format!(
                                "more audio placeholders than audio_embeds rows ({num_rows})"
                            )));
                        }
                        let k = clip_off + audio_seen;
                        let row_idx = match stride_opt {
                            Some((live_w, stride_w)) => {
                                base + (k / live_w) * stride_w + (k % live_w)
                            }
                            None => base + k,
                        };
                        audio_offsets[r] = row_idx as i32;
                        audio_seen += 1;
                    }
                }
            }
            if clip.emit_token {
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

        // Build per-64-row-block KV write offsets, homogeneous vs mixed flags, aligned-chunk hints,
        // active chunk counts, superblock pair/quad group flags, and (only for mixed blocks)
        // per-row KV read chunk offsets — all packed into ONE single PDMA upload below.
        let mut block_slots = Vec::with_capacity(R::BLOCKS);
        let mut block_chunks = Vec::with_capacity(R::BLOCKS);
        let mut block_aligned_chunks = Vec::with_capacity(R::BLOCKS);
        let mut slot_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut chunk_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut aligned_chunk_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut mixed_slot_a_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut mixed_slot_b_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut mixed_chunk_a_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut mixed_chunk_b_ts_vec = Vec::with_capacity(R::BLOCKS);
        let mut mixed_is_b = vec![0.0f32; R::SIZE];

        let kv_block_elems = AsrKvHeads::SIZE * AsrPrefill64::SIZE;
        let kv_block_bytes = kv_block_elems * 4;
        let mut kv_writes_flat: Vec<i32> = Vec::with_capacity(R::BLOCKS * kv_block_elems);
        let mut mixed_reads_flat: Vec<i32> = Vec::new();
        let mut kv_read_idx: Vec<Option<usize>> =
            Vec::with_capacity(R::BLOCKS * MaxAsrKvChunks::SIZE);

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
            let is_two_slot_mixed = is_mixed && !more_than_two && second_slot.is_some();
            let (ms_a, ms_b, mc_a, mc_b) = if is_two_slot_mixed {
                let sa = single_slot.unwrap();
                let sb = second_slot.unwrap();
                for r in 0..AsrPrefill64::SIZE {
                    if row_slots[base_r + r] == sb {
                        mixed_is_b[base_r + r] = 1.0f32;
                    }
                }
                (
                    sa,
                    sb,
                    (max_pos_a + 1).div_ceil(AsrKvChunk::SIZE).max(1),
                    (max_pos_b + 1).div_ceil(AsrKvChunk::SIZE).max(1),
                )
            } else {
                (0, AsrBatch::SIZE, 1, 1)
            };
            mixed_slot_a_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[ms_a], ..)?);
            mixed_slot_b_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[ms_b], ..)?);
            mixed_chunk_a_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[mc_a], ..)?);
            mixed_chunk_b_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[mc_b], ..)?);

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
                    // Padding rows write harmlessly to unused tail positions past prompt end
                    // (masked out causally in prefill and overwritten by decode/continuation).
                    let p0 = positions[base_r] as usize;
                    if row_slots[base_r] != usize::MAX && p0 % AsrKvChunk::SIZE == 0 {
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
            slot_ts_vec.push(alias::<i32, Chip, m![1]>(
                &self.scalars[block_slot_val],
                ..,
            )?);
            chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[active_chunks], ..)?);
            aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[aligned_chunk], ..)?);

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
            let ps = if s0 < AsrBatch::SIZE
                && s0 == s1
                && block_chunks[2 * p + 1] >= block_chunks[2 * p]
            {
                s0
            } else {
                AsrBatch::SIZE
            };
            pair_slots.push(ps);
            pair_slot_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[ps], ..)?);
        }
        if pair_slot_ts_vec.is_empty() {
            pair_slot_ts_vec.push(alias::<i32, Chip, m![1]>(
                &self.scalars[AsrBatch::SIZE],
                ..,
            )?);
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
            quad_slot_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[qs], ..)?);
        }
        if quad_slot_ts_vec.is_empty() {
            quad_slot_ts_vec.push(alias::<i32, Chip, m![1]>(
                &self.scalars[AsrBatch::SIZE],
                ..,
            )?);
        }

        // Append 2 host-precomputed scalars onto `aligned_chunk_ts_vec` using pre-uploaded
        // `self.scalars` (ZERO extra PDMA, ZERO runtime `if` chains in NPU MIR, only 1 SPM slot!):
        // - `[R::BLOCKS]`: `aligned_base` (`0..=15` if all `R::BLOCKS` contiguous on `slots[0]`, else `16`)
        // - `[R::BLOCKS + 1]`: bit-packed `flags`:
        //   - for `R::BLOCKS <= 8`: bits 0..4 = `pair_kv_ok[p]`, bit 4 = `quad_ok[0]`, bit 5 = `quad_ok[1]` (`0..64`)
        //   - for `R::BLOCKS >= 10`: bit 0 = `all_pairs_aligned_bad`, bit 1 = `first3_pairs_bad`,
        //     bit 2 = `tail_pairs_bad` (`0..8`)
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
        aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[aligned_base], ..)?);
        aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[flags], ..)?);

        // Pack ALL metadata (`token_ids`, `audio_offsets`, `positions`, `rope_offsets`,
        // `kv_writes[0..BLOCKS]`, mixed `kv_read_offsets`, and `keep_row_offsets`) into ONE single
        // PDMA host->HBM upload (zero extra PCIe roundtrips, 256B-aligned sections).
        let r_bytes = R::SIZE * 4;
        let kv_writes_total_bytes = R::BLOCKS * kv_block_bytes;
        let mixed_reads_total_bytes = mixed_reads_flat.len() * 4;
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
        for &v in &mixed_is_b {
            packed_meta.extend_from_slice(&v.to_le_bytes());
        }
        for slice in [
            &kv_writes_flat[..],
            &mixed_reads_flat[..],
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
        for idx_opt in kv_read_idx {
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
        let slot_ts_s = Slice::from(slot_ts_vec);
        let chunk_ts_s = Slice::from(chunk_ts_vec);
        let kv_read_s = Slice::from(kv_read_vec);
        let aligned_chunk_ts_s = Slice::from(aligned_chunk_ts_vec);
        let pair_slot_ts_s = Slice::from(pair_slot_ts_vec);
        let quad_slot_ts_s = Slice::from(quad_slot_ts_vec);
        let mixed_slot_a_ts_s = Slice::from(mixed_slot_a_ts_vec);
        let mixed_slot_b_ts_s = Slice::from(mixed_slot_b_ts_vec);
        let mixed_chunk_a_ts_s = Slice::from(mixed_chunk_a_ts_vec);
        let mixed_chunk_b_ts_s = Slice::from(mixed_chunk_b_ts_vec);

        let keep_waves = if keep_count == 0 {
            0
        } else if keep_count <= 8 {
            1
        } else {
            2
        };
        let keep_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&self.scalars[keep_waves], ..)?;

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
            tokens.push(i32::from_le_bytes([
                raw[i * 4],
                raw[i * 4 + 1],
                raw[i * 4 + 2],
                raw[i * 4 + 3],
            ]));
        }
        Ok(tokens)
    }

    /// Single-launch wave-sliced 28-layer decode + fused 151,936 LM head & greedy argmax for
    /// `slots` (each in `0..64`) at `positions` with input `token_ids`.
    ///
    /// Automatically selects `active_waves` (`1, 2, 4, 8` waves of 8 rows) based on
    /// `max(slots) + 1`, returning next greedy token IDs in the same order as `slots`.
    pub async fn decode_step(
        &self,
        device: &mut Device,
        slots: &[usize],
        positions: &[usize],
        token_ids: &[i32],
    ) -> io::Result<Vec<i32>> {
        let other = io::Error::other;
        let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidInput, msg.to_string());
        let count = slots.len();
        if count != positions.len() || count != token_ids.len() || count > AsrBatch::SIZE {
            return Err(invalid(
                "slots, positions, and token_ids must match and have len <= 64",
            ));
        }
        if count == 0 {
            return Ok(Vec::new());
        }

        let mut active_slot = [false; AsrBatch::SIZE];
        let mut tok_vec = vec![0i32; AsrBatch::SIZE];
        let mut pos_vec = vec![0i32; AsrBatch::SIZE];
        let mut rope_vec = vec![0i32; AsrBatch::SIZE];
        let mut max_pos = 0usize;
        let mut max_slot = 0usize;
        for i in 0..count {
            let s = slots[i];
            let p = positions[i];
            if s >= AsrBatch::SIZE || p >= SINK_POS {
                return Err(invalid("slot >= 64 or pos >= 1023"));
            }
            if active_slot[s] {
                return Err(invalid("duplicate slot in decode_step"));
            }
            active_slot[s] = true;
            tok_vec[s] = token_ids[i];
            pos_vec[s] = p as i32;
            rope_vec[s] = (p * ROPE_ROW_BYTES) as i32;
            max_pos = max_pos.max(p);
            max_slot = max_slot.max(s);
        }

        let active_waves = if max_slot < 8 {
            1
        } else if max_slot < 16 {
            2
        } else if max_slot < 32 {
            4
        } else {
            8
        };
        let active_chunks = (max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1);
        let mut wave_chunks_vec = Vec::with_capacity(active_waves);
        for w in 0..active_waves {
            let mut w_has_active = false;
            let mut w_max_pos = 0usize;
            for lane in 0..8 {
                let s = w * 8 + lane;
                if active_slot[s] {
                    w_has_active = true;
                    w_max_pos = w_max_pos.max(pos_vec[s] as usize);
                }
            }
            let wc = if w_has_active {
                (w_max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1)
            } else {
                0
            };
            wave_chunks_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[wc], ..)?);
        }
        let wave_chunks_ts = Slice::from(wave_chunks_vec);

        let mut kv_off = vec![0i32; AsrKvHeads::SIZE * AsrBatch::SIZE];
        for h in 0..AsrKvHeads::SIZE {
            for s in 0..AsrBatch::SIZE {
                let p = if active_slot[s] {
                    pos_vec[s] as usize
                } else {
                    SINK_POS
                };
                kv_off[h * AsrBatch::SIZE + s] =
                    (((h * AsrBatch::SIZE + s) * AsrKvCap::SIZE + p) * HEAD_BYTES) as i32;
            }
        }

        // Pack all 4 small i32 metadata arrays into ONE single 2,816-byte PDMA upload.
        let b_bytes = AsrBatch::SIZE * 4;
        let kv_bytes = AsrKvHeads::SIZE * AsrBatch::SIZE * 4;
        let mut packed = Vec::with_capacity(3 * b_bytes + kv_bytes);
        for slice in [&tok_vec[..], &pos_vec[..], &rope_vec[..], &kv_off[..]] {
            for &v in slice {
                packed.extend_from_slice(&v.to_le_bytes());
            }
        }
        let packed_buf = HostBufferSlice::from(&packed[..])
            .to_hbm(&mut device.pdma)
            .await
            .map_err(other)?;
        let tok_t: HbmTensor<i32, Chip, m![AsrBatch]> = alias(&packed_buf, 0..b_bytes)?;
        let pos_t: HbmTensor<i32, Chip, m![AsrBatch]> = alias(&packed_buf, b_bytes..2 * b_bytes)?;
        let rope_t: HbmTensor<i32, Chip, m![AsrBatch]> =
            alias(&packed_buf, 2 * b_bytes..3 * b_bytes)?;
        let kv_off_t: HbmTensor<i32, Chip, m![AsrKvHeads, AsrBatch]> =
            alias(&packed_buf, 3 * b_bytes..3 * b_bytes + kv_bytes)?;
        let chunks_t: HbmTensor<i32, Chip, m![1]> = alias(&self.scalars[active_chunks], ..)?;
        let kv_lanes = if max_slot < 1 {
            1
        } else if max_slot < 4 {
            4
        } else {
            8
        };
        let kv_lanes_t: HbmTensor<i32, Chip, m![1]> = alias(&self.scalars[kv_lanes], ..)?;

        let next_tokens_t = {
            let mut kv_guard = self
                .kv
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            macro_rules! run_decode {
                ($w:literal) => {{
                    let launch = FastAsrDecodeLaunch::<$w> { model: &self.model };
                    Function::new(&launch, forward)
                        .forward(
                            device,
                            (),
                            &mut *kv_guard,
                            (
                                &tok_t,
                                &pos_t,
                                &rope_t,
                                &kv_off_t,
                                &chunks_t,
                                &kv_lanes_t,
                                &wave_chunks_ts,
                            ),
                        )
                        .await?
                }};
            }
            match active_waves {
                1 => run_decode!(1),
                2 => run_decode!(2),
                4 => run_decode!(4),
                _ => run_decode!(8),
            }
        };

        let mut raw = vec![0u8; AsrBatch::SIZE * 4];
        next_tokens_t
            .into_buffer()
            .to_host(&mut device.pdma)
            .output(&mut raw[..])
            .await
            .map_err(other)?;
        let mut out = Vec::with_capacity(count);
        for &s in slots {
            out.push(i32::from_le_bytes([
                raw[s * 4],
                raw[s * 4 + 1],
                raw[s * 4 + 2],
                raw[s * 4 + 3],
            ]));
        }
        Ok(out)
    }

    /// Standalone `final_norm + DualDenseLmHeadArgmax` launch (for microbenchmarking / unit tests).

    /// Choose the smallest `FastAsrMixedLaunch` total row count (`R = 64 + R_pf`) that fits
    /// `pf_aligned_rows` (sum of 64-aligned prefill block rows, `<= 704`) plus 64 decode rows.
    pub fn pick_mixed_rows(pf_aligned_rows: usize) -> io::Result<usize> {
        if pf_aligned_rows <= 64 {
            Ok(128)
        } else if pf_aligned_rows <= 192 {
            Ok(256)
        } else if pf_aligned_rows <= 320 {
            Ok(384)
        } else if pf_aligned_rows <= 448 {
            Ok(512)
        } else if pf_aligned_rows <= 576 {
            Ok(640)
        } else if pf_aligned_rows <= 704 {
            Ok(768)
        } else {
            Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("mixed prefill aligned rows {pf_aligned_rows} exceeds max 704"),
            ))
        }
    }

    /// Single-launch fused 28-layer mixed prefill (`clips`, strictly 64-row block-aligned with
    /// `start_pos % 64 == 0`) + active decode (`dec_slots`, `dec_positions`, `dec_token_ids`) +
    /// unified 151,936 LM head & greedy argmax.
    ///
    /// Returns `(dec_next_tokens, pf_first_tokens)` in input order.
    #[allow(clippy::too_many_arguments)]
    pub async fn mixed_step_direct_strided_with_rows(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<(&HbmBuffer, &[(usize, usize, usize)], Option<(usize, usize)>)>,
        dec_slots: &[usize],
        dec_positions: &[usize],
        dec_token_ids: &[i32],
        r_launch: usize,
    ) -> io::Result<(Vec<i32>, Vec<i32>)> {
        if dec_slots.is_empty() {
            let pf = self
                .prefill_packed_direct_strided_with_rows(device, clips, direct_audio, r_launch)
                .await?;
            return Ok((Vec::new(), pf));
        }
        if clips.is_empty() {
            let dec = self
                .decode_step(device, dec_slots, dec_positions, dec_token_ids)
                .await?;
            return Ok((dec, Vec::new()));
        }
        let max_dec_slot = dec_slots.iter().copied().max().unwrap_or(0);
        let eff_r = if r_launch == 128 && max_dec_slot >= 16 {
            256
        } else {
            r_launch
        };
        macro_rules! run_mix {
            ($r:ty, $w:literal) => {
                self.mixed_step_impl::<$r, $w>(
                    device,
                    clips,
                    direct_audio,
                    dec_slots,
                    dec_positions,
                    dec_token_ids,
                )
                .await
            };
        }
        match eff_r {
            128 if max_dec_slot < 8 => run_mix!(AsrPrefill128, 1),
            128 => run_mix!(AsrPrefill128, 2),
            256 if max_dec_slot < 8 => run_mix!(AsrPrefill256, 1),
            256 if max_dec_slot < 16 => run_mix!(AsrPrefill256, 2),
            256 => run_mix!(AsrPrefill256, 8),
            384 if max_dec_slot < 16 => run_mix!(AsrPrefill384, 2),
            384 => run_mix!(AsrPrefill384, 8),
            512 if max_dec_slot < 16 => run_mix!(AsrPrefill512, 2),
            512 => run_mix!(AsrPrefill512, 8),
            640 if max_dec_slot < 16 => run_mix!(AsrPrefill640, 2),
            640 => run_mix!(AsrPrefill640, 8),
            768 if max_dec_slot < 16 => run_mix!(AsrPrefill768, 2),
            768 => run_mix!(AsrPrefill768, 8),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("unsupported mixed launch size R={r_launch}"),
            )),
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn mixed_step_impl<R: PrefillShape + Sync + Send, const WAVES: usize>(
        &self,
        device: &mut Device,
        clips: &[PrefillClip<'_>],
        direct_audio: Option<(&HbmBuffer, &[(usize, usize, usize)], Option<(usize, usize)>)>,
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
        if let Some((_, ranges, _)) = direct_audio {
            if ranges.len() != clips.len() {
                return Err(invalid(
                    "direct_audio ranges length must match clips length".into(),
                ));
            }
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

            let clip_audio_base = if let Some((_, ranges, stride_opt)) = direct_audio {
                let (base, clip_off, num_rows) = ranges[ci];
                if num_rows > 0 {
                    let max_k = clip_off + num_rows - 1;
                    let max_row = match stride_opt {
                        Some((lw, sw)) => base + (max_k / lw) * sw + (max_k % lw),
                        None => base + max_k,
                    };
                    if max_row >= AsrAudioBufCap::SIZE {
                        return Err(invalid(format!(
                            "direct audio max_row {max_row} >= cap {}",
                            AsrAudioBufCap::SIZE
                        )));
                    }
                    Some((base, clip_off, num_rows, stride_opt))
                } else {
                    None
                }
            } else if let Some((buf, num_rows)) = clip.audio_embeds {
                if num_rows > 0 {
                    if next_audio_row + num_rows > AsrAudioBufCap::SIZE {
                        return Err(invalid(format!(
                            "audio rows {} exceed staging cap {}",
                            next_audio_row + num_rows,
                            AsrAudioBufCap::SIZE
                        )));
                    }
                    let src = buf.alias(..num_rows * HIDDEN_ROW_BYTES).map_err(other)?;
                    let dst = self
                        .audio_staging
                        .alias(
                            next_audio_row * HIDDEN_ROW_BYTES
                                ..(next_audio_row + num_rows) * HIDDEN_ROW_BYTES,
                        )
                        .map_err(other)?;
                    audio_copies.push((src, dst));
                    let base = next_audio_row;
                    next_audio_row += num_rows;
                    Some((base, 0usize, num_rows, None))
                } else {
                    None
                }
            } else {
                None
            };

            let mut audio_seen = 0usize;
            for (i, &tok) in clip.token_ids.iter().enumerate() {
                let r = cursor + i;
                let pos = clip.start_pos + i;
                token_ids[r] = tok;
                positions[r] = pos as i32;
                rope_offsets[r] = (pos * ROPE_ROW_BYTES) as i32;
                row_slots[r] = clip.slot;
                if tok == clip.audio_placeholder_id {
                    if let Some((base, clip_off, num_rows, stride_opt)) = clip_audio_base {
                        if audio_seen >= num_rows {
                            return Err(invalid(format!(
                                "more audio placeholders than audio rows ({num_rows})"
                            )));
                        }
                        let k = clip_off + audio_seen;
                        let row_idx = match stride_opt {
                            Some((lw, sw)) => base + (k / lw) * sw + (k % lw),
                            None => base + k,
                        };
                        audio_offsets[r] = row_idx as i32;
                        audio_seen += 1;
                    }
                }
            }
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
            slot_ts_vec.push(alias::<i32, Chip, m![1]>(
                &self.scalars[block_slots[b]],
                ..,
            )?);
            aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(
                &self.scalars[block_aligned_chunks[b]],
                ..,
            )?);
        }
        aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[pair_kv_flags], ..)?);
        aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(
            &self.scalars[pair_attn_flags],
            ..,
        )?);
        aligned_chunk_ts_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[quad_flags], ..)?);

        let dec_active_chunks = (dec_max_pos + 1).div_ceil(AsrKvChunk::SIZE).max(1);
        let mut dec_wave_chunks_vec = Vec::with_capacity(WAVES);
        for w in 0..WAVES {
            let mut has = false;
            let mut wmax = 0usize;
            for lane in 0..8 {
                let s = w * 8 + lane;
                if dec_active[s] {
                    has = true;
                    wmax = wmax.max(positions[dec_row_base + s] as usize);
                }
            }
            let wc = if has {
                (wmax + 1).div_ceil(AsrKvChunk::SIZE).max(1)
            } else {
                0
            };
            dec_wave_chunks_vec.push(alias::<i32, Chip, m![1]>(&self.scalars[wc], ..)?);
        }

        let mut dec_kv_off = vec![0i32; AsrKvHeads::SIZE * AsrBatch::SIZE];
        for h in 0..AsrKvHeads::SIZE {
            for s in 0..AsrBatch::SIZE {
                let p = if dec_active[s] {
                    positions[dec_row_base + s] as usize
                } else {
                    SINK_POS
                };
                dec_kv_off[h * AsrBatch::SIZE + s] =
                    (((h * AsrBatch::SIZE + s) * AsrKvCap::SIZE + p) * HEAD_BYTES) as i32;
            }
        }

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

        let pf_slot_s = Slice::from(slot_ts_vec);
        let pf_aligned_s = Slice::from(aligned_chunk_ts_vec);
        let dec_active_chunks_t: HbmTensor<i32, Chip, m![1]> =
            alias(&self.scalars[dec_active_chunks], ..)?;
        let dec_wave_chunks_s = Slice::from(dec_wave_chunks_vec);
        let lm_waves_t: HbmTensor<i32, Chip, m![1]> = alias(&self.scalars[lm_waves], ..)?;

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
        let read_i32 = |idx: usize| -> i32 {
            i32::from_le_bytes([
                raw[idx * 4],
                raw[idx * 4 + 1],
                raw[idx * 4 + 2],
                raw[idx * 4 + 3],
            ])
        };
        let dec_out: Vec<i32> = (0..n_dec).map(read_i32).collect();
        let pf_out: Vec<i32> = (0..n_pf_emit).map(|j| read_i32(n_dec + j)).collect();
        Ok((dec_out, pf_out))
    }
}
