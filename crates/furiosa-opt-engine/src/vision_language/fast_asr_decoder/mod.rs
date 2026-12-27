//! High-level 8-PE engine wrapper for [`FastAsrDecoder`]:
//! - Loads `Qwen3-ASR-1.7B-hf` text decoder weights + tied `DualDenseLmHeadArgmax` once.
//! - Manages persistent `AsrKv` (`64` streams x `1024` positions = `7.0 GiB` HBM).
//! - Tightly packs multi-clip prefills (`R = 64, 128, 256, 384, 512, 640, 768`) with on-device
//!   audio splicing (ZERO host roundtrip), hybrid homogeneous-broadcast / mixed-gather causal
//!   attention, multi-chunk continuation, and fused step-0 argmax.
//! - Runs wave-sliced (`B <= 8 / 16 / 32 / 64`) single-launch 28-layer decode + fused LM head &
//!   argmax returning ONLY `[B]` `i32` token IDs.

use std::io;
use std::sync::Mutex;

use furiosa_opt_models::models::decoder::attention::Head;
use furiosa_opt_models::models::vision_language::qwen3_asr::fast_decoder::{
    AsrAudioBufCap, AsrBatch, AsrHidden, AsrKv, AsrKvCap, AsrKvChunk, AsrKvHeads, AsrPrefill64,
    AsrPrefill128, AsrPrefill256, AsrPrefill384, AsrPrefill512, AsrPrefill640, AsrPrefill768,
    FastAsrDecodeLaunch, FastAsrDecoder,
};
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

use crate::AsyncModule;
use crate::function::{Function, forward};
use slots::{build_decode_kv_offsets, build_wave_chunk_scalars, read_i32_le, scalar_tensor};

mod launch;
mod slots;
mod weights;

/// Default Qwen3-ASR `<|audio_pad|>` placeholder token ID.
pub const AUDIO_PAD_TOKEN_ID: i32 = 151_676;

/// Maximum rows in the on-device audio embedding buffer (`AsrAudioBufCap`).
pub const ASR_AUDIO_BUF_CAP: usize = AsrAudioBufCap::SIZE;

/// Maximum rows in a single `FastAsrPrefillLaunch` call (`AsrPrefill768`).
pub const ASR_MAX_PREFILL_ROWS: usize = AsrPrefill768::SIZE;

pub(super) const SINK_POS: usize = AsrKvCap::SIZE - 1;
pub(super) const HEAD_BYTES: usize = Head::SIZE * size_of::<bf16>(); // 256 B
pub(super) const CHUNK_BYTES: usize = AsrKvChunk::SIZE * HEAD_BYTES; // 16,384 B
pub(super) const ROPE_ROW_BYTES: usize = 64 * size_of::<bf16>(); // 128 B
pub(super) const HIDDEN_ROW_BYTES: usize = AsrHidden::SIZE * size_of::<bf16>(); // 4,096 B

pub(super) type DirectAudio<'a> = (
    &'a HbmBuffer,
    &'a [(usize, usize, usize)],
    Option<(usize, usize)>,
);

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
    pub(super) kv: Mutex<AsrKv>,
    /// Reusable `[AsrAudioBufCap=512, 2048]` BF16 staging buffer; row 0 is permanently zeroed.
    pub(super) audio_staging: HbmBuffer,
    /// Pre-uploaded scalar constants `0..=64` (slots, chunk counts, wave counts) to avoid per-step
    /// scalar PDMA roundtrips.
    pub(super) scalars: Vec<HbmBuffer>,
    /// Pre-uploaded `[8, 64]` zero offset buffer reused for unused mixed-read slots.
    pub(super) zero_read_offsets: HbmBuffer,
    /// Pre-uploaded zero `[64, 128]` chunk for fast KV zeroing.
    pub(super) zero_kv_chunk:
        HbmTensor<bf16, furiosa_opt_models::tensor::parallel::Chip, m![AsrKvChunk, Head]>,
}

impl FastAsrDecoderEngine {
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

    /// Choose the smallest compiled prefill width `R in {64, 128, 256, 384, 512, 640, 768}`
    /// fitting `rows_needed`.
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
        direct_audio: Option<DirectAudio<'_>>,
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
        let wave_chunks_ts = Slice::from(build_wave_chunk_scalars(
            &self.scalars,
            &active_slot,
            &pos_vec,
            0,
            active_waves,
        )?);
        let kv_off = build_decode_kv_offsets(&active_slot, &pos_vec, 0);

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
        let chunks_t = scalar_tensor(&self.scalars, active_chunks)?;
        let kv_lanes = if max_slot < 1 {
            1
        } else if max_slot < 4 {
            4
        } else {
            8
        };
        let kv_lanes_t = scalar_tensor(&self.scalars, kv_lanes)?;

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
            out.push(read_i32_le(&raw, s)?);
        }
        Ok(out)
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
        direct_audio: Option<DirectAudio<'_>>,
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
}
