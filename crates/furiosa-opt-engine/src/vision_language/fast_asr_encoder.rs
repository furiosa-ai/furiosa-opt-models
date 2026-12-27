//! Engine wrapper for the single-launch 8-PE fused `Qwen/Qwen3-ASR-1.7B-hf` Audio Encoder.

use std::io;
use std::marker::PhantomData;

use crate::{Function, forward};
use furiosa_opt_models::load::{Checkpoint, Context, Load, LoadError};
use furiosa_opt_models::models::vision_language::qwen3_asr::fast_encoder::{
    CHUNK_FRAMES, FastAsrEncoderWeights, FastAsrFrontendLaunch, FastAsrTowerLaunch, Front8,
    Front16, Front32, Front64, FrontendSpan, Hidden32, Mel, Mel102, Text, WINDOW_CHUNKS,
    WINDOW_FRAMES, WINDOW_ROWS, WinKeys, WindowSpan, audio_rows,
};
use furiosa_opt_models::ops::index::copy;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

type MelGroupTensor<S> =
    HbmTensor<bf16, Chip, m![{ Symbol<<S as FrontendSpan>::Chunks> }, Mel / 16, Mel102, Mel % 16]>;
type MaskGroupTensor<S> = HbmTensor<
    bf16,
    Chip,
    m![{ Symbol<<<S as FrontendSpan>::Window as WindowSpan>::Wins> }, WinKeys],
>;
type TowerOutTensor<S> =
    HbmTensor<bf16, Chip, m![{ Symbol<<<S as FrontendSpan>::Window as WindowSpan>::Rows> }, Text]>;
type WindowPlan<'a> = (Vec<WindowSlice<'a>>, Vec<usize>, Vec<usize>, usize);

const MASKED_ATTN: f32 = -30000.0;

/// One clip's mel spectrogram frames on host: `[feat_len, 128]` row-major BF16.
pub struct AudioClipInput<'a> {
    pub mel_frames_bf16: &'a [bf16],
    pub feat_len: usize,
}

/// Live audio embedding rows produced by one full 800-frame encoder window (`8 chunks * 13`).
pub const WINDOW_LIVE_ROWS: usize = 104;
/// Stride in rows between consecutive windows in raw encoder output (`WinKeys = 128`).
pub const WINDOW_STRIDE_ROWS: usize = WINDOW_ROWS;

/// On-device encoded audio embeddings (`[total_rows, 2048]` BF16) with per-clip offsets/counts.
pub struct EncodedAudioBatch {
    pub embeddings: HbmBuffer,
    pub clip_offsets: Vec<usize>,
    pub clip_rows: Vec<usize>,
    pub total_rows: usize,
    /// When `true` (zero-copy direct `<= 8`-window output), each clip starts at window-aligned
    /// `clip_offsets[i]` and every `WINDOW_LIVE_ROWS (104)` rows steps by `WINDOW_STRIDE_ROWS (128)`
    /// across the 24 per-window padding rows. When `false`, each clip's `clip_rows[i]` rows are
    /// packed contiguously at `clip_offsets[i]..clip_offsets[i] + clip_rows[i]`.
    pub window_strided: bool,
}

struct WindowSlice<'a> {
    frames: &'a [bf16],
    frame_len: usize,
    live_rows: usize,
    dst_row_offset: usize,
}

/// 8-PE fused Qwen3-ASR 1.7B audio encoder keeping output embeddings resident in device HBM.
pub struct FastAsrEncoder {
    weights: FastAsrEncoderWeights,
}

impl FastAsrEncoder {
    pub fn load(checkpoint: &Checkpoint, device: &mut Device) -> Result<Self, LoadError> {
        let weights = Context::new(device).field("", "model", |cx| {
            FastAsrEncoderWeights::load(cx, checkpoint)
        })?;
        Ok(Self { weights })
    }

    pub fn weights(&self) -> &FastAsrEncoderWeights {
        &self.weights
    }

    /// Encode a batch of clips into one contiguous on-device HBM buffer `[total_rows, 2048]` BF16
    /// without copying audio embeddings back to host.
    pub async fn encode_batch(
        &self,
        device: &mut Device,
        clips: &[AudioClipInput<'_>],
    ) -> io::Result<EncodedAudioBatch> {
        let (windows, clip_offsets, clip_rows, total_rows) = plan_windows(clips)?;
        let row_bytes = Text::SIZE * size_of::<bf16>();
        let embeddings =
            HbmBuffer::alloc(device, total_rows.max(1) * row_bytes).map_err(io::Error::other)?;
        if windows.is_empty() {
            return Ok(EncodedAudioBatch {
                embeddings,
                clip_offsets,
                clip_rows,
                total_rows,
                window_strided: false,
            });
        }

        let mut cursor = 0;
        while cursor < windows.len() {
            let take = (windows.len() - cursor).min(8);
            let group = &windows[cursor..cursor + take];
            let out_buf = self.run_window_group(device, group).await?;
            copy_live_windows(device, &out_buf, &embeddings, group)?;
            cursor += take;
        }

        Ok(EncodedAudioBatch {
            embeddings,
            clip_offsets,
            clip_rows,
            total_rows,
            window_strided: false,
        })
    }

    /// Zero-copy variant of [`Self::encode_batch`] for direct handoff to
    /// [`crate::vision_language::fast_asr_decoder::FastAsrDecoderEngine`]:
    /// when the batch fits in one encoder launch (`<= 8` windows), writes the tower output
    /// directly into a `>= min_buf_rows` HBM buffer with ZERO `copy_live_windows` / `ops_copy`
    /// launches! Each clip's `clip_rows[i]` embeddings remain 100% contiguous at
    /// `clip_offsets[i]..clip_offsets[i] + clip_rows[i]` (with inter-clip window padding left in
    /// place and skipped via `audio_offsets`).
    pub async fn encode_batch_direct(
        &self,
        device: &mut Device,
        clips: &[AudioClipInput<'_>],
        min_buf_rows: usize,
    ) -> io::Result<EncodedAudioBatch> {
        let (windows, compact_offsets, clip_rows, compact_total_rows) = plan_windows(clips)?;
        let row_bytes = Text::SIZE * size_of::<bf16>();
        if windows.is_empty() {
            let embeddings = HbmBuffer::alloc(device, min_buf_rows.max(1) * row_bytes)
                .map_err(io::Error::other)?;
            return Ok(EncodedAudioBatch {
                embeddings,
                clip_offsets: compact_offsets,
                clip_rows,
                total_rows: 0,
                window_strided: false,
            });
        }
        if windows.len() <= 8 {
            // Compute per-clip starting window index so each clip reads directly from `out_buf`
            // (with window stride 128 across each 104-row live window, skipping the 24 padding rows
            // via per-row `audio_offsets` in `FastAsrDecoderEngine`).
            let mut clip_offsets = Vec::with_capacity(clips.len());
            let mut w_cursor = 0usize;
            for clip in clips {
                clip_offsets.push(w_cursor * WINDOW_ROWS);
                let n_wins = clip.feat_len.div_ceil(WINDOW_FRAMES);
                w_cursor += n_wins;
            }
            debug_assert_eq!(w_cursor, windows.len());
            let (embeddings, total_rows) = match windows.len() {
                1 => {
                    self.run_span_into::<Front8>(device, &windows, min_buf_rows)
                        .await?
                }
                2 => {
                    self.run_span_into::<Front16>(device, &windows, min_buf_rows)
                        .await?
                }
                3..=4 => {
                    self.run_span_into::<Front32>(device, &windows, min_buf_rows)
                        .await?
                }
                5..=8 => {
                    self.run_span_into::<Front64>(device, &windows, min_buf_rows)
                        .await?
                }
                n => {
                    return Err(io::Error::new(
                        io::ErrorKind::Unsupported,
                        format!("unexpected window count {n}"),
                    ));
                }
            };
            return Ok(EncodedAudioBatch {
                embeddings,
                clip_offsets,
                clip_rows,
                total_rows,
                window_strided: true,
            });
        }

        // > 8 windows: compact into one contiguous buffer (padded to at least `min_buf_rows`).
        let embeddings = HbmBuffer::alloc(device, compact_total_rows.max(min_buf_rows) * row_bytes)
            .map_err(io::Error::other)?;
        let mut cursor = 0;
        while cursor < windows.len() {
            let take = (windows.len() - cursor).min(8);
            let group = &windows[cursor..cursor + take];
            let out_buf = self.run_window_group(device, group).await?;
            copy_live_windows(device, &out_buf, &embeddings, group)?;
            cursor += take;
        }
        Ok(EncodedAudioBatch {
            embeddings,
            clip_offsets: compact_offsets,
            clip_rows,
            total_rows: compact_total_rows,
            window_strided: false,
        })
    }

    async fn run_window_group(
        &self,
        device: &mut Device,
        group: &[WindowSlice<'_>],
    ) -> io::Result<HbmBuffer> {
        match group.len() {
            1 => self.run_span::<Front8>(device, group).await,
            2 => self.run_span::<Front16>(device, group).await,
            3..=4 => self.run_span::<Front32>(device, group).await,
            5..=8 => self.run_span::<Front64>(device, group).await,
            n => Err(io::Error::new(
                io::ErrorKind::Unsupported,
                format!("unexpected window group size {n}"),
            )),
        }
    }

    async fn run_span_into<S: FrontendSpan>(
        &self,
        device: &mut Device,
        group: &[WindowSlice<'_>],
        min_buf_rows: usize,
    ) -> io::Result<(HbmBuffer, usize)> {
        let (mel_hbm, mask_hbm) = upload_group::<S>(device, group).await?;
        let front = FastAsrFrontendLaunch::<S> {
            weights: &self.weights.frontend,
            _span: PhantomData,
        };
        let embedded: Hidden32<S::Window> = Function::new(&front, forward)
            .forward_tracked(device, (), &mut (), &mel_hbm)?
            .0;
        let tower = FastAsrTowerLaunch::<S::Window> {
            weights: &self.weights,
            _span: PhantomData,
        };
        let span_rows = <S::Window as WindowSpan>::WINDOWS * WINDOW_ROWS;
        let alloc_rows = span_rows.max(min_buf_rows);
        let row_bytes = Text::SIZE * size_of::<bf16>();
        let out_buf = HbmBuffer::alloc(device, alloc_rows * row_bytes).map_err(io::Error::other)?;
        let mut out_t: TowerOutTensor<S> = alias(&out_buf, ..span_rows * row_bytes)?;
        let _done = Function::new(&tower, forward).forward_into_tracked(
            device,
            (),
            &mut (),
            (&embedded, &mask_hbm),
            &mut out_t,
        )?;
        Ok((out_buf, span_rows))
    }

    async fn run_span<S: FrontendSpan>(
        &self,
        device: &mut Device,
        group: &[WindowSlice<'_>],
    ) -> io::Result<HbmBuffer> {
        let (mel_hbm, mask_hbm) = upload_group::<S>(device, group).await?;
        let front = FastAsrFrontendLaunch::<S> {
            weights: &self.weights.frontend,
            _span: PhantomData,
        };
        let embedded: Hidden32<S::Window> = Function::new(&front, forward)
            .forward_tracked(device, (), &mut (), &mel_hbm)?
            .0;
        let tower = FastAsrTowerLaunch::<S::Window> {
            weights: &self.weights,
            _span: PhantomData,
        };
        let (out, _done) = Function::new(&tower, forward).forward_tracked(
            device,
            (),
            &mut (),
            (&embedded, &mask_hbm),
        )?;
        Ok(out.into_buffer())
    }

    /// Download an `EncodedAudioBatch`'s `[total_rows, 2048]` BF16 embeddings to host for testing.
    pub async fn download_embeddings(
        device: &mut Device,
        batch: &EncodedAudioBatch,
    ) -> io::Result<Vec<bf16>> {
        let total_elems = batch.total_rows * Text::SIZE;
        let mut bytes = vec![0u8; total_elems * size_of::<bf16>()];
        if total_elems > 0 {
            let src = batch
                .embeddings
                .alias(..bytes.len())
                .map_err(io::Error::other)?;
            src.to_host(&mut device.pdma)
                .output(&mut bytes[..])
                .await
                .map_err(io::Error::other)?;
        }
        let mut out = Vec::with_capacity(total_elems);
        for chunk in bytes.chunks_exact(2) {
            out.push(bf16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
        Ok(out)
    }
}

fn plan_windows<'a>(clips: &'a [AudioClipInput<'a>]) -> io::Result<WindowPlan<'a>> {
    let mut windows = Vec::new();
    let mut clip_offsets = Vec::with_capacity(clips.len());
    let mut clip_rows = Vec::with_capacity(clips.len());
    let mut total_rows = 0usize;

    for clip in clips {
        if clip.mel_frames_bf16.len() < clip.feat_len * Mel::SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "clip mel buffer has {} elements, need at least {} for feat_len={}",
                    clip.mel_frames_bf16.len(),
                    clip.feat_len * Mel::SIZE,
                    clip.feat_len
                ),
            ));
        }
        let rows = audio_rows(clip.feat_len);
        clip_offsets.push(total_rows);
        clip_rows.push(rows);
        let mut written = 0usize;
        for start in (0..clip.feat_len).step_by(WINDOW_FRAMES) {
            let end = clip.feat_len.min(start + WINDOW_FRAMES);
            let frame_len = end - start;
            let live_rows = audio_rows(frame_len);
            windows.push(WindowSlice {
                frames: &clip.mel_frames_bf16[start * Mel::SIZE..end * Mel::SIZE],
                frame_len,
                live_rows,
                dst_row_offset: total_rows + written,
            });
            written += live_rows;
        }
        debug_assert_eq!(written, rows);
        total_rows += rows;
    }

    Ok((windows, clip_offsets, clip_rows, total_rows))
}

async fn upload_group<S: FrontendSpan>(
    device: &mut Device,
    group: &[WindowSlice<'_>],
) -> io::Result<(MelGroupTensor<S>, MaskGroupTensor<S>)> {
    let chunks = <S::Chunks as AxisName>::SIZE;
    let wins = <S::Window as WindowSpan>::WINDOWS;

    const MEL_BANDS: usize = 8; // Mel / 16 = 128 / 16
    const BAND_ELEMS: usize = 16; // Mel % 16
    let band_stride = Mel102::SIZE * BAND_ELEMS;
    let chunk_stride = MEL_BANDS * band_stride;
    let mut mel_bf16 = vec![bf16::from_bits(0); chunks * chunk_stride];

    for (w, win) in group.iter().enumerate() {
        let base_chunk = w * WINDOW_CHUNKS;
        for (ci, frame_start) in (0..win.frame_len).step_by(CHUNK_FRAMES).enumerate() {
            let chunk_idx = base_chunk + ci;
            if chunk_idx >= chunks {
                break;
            }
            let clen = CHUNK_FRAMES.min(win.frame_len - frame_start);
            // Frame 0 is zero padding; frames `1..1+clen` hold live mel frames; remaining frames stay 0.
            let chunk_base = chunk_idx * chunk_stride;
            let src_slice = &win.frames[frame_start * Mel::SIZE..(frame_start + clen) * Mel::SIZE];
            for t in 0..clen {
                let row = &src_slice[t * Mel::SIZE..(t + 1) * Mel::SIZE];
                let dst_t_off = (t + 1) * BAND_ELEMS;
                for mg in 0..MEL_BANDS {
                    let dst_off = chunk_base + mg * band_stride + dst_t_off;
                    mel_bf16[dst_off..dst_off + BAND_ELEMS]
                        .copy_from_slice(&row[mg * BAND_ELEMS..(mg + 1) * BAND_ELEMS]);
                }
            }
        }
    }

    let mut mask_bf16 = vec![bf16::from_f32(MASKED_ATTN); wins * WinKeys::SIZE];
    for (w, win) in group.iter().enumerate() {
        let live = win.live_rows.min(WinKeys::SIZE);
        mask_bf16[w * WinKeys::SIZE..w * WinKeys::SIZE + live].fill(bf16::from_f32(0.0));
    }

    // SAFETY: `bf16` is a 2-byte POD value on little-endian hosts; HBM uses host-endian BF16.
    const _: () = assert!(cfg!(target_endian = "little") && size_of::<bf16>() == 2);
    let mel_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            mel_bf16.as_ptr().cast::<u8>(),
            mel_bf16.len() * size_of::<bf16>(),
        )
    };
    let mask_bytes: &[u8] = unsafe {
        std::slice::from_raw_parts(
            mask_bf16.as_ptr().cast::<u8>(),
            mask_bf16.len() * size_of::<bf16>(),
        )
    };

    let mel_buf = HostBufferSlice::from(mel_bytes)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;
    let mask_buf = HostBufferSlice::from(mask_bytes)
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?;

    Ok((alias(&mel_buf, ..)?, alias(&mask_buf, ..)?))
}

fn copy_live_windows(
    device: &mut Device,
    out_buf: &HbmBuffer,
    embeddings: &HbmBuffer,
    group: &[WindowSlice<'_>],
) -> io::Result<()> {
    let row_bytes = Text::SIZE * size_of::<bf16>();
    let mut pairs: Vec<(HbmBuffer, HbmBuffer)> = Vec::with_capacity(group.len());
    for (w, win) in group.iter().enumerate() {
        if win.live_rows == 0 {
            continue;
        }
        let src_start = w * WINDOW_ROWS * row_bytes;
        let src_end = src_start + win.live_rows * row_bytes;
        let dst_start = win.dst_row_offset * row_bytes;
        let dst_end = dst_start + win.live_rows * row_bytes;
        let src = out_buf
            .alias(src_start..src_end)
            .map_err(io::Error::other)?;
        let dst = embeddings
            .alias(dst_start..dst_end)
            .map_err(io::Error::other)?;
        pairs.push((src, dst));
    }
    if !pairs.is_empty() {
        copy(device, pairs.iter_mut().map(|(src, dst)| (&*src, dst)))?;
    }
    Ok(())
}
