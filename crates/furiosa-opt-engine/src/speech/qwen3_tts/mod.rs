//! Qwen3-TTS's speech decoder on the device: a launch's codec frames through the codebooks,
//! `pre_conv` and the transformer into latent rows, then through the upsamplers, the convolution
//! and the blocks into contiguous 24 kHz samples.
//!
//! - On 8-PE, runs PR #99's baseline path (`WaveformBackend::Base` / `FrontBackend::Base`).
//! - On 4-PE, runs the fused half-chip path (`UpsamplePe4`, `WaveformSpan*Pe4`,
//!   `PreTransformer*Pe4`, `QuantizeLaunch*Pe4`) with packed batching.

use crate::{AsyncModule, Function, forward, forward_pe4};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice;
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::front::{
    Attention, Code, ENTRIES, FrontBackend, FrontBase, FrontPe4, GROUPS, Keyed, LayerBase, Narrow,
    Picked, Picks, Picks32, Picks64, PreTransformer32Pe4, PreTransformer64PackedPe4,
    PreTransformerPackedPe4, QuantizeLaunch32Pe4, QuantizeLaunch64Pe4, QuantizeLaunchPe4, SLIDING,
};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{
    BASE_LEAD, BASE_LEADS, BLOCK, BaseBlocks, BaseRows1, BaseRows2, BaseRows3, BaseRows4, Biased,
    BlockBase, CausalConv, CausalLaunch, Code2Wav, Codec, ConvNeXtBase, Convolution, DILATIONS,
    FRAMES, FRAMES32, FRAMES64, Fifth16, FifthBase, First, Fourth4, FourthBase, Frames, Frames16,
    Frames32, Frames64, Frames80, Front, HALO, HALO_UP, LEAD, Latent, Latents, Latents6, Latents8,
    Latents16, Latents24, Latents32, Latents48, Latents64, Latents80, Latents96, OutputHead,
    Phased, Rows4, Rows4_8, Rows4_16, Rows4_64, Rows4_96, SPAN, SPAN6, SPAN8, SPAN16, SPAN24,
    SPAN48, SPAN64, SPAN80, SPAN96, Samples, Second, Snake, SnakeBeta, TAPS, Tap3, Tap7, Third,
    Third2, Tile16, Tile32, Tile40, Tile64, Tile80, Tile128, Tile160, Tile256, Twice, Twice16,
    Twice32, Twice64, Twice80, UP_SPAN, UP_SPAN16, UP_SPAN32, UP_SPAN80, UnitBase, Upsample,
    UpsamplePe4, Waveform, WaveformBackend, WaveformBase, WaveformPe4, WaveformSpan6Pe4,
    WaveformSpan8Pe4, WaveformSpan16Pe4, WaveformSpan24Pe4, WaveformSpan32Pe4, WaveformSpan48Pe4,
    WaveformSpan64Pe4, WaveformSpan80Pe4, WaveformSpan96Pe4, WindowBase, row_dilation,
};
use furiosa_opt_models::ops::index::copy;
use furiosa_opt_models::ops::index::gather::Gather;
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::pointwise::activation::{Exp, Gelu, Silu};
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::pointwise::multiply::{Divide, Multiply};
use furiosa_opt_models::tensor::axis;
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::io;
use std::marker::PhantomData;

pub use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::front::Quantized;
pub use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{
    First as FirstCh, Fourth as FourthCh, Latents32 as LatentsSpan, Rows1 as Rows1Span,
    Rows2 as Rows2Span, Rows3 as Rows3Span, Rows4 as Rows4Span, SAMPLES, Second as SecondCh,
    Third as ThirdCh,
};

/// Rows of `W` channels, one a sample.
pub type Signal<R, W> = HbmTensor<bf16, Chip, m![R, W]>;

/// Base 128-frame waveform output (`[BaseBlocks, Samples]`).
pub type BaseWave = Signal<BaseBlocks, Samples>;

type Pairs = axis::Rows<{ BaseRows2::SIZE / 2 }>;
type Quads = axis::Rows<{ BaseRows3::SIZE / 4 }>;
type Sixteens = axis::Rows<{ BaseRows4::SIZE / 16 }>;

/// Frames before a launch's new frames decoded again for sliding-window context.
pub const CONTEXT: usize = SLIDING;

/// The samples a second of the decoder's output holds.
pub const RATE: usize = 24000;

mod base;
mod packed;
mod pe4;

pub(super) use base::{
    add, combine, convolve_windows, linear, masked, norm_blocks, project, window,
};
use base::{
    causal_base, convnext_base, decode_base, frame, layer_base, pack_offsets, upload_offsets,
};
pub use base::{offsets, recast};
use packed::speak_packed_pe4;
use pe4::{
    causal_dense_pe4, decode_latents_range_pe4, decode_range_buf_in_pe4, pre_conv_slice_pe4,
    run_pe4, run_pe4_into, run_upsample_conv_pe4, synthesize_range_small_pe4,
};

pub async fn upsample<R, Doubled>(
    device: &mut Device,
    upsample: &Upsample,
    framed: &HbmBuffer,
    x: &Signal<R, Latent>,
) -> io::Result<Signal<Doubled, Latent>>
where
    R: AxisName + Send + Sync,
    Doubled: AxisName + Send + Sync,
{
    const { assert!(Doubled::SIZE == 2 * R::SIZE) };
    let base = upsample
        .base
        .as_ref()
        .ok_or_else(|| io::Error::other("baseline upsample weights not loaded"))?;
    let phased = project(device, &base.transpose, x).await?;
    convnext_base(device, &base.block, framed, recast(phased)?).await
}

pub async fn convolve(
    device: &mut Device,
    waveform: &Waveform,
    x: Signal<Latents, Latent>,
) -> io::Result<Signal<Latents, First>> {
    match &waveform.backend {
        WaveformBackend::Base(base) => {
            frame(device, &waveform.framed.latents, BASE_LEAD, x)?;
            causal_base::<Latents, _, _, TAPS>(
                device,
                &waveform.framed.latents,
                &base.conv,
                (BASE_LEAD, 1),
            )
            .await
        }
        WaveformBackend::Pe4(pe4) => {
            frame(device, &pe4.conv0, LEAD, x)?;
            let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
            causal_dense_pe4::<Latents, Latent, First, Tap7, Tile32, TAPS>(
                device, &pe4.conv0, &pe4.conv, starts,
            )
            .await
        }
    }
}

pub async fn decode_range(
    device: &mut Device,
    waveform: &Waveform,
    x: &Signal<Frames, Latent>,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    if from_frame >= to_frame {
        return Ok(Vec::new());
    }
    match &waveform.backend {
        WaveformBackend::Base(base) => {
            let wave = decode_base(device, waveform, base, x)
                .await?
                .to_host::<m![BaseBlocks, Samples]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            Ok(wave[from_frame * SAMPLES..to_frame * SAMPLES]
                .iter()
                .map(|s| s.to_f32())
                .collect())
        }
        WaveformBackend::Pe4(pe4) => {
            let lat = run_upsample_conv_pe4::<
                Frames,
                Twice,
                Latents,
                Tile64,
                Tile32,
                Tile128,
                Tile64,
                Tile32,
                Tile256,
                64,
                128,
                128,
                256,
                64,
                128,
            >(device, waveform, pe4, x)
            .await?;
            decode_latents_range_pe4(
                device,
                pe4,
                &lat.into_buffer(),
                FRAMES,
                from_frame,
                to_frame,
            )
            .await
        }
    }
}

pub async fn quantize(
    device: &mut Device,
    front: &Front,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
) -> io::Result<Signal<Frames, Quantized>> {
    match &front.backend {
        FrontBackend::Base(base) => {
            let picked: HbmTensor<bf16, Chip, m![Picks, Code]> = Function::new(&Gather, forward)
                .forward(device, (), &mut (), (&front.codebooks, offsets))
                .await?;
            let picked: Signal<Frames, Picked> = recast(picked)?;
            linear(device, &base.quantize, &picked).await
        }
        FrontBackend::Pe4(pe4) => {
            let launch = QuantizeLaunchPe4 {
                codebooks: &front.codebooks,
                quantize: &pe4.quantize,
            };
            Function::new(launch, forward_pe4)
                .forward(device, (), &mut (), offsets)
                .await
        }
    }
}

pub async fn convolve_codes(
    device: &mut Device,
    front: &Front,
    x: Signal<Frames, Quantized>,
) -> io::Result<Signal<Frames, Latent>> {
    match &front.backend {
        FrontBackend::Base(base) => {
            frame(device, &front.framed, BASE_LEAD, x)?;
            causal_base::<Frames, _, _, 3>(device, &front.framed, &base.pre_conv, (BASE_LEAD, 1))
                .await
        }
        FrontBackend::Pe4(pe4) => {
            frame(device, &front.framed, LEAD, x)?;
            causal_dense_pe4::<Frames, Quantized, Latent, Tap3, Tile64, 3>(
                device,
                &front.framed,
                &pe4.pre_conv,
                [LEAD - 2, LEAD - 1, LEAD],
            )
            .await
        }
    }
}

pub async fn transform(
    device: &mut Device,
    front: &Front,
    x: &Signal<Frames, Latent>,
) -> io::Result<Signal<Frames, Latent>> {
    match &front.backend {
        FrontBackend::Base(base) => {
            let mut h: Signal<Frames, Narrow> = project(device, &base.input_proj, x).await?;
            for layer in &base.layers {
                h = layer_base(device, base, layer, h).await?;
            }
            let normed = Function::new(&base.norm, forward)
                .forward(device, (), &mut (), &h)
                .await?;
            project(device, &base.output_proj, &normed).await
        }
        FrontBackend::Pe4(pe4) => {
            Function::new(
                PreTransformerPackedPe4::single(&pe4.transformer),
                forward_pe4,
            )
            .forward(device, (), &mut (), x)
            .await
        }
    }
}

pub async fn synthesize_range(
    device: &mut Device,
    codec: &Codec,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    if from_frame >= to_frame {
        return Ok(Vec::new());
    }
    match (&codec.front.backend, &codec.waveform.backend) {
        (FrontBackend::Base(_), WaveformBackend::Base(_)) => {
            let q = quantize(device, &codec.front, offsets).await?;
            let l = convolve_codes(device, &codec.front, q).await?;
            let l = transform(device, &codec.front, &l).await?;
            decode_range(device, &codec.waveform, &l, from_frame, to_frame).await
        }
        (FrontBackend::Pe4(f_pe4), WaveformBackend::Pe4(w_pe4)) => {
            let mut dst: Signal<Frames, Quantized> = window(&codec.front.framed, LEAD)?;
            let q_launch = QuantizeLaunchPe4 {
                codebooks: &codec.front.codebooks,
                quantize: &f_pe4.quantize,
            };
            run_pe4_into(device, q_launch, offsets, &mut dst)?;
            let latent = causal_dense_pe4::<Frames, Quantized, Latent, Tap3, Tile64, 3>(
                device,
                &codec.front.framed,
                &f_pe4.pre_conv,
                [LEAD - 2, LEAD - 1, LEAD],
            )
            .await?;
            let latent = Function::new(
                PreTransformerPackedPe4::single(&f_pe4.transformer),
                forward_pe4,
            )
            .forward(device, (), &mut (), &latent)
            .await?;
            decode_range_buf_in_pe4(
                device,
                &codec.waveform,
                w_pe4,
                &latent.into_buffer(),
                FRAMES,
                from_frame,
                to_frame,
            )
            .await
        }
        _ => Err(io::Error::other(
            "mismatched front/waveform topology backends",
        )),
    }
}

pub async fn speak(
    device: &mut Device,
    codec: &Codec,
    codes: &[[i32; GROUPS]],
) -> io::Result<Vec<f32>> {
    speak_with_context(device, codec, codes, 0).await
}

pub async fn speak_with_context(
    device: &mut Device,
    codec: &Codec,
    codes: &[[i32; GROUPS]],
    skip: usize,
) -> io::Result<Vec<f32>> {
    let skip = skip.min(codes.len());
    let mut samples = Vec::with_capacity((codes.len() - skip) * SAMPLES);
    if let (FrontBackend::Pe4(f_pe4), WaveformBackend::Pe4(w_pe4)) =
        (&codec.front.backend, &codec.waveform.backend)
    {
        macro_rules! speak_small {
            ($n:expr, $picks:ty, $frames:ty, $tile:ty, $ql:ident, $pt:ident) => {{
                let offs = pack_offsets($n, &[(0, codes)])?;
                return synthesize_range_small_pe4::<$picks, $frames>(
                    device,
                    codec,
                    w_pe4,
                    &offs,
                    skip,
                    codes.len(),
                    |dev, offsets_t| {
                        let mut dst: Signal<$frames, Quantized> =
                            window(&codec.front.framed, LEAD)?;
                        run_pe4_into(
                            dev,
                            $ql {
                                codebooks: &codec.front.codebooks,
                                quantize: &f_pe4.quantize,
                            },
                            offsets_t,
                            &mut dst,
                        )?;
                        let mut lat =
                            Signal::<$frames, Latent>::alloc(dev).map_err(io::Error::other)?;
                        pre_conv_slice_pe4::<$frames, $tile>(
                            dev,
                            &codec.front.framed,
                            &f_pe4.pre_conv,
                            LEAD,
                            &mut lat,
                        )?;
                        Ok(run_pe4(dev, $pt::single(&f_pe4.transformer), &lat)?.into_buffer())
                    },
                )
                .await;
            }};
        }
        if codes.len() <= FRAMES32 {
            speak_small!(
                FRAMES32,
                Picks32,
                Frames32,
                Tile32,
                QuantizeLaunch32Pe4,
                PreTransformer32Pe4
            );
        }
        if codes.len() <= FRAMES64 {
            speak_small!(
                FRAMES64,
                Picks64,
                Frames64,
                Tile64,
                QuantizeLaunch64Pe4,
                PreTransformer64PackedPe4
            );
        }
    }
    let mut start = skip;
    while start < codes.len() {
        let context = start.min(CONTEXT);
        let end = codes.len().min(start + FRAMES - context);
        let offs = offsets(&codes[start - context..end])?;
        let offsets_t: HbmTensor<i32, Chip, m![Picks]> = upload_offsets(device, &offs).await?;
        samples.extend(
            synthesize_range(device, codec, &offsets_t, context, context + end - start).await?,
        );
        start = end;
    }
    Ok(samples)
}

// ---------------------------------------------------------------------------
// 4-PE packed batch decoding (2x32, 4x32, 2x64)
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// speech::Model for Code2Wav
// ---------------------------------------------------------------------------

impl super::Model for Code2Wav {
    const GROUPS: usize = GROUPS;
    const ENTRIES: usize = ENTRIES;
    const SAMPLES: usize = SAMPLES;
    const RATE: usize = RATE;

    fn decode<'a>(
        &'a self,
        device: &'a mut Device,
        codes: &'a [i32],
    ) -> std::pin::Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        self.decode_context(device, codes, 0)
    }

    fn decode_context<'a>(
        &'a self,
        device: &'a mut Device,
        codes: &'a [i32],
        context: usize,
    ) -> std::pin::Pin<Box<dyn Future<Output = io::Result<Vec<f32>>> + Send + 'a>> {
        Box::pin(async move {
            let (frames, []) = codes.as_chunks::<GROUPS>() else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a frame holds sixteen codebook entries",
                ));
            };
            speak_with_context(device, &self.0, frames, context).await
        })
    }

    fn decode_batch<'a>(
        &'a self,
        device: &'a mut Device,
        items: &'a [(&'a [i32], usize)],
    ) -> std::pin::Pin<Box<dyn Future<Output = io::Result<Vec<Vec<f32>>>> + Send + 'a>> {
        Box::pin(async move {
            let mut parsed: Vec<(&[[i32; GROUPS]], usize)> = Vec::with_capacity(items.len());
            for &(codes, context) in items {
                let (frames, []) = codes.as_chunks::<GROUPS>() else {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "a frame holds sixteen codebook entries",
                    ));
                };
                parsed.push((frames, context));
            }
            let (FrontBackend::Pe4(f_pe4), WaveformBackend::Pe4(w_pe4)) =
                (&self.0.front.backend, &self.0.waveform.backend)
            else {
                let mut out = Vec::with_capacity(parsed.len());
                for (frames, context) in parsed {
                    out.push(speak_with_context(device, &self.0, frames, context).await?);
                }
                return Ok(out);
            };

            let mut results: Vec<Option<Vec<f32>>> = vec![None; parsed.len()];
            let win_len = |idx: usize| -> usize {
                let (frames, ctx) = parsed[idx];
                frames
                    .len()
                    .saturating_sub(ctx.min(frames.len()).saturating_sub(HALO))
            };

            let (mut q_a_only, mut q_any, mut pair_a_only, mut pair_b, mut singles) =
                (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
            for (idx, &(frames, ctx)) in parsed.iter().enumerate() {
                if frames.len() <= 32 && ctx >= HALO_UP {
                    q_any.push(idx);
                } else if frames.len() <= 32 {
                    q_a_only.push(idx);
                } else if frames.len() <= 64 && ctx >= HALO_UP {
                    pair_b.push(idx);
                } else if frames.len() <= 64 {
                    pair_a_only.push(idx);
                } else {
                    singles.push(idx);
                }
            }
            q_any.sort_by_key(|&i| win_len(i));
            q_a_only.sort_by_key(|&i| win_len(i));

            // 1. Pack 3-4 clips (<=32f) into 4x32.
            while usize::from(!q_a_only.is_empty()) + q_any.len() >= 3 {
                let mut slot_idxs = [None; 4];
                slot_idxs[0] = if !q_a_only.is_empty() {
                    Some(q_a_only.remove(0))
                } else {
                    Some(q_any.remove(0))
                };
                for slot in &mut slot_idxs[1..] {
                    if !q_any.is_empty() {
                        *slot = Some(q_any.remove(0));
                    }
                }
                let slot_items: Vec<_> = slot_idxs.iter().map(|o| o.map(|i| parsed[i])).collect();
                let waves = speak_packed_pe4::<Picks, Frames, Frames32, Tile64, Tile32, _>(
                    device,
                    &self.0,
                    f_pe4,
                    w_pe4,
                    32,
                    &slot_items,
                    |dev, offs, dst| {
                        run_pe4_into(
                            dev,
                            QuantizeLaunchPe4 {
                                codebooks: &self.0.front.codebooks,
                                quantize: &f_pe4.quantize,
                            },
                            offs,
                            dst,
                        )
                    },
                    PreTransformerPackedPe4::quad_4x32(&f_pe4.transformer),
                )
                .await?;
                for (maybe_idx, wave) in slot_idxs.into_iter().zip(waves) {
                    if let Some(idx) = maybe_idx {
                        results[idx] = Some(wave);
                    }
                }
            }

            // 2. Pack remaining pairs (<=32f) into 2x32.
            while (!q_a_only.is_empty() && !q_any.is_empty()) || q_any.len() >= 2 {
                let idx_a = if !q_a_only.is_empty() {
                    q_a_only.remove(0)
                } else {
                    q_any.remove(0)
                };
                let idx_b = q_any.remove(0);
                let items2 = [Some(parsed[idx_a]), Some(parsed[idx_b])];
                let mut waves = speak_packed_pe4::<Picks64, Frames64, Frames32, Tile64, Tile32, _>(
                    device,
                    &self.0,
                    f_pe4,
                    w_pe4,
                    32,
                    &items2,
                    |dev, offs, dst| {
                        run_pe4_into(
                            dev,
                            QuantizeLaunch64Pe4 {
                                codebooks: &self.0.front.codebooks,
                                quantize: &f_pe4.quantize,
                            },
                            offs,
                            dst,
                        )
                    },
                    PreTransformer64PackedPe4::pair_2x32(&f_pe4.transformer),
                )
                .await?;
                results[idx_b] = waves.pop();
                results[idx_a] = waves.pop();
            }

            // 3. Spill leftover <=32f clips into 2x64 pools.
            pair_a_only.extend(q_a_only);
            pair_b.extend(q_any);
            pair_b.sort_by_key(|&i| win_len(i));
            pair_a_only.sort_by_key(|&i| win_len(i));

            let mut pairs64: Vec<(usize, usize)> = Vec::new();
            while let Some(idx_a) = pair_a_only.pop() {
                let wa = win_len(idx_a);
                let pick = [SPAN, SPAN48, SPAN64, SPAN96]
                    .into_iter()
                    .find_map(|cap| pair_b.iter().rposition(|&ib| wa + win_len(ib) <= cap))
                    .or_else(|| (!pair_b.is_empty()).then_some(pair_b.len() - 1));
                if let Some(pos) = pick {
                    pairs64.push((idx_a, pair_b.remove(pos)));
                } else {
                    singles.push(idx_a);
                }
            }
            while pair_b.len() >= 2 {
                let pair = if win_len(pair_b[0]) + win_len(pair_b[1]) <= SPAN {
                    (pair_b.remove(0), pair_b.remove(0))
                } else if let Some(ib) = pair_b.pop() {
                    let wb = win_len(ib);
                    let pos = pair_b
                        .iter()
                        .rposition(|&ia| win_len(ia) + wb <= SPAN96)
                        .unwrap_or(pair_b.len() - 1);
                    (pair_b.remove(pos), ib)
                } else {
                    break;
                };
                pairs64.push(pair);
            }
            for (idx_a, idx_b) in pairs64 {
                let items2 = [Some(parsed[idx_a]), Some(parsed[idx_b])];
                let mut waves = speak_packed_pe4::<Picks, Frames, Frames64, Tile64, Tile64, _>(
                    device,
                    &self.0,
                    f_pe4,
                    w_pe4,
                    64,
                    &items2,
                    |dev, offs, dst| {
                        run_pe4_into(
                            dev,
                            QuantizeLaunchPe4 {
                                codebooks: &self.0.front.codebooks,
                                quantize: &f_pe4.quantize,
                            },
                            offs,
                            dst,
                        )
                    },
                    PreTransformerPackedPe4::pair_2x64(&f_pe4.transformer),
                )
                .await?;
                results[idx_b] = waves.pop();
                results[idx_a] = waves.pop();
            }
            singles.extend(pair_b);
            for idx in singles {
                let (frames, ctx) = parsed[idx];
                results[idx] = Some(speak_with_context(device, &self.0, frames, ctx).await?);
            }
            Ok(results.into_iter().map(|r| r.unwrap_or_default()).collect())
        })
    }
}
