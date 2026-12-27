//! Single-clip 4-PE half-chip speech decoder launches (`UpsamplePe4`, `WaveformSpan*Pe4`,
//! `PreTransformer*Pe4`, `QuantizeLaunch*Pe4`).

use super::base::upload_offsets;
use super::*;

pub(super) fn run_pe4_into<M, I, O>(
    device: &mut Device,
    module: M,
    input: I,
    output: &mut O,
) -> io::Result<()>
where
    M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
    I: DeviceSend + Send,
    O: DeviceOutput,
{
    Function::new(module, forward_pe4).forward_into(device, (), &mut (), input, output)
}

pub(super) fn run_pe4<M, I, O>(device: &mut Device, module: M, input: I) -> io::Result<O>
where
    M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
    I: DeviceSend + Send,
    O: DeviceOutput,
{
    let mut output = O::alloc(device).map_err(io::Error::other)?;
    run_pe4_into(device, module, input, &mut output)?;
    Ok(output)
}

// ---------------------------------------------------------------------------
// Offset planning (unified across solo 32/64/128 and packed 2x32/2x64/4x32)
// ---------------------------------------------------------------------------

pub(super) async fn causal_dense_pe4<R, In, Out, Tap, Tile, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    conv: &CausalConv<In, Out, Tap>,
    starts: [usize; N],
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    Tap: AxisName + Send + Sync,
    Tile: AxisName + Send + Sync,
{
    let windows: [Signal<R, In>; N] = starts
        .iter()
        .map(|&s| window::<R, In>(framed, s))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = CausalLaunch::<In, Out, Tap, Tile, N, 1> {
        conv,
        tile: PhantomData,
    };
    run_pe4(device, launch, &windows)
}

pub(super) fn pre_conv_slice_pe4<R, Tile>(
    device: &mut Device,
    framed: &HbmBuffer,
    conv: &CausalConv<Quantized, Latent, Tap3>,
    start: usize,
    dst: &mut Signal<R, Latent>,
) -> io::Result<()>
where
    R: AxisName + Send + Sync,
    Tile: AxisName + Send + Sync,
{
    let windows: [Signal<R, Quantized>; 3] = [start - 2, start - 1, start]
        .iter()
        .map(|&s| window::<R, Quantized>(framed, s))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = CausalLaunch::<Quantized, Latent, Tap3, Tile, 3, 1> {
        conv,
        tile: PhantomData,
    };
    run_pe4_into(device, launch, &windows, dst)
}

pub(super) async fn run_upsample_conv_pe4<
    R,
    R2,
    R4,
    TTile0,
    CTile0,
    H2,
    TTile1,
    CTile1,
    H4,
    const PAD_P0: usize,
    const PAD2: usize,
    const PAD_P1: usize,
    const PAD4: usize,
    const QR2: usize,
    const QR4: usize,
>(
    device: &mut Device,
    waveform: &Waveform,
    pe4: &WaveformPe4,
    x: &Signal<R, Latent>,
) -> io::Result<Signal<R4, First>>
where
    R: AxisName + Send + Sync,
    R2: AxisName + Send + Sync,
    R4: AxisName + Send + Sync,
    TTile0: FramedSlice + Send + Sync,
    CTile0: FramedSlice + Send + Sync,
    H2: FramedSlice + Send + Sync,
    TTile1: FramedSlice + Send + Sync,
    CTile1: FramedSlice + Send + Sync,
    H4: FramedSlice + Send + Sync,
{
    let [u0, u1] = &waveform.upsample;
    let launch = UpsamplePe4::<
        R2,
        R4,
        TTile0,
        CTile0,
        H2,
        TTile1,
        CTile1,
        H4,
        PAD_P0,
        PAD2,
        PAD_P1,
        PAD4,
        QR2,
        QR4,
    > {
        first: u0
            .pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE upsample[0] not loaded"))?,
        second: u1
            .pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE upsample[1] not loaded"))?,
        marker: PhantomData,
    };
    let mut dst: Signal<R4, Latent> = window(&pe4.conv0, LEAD)?;
    run_pe4_into(device, launch, x, &mut dst)?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    causal_dense_pe4::<R4, Latent, First, Tap7, Tile32, TAPS>(device, &pe4.conv0, &pe4.conv, starts)
        .await
}

macro_rules! run_waveform_span_pe4 {
    ($span_ty:ident, $out_rows:ident, $device:expr, $pe4:expr, $input:expr) => {{
        let launch = $span_ty {
            block1_snake: &$pe4.block1_snake,
            block1_transpose: &$pe4.block1_transpose,
            block1_units: &$pe4.block1_units,
            block2: &$pe4.block2,
            block3: &$pe4.block3,
            block4: &$pe4.block4,
            snake: &$pe4.snake,
            output_head: &$pe4.output_head,
            marker: PhantomData,
        };
        run_pe4($device, launch, $input)?
            .to_host::<m![$out_rows]>(&mut $device.pdma)
            .await
            .map_err(io::Error::other)?
            .into_vec()
    }};
}

pub(super) async fn run_span_slice_pe4(
    device: &mut Device,
    pe4: &WaveformPe4,
    buf: &HbmBuffer,
    start_frame: usize,
    span_frames: usize,
) -> io::Result<Vec<bf16>> {
    let fb = 4 * First::SIZE * size_of::<bf16>();
    macro_rules! dispatch_span {
        ($($frames:ident => ($lat:ident, $span_ty:ident, $out_rows:ident)),* $(,)?) => {
            match span_frames {
                $(
                    $frames => {
                        let slice: Signal<$lat, First> = alias(buf, start_frame * fb..(start_frame + $frames) * fb)?;
                        Ok(run_waveform_span_pe4!($span_ty, $out_rows, device, pe4, &slice))
                    }
                )*
                other => Err(io::Error::other(format!("unsupported 4-PE waveform span {other}"))),
            }
        };
    }
    dispatch_span!(
        SPAN6  => (Latents6,  WaveformSpan6Pe4,  Rows4_8),
        SPAN8  => (Latents8,  WaveformSpan8Pe4,  Rows4_8),
        SPAN16 => (Latents16, WaveformSpan16Pe4, Rows4_16),
        SPAN24 => (Latents24, WaveformSpan24Pe4, Rows4),
        SPAN   => (Latents32, WaveformSpan32Pe4, Rows4),
        SPAN48 => (Latents48, WaveformSpan48Pe4, Rows4_64),
        SPAN64 => (Latents64, WaveformSpan64Pe4, Rows4_64),
        SPAN80 => (Latents80, WaveformSpan80Pe4, Rows4_96),
        SPAN96 => (Latents96, WaveformSpan96Pe4, Rows4_96),
    )
}

pub(super) const PE4_SPANS: [usize; 9] = [
    SPAN6, SPAN8, SPAN16, SPAN24, SPAN, SPAN48, SPAN64, SPAN80, SPAN96,
];

pub(super) async fn decode_latents_range_pe4(
    device: &mut Device,
    pe4: &WaveformPe4,
    latents_buf: &HbmBuffer,
    buf_frames: usize,
    local_from: usize,
    local_to: usize,
) -> io::Result<Vec<f32>> {
    if local_from >= local_to {
        return Ok(Vec::new());
    }
    let mut samples = Vec::with_capacity((local_to - local_from) * SAMPLES);
    let mut cursor = local_from;
    while cursor < local_to {
        let mut chosen = None;
        for &span in &PE4_SPANS {
            if buf_frames < span {
                continue;
            }
            let start = cursor.saturating_sub(HALO).min(buf_frames - span);
            if (cursor < HALO || cursor - start >= HALO) && local_to - start <= span {
                chosen = Some((start, span));
                break;
            }
        }
        let (start, span) = chosen.unwrap_or_else(|| {
            // Remaining tail > max fitting single span: advance by SPAN96 / SPAN64 / SPAN32.
            let step = if buf_frames >= SPAN96 && local_to - cursor > SPAN64 {
                SPAN96
            } else if buf_frames >= SPAN64 && local_to - cursor > SPAN {
                SPAN64
            } else {
                SPAN
            };
            let start = cursor.saturating_sub(HALO).min(buf_frames - step);
            (start, step)
        });
        let end = local_to.min(start + span);
        let wave = run_span_slice_pe4(device, pe4, latents_buf, start, span).await?;
        let (lo, hi) = ((cursor - start) * SAMPLES, (end - start) * SAMPLES);
        samples.extend(wave[lo..hi].iter().map(|s| s.to_f32()));
        cursor = end;
    }
    Ok(samples)
}

pub(super) async fn upsample_and_convolve_buf_pe4(
    device: &mut Device,
    waveform: &Waveform,
    pe4: &WaveformPe4,
    x_buf: &HbmBuffer,
    in_frames: usize,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<(HbmBuffer, usize, usize, usize)> {
    let row_bytes = Latent::SIZE * size_of::<bf16>();
    let up_start = |span: usize| {
        if from_frame < HALO_UP {
            0
        } else {
            (from_frame - HALO_UP).min(in_frames.saturating_sub(span))
        }
    };
    macro_rules! try_up_span {
        ($span:expr, $f:ident, $t:ident, $l:ident, $($args:tt)*) => {{
            let st = up_start($span);
            if in_frames >= $span && to_frame <= st + $span {
                let sliced: Signal<$f, Latent> = alias(x_buf, st * row_bytes..(st + $span) * row_bytes)?;
                let lat = run_upsample_conv_pe4::<$f, $t, $l, $($args)*>(device, waveform, pe4, &sliced).await?;
                return Ok((lat.into_buffer(), $span, from_frame - st, to_frame - st));
            }
        }};
    }
    try_up_span!(
        UP_SPAN16, Frames16, Twice16, Latents16, Tile16, Tile32, Tile16, Tile32, Tile32, Tile32,
        16, 32, 32, 64, 8, 16
    );
    try_up_span!(
        UP_SPAN32, Frames32, Twice32, Latents32, Tile32, Tile32, Tile32, Tile64, Tile32, Tile64,
        32, 64, 64, 128, 16, 32
    );
    try_up_span!(
        UP_SPAN, Frames64, Twice64, Latents64, Tile32, Tile32, Tile64, Tile64, Tile32, Tile128, 32,
        64, 64, 128, 32, 64
    );
    try_up_span!(
        UP_SPAN80, Frames80, Twice80, Latents80, Tile40, Tile40, Tile80, Tile80, Tile40, Tile160,
        40, 80, 80, 160, 40, 80
    );
    let x: Signal<Frames, Latent> = alias(x_buf, ..)?;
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
    >(device, waveform, pe4, &x)
    .await?;
    Ok((lat.into_buffer(), FRAMES, from_frame, to_frame))
}

pub(super) async fn decode_range_buf_in_pe4(
    device: &mut Device,
    waveform: &Waveform,
    pe4: &WaveformPe4,
    x_buf: &HbmBuffer,
    in_frames: usize,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    if from_frame >= to_frame {
        return Ok(Vec::new());
    }
    let (lat_buf, buf_frames, local_from, local_to) = upsample_and_convolve_buf_pe4(
        device, waveform, pe4, x_buf, in_frames, from_frame, to_frame,
    )
    .await?;
    decode_latents_range_pe4(device, pe4, &lat_buf, buf_frames, local_from, local_to).await
}

// ---------------------------------------------------------------------------
// Public stage APIs (keep PR #99 test signatures 100% intact + dispatch 4-PE)
// ---------------------------------------------------------------------------

pub(super) async fn synthesize_range_small_pe4<P, F>(
    device: &mut Device,
    codec: &Codec,
    w_pe4: &WaveformPe4,
    offs: &[i32],
    from_frame: usize,
    to_frame: usize,
    run_front: impl FnOnce(&mut Device, &HbmTensor<i32, Chip, m![P]>) -> io::Result<HbmBuffer>,
) -> io::Result<Vec<f32>>
where
    P: AxisName,
    F: AxisName,
{
    let offsets_t: HbmTensor<i32, Chip, m![P]> = upload_offsets(device, offs).await?;
    let latent_buf = run_front(device, &offsets_t)?;
    decode_range_buf_in_pe4(
        device,
        &codec.waveform,
        w_pe4,
        &latent_buf,
        F::SIZE,
        from_frame,
        to_frame,
    )
    .await
}
