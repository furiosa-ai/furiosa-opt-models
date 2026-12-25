//! Qwen3-TTS's speech decoder on the device: a launch's codec frames through the codebooks,
//! `pre_conv` and the transformer into latent rows, then through the upsamplers, the convolution
//! and the blocks into contiguous 24 kHz samples, each convolution a sum of tap projections of
//! windows of a framed buffer.
//!
//! - The host plans the byte offsets of each frame's codebook entries ([`offsets`]); the device
//!   reads no code.

use crate::{AsyncModule, Function, forward, forward_pe4};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::front::{
    Code, ENTRIES, GROUPS, Picks, Picks32, Picks64, PreTransformer32Pe4, PreTransformer64PackedPe4,
    PreTransformerPacked, PreTransformerPackedPe4, QuantizeLaunch, QuantizeLaunch32Pe4,
    QuantizeLaunch64Pe4, QuantizeLaunchPe4, SLIDING,
};
use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{
    Biased, Block, CausalConv, CausalConv2Full, CausalConv7, CausalConv7Full, CausalDense1,
    CausalLaunch, CausalSnakeLaunch2Full, CausalSnakeLaunch2Split, CausalSnakeLaunch7,
    CausalSnakeLaunch7Full, Code2Wav, Codec, ConvNeXt, ConvNeXtLaunch, Convolution, FRAMES,
    FRAMES32, FRAMES64, Fifth, First, Fourth, Frames, Frames16, Frames32, Frames64, Frames80,
    Front, HALO, HALO_UP, LEAD, Latent, Latents, Latents6, Latents8, Latents16, Latents24,
    Latents32, Latents48, Latents64, Latents80, Latents96, OutputSnakeConv7Clamp, Phased1, Phased2,
    Phased3, Phased4, Phases, Rows1, Rows1_16, Rows1_64, Rows2, Rows2_16, Rows2_64, Rows3,
    Rows3_16, Rows3_64, Rows4, Rows4_8, Rows4_16, Rows4_64, Rows4_96, SPAN, SPAN6, SPAN8, SPAN16,
    SPAN24, SPAN48, SPAN64, SPAN80, SPAN96, Second, Snake, SnakeBeta, TAPS, Tap1, Tap2, Tap3, Tap7,
    Third, Tile16, Tile32, Tile40, Tile64, Tile80, Tile128, Tile160, Tile256, Tile640, Tile1280,
    Tile5120, Tile10240, Tile15360, Tile30720, Twice, Twice16, Twice32, Twice64, Twice80, Twin,
    UP_SPAN, UP_SPAN16, UP_SPAN32, UP_SPAN80, Unit, UnitTail, Upsample, UpsamplePe4, Waveform,
    WaveformSpan6Pe4, WaveformSpan8Pe4, WaveformSpan16Pe4, WaveformSpan24Pe4, WaveformSpan32Pe4,
    WaveformSpan48Pe4, WaveformSpan64Pe4, WaveformSpan80Pe4, WaveformSpan96Pe4,
};
use furiosa_opt_models::ops::index::copy;
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::pointwise::multiply::Multiply;
use furiosa_opt_models::tensor::memory::alias;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::DeviceOutput;
use std::io;
use std::marker::PhantomData;

/// Dispatches `CL = 2` (8-PE) launches to `forward` and `CL = 1` (4-PE) launches to `forward_pe4`
/// without cross-monomorphizing 2-cluster modules under `#[device(pe = 4)]` or vice versa.
struct Cl<const CL: usize>;

trait ClusterRunner {
    fn run_into<M, I, O>(
        device: &mut Device,
        module: M,
        input: I,
        output: &mut O,
    ) -> io::Result<()>
    where
        M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
        I: DeviceSend + Send,
        O: DeviceOutput;

    fn run<M, I, O>(device: &mut Device, module: M, input: I) -> io::Result<O>
    where
        M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
        I: DeviceSend + Send,
        O: DeviceOutput,
    {
        let mut output = O::alloc(device).map_err(io::Error::other)?;
        Self::run_into(device, module, input, &mut output)?;
        Ok(output)
    }
}

impl ClusterRunner for Cl<2> {
    fn run_into<M, I, O>(device: &mut Device, module: M, input: I, output: &mut O) -> io::Result<()>
    where
        M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
        I: DeviceSend + Send,
        O: DeviceOutput,
    {
        Function::new(module, forward).forward_into(device, (), &mut (), input, output)
    }
}

impl ClusterRunner for Cl<1> {
    fn run_into<M, I, O>(device: &mut Device, module: M, input: I, output: &mut O) -> io::Result<()>
    where
        M: DeviceSend + Sync + for<'s> furiosa_opt_models::Module<I, (), &'s mut (), Output = O>,
        I: DeviceSend + Send,
        O: DeviceOutput,
    {
        Function::new(module, forward_pe4).forward_into(device, (), &mut (), input, output)
    }
}

pub use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::front::Quantized;
pub use furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::{
    First as FirstCh, Fourth as FourthCh, Latents32 as LatentsSpan, Rows1 as Rows1Span,
    Rows2 as Rows2Span, Rows3 as Rows3Span, Rows4 as Rows4Span, SAMPLES, Second as SecondCh,
    Third as ThirdCh,
};

/// Rows of `W` channels, one a sample.
pub type Signal<R, W> = HbmTensor<bf16, Chip, m![R, W]>;

/// A 32-frame waveform launch's live samples (`61,440`), each within [-1, 1].
pub type Wave = HbmTensor<bf16, Chip, m![Rows4]>;

/// `rows` projected by `projection`.
pub(super) async fn project<R, In, Out>(
    device: &mut Device,
    projection: &Biased<In, Out>,
    rows: &Signal<R, In>,
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    Function::new(projection, forward)
        .forward(device, (), &mut (), rows)
        .await
}

pub(super) async fn add<R, W>(
    device: &mut Device,
    a: &Signal<R, W>,
    b: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    Function::new(&Add, forward)
        .forward(device, (), &mut (), (a, b))
        .await
}

/// SnakeBeta: `x` plus its periodic term, one launch.
async fn snake<R, W>(
    device: &mut Device,
    snake: &Snake<W>,
    x: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    Function::new(SnakeBeta(snake), forward)
        .forward(device, (), &mut (), x)
        .await
}

/// SnakeBeta of `x` launched into `framed`'s rows from row `start` on, the window it fills: the
/// convolution after reads its taps' windows of `framed` with no copy between.
fn snake_framed<R, W>(
    device: &mut Device,
    snake: &Snake<W>,
    x: &Signal<R, W>,
    (framed, start): (&HbmBuffer, usize),
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
{
    let mut activated = window(framed, start)?;
    Function::new(SnakeBeta(snake), forward).forward_into(
        device,
        (),
        &mut (),
        x,
        &mut activated,
    )?;
    Ok(activated)
}

/// `tensor`'s storage as rows of another shape.
pub fn recast<A: M, B: M>(
    tensor: HbmTensor<bf16, Chip, A>,
) -> io::Result<HbmTensor<bf16, Chip, B>> {
    alias(&tensor.into_buffer(), ..)
}

/// `rows` of `framed` from row `start` on, as a signal.
pub(super) fn window<R: AxisName, W: AxisName>(
    framed: &HbmBuffer,
    start: usize,
) -> io::Result<Signal<R, W>> {
    let row = W::SIZE * size_of::<bf16>();
    alias(framed, start * row..(start + R::SIZE) * row)
}

/// `signal` copied into `framed` from row `start` on, and the copy as a signal.
pub(super) fn frame<R: AxisName, W: AxisName>(
    device: &mut Device,
    framed: &HbmBuffer,
    start: usize,
    signal: Signal<R, W>,
) -> io::Result<Signal<R, W>> {
    let row = W::SIZE * size_of::<bf16>();
    let source = signal.into_buffer();
    let mut target = framed
        .alias(start * row..(start + R::SIZE) * row)
        .map_err(io::Error::other)?;
    copy(device, [(&source, &mut target)])?;
    window(framed, start)
}

/// The sum of each of `taps`' projection of its window of `framed`, tap `k`'s from row
/// `starts[k]`, written directly into `out_framed` at `LEAD` (in units of `OutUnit` rows).
fn convolve_windows_into<R, In, Out, OutUnit, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    starts: [usize; N],
    out_framed: &HbmBuffer,
) -> io::Result<()>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    OutUnit: AxisName + Send + Sync,
{
    const { assert!(Out::SIZE.is_multiple_of(OutUnit::SIZE)) };
    let windows: [Signal<R, In>; N] = (starts.iter())
        .map(|&start| window::<R, In>(framed, start))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let unit_row = OutUnit::SIZE * size_of::<bf16>();
    let out_bytes = R::SIZE * Out::SIZE * size_of::<bf16>();
    let mut dst: Signal<R, Out> = alias(out_framed, LEAD * unit_row..LEAD * unit_row + out_bytes)?;
    Function::new(Convolution(taps), forward).forward_into(device, (), &mut (), &windows, &mut dst)
}

/// The sum of each of `taps`' projection of its window of `framed`, tap `k`'s from row
/// `starts[k]`, one launch.
pub(super) async fn convolve_windows<R, In, Out, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    starts: [usize; N],
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let windows: [Signal<R, In>; N] = (starts.iter())
        .map(|&start| window::<R, In>(framed, start))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    Function::new(Convolution(taps), forward)
        .forward(device, (), &mut (), &windows)
        .await
}

/// The causal convolution of the signal framed in `framed` after `lead` rows by `taps`, `apart`
/// rows apart: tap `k` of `N` projects the window `(N - 1 - k) apart` rows before the signal's.
async fn causal<R, In, Out, const N: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    taps: &[Biased<In, Out>; N],
    (lead, apart): (usize, usize),
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
{
    let starts = core::array::from_fn(|tap| lead - (N - 1 - tap) * apart);
    convolve_windows::<R, In, Out, N>(device, framed, taps, starts).await
}

/// `Qwen3TTSTokenizerV2ConvNeXtBlock` over rows already placed at `LEAD` in `framed`, writing
/// directly into `out` if provided (zero `place[64]` halo copies).
async fn convnext_framed_into<R, Tile, const CL: usize>(
    device: &mut Device,
    block: &ConvNeXt,
    framed: &HbmBuffer,
    out_framed: Option<&HbmBuffer>,
) -> io::Result<Signal<R, Latent>>
where
    R: AxisName + Send + Sync,
    Tile: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    let x: Signal<R, Latent> = window(framed, LEAD)?;
    let windows: [Signal<R, Latent>; TAPS] = (0..TAPS)
        .map(|tap| window::<R, Latent>(framed, LEAD - (TAPS - 1 - tap)))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = ConvNeXtLaunch::<Tile, CL> {
        block,
        tile: PhantomData,
    };
    if let Some(target_buf) = out_framed {
        let mut dst: Signal<R, Latent> = window(target_buf, LEAD)?;
        Cl::<CL>::run_into(device, launch, (&windows, &x), &mut dst)?;
        Ok(dst)
    } else {
        Cl::<CL>::run(device, launch, (&windows, &x))
    }
}

/// An upsampler of `x`: writes transposed phases directly at `LEAD` in `framed` (eliminating
/// `place[64]`), then runs its ConvNeXt block, optionally writing directly at `LEAD` in
/// `out_framed`.
async fn upsample_into<R, Doubled, TTile, CTile, const CL: usize>(
    device: &mut Device,
    upsample: &Upsample,
    framed: &HbmBuffer,
    out_framed: Option<&HbmBuffer>,
    x: &Signal<R, Latent>,
) -> io::Result<Signal<Doubled, Latent>>
where
    R: AxisName + Send + Sync,
    Doubled: AxisName + Send + Sync,
    TTile: AxisName + Send + Sync,
    CTile: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    const { assert!(Doubled::SIZE == 2 * R::SIZE) };
    let row = Latent::SIZE * size_of::<bf16>();
    let mut phased_dst: Signal<R, Phases> =
        alias(framed, LEAD * row..(LEAD + Doubled::SIZE) * row)?;
    let transpose = CausalDense1::<Latent, Phases, Tap1, TTile, CL> {
        conv: &upsample.transpose,
        tile: PhantomData,
    };
    Cl::<CL>::run_into(device, &transpose, x, &mut phased_dst)?;
    convnext_framed_into::<Doubled, CTile, CL>(device, &upsample.block, framed, out_framed).await
}

/// An upsampler of `x`: both phases of each row, read as twice the rows, then its ConvNeXt block,
/// framed in `framed`.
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
    if device.topology().pes == 4 {
        upsample_into::<R, Doubled, Tile64, Tile32, 1>(device, upsample, framed, None, x).await
    } else {
        upsample_into::<R, Doubled, Tile64, Tile32, 2>(device, upsample, framed, None, x).await
    }
}

/// Causal 1D dense convolution of `N` tap windows of `framed`, launched via [`CausalLaunch`].
async fn causal_dense<R, In, Out, Tap, Tile, const N: usize, const CL: usize>(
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
    Cl<CL>: ClusterRunner,
{
    let windows: [Signal<R, In>; N] = (starts.iter())
        .map(|&start| window::<R, In>(framed, start))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = CausalLaunch::<In, Out, Tap, Tile, N, CL> {
        conv,
        tile: PhantomData,
    };
    Cl::<CL>::run(device, launch, &windows)
}

/// Causal 1D dense convolution of `N` tap windows of `framed`, written directly at `LEAD` rows
/// of `OutUnit` inside `out_framed` (zero halo copy).
#[allow(dead_code)]
fn causal_dense_into<R, In, Out, OutUnit, Tap, Tile, const N: usize, const CL: usize>(
    device: &mut Device,
    framed: &HbmBuffer,
    conv: &CausalConv<In, Out, Tap>,
    starts: [usize; N],
    out_framed: &HbmBuffer,
) -> io::Result<()>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    OutUnit: AxisName + Send + Sync,
    Tap: AxisName + Send + Sync,
    Tile: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    const { assert!(Out::SIZE.is_multiple_of(OutUnit::SIZE)) };
    let windows: [Signal<R, In>; N] = (starts.iter())
        .map(|&start| window::<R, In>(framed, start))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = CausalLaunch::<In, Out, Tap, Tile, N, CL> {
        conv,
        tile: PhantomData,
    };
    let unit_row = OutUnit::SIZE * size_of::<bf16>();
    let out_bytes = R::SIZE * Out::SIZE * size_of::<bf16>();
    let mut dst: Signal<R, Out> = alias(out_framed, LEAD * unit_row..LEAD * unit_row + out_bytes)?;
    Cl::<CL>::run_into(device, launch, &windows, &mut dst)
}

/// SnakeBeta over 1536-wide packed rows, written into `framed` after `lead` rows of `C` channels.
fn snake_packed_framed<RPacked, C>(
    device: &mut Device,
    act: &Snake<First>,
    x_packed: &Signal<RPacked, First>,
    (framed, lead): (&HbmBuffer, usize),
) -> io::Result<()>
where
    RPacked: AxisName + Send + Sync,
    C: AxisName + Send + Sync,
{
    const { assert!(First::SIZE.is_multiple_of(C::SIZE)) };
    let ratio = First::SIZE / C::SIZE;
    debug_assert!(lead.is_multiple_of(ratio));
    snake_framed(device, act, x_packed, (framed, lead / ratio))?;
    Ok(())
}

/// Fused 1-read DM-sliding `act1 -> conv1` (`CausalSnakeLaunch7`) followed by `UnitTail` writing
/// directly into `out_framed[LEAD..]` (zero `act1` launch, zero `place[64]` copies).
async fn unit_pingpong<
    R,
    C,
    Tile7,
    Tile1,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
>(
    device: &mut Device,
    unit: &Unit<C>,
    in_framed: &HbmBuffer,
    out_framed: &HbmBuffer,
) -> io::Result<()>
where
    R: AxisName + Send + Sync,
    C: Twin + Send + Sync,
    C::Out: Send + Sync,
    Tile7: AxisName + Send + Sync,
    Tile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    let body: Signal<R, C> = window(in_framed, LEAD)?;
    let halo: Signal<R, C> = window(in_framed, LEAD - H)?;
    let launch = CausalSnakeLaunch7::<C, C::Out, Tile7, D, H, RW, CL> {
        snake: &unit.act1,
        conv: &unit.conv1,
        tile: PhantomData,
    };
    let filtered: Signal<R, C> = recast(Cl::<CL>::run(device, launch, (&body, &halo))?)?;
    let x_res: Signal<R, C::Out> = window(in_framed, LEAD)?;
    let mut dst: Signal<R, C> = window(out_framed, LEAD)?;
    let tail = UnitTail::<R, C, Tile1, CausalConv7<C, C::Out>, CL> {
        unit,
        marker: PhantomData,
    };
    Cl::<CL>::run_into(device, tail, (&x_res, &filtered), &mut dst)
}

/// Runs the three residual units of a decoder block at dilations 1, 3, and 9 ping-ponging between
/// `buf_a` (holding the input at `LEAD`) and `buf_b`, returning the final `buf_b[LEAD..]` signal.
async fn run_units<
    R,
    C,
    Tile7,
    Tile1,
    const H1: usize,
    const H3: usize,
    const H9: usize,
    const RW: usize,
    const CL: usize,
>(
    device: &mut Device,
    units: &[Unit<C>; 3],
    (buf_a, buf_b): (&HbmBuffer, &HbmBuffer),
) -> io::Result<Signal<R, C>>
where
    R: AxisName + Send + Sync,
    C: Twin + Send + Sync,
    C::Out: Send + Sync,
    Tile7: AxisName + Send + Sync,
    Tile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    unit_pingpong::<R, C, Tile7, Tile1, 1, H1, RW, CL>(device, &units[0], buf_a, buf_b).await?;
    unit_pingpong::<R, C, Tile7, Tile1, 3, H3, RW, CL>(device, &units[1], buf_b, buf_a).await?;
    unit_pingpong::<R, C, Tile7, Tile1, 9, H9, RW, CL>(device, &units[2], buf_a, buf_b).await?;
    window(buf_b, LEAD)
}

/// Fused 1-read DM-sliding `act1 -> conv1` (`CausalSnakeLaunch7Full`, single hoisted TRF)
/// followed by `UnitTail` writing directly into `out_framed[LEAD..]`.
async fn unit_pingpong_full<
    R,
    C,
    Tile7,
    Tile1,
    const D: usize,
    const H: usize,
    const RW: usize,
    const CL: usize,
>(
    device: &mut Device,
    unit: &Unit<C, CausalConv7Full<C, C::Out>>,
    in_framed: &HbmBuffer,
    out_framed: &HbmBuffer,
) -> io::Result<()>
where
    R: AxisName + Send + Sync,
    C: Twin + Send + Sync,
    C::Out: Send + Sync,
    Tile7: AxisName + Send + Sync,
    Tile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    let body: Signal<R, C> = window(in_framed, LEAD)?;
    let halo: Signal<R, C> = window(in_framed, LEAD - H)?;
    let launch = CausalSnakeLaunch7Full::<C, C::Out, Tile7, D, H, RW, CL> {
        snake: &unit.act1,
        conv: &unit.conv1,
        tile: PhantomData,
    };
    let filtered: Signal<R, C> = recast(Cl::<CL>::run(device, launch, (&body, &halo))?)?;
    let x_res: Signal<R, C::Out> = window(in_framed, LEAD)?;
    let mut dst: Signal<R, C> = window(out_framed, LEAD)?;
    let tail = UnitTail::<R, C, Tile1, CausalConv7Full<C, C::Out>, CL> {
        unit,
        marker: PhantomData,
    };
    Cl::<CL>::run_into(device, tail, (&x_res, &filtered), &mut dst)
}

/// Runs the three single-TRF residual units of `block1`/`block4` at dilations 1, 3, and 9
/// ping-ponging between `buf_a` and `buf_b`, ending in `buf_b[LEAD..]`.
async fn run_units_full<
    R,
    C,
    Tile7,
    Tile1,
    const H1: usize,
    const H3: usize,
    const H9: usize,
    const RW: usize,
    const CL: usize,
>(
    device: &mut Device,
    units: &[Unit<C, CausalConv7Full<C, C::Out>>; 3],
    (buf_a, buf_b): (&HbmBuffer, &HbmBuffer),
) -> io::Result<Signal<R, C>>
where
    R: AxisName + Send + Sync,
    C: Twin + Send + Sync,
    C::Out: Send + Sync,
    Tile7: AxisName + Send + Sync,
    Tile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    unit_pingpong_full::<R, C, Tile7, Tile1, 1, H1, RW, CL>(device, &units[0], buf_a, buf_b)
        .await?;
    unit_pingpong_full::<R, C, Tile7, Tile1, 3, H3, RW, CL>(device, &units[1], buf_b, buf_a)
        .await?;
    unit_pingpong_full::<R, C, Tile7, Tile1, 9, H9, RW, CL>(device, &units[2], buf_a, buf_b)
        .await?;
    window(buf_b, LEAD)
}

/// Block 1 (`Affine` 2-tap transposed conv + 3 single-TRF `CausalSnakeLaunch7Full` residual units).
pub async fn block_affine<
    RIn,
    RInPacked,
    ROut,
    In,
    Out,
    P,
    Tile7,
    Tile1,
    const H1: usize,
    const H3: usize,
    const H9: usize,
    const RW: usize,
>(
    device: &mut Device,
    block: &Block<[Biased<In, P>; 2], Out, First, CausalConv7Full<Out, Out::Out>>,
    (input, out_a, out_b): (&HbmBuffer, &HbmBuffer, &HbmBuffer),
    x: Signal<RIn, In>,
) -> io::Result<Signal<ROut, Out>>
where
    RIn: AxisName + Send + Sync,
    RInPacked: AxisName + Send + Sync,
    ROut: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: Twin + Send + Sync,
    Out::Out: Send + Sync,
    P: AxisName + Send + Sync,
    Tile7: AxisName + Send + Sync,
    Tile1: AxisName + Send + Sync,
{
    const { assert!(RIn::SIZE * P::SIZE == ROut::SIZE * Out::SIZE) };
    const { assert!(RIn::SIZE * In::SIZE == RInPacked::SIZE * First::SIZE) };
    let x_packed: Signal<RInPacked, First> = recast(x)?;
    snake_packed_framed::<RInPacked, In>(device, &block.snake, &x_packed, (input, LEAD))?;
    convolve_windows_into::<RIn, In, P, Out, 2>(
        device,
        input,
        &block.transpose,
        [LEAD, LEAD - 1],
        out_a,
    )?;
    run_units_full::<ROut, Out, Tile7, Tile1, H1, H3, H9, RW, 2>(
        device,
        &block.units,
        (out_a, out_b),
    )
    .await
}

/// Block 2 or 3: fused 1-read `SnakeBeta -> split 2-tap transposed conv` reading `in_framed`
/// directly (zero `SnakeBeta` launch, zero HBM roundtrip) + 3 `3+3+1` residual units.
async fn block_causal_split<
    RIn,
    ROut,
    In,
    Out,
    P,
    TTile,
    UTile7,
    UTile1,
    const TRW: usize,
    const H1: usize,
    const H3: usize,
    const H9: usize,
    const URW: usize,
    const CL: usize,
>(
    device: &mut Device,
    block: &Block<CausalConv<In, P, Tap2>, Out, In, CausalConv7<Out, Out::Out>>,
    (in_framed, out_a, out_b): (&HbmBuffer, &HbmBuffer, &HbmBuffer),
) -> io::Result<Signal<ROut, Out>>
where
    RIn: AxisName + Send + Sync,
    ROut: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: Twin + Send + Sync,
    Out::Out: Send + Sync,
    P: AxisName + Send + Sync,
    TTile: AxisName + Send + Sync,
    UTile7: AxisName + Send + Sync,
    UTile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    const { assert!(RIn::SIZE * P::SIZE == ROut::SIZE * Out::SIZE) };
    const { assert!(P::SIZE.is_multiple_of(Out::SIZE)) };
    let body: Signal<RIn, In> = window(in_framed, LEAD)?;
    let halo: Signal<RIn, In> = window(in_framed, LEAD - 1)?;
    let unit_row = Out::SIZE * size_of::<bf16>();
    let out_bytes = RIn::SIZE * P::SIZE * size_of::<bf16>();
    let mut dst: Signal<RIn, P> = alias(out_a, LEAD * unit_row..LEAD * unit_row + out_bytes)?;
    let launch = CausalSnakeLaunch2Split::<In, P, Tap2, TTile, TRW, CL> {
        snake: &block.snake,
        conv: &block.transpose,
        tile: PhantomData,
    };
    Cl::<CL>::run_into(device, launch, (&body, &halo), &mut dst)?;
    run_units::<ROut, Out, UTile7, UTile1, H1, H3, H9, URW, CL>(
        device,
        &block.units,
        (out_a, out_b),
    )
    .await
}

/// Block 4: fused 1-read `SnakeBeta -> single-TRF 2-tap transposed conv` reading `in_framed`
/// directly + 3 single-TRF `CausalSnakeLaunch7Full` residual units (all `Blocks = 1`).
async fn block_causal_full<
    RIn,
    ROut,
    In,
    Out,
    P,
    TTile,
    UTile7,
    UTile1,
    const TRW: usize,
    const H1: usize,
    const H3: usize,
    const H9: usize,
    const URW: usize,
    const CL: usize,
>(
    device: &mut Device,
    block: &Block<CausalConv2Full<In, P>, Out, In, CausalConv7Full<Out, Out::Out>>,
    (in_framed, out_a, out_b): (&HbmBuffer, &HbmBuffer, &HbmBuffer),
) -> io::Result<Signal<ROut, Out>>
where
    RIn: AxisName + Send + Sync,
    ROut: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: Twin + Send + Sync,
    Out::Out: Send + Sync,
    P: AxisName + Send + Sync,
    TTile: AxisName + Send + Sync,
    UTile7: AxisName + Send + Sync,
    UTile1: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    const { assert!(RIn::SIZE * P::SIZE == ROut::SIZE * Out::SIZE) };
    const { assert!(P::SIZE.is_multiple_of(Out::SIZE)) };
    let body: Signal<RIn, In> = window(in_framed, LEAD)?;
    let halo: Signal<RIn, In> = window(in_framed, LEAD - 1)?;
    let unit_row = Out::SIZE * size_of::<bf16>();
    let out_bytes = RIn::SIZE * P::SIZE * size_of::<bf16>();
    let mut dst: Signal<RIn, P> = alias(out_a, LEAD * unit_row..LEAD * unit_row + out_bytes)?;
    let launch = CausalSnakeLaunch2Full::<In, P, TTile, TRW, CL> {
        snake: &block.snake,
        conv: &block.transpose,
        tile: PhantomData,
    };
    Cl::<CL>::run_into(device, launch, (&body, &halo), &mut dst)?;
    run_units_full::<ROut, Out, UTile7, UTile1, H1, H3, H9, URW, CL>(
        device,
        &block.units,
        (out_a, out_b),
    )
    .await
}

/// The decoder's first convolution of the second upsampler's rows `x`, framed in `framed`.
pub async fn convolve(
    device: &mut Device,
    waveform: &Waveform,
    x: Signal<Latents, Latent>,
) -> io::Result<Signal<Latents, First>> {
    let framed = &waveform.framed.latents;
    frame(device, framed, LEAD, x)?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    if device.topology().pes == 4 {
        causal_dense::<Latents, Latent, First, Tap7, Tile32, TAPS, 1>(
            device,
            framed,
            &waveform.conv,
            starts,
        )
        .await
    } else {
        causal_dense::<Latents, Latent, First, Tap7, Tile32, TAPS, 2>(
            device,
            framed,
            &waveform.conv,
            starts,
        )
        .await
    }
}

/// Fused final `SnakeBeta -> 7-tap causal 1-ch conv -> [-1, 1] clamp` reading `framed.fifth_b`
/// directly (zero `waveform.snake` launch, zero 23.6 MB HBM roundtrip, zero `Clamp` pass).
async fn output_generic<R4, const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
) -> io::Result<HbmTensor<bf16, Chip, m![R4]>>
where
    R4: AxisName + Send + Sync,
    Cl<CL>: ClusterRunner,
{
    let body: Signal<R4, Fifth> = window(&waveform.framed.fifth_b, LEAD)?;
    let halo: Signal<R4, Fifth> = window(&waveform.framed.fifth_b, LEAD - 6)?;
    let launch = OutputSnakeConv7Clamp::<Fifth, CL> {
        snake: &waveform.snake,
        conv: &waveform.output_head,
    };
    Cl::<CL>::run(device, launch, (&body, &halo))
}

/// The last SnakeBeta and convolution of the last block's 32-frame rows, clamped to `[-1, 1]`.
pub async fn output(device: &mut Device, waveform: &Waveform) -> io::Result<Wave> {
    if device.topology().pes == 4 {
        output_generic::<Rows4, 1>(device, waveform).await
    } else {
        output_generic::<Rows4, 2>(device, waveform).await
    }
}

async fn upsample_and_convolve_cl<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
    x: &Signal<Frames, Latent>,
) -> io::Result<Signal<Latents, First>>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let [first, second] = &waveform.upsample;
    let x: Signal<Twice, Latent> =
        upsample_into::<Frames, Twice, Tile64, Tile32, CL>(device, first, &framed.twice, None, x)
            .await?;
    let _x: Signal<Latents, Latent> = upsample_into::<Twice, Latents, Tile64, Tile32, CL>(
        device,
        second,
        &framed.latents,
        Some(&framed.conv0),
        &x,
    )
    .await?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    causal_dense::<Latents, Latent, First, Tap7, Tile32, TAPS, CL>(
        device,
        &framed.conv0,
        &waveform.conv,
        starts,
    )
    .await
}

/// Runs single-launch 4-PE `upsample[0] -> upsample[1]` directly into `framed.conv0[LEAD..]`,
/// followed by cached `decoder.0.conv` (`[R, Latent] -> [R4, First]`, 2 launches total vs 5).
async fn run_upsample_conv_pe4<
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
    x: &Signal<R, Latent>,
) -> io::Result<Signal<R4, First>>
where
    R: AxisName + Send + Sync,
    R2: AxisName + Send + Sync,
    R4: AxisName + Send + Sync,
    TTile0: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
    CTile0: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
    H2: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
    TTile1: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
    CTile1: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
    H4: furiosa_opt_models::models::decoder::attention::qwen3_tts::codec::causal::FramedSlice
        + Send
        + Sync,
{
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
        upsample: &waveform.upsample,
        marker: PhantomData,
    };
    let mut dst: Signal<R4, Latent> = window(&waveform.framed.conv0, LEAD)?;
    Cl::<1>::run_into(device, launch, x, &mut dst)?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    causal_dense::<R4, Latent, First, Tap7, Tile32, TAPS, 1>(
        device,
        &waveform.framed.conv0,
        &waveform.conv,
        starts,
    )
    .await
}

/// Runs `upsample` (2x, 2x) and `decoder.0.conv` on the full 128-frame transformer latent sequence,
/// returning `[512, 1536]` (4 latent rows per codec frame) with zero `place[64]` halo copies.
pub async fn upsample_and_convolve(
    device: &mut Device,
    waveform: &Waveform,
    x: &Signal<Frames, Latent>,
) -> io::Result<Signal<Latents, First>> {
    if device.topology().pes == 4 {
        run_upsample_conv_pe4::<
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
        >(device, waveform, x)
        .await
    } else {
        upsample_and_convolve_cl::<2>(device, waveform, x).await
    }
}

async fn decode_span64_tail<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_64]>>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let _x2: Signal<Rows2_64, Third> = block_causal_split::<
        Rows1_64,
        Rows2_64,
        Second,
        Third,
        Phased2,
        Tile128,
        Tile1280,
        Tile1280,
        32,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block2,
        (&framed.second_b, &framed.third, &framed.third_b),
    )
    .await?;
    let _x3: Signal<Rows3_64, Fourth> = block_causal_split::<
        Rows2_64,
        Rows3_64,
        Third,
        Fourth,
        Phased3,
        Tile640,
        Tile5120,
        Tile5120,
        40,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block3,
        (&framed.third_b, &framed.fourth, &framed.fourth_b),
    )
    .await?;
    let _x4: Signal<Rows4_64, Fifth> = block_causal_full::<
        Rows3_64,
        Rows4_64,
        Fourth,
        Fifth,
        Phased4,
        Tile10240,
        Tile30720,
        Tile30720,
        160,
        6,
        20,
        60,
        240,
        CL,
    >(
        device,
        &waveform.block4,
        (&framed.fourth_b, &framed.fifth, &framed.fifth_b),
    )
    .await?;
    output_generic::<Rows4_64, CL>(device, waveform).await
}

macro_rules! run_waveform_span_pe4 {
    ($ty:ident, $device:expr, $waveform:expr, $x:expr) => {{
        let b1_t = $waveform
            .block1_transpose_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE block1_transpose_pe4 weights not loaded"))?;
        let launch = $ty {
            block1_snake: &$waveform.block1.snake,
            block1_transpose: b1_t,
            block1_units: &$waveform.block1.units,
            block2: &$waveform.block2,
            block3: &$waveform.block3,
            block4: &$waveform.block4,
            snake: &$waveform.snake,
            output_head: &$waveform.output_head,
            marker: PhantomData,
        };
        Cl::<1>::run($device, launch, $x)
    }};
}

/// Decodes a 64-frame (2x32 batched) slice `[256, 1536]` through `block1..4` and `output` into
/// `[1024, 128]` samples (`122,880` live samples), hoisting every conv weight ONCE across both
/// 32-frame clips.
pub async fn decode_span64(
    device: &mut Device,
    waveform: &Waveform,
    x: Signal<Latents64, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_64]>> {
    let framed = &waveform.framed;
    if device.topology().pes == 4 {
        run_waveform_span_pe4!(WaveformSpan64Pe4, device, waveform, &x)
    } else {
        let _x1: Signal<Rows1_64, Second> = block_affine::<
            Latents64,
            Latents64,
            Rows1_64,
            First,
            Second,
            Phased1,
            Tile256,
            Tile256,
            8,
            32,
            64,
            128,
        >(
            device,
            &waveform.block1,
            (&framed.first, &framed.second, &framed.second_b),
            x,
        )
        .await?;
        decode_span64_tail::<2>(device, waveform).await
    }
}

async fn decode_span_tail<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
) -> io::Result<Wave>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let _x2: Signal<Rows2, Third> = block_causal_split::<
        Rows1,
        Rows2,
        Second,
        Third,
        Phased2,
        Tile128,
        Tile1280,
        Tile1280,
        32,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block2,
        (&framed.second_b, &framed.third, &framed.third_b),
    )
    .await?;
    let _x3: Signal<Rows3, Fourth> = block_causal_split::<
        Rows2,
        Rows3,
        Third,
        Fourth,
        Phased3,
        Tile640,
        Tile5120,
        Tile5120,
        40,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block3,
        (&framed.third_b, &framed.fourth, &framed.fourth_b),
    )
    .await?;
    let _x4: Signal<Rows4, Fifth> = block_causal_full::<
        Rows3,
        Rows4,
        Fourth,
        Fifth,
        Phased4,
        Tile10240,
        Tile30720,
        Tile30720,
        160,
        6,
        20,
        60,
        240,
        CL,
    >(
        device,
        &waveform.block4,
        (&framed.fourth_b, &framed.fifth, &framed.fifth_b),
    )
    .await?;
    output_generic::<Rows4, CL>(device, waveform).await
}

/// Decodes a 32-frame slice `[128, 1536]` through `block1..4` and `output` into `[512, 128]`
/// samples (`61,440` live samples for 32 frames).
pub async fn decode_span(
    device: &mut Device,
    waveform: &Waveform,
    x: Signal<Latents32, First>,
) -> io::Result<Wave> {
    let framed = &waveform.framed;
    if device.topology().pes == 4 {
        run_waveform_span_pe4!(WaveformSpan32Pe4, device, waveform, &x)
    } else {
        let _x1: Signal<Rows1, Second> = block_affine::<
            Latents32,
            Latents32,
            Rows1,
            First,
            Second,
            Phased1,
            Tile256,
            Tile256,
            8,
            32,
            64,
            128,
        >(
            device,
            &waveform.block1,
            (&framed.first, &framed.second, &framed.second_b),
            x,
        )
        .await?;
        decode_span_tail::<2>(device, waveform).await
    }
}

async fn decode_span16_tail<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_16]>>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let _x2: Signal<Rows2_16, Third> = block_causal_split::<
        Rows1_16,
        Rows2_16,
        Second,
        Third,
        Phased2,
        Tile128,
        Tile1280,
        Tile1280,
        32,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block2,
        (&framed.second_b, &framed.third, &framed.third_b),
    )
    .await?;
    let _x3: Signal<Rows3_16, Fourth> = block_causal_split::<
        Rows2_16,
        Rows3_16,
        Third,
        Fourth,
        Phased3,
        Tile640,
        Tile5120,
        Tile5120,
        40,
        8,
        20,
        80,
        80,
        CL,
    >(
        device,
        &waveform.block3,
        (&framed.third_b, &framed.fourth, &framed.fourth_b),
    )
    .await?;
    let _x4: Signal<Rows4_16, Fifth> = block_causal_full::<
        Rows3_16,
        Rows4_16,
        Fourth,
        Fifth,
        Phased4,
        Tile5120,
        Tile15360,
        Tile15360,
        80,
        6,
        20,
        60,
        120,
        CL,
    >(
        device,
        &waveform.block4,
        (&framed.fourth_b, &framed.fifth, &framed.fifth_b),
    )
    .await?;
    output_generic::<Rows4_16, CL>(device, waveform).await
}

/// 4-PE 6-frame waveform decoder (`Latents6 = 24 -> 11,520` live samples inside a 1-wave
/// `Rows4_8 = 15,360` output buffer = 4 halo + up to 2 output frames, or ctx=0 + up to 6 frames).
async fn decode_span6_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x6: Signal<Latents6, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_8]>> {
    run_waveform_span_pe4!(WaveformSpan6Pe4, device, waveform, &x6)
}

/// 4-PE 8-frame waveform decoder (`Latents8 = 32 -> Rows4_8 = 15,360` samples = 4 halo + up to 4
/// output frames, or ctx=0 + up to 8 frames).
async fn decode_span8_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x8: Signal<Latents8, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_8]>> {
    run_waveform_span_pe4!(WaveformSpan8Pe4, device, waveform, &x8)
}

/// 4-PE 16-frame waveform decoder taking an exact `[64, 1536]` latent slice (`SPAN16` frames).
async fn decode_span16_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x16: Signal<Latents16, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_16]>> {
    run_waveform_span_pe4!(WaveformSpan16Pe4, device, waveform, &x16)
}

/// 4-PE 24-frame waveform decoder (`Latents24 = 96 -> 46,080` live samples inside a 1-wave
/// `Rows4 = 61,440` output buffer = e.g. 4x(4+1..2) quad or 3x(4+4) triple packed clips).
async fn decode_span24_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x24: Signal<Latents24, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4]>> {
    run_waveform_span_pe4!(WaveformSpan24Pe4, device, waveform, &x24)
}

/// 4-PE 48-frame waveform decoder (`Latents48 = 192 -> 92,160` live samples inside a 2-wave
/// `Rows4_64 = 122,880` output buffer), closing the 32->64 cliff for `4x(4+8)=48f` and `2x(4+16)=40f`.
async fn decode_span48_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x48: Signal<Latents48, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_64]>> {
    run_waveform_span_pe4!(WaveformSpan48Pe4, device, waveform, &x48)
}

/// 4-PE 80-frame waveform decoder (`Latents80 = 320 -> 153,600` live samples inside a 3-wave
/// `Rows4_96 = 184,320` output buffer) for single throughput clips `new=61..76` or packed pairs.
async fn decode_span80_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x80: Signal<Latents80, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_96]>> {
    run_waveform_span_pe4!(WaveformSpan80Pe4, device, waveform, &x80)
}

/// 4-PE 96-frame waveform decoder (`Latents96 = 384 -> Rows4_96 = 184,320` live samples, 3 waves
/// of 256 slices) for single throughput clips `new=77..92` or packed `2x40..44` pairs.
async fn decode_span96_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x96: Signal<Latents96, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_96]>> {
    run_waveform_span_pe4!(WaveformSpan96Pe4, device, waveform, &x96)
}

/// Decodes the first 16 frames of a 32-frame latent slice `[128, 1536]` through `block1..4` and
/// `output` into `[256, 128]` samples (`30,720` live samples = 4 halo + up to 12 output frames).
pub async fn decode_span16(
    device: &mut Device,
    waveform: &Waveform,
    x: Signal<Latents32, First>,
) -> io::Result<HbmTensor<bf16, Chip, m![Rows4_16]>> {
    let framed = &waveform.framed;
    if device.topology().pes == 4 {
        let bytes16 = Latents16::SIZE * First::SIZE * size_of::<bf16>();
        let x16: Signal<Latents16, First> = alias(&x.into_buffer(), 0..bytes16)?;
        decode_span16_pe4(device, waveform, x16).await
    } else {
        snake_packed_framed::<Latents32, First>(
            device,
            &waveform.block1.snake,
            &x,
            (&framed.first, LEAD),
        )?;
        convolve_windows_into::<Latents32, First, Phased1, Second, 2>(
            device,
            &framed.first,
            &waveform.block1.transpose,
            [LEAD, LEAD - 1],
            &framed.second,
        )?;
        let _x1: Signal<Rows1_16, Second> =
            run_units_full::<Rows1_16, Second, Tile256, Tile256, 8, 32, 64, 128, 2>(
                device,
                &waveform.block1.units,
                (&framed.second, &framed.second_b),
            )
            .await?;
        decode_span16_tail::<2>(device, waveform).await
    }
}

async fn upsample_and_convolve64_buf_cl<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents64, First>>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let [first, second] = &waveform.upsample;
    let row_bytes = Latent::SIZE * size_of::<bf16>();
    let sliced: Signal<Frames64, Latent> = alias(
        x_buf,
        up_start * row_bytes..(up_start + UP_SPAN) * row_bytes,
    )?;
    let x: Signal<Twice64, Latent> = upsample_into::<Frames64, Twice64, Tile32, Tile32, CL>(
        device,
        first,
        &framed.twice,
        None,
        &sliced,
    )
    .await?;
    let _x: Signal<Latents64, Latent> = upsample_into::<Twice64, Latents64, Tile64, Tile32, CL>(
        device,
        second,
        &framed.latents,
        Some(&framed.conv0),
        &x,
    )
    .await?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    causal_dense::<Latents64, Latent, First, Tap7, Tile32, TAPS, CL>(
        device,
        &framed.conv0,
        &waveform.conv,
        starts,
    )
    .await
}

/// Runs `upsample` (2x, 2x) and `decoder.0.conv` on a 64-frame causal slice `up_start..up_start+64`
/// of the 128-frame transformer latents buffer, returning `[256, 1536]` with zero `place[64]` copies.
async fn upsample_and_convolve64_buf(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents64, First>> {
    if device.topology().pes == 4 {
        let row_bytes = Latent::SIZE * size_of::<bf16>();
        let sliced: Signal<Frames64, Latent> = alias(
            x_buf,
            up_start * row_bytes..(up_start + UP_SPAN) * row_bytes,
        )?;
        run_upsample_conv_pe4::<
            Frames64,
            Twice64,
            Latents64,
            Tile32,
            Tile32,
            Tile64,
            Tile64,
            Tile32,
            Tile128,
            32,
            64,
            64,
            128,
            32,
            64,
        >(device, waveform, &sliced)
        .await
    } else {
        upsample_and_convolve64_buf_cl::<2>(device, waveform, x_buf, up_start).await
    }
}

async fn upsample_and_convolve80_buf_cl<const CL: usize>(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents80, First>>
where
    Cl<CL>: ClusterRunner,
{
    let framed = &waveform.framed;
    let [first, second] = &waveform.upsample;
    let row_bytes = Latent::SIZE * size_of::<bf16>();
    let sliced: Signal<Frames80, Latent> = alias(
        x_buf,
        up_start * row_bytes..(up_start + UP_SPAN80) * row_bytes,
    )?;
    let x: Signal<Twice80, Latent> = upsample_into::<Frames80, Twice80, Tile40, Tile40, CL>(
        device,
        first,
        &framed.twice,
        None,
        &sliced,
    )
    .await?;
    let _x: Signal<Latents80, Latent> = upsample_into::<Twice80, Latents80, Tile80, Tile40, CL>(
        device,
        second,
        &framed.latents,
        Some(&framed.conv0),
        &x,
    )
    .await?;
    let starts: [usize; TAPS] = core::array::from_fn(|tap| LEAD - (TAPS - 1 - tap));
    causal_dense::<Latents80, Latent, First, Tap7, Tile32, TAPS, CL>(
        device,
        &framed.conv0,
        &waveform.conv,
        starts,
    )
    .await
}

/// Runs `upsample` (2x, 2x) and `decoder.0.conv` on an 80-frame causal slice
/// `up_start..up_start+80` (12 halo + up to 68 output frames, covering `ctx=16, chunk=60` without
/// falling back to the 128-frame path), returning `[320, 1536]`.
async fn upsample_and_convolve80_buf(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents80, First>> {
    if device.topology().pes == 4 {
        let row_bytes = Latent::SIZE * size_of::<bf16>();
        let sliced: Signal<Frames80, Latent> = alias(
            x_buf,
            up_start * row_bytes..(up_start + UP_SPAN80) * row_bytes,
        )?;
        run_upsample_conv_pe4::<
            Frames80,
            Twice80,
            Latents80,
            Tile40,
            Tile40,
            Tile80,
            Tile80,
            Tile40,
            Tile160,
            40,
            80,
            80,
            160,
            40,
            80,
        >(device, waveform, &sliced)
        .await
    } else {
        upsample_and_convolve80_buf_cl::<2>(device, waveform, x_buf, up_start).await
    }
}

/// Runs `upsample` (2x, 2x) and `decoder.0.conv` on a 16-frame causal slice `up_start..up_start+16`
/// on 4-PE (`CL = 1`), returning `[64, 1536]` (12 halo + up to 4 output frames).
async fn upsample_and_convolve16_buf_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents16, First>> {
    let row_bytes = Latent::SIZE * size_of::<bf16>();
    let sliced: Signal<Frames16, Latent> = alias(
        x_buf,
        up_start * row_bytes..(up_start + UP_SPAN16) * row_bytes,
    )?;
    run_upsample_conv_pe4::<
        Frames16,
        Twice16,
        Latents16,
        Tile16,
        Tile32,
        Tile16,
        Tile32,
        Tile32,
        Tile32,
        16,
        32,
        32,
        64,
        8,
        16,
    >(device, waveform, &sliced)
    .await
}

/// Runs `upsample` (2x, 2x) and `decoder.0.conv` on a 32-frame causal slice `up_start..up_start+32`
/// on 4-PE (`CL = 1`), returning `[128, 1536]`.
async fn upsample_and_convolve32_buf_pe4(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    up_start: usize,
) -> io::Result<Signal<Latents32, First>> {
    let row_bytes = Latent::SIZE * size_of::<bf16>();
    let sliced: Signal<Frames32, Latent> = alias(
        x_buf,
        up_start * row_bytes..(up_start + UP_SPAN32) * row_bytes,
    )?;
    run_upsample_conv_pe4::<
        Frames32,
        Twice32,
        Latents32,
        Tile32,
        Tile32,
        Tile32,
        Tile64,
        Tile32,
        Tile64,
        32,
        64,
        64,
        128,
        16,
        32,
    >(device, waveform, &sliced)
    .await
}

/// Decodes an `in_frames`-frame latent buffer (`32` or `128`) into samples for frames
/// `from_frame..to_frame` using the smallest fitting upsample/conv span (`16`, `32`, `64`, `80`,
/// or `128`) and waveform span (`8`, `16`, `32`, `64`).
async fn decode_range_buf_in(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    in_frames: usize,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    if from_frame >= to_frame {
        return Ok(Vec::new());
    }
    let is_pe4 = device.topology().pes == 4;
    let up_start16 = if from_frame < HALO_UP {
        0
    } else {
        (from_frame - HALO_UP).min(in_frames.saturating_sub(UP_SPAN16))
    };
    let up_start32 = if from_frame < HALO_UP {
        0
    } else {
        (from_frame - HALO_UP).min(in_frames.saturating_sub(UP_SPAN32))
    };
    let (latents_buf, buf_frames, local_from, local_to) = if is_pe4
        && in_frames >= UP_SPAN16
        && to_frame <= up_start16 + UP_SPAN16
    {
        let latents = upsample_and_convolve16_buf_pe4(device, waveform, x_buf, up_start16).await?;
        (
            latents.into_buffer(),
            UP_SPAN16,
            from_frame - up_start16,
            to_frame - up_start16,
        )
    } else if is_pe4 && in_frames >= UP_SPAN32 && to_frame <= up_start32 + UP_SPAN32 {
        let latents = upsample_and_convolve32_buf_pe4(device, waveform, x_buf, up_start32).await?;
        (
            latents.into_buffer(),
            UP_SPAN32,
            from_frame - up_start32,
            to_frame - up_start32,
        )
    } else {
        let up_start64 = if from_frame < HALO_UP {
            0
        } else {
            (from_frame - HALO_UP).min(in_frames.saturating_sub(UP_SPAN))
        };
        let up_start80 = if from_frame < HALO_UP {
            0
        } else {
            (from_frame - HALO_UP).min(in_frames.saturating_sub(UP_SPAN80))
        };
        if in_frames >= UP_SPAN && to_frame <= up_start64 + UP_SPAN {
            let latents = upsample_and_convolve64_buf(device, waveform, x_buf, up_start64).await?;
            (
                latents.into_buffer(),
                UP_SPAN,
                from_frame - up_start64,
                to_frame - up_start64,
            )
        } else if in_frames >= UP_SPAN80 && to_frame <= up_start80 + UP_SPAN80 {
            let latents = upsample_and_convolve80_buf(device, waveform, x_buf, up_start80).await?;
            (
                latents.into_buffer(),
                UP_SPAN80,
                from_frame - up_start80,
                to_frame - up_start80,
            )
        } else {
            let x: Signal<Frames, Latent> = alias(x_buf, ..)?;
            let latents = upsample_and_convolve(device, waveform, &x).await?;
            (latents.into_buffer(), FRAMES, from_frame, to_frame)
        }
    };
    decode_latents_range(
        device,
        waveform,
        &latents_buf,
        buf_frames,
        local_from,
        local_to,
    )
    .await
}

/// Decodes a 128-frame latent buffer into samples for frames `from_frame..to_frame` using the
/// smallest fitting upsample/conv span (`32`, `64`, `80`, or `128`) and waveform span (`8`, `16`,
/// `32`, `64`).
async fn decode_range_buf(
    device: &mut Device,
    waveform: &Waveform,
    x_buf: &HbmBuffer,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    decode_range_buf_in(device, waveform, x_buf, FRAMES, from_frame, to_frame).await
}

/// Decodes a 128-frame latent sequence into samples for frames `from_frame..to_frame`.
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
    let latents = upsample_and_convolve(device, waveform, x).await?;
    decode_latents_range(
        device,
        waveform,
        &latents.into_buffer(),
        FRAMES,
        from_frame,
        to_frame,
    )
    .await
}

/// Decodes `local_from..local_to` from an already-upsampled `[buf_frames * 4, First]` latent buffer.
async fn decode_latents_range(
    device: &mut Device,
    waveform: &Waveform,
    latents_buf: &HbmBuffer,
    buf_frames: usize,
    local_from: usize,
    local_to: usize,
) -> io::Result<Vec<f32>> {
    if local_from >= local_to {
        return Ok(Vec::new());
    }
    let is_pe4 = device.topology().pes == 4;
    let frame_bytes = 4 * First::SIZE * size_of::<bf16>();
    let span6_bytes = SPAN6 * frame_bytes;
    let span8_bytes = SPAN8 * frame_bytes;
    let span16_bytes = SPAN16 * frame_bytes;
    let span24_bytes = SPAN24 * frame_bytes;
    let span32_bytes = SPAN * frame_bytes;
    let span48_bytes = SPAN48 * frame_bytes;
    let span64_bytes = SPAN64 * frame_bytes;
    let span80_bytes = SPAN80 * frame_bytes;
    let span96_bytes = SPAN96 * frame_bytes;
    let mut samples = Vec::with_capacity((local_to - local_from) * SAMPLES);
    let mut cursor = local_from;
    while cursor < local_to {
        let remaining = local_to - cursor;
        let start6 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN6));
        let use_span6 = is_pe4
            && buf_frames >= SPAN6
            && (cursor < HALO || cursor - start6 >= HALO)
            && local_to - start6 <= SPAN6;
        let start8 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN8));
        let use_span8 = !use_span6
            && is_pe4
            && buf_frames >= SPAN8
            && (cursor < HALO || cursor - start8 >= HALO)
            && local_to - start8 <= SPAN8;
        let span16_need = if is_pe4 { SPAN16 } else { SPAN };
        let start16 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(span16_need));
        let use_span16 = !use_span6
            && !use_span8
            && buf_frames >= span16_need
            && (cursor < HALO || cursor - start16 >= HALO)
            && local_to - start16 <= SPAN16;
        let start24 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN24));
        let use_span24 = !use_span6
            && !use_span8
            && !use_span16
            && is_pe4
            && buf_frames >= SPAN24
            && (cursor < HALO || cursor - start24 >= HALO)
            && local_to - start24 <= SPAN24;
        let start32 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN));
        let use_span32 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && buf_frames >= SPAN
            && (cursor < HALO || cursor - start32 >= HALO)
            && local_to - start32 <= SPAN;
        let start48 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN48));
        let use_span48 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && is_pe4
            && buf_frames >= SPAN48
            && (cursor < HALO || cursor - start48 >= HALO)
            && local_to - start48 <= SPAN48;
        let start64 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN64));
        let use_span64_fit = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && !use_span48
            && buf_frames >= SPAN64
            && (cursor < HALO || cursor - start64 >= HALO)
            && local_to - start64 <= SPAN64;
        let start80 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN80));
        // When `SPAN64` leaves `<= 4` frames (`SPAN6/8`), `SPAN64 + SPAN8` (~18.7 ms) beats
        // `SPAN80` (~19.5 ms); use `SPAN80` whenever `SPAN64` would otherwise need `SPAN16+`.
        let beats_span64_plus_tiny = buf_frames >= SPAN64
            && (cursor < HALO || cursor - start64 >= HALO)
            && local_to <= start64 + SPAN64 + 4;
        let use_span80 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && !use_span48
            && !use_span64_fit
            && !beats_span64_plus_tiny
            && is_pe4
            && buf_frames >= SPAN80
            && (cursor < HALO || cursor - start80 >= HALO)
            && local_to - start80 <= SPAN80;
        let start96 = cursor
            .saturating_sub(HALO)
            .min(buf_frames.saturating_sub(SPAN96));
        let use_span96 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && !use_span48
            && !use_span64_fit
            && !beats_span64_plus_tiny
            && !use_span80
            && is_pe4
            && buf_frames >= SPAN96
            && (cursor < HALO || cursor - start96 >= HALO)
            && (local_to - start96 <= SPAN96 || remaining > SPAN64 - HALO);
        let use_span64 = use_span64_fit
            || (!use_span6
                && !use_span8
                && !use_span16
                && !use_span24
                && !use_span32
                && !use_span48
                && !use_span80
                && !use_span96
                && remaining > SPAN - HALO
                && buf_frames >= SPAN64);
        let (start, end, wave): (usize, usize, Vec<bf16>) = if use_span6 {
            let start = start6;
            let end = local_to.min(start + SPAN6);
            let slice: Signal<Latents6, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span6_bytes,
            )?;
            let w = decode_span6_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span8 {
            let start = start8;
            let end = local_to.min(start + SPAN8);
            let slice: Signal<Latents8, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span8_bytes,
            )?;
            let w = decode_span8_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span16 {
            let start = start16;
            let end = local_to.min(start + SPAN16);
            let w = if is_pe4 {
                let slice: Signal<Latents16, First> = alias(
                    latents_buf,
                    start * frame_bytes..start * frame_bytes + span16_bytes,
                )?;
                decode_span16_pe4(device, waveform, slice)
                    .await?
                    .to_host::<m![Rows4_16]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec()
            } else {
                let slice: Signal<Latents32, First> = alias(
                    latents_buf,
                    start * frame_bytes..start * frame_bytes + span32_bytes,
                )?;
                decode_span16(device, waveform, slice)
                    .await?
                    .to_host::<m![Rows4_16]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec()
            };
            (start, end, w)
        } else if use_span24 {
            let start = start24;
            let end = local_to.min(start + SPAN24);
            let slice: Signal<Latents24, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span24_bytes,
            )?;
            let w = decode_span24_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span32 {
            let start = start32;
            let end = local_to.min(start + SPAN);
            let slice: Signal<Latents32, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span32_bytes,
            )?;
            let w = decode_span(device, waveform, slice)
                .await?
                .to_host::<m![Rows4]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span48 {
            let start = start48;
            let end = local_to.min(start + SPAN48);
            let slice: Signal<Latents48, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span48_bytes,
            )?;
            let w = decode_span48_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_64]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span64 {
            let start = if cursor < HALO {
                0
            } else {
                (cursor - HALO).min(buf_frames - SPAN64)
            };
            let end = local_to.min(start + SPAN64);
            let slice: Signal<Latents64, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span64_bytes,
            )?;
            let w = decode_span64(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_64]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span80 {
            let start = start80;
            let end = local_to.min(start + SPAN80);
            let slice: Signal<Latents80, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span80_bytes,
            )?;
            let w = decode_span80_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_96]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else if use_span96 {
            let start = start96;
            let end = local_to.min(start + SPAN96);
            let slice: Signal<Latents96, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span96_bytes,
            )?;
            let w = decode_span96_pe4(device, waveform, slice)
                .await?
                .to_host::<m![Rows4_96]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        } else {
            let start = if cursor < HALO {
                0
            } else {
                (cursor - HALO).min(buf_frames - SPAN)
            };
            let end = local_to.min(start + SPAN);
            let slice: Signal<Latents32, First> = alias(
                latents_buf,
                start * frame_bytes..start * frame_bytes + span32_bytes,
            )?;
            let w = decode_span(device, waveform, slice)
                .await?
                .to_host::<m![Rows4]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec();
            (start, end, w)
        };
        let lo = (cursor - start) * SAMPLES;
        let hi = (end - start) * SAMPLES;
        samples.extend(wave[lo..hi].iter().map(|sample| sample.to_f32()));
        cursor = end;
    }
    Ok(samples)
}

/// `rows` projected by `linear`, whose weight may be a call's own rows.
pub(super) async fn linear<R, In, Out, T>(
    device: &mut Device,
    linear: &Linear<In, Out, Chip, T>,
    rows: &Signal<R, In>,
) -> io::Result<Signal<R, Out>>
where
    R: AxisName + Send + Sync,
    In: AxisName + Send + Sync,
    Out: AxisName + Send + Sync,
    Linear<In, Out, Chip, T>: DeviceSend + Sync,
    T: core::borrow::Borrow<HbmTensor<bf16, Chip, m![Out, In]>>,
{
    Function::new(linear, forward)
        .forward(device, (), &mut (), rows)
        .await
}

/// The elementwise `op` of `a` and `b`.
pub(super) async fn combine<R, W, Op>(
    device: &mut Device,
    op: &Op,
    a: &Signal<R, W>,
    b: &Signal<R, W>,
) -> io::Result<Signal<R, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Op: DeviceSend
        + Sync
        + for<'x> furiosa_opt_models::Op<(&'x Signal<R, W>, &'x Signal<R, W>), Output = Signal<R, W>>,
{
    Function::new(op, forward)
        .forward(device, (), &mut (), (a, b))
        .await
}

/// The byte offsets a launch's picks gather, frame-major: frame `t`'s entry of codebook `g` lies at
/// row `2048 g + codes[t][g]` of the codebooks. The launch's frames past `codes` pick each first
/// entry.
pub fn offsets(codes: &[[i32; GROUPS]]) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    if codes.len() > FRAMES {
        return Err(invalid("a launch holds 128 frames"));
    }
    let row = Code::SIZE * size_of::<bf16>();
    let mut offsets = vec![0; FRAMES * GROUPS];
    for (frame, entries) in codes.iter().enumerate() {
        for (group, &code) in entries.iter().enumerate() {
            let code = usize::try_from(code)
                .ok()
                .filter(|&code| code < ENTRIES)
                .ok_or_else(|| invalid("a code lies outside its codebook"))?;
            let at = (group * ENTRIES + code) * row;
            offsets[frame * GROUPS + group] =
                i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
        }
    }
    for (at, offset) in offsets.iter_mut().enumerate().skip(codes.len() * GROUPS) {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    Ok(offsets)
}

/// Each frame's entries of the codebooks the `offsets` pick, summed through `output_proj`.
pub async fn quantize(
    device: &mut Device,
    front: &Front,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
) -> io::Result<Signal<Frames, Quantized>> {
    if device.topology().pes == 4 {
        let q = front
            .quantize_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE quantize_pe4 weights not loaded"))?;
        let launch = QuantizeLaunchPe4 {
            codebooks: &front.codebooks,
            quantize: q,
        };
        Function::new(launch, forward_pe4)
            .forward(device, (), &mut (), offsets)
            .await
    } else {
        let launch = QuantizeLaunch {
            codebooks: &front.codebooks,
            quantize: &front.quantize,
        };
        Function::new(launch, forward)
            .forward(device, (), &mut (), offsets)
            .await
    }
}

/// Each frame's entries of the codebooks the `offsets` pick, summed through `output_proj`,
/// written directly at `LEAD` in `front.framed` (eliminating `place[64]`).
async fn quantize_into_framed(
    device: &mut Device,
    front: &Front,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
) -> io::Result<()> {
    let mut dst: Signal<Frames, Quantized> = window(&front.framed, LEAD)?;
    if device.topology().pes == 4 {
        let q = front
            .quantize_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE quantize_pe4 weights not loaded"))?;
        let launch = QuantizeLaunchPe4 {
            codebooks: &front.codebooks,
            quantize: q,
        };
        Function::new(launch, forward_pe4).forward_into(device, (), &mut (), offsets, &mut dst)?;
    } else {
        let launch = QuantizeLaunch {
            codebooks: &front.codebooks,
            quantize: &front.quantize,
        };
        Function::new(launch, forward).forward_into(device, (), &mut (), offsets, &mut dst)?;
    }
    Ok(())
}

/// Runs `pre_conv` over rows already placed at `LEAD` in `front.framed`.
async fn pre_conv_framed(device: &mut Device, front: &Front) -> io::Result<Signal<Frames, Latent>> {
    if device.topology().pes == 4 {
        let conv = front
            .pre_conv_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
        let starts = [LEAD - 2, LEAD - 1, LEAD];
        causal_dense::<Frames, Quantized, Latent, Tap3, Tile64, 3, 1>(
            device,
            &front.framed,
            conv,
            starts,
        )
        .await
    } else {
        causal::<Frames, _, _, 3>(device, &front.framed, &front.pre_conv, (LEAD, 1)).await
    }
}

/// `pre_conv` of the quantized rows `x`.
pub async fn convolve_codes(
    device: &mut Device,
    front: &Front,
    x: Signal<Frames, Quantized>,
) -> io::Result<Signal<Frames, Latent>> {
    frame(device, &front.framed, LEAD, x)?;
    pre_conv_framed(device, front).await
}

/// The rows `keys` times each head's mask of `masks`, the head's block of `buffer`, one after
/// another: the block-diagonal keys, a launch a head. Used by `speech/encoder.rs`.
pub(super) fn masked<R, W, Stacked, const HEADS: usize>(
    device: &mut Device,
    masks: &[Signal<R, W>; HEADS],
    keys: &HbmBuffer,
    buffer: &HbmBuffer,
) -> io::Result<Signal<Stacked, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Stacked: AxisName,
{
    const { assert!(Stacked::SIZE == HEADS * R::SIZE) };
    let bytes = R::SIZE * W::SIZE * size_of::<bf16>();
    let keys: Signal<R, W> = alias(keys, ..)?;
    let function = Function::new(&Multiply, forward);
    for (head, mask) in masks.iter().enumerate() {
        let mut block: Signal<R, W> = alias(buffer, head * bytes..(head + 1) * bytes)?;
        function.forward_into(device, (), &mut (), (&keys, mask), &mut block)?;
    }
    alias(buffer, ..)
}

/// `norm` of `x` launched into each block of `buffer` in turn, `Stacked / R` blocks: as many copies
/// of the rows as a launch of the norm a block, with no copy between. Used by `speech/encoder.rs`.
pub(super) fn norm_blocks<N, F, R, W, Stacked>(
    norm: &Function<N, F>,
    device: &mut Device,
    x: &Signal<R, W>,
    buffer: &HbmBuffer,
) -> io::Result<Signal<Stacked, W>>
where
    R: AxisName + Send + Sync,
    W: AxisName + Send + Sync,
    Stacked: AxisName,
    N: DeviceSend
        + for<'x> furiosa_opt_models::Module<&'x Signal<R, W>, (), &'x mut (), Output = Signal<R, W>>
        + Sync,
    F: Copy
        + Sync
        + for<'d, 'm, 'x, 's> DeviceFn<
            (&'d mut Device, &'m N, (), &'s mut (), &'x Signal<R, W>),
            Output = Signal<R, W>,
        >,
{
    const { assert!(Stacked::SIZE.is_multiple_of(R::SIZE)) };
    let bytes = R::SIZE * W::SIZE * size_of::<bf16>();
    for block in 0..Stacked::SIZE / R::SIZE {
        let mut rows: Signal<R, W> = alias(buffer, block * bytes..(block + 1) * bytes)?;
        norm.forward_into(device, (), &mut (), x, &mut rows)?;
    }
    alias(buffer, ..)
}

/// `pre_transformer` of the latent rows `x`: all 8 layers + input/output projections in one
/// single device launch via [`PreTransformerPacked`] (or [`PreTransformerPackedPe4`] on 4-PE).
pub async fn transform(
    device: &mut Device,
    front: &Front,
    x: &Signal<Frames, Latent>,
) -> io::Result<Signal<Frames, Latent>> {
    if device.topology().pes == 4 {
        let launch = PreTransformerPackedPe4::single(&front.transformer);
        Function::new(launch, forward_pe4)
            .forward(device, (), &mut (), x)
            .await
    } else {
        Function::new(PreTransformerPacked::single(&front.transformer), forward)
            .forward(device, (), &mut (), x)
            .await
    }
}

/// Byte offsets for a 32-frame solo launch (`Picks32 = 512`).
fn offsets32(codes: &[[i32; GROUPS]]) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    if codes.len() > FRAMES32 {
        return Err(invalid("a 32-frame launch holds at most 32 frames"));
    }
    let row = Code::SIZE * size_of::<bf16>();
    let mut offsets = vec![0; FRAMES32 * GROUPS];
    for (frame, entries) in codes.iter().enumerate() {
        for (group, &code) in entries.iter().enumerate() {
            let code = usize::try_from(code)
                .ok()
                .filter(|&code| code < ENTRIES)
                .ok_or_else(|| invalid("a code lies outside its codebook"))?;
            let at = (group * ENTRIES + code) * row;
            offsets[frame * GROUPS + group] =
                i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
        }
    }
    for (at, offset) in offsets.iter_mut().enumerate().skip(codes.len() * GROUPS) {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    Ok(offsets)
}

async fn synthesize_range32_pe4(
    device: &mut Device,
    codec: &Codec,
    offsets: &HbmTensor<i32, Chip, m![Picks32]>,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    let q = codec
        .front
        .quantize_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE quantize_pe4 weights not loaded"))?;
    let mut dst: Signal<Frames32, Quantized> = window(&codec.front.framed, LEAD)?;
    let q_launch = QuantizeLaunch32Pe4 {
        codebooks: &codec.front.codebooks,
        quantize: q,
    };
    Function::new(q_launch, forward_pe4).forward_into(device, (), &mut (), offsets, &mut dst)?;
    let pre_conv = codec
        .front
        .pre_conv_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
    let starts = [LEAD - 2, LEAD - 1, LEAD];
    let latent = causal_dense::<Frames32, Quantized, Latent, Tap3, Tile32, 3, 1>(
        device,
        &codec.front.framed,
        pre_conv,
        starts,
    )
    .await?;
    let latent = Function::new(PreTransformer32Pe4(&codec.front.transformer), forward_pe4)
        .forward(device, (), &mut (), &latent)
        .await?;
    decode_range_buf_in(
        device,
        &codec.waveform,
        &latent.into_buffer(),
        FRAMES32,
        from_frame,
        to_frame,
    )
    .await
}

/// Byte offsets for a 64-frame solo launch (`Picks64 = 1024`).
fn offsets64(codes: &[[i32; GROUPS]]) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    if codes.len() > FRAMES64 {
        return Err(invalid("a 64-frame launch holds at most 64 frames"));
    }
    let row = Code::SIZE * size_of::<bf16>();
    let mut offsets = vec![0; FRAMES64 * GROUPS];
    for (frame, entries) in codes.iter().enumerate() {
        for (group, &code) in entries.iter().enumerate() {
            let code = usize::try_from(code)
                .ok()
                .filter(|&code| code < ENTRIES)
                .ok_or_else(|| invalid("a code lies outside its codebook"))?;
            let at = (group * ENTRIES + code) * row;
            offsets[frame * GROUPS + group] =
                i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
        }
    }
    for (at, offset) in offsets.iter_mut().enumerate().skip(codes.len() * GROUPS) {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    Ok(offsets)
}

fn pre_conv_slice_pe4<R, Tile>(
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
    let starts = [start - 2, start - 1, start];
    let windows: [Signal<R, Quantized>; 3] = (starts.iter())
        .map(|&s| window::<R, Quantized>(framed, s))
        .collect::<io::Result<Vec<_>>>()?
        .try_into()
        .map_err(|_| io::Error::other("a window a tap"))?;
    let launch = CausalLaunch::<Quantized, Latent, Tap3, Tile, 3, 1> {
        conv,
        tile: PhantomData,
    };
    Cl::<1>::run_into(device, launch, &windows, dst)
}

async fn synthesize_range64_pe4(
    device: &mut Device,
    codec: &Codec,
    offsets: &HbmTensor<i32, Chip, m![Picks64]>,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    let q = codec
        .front
        .quantize_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE quantize_pe4 weights not loaded"))?;
    let mut dst: Signal<Frames64, Quantized> = window(&codec.front.framed, LEAD)?;
    let q_launch = QuantizeLaunch64Pe4 {
        codebooks: &codec.front.codebooks,
        quantize: q,
    };
    Function::new(q_launch, forward_pe4).forward_into(device, (), &mut (), offsets, &mut dst)?;
    let pre_conv = codec
        .front
        .pre_conv_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
    let starts = [LEAD - 2, LEAD - 1, LEAD];
    let latent = causal_dense::<Frames64, Quantized, Latent, Tap3, Tile64, 3, 1>(
        device,
        &codec.front.framed,
        pre_conv,
        starts,
    )
    .await?;
    let latent = Function::new(
        PreTransformer64PackedPe4::single(&codec.front.transformer),
        forward_pe4,
    )
    .forward(device, (), &mut (), &latent)
    .await?;
    decode_range_buf_in(
        device,
        &codec.waveform,
        &latent.into_buffer(),
        FRAMES64,
        from_frame,
        to_frame,
    )
    .await
}

/// Runs `front` (`quantize -> pre_conv -> pre_transformer`) and decodes frames
/// `from_frame..to_frame` into host FP32 samples.
pub async fn synthesize_range(
    device: &mut Device,
    codec: &Codec,
    offsets: &HbmTensor<i32, Chip, m![Picks]>,
    from_frame: usize,
    to_frame: usize,
) -> io::Result<Vec<f32>> {
    quantize_into_framed(device, &codec.front, offsets).await?;
    let latent = pre_conv_framed(device, &codec.front).await?;
    let latent = transform(device, &codec.front, &latent).await?;
    decode_range_buf(
        device,
        &codec.waveform,
        &latent.into_buffer(),
        from_frame,
        to_frame,
    )
    .await
}

/// Frames before a launch's new frames that it decodes again for their samples' context: the
/// transformer's sliding window. A launch's first frames depend on much more than the 25 frames of
/// Transformers' `chunked_decode`, whose 300-frame chunks rarely need them: with 25 the frames
/// after a boundary keep a cosine of 0.2 to 0.97 of the whole decode's samples, with 72 above 0.95.
pub const CONTEXT: usize = SLIDING;

/// Codes of any count as their samples, [`SAMPLES`] a frame on the host: launches of the next
/// `FRAMES - CONTEXT` frames, each after the up to [`CONTEXT`] frames before them, whose samples
/// it leaves out.
pub async fn speak(
    device: &mut Device,
    codec: &Codec,
    codes: &[[i32; GROUPS]],
) -> io::Result<Vec<f32>> {
    speak_with_context(device, codec, codes, 0).await
}

/// Same as [`speak`], but skips waveform synthesis for the leading `skip` context frames (which
/// still flow through `front` for transformer sliding-window context and up to [`HALO`] frames for
/// exact causal waveform continuity).
pub async fn speak_with_context(
    device: &mut Device,
    codec: &Codec,
    codes: &[[i32; GROUPS]],
    skip: usize,
) -> io::Result<Vec<f32>> {
    let start_at = skip.min(codes.len());
    let mut samples = Vec::with_capacity((codes.len() - start_at) * SAMPLES);
    let mut start = start_at;
    while start < codes.len() {
        let context = start.min(CONTEXT);
        let end = codes.len().min(start + FRAMES - context);
        let chunk_codes = &codes[start - context..end];
        let chunk = if device.topology().pes == 4 && chunk_codes.len() <= FRAMES32 {
            let offs = offsets32(chunk_codes)?;
            let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
            let offs_t: HbmTensor<i32, Chip, m![Picks32]> = HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .try_into()
                .map_err(io::Error::other)?;
            synthesize_range32_pe4(device, codec, &offs_t, context, context + (end - start)).await?
        } else if device.topology().pes == 4 && chunk_codes.len() <= FRAMES64 {
            let offs = offsets64(chunk_codes)?;
            let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
            let offs_t: HbmTensor<i32, Chip, m![Picks64]> = HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .try_into()
                .map_err(io::Error::other)?;
            synthesize_range64_pe4(device, codec, &offs_t, context, context + (end - start)).await?
        } else {
            let offsets = offsets(chunk_codes)?;
            let bytes: Vec<u8> = offsets
                .iter()
                .flat_map(|offset| offset.to_le_bytes())
                .collect();
            let offsets: HbmTensor<i32, Chip, m![Picks]> = HostBufferSlice::from(&bytes[..])
                .to_hbm(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .try_into()
                .map_err(io::Error::other)?;
            synthesize_range(device, codec, &offsets, context, context + (end - start)).await?
        };
        samples.extend(chunk);
        start = end;
    }
    Ok(samples)
}

#[derive(Clone, Copy)]
struct PackedWindow {
    slot: usize,
    start_global: usize,
    from_offset: usize,
    live_frames: usize,
    win_len: usize,
}

/// Decodes a set of independent clip windows from an already-upsampled `[latents_frames * 4, First]`
/// buffer by packing them back-to-back into the fewest smallest-span (`SPAN8`, `SPAN16`, `SPAN`,
/// `SPAN64`) waveform launches. Any clip with `from_offset < HALO` MUST be first (`slot == 0`) so
/// it sits at offset 0 of the first packed launch and sees exact `LEAD` zero rows.
async fn decode_packed_windows(
    device: &mut Device,
    waveform: &Waveform,
    latents_buf: &HbmBuffer,
    latents_frames: usize,
    windows: &[PackedWindow],
    n_slots: usize,
) -> io::Result<Vec<Vec<f32>>> {
    let mut out = vec![Vec::new(); n_slots];
    let active: Vec<PackedWindow> = windows
        .iter()
        .copied()
        .filter(|w| w.live_frames > 0 && w.win_len > 0)
        .collect();
    if active.is_empty() {
        return Ok(out);
    }
    let is_pe4 = device.topology().pes == 4;
    let frame_bytes = 4 * First::SIZE * size_of::<bf16>();
    let max_span = if is_pe4 { SPAN96 } else { SPAN64 };

    // Greedily partition `active` into groups whose summed window length fits in `max_span`.
    let mut cursor = 0;
    while cursor < active.len() {
        let mut group_end = cursor;
        let mut total_w = 0;
        while group_end < active.len() {
            let next_w = active[group_end].win_len;
            if group_end > cursor && total_w + next_w > max_span {
                break;
            }
            if next_w > max_span {
                break;
            }
            total_w += next_w;
            group_end += 1;
        }
        if group_end == cursor {
            // Single window exceeds `max_span`; fall back to `decode_latents_range`.
            let w = active[cursor];
            let from = w.start_global + w.from_offset;
            out[w.slot] = decode_latents_range(
                device,
                waveform,
                latents_buf,
                latents_frames,
                from,
                from + w.live_frames,
            )
            .await?;
            cursor += 1;
            continue;
        }
        let group = &active[cursor..group_end];
        if group.len() == 1
            && is_pe4
            && total_w > SPAN64
            && total_w <= SPAN64 + 4
            && latents_frames >= SPAN64
        {
            let w = group[0];
            let from = w.start_global + w.from_offset;
            out[w.slot] = decode_latents_range(
                device,
                waveform,
                latents_buf,
                latents_frames,
                from,
                from + w.live_frames,
            )
            .await?;
            cursor = group_end;
            continue;
        }
        let use_span6 = is_pe4 && total_w <= SPAN6;
        let use_span8 = !use_span6 && is_pe4 && total_w <= SPAN8;
        let use_span16 = !use_span6 && !use_span8 && total_w <= SPAN16;
        let use_span24 = !use_span6 && !use_span8 && !use_span16 && is_pe4 && total_w <= SPAN24;
        let use_span32 = !use_span6 && !use_span8 && !use_span16 && !use_span24 && total_w <= SPAN;
        let use_span48 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && is_pe4
            && total_w <= SPAN48;
        let use_span64 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && !use_span48
            && total_w <= SPAN64;
        let use_span80 = !use_span6
            && !use_span8
            && !use_span16
            && !use_span24
            && !use_span32
            && !use_span48
            && !use_span64
            && is_pe4
            && total_w <= SPAN80;
        let span_frames = if use_span6 {
            SPAN6
        } else if use_span8 {
            SPAN8
        } else if use_span16 && is_pe4 {
            SPAN16
        } else if use_span24 {
            SPAN24
        } else if use_span16 || use_span32 {
            SPAN
        } else if use_span48 {
            SPAN48
        } else if use_span64 {
            SPAN64
        } else if use_span80 {
            SPAN80
        } else {
            SPAN96
        };

        // Zero-copy alias `latents_buf` directly when `group.len() == 1` to eliminate HBM
        // allocation and `place_pe4` copies.
        let (input_buf, zero_copy_base): (HbmBuffer, Option<usize>) = if group.len() == 1 {
            let w = group[0];
            if w.start_global + span_frames <= latents_frames {
                let buf = latents_buf
                    .alias(
                        w.start_global * frame_bytes..(w.start_global + span_frames) * frame_bytes,
                    )
                    .map_err(io::Error::other)?;
                (buf, Some(w.start_global))
            } else if latents_frames >= span_frames && w.from_offset >= HALO {
                let shifted = latents_frames - span_frames;
                let buf = latents_buf
                    .alias(shifted * frame_bytes..latents_frames * frame_bytes)
                    .map_err(io::Error::other)?;
                (buf, Some(shifted))
            } else {
                let combined = HbmBuffer::alloc(device, span_frames * frame_bytes)
                    .map_err(io::Error::other)?;
                let mut srcs = Vec::with_capacity(2);
                let mut dsts = Vec::with_capacity(2);
                let bytes = w.win_len * frame_bytes;
                srcs.push(
                    latents_buf
                        .alias(w.start_global * frame_bytes..w.start_global * frame_bytes + bytes)
                        .map_err(io::Error::other)?,
                );
                dsts.push(combined.alias(0..bytes).map_err(io::Error::other)?);
                let pad_frames = span_frames - total_w;
                if pad_frames > 0 {
                    let pad_bytes = pad_frames * frame_bytes;
                    srcs.push(latents_buf.alias(0..pad_bytes).map_err(io::Error::other)?);
                    dsts.push(
                        combined
                            .alias(total_w * frame_bytes..span_frames * frame_bytes)
                            .map_err(io::Error::other)?,
                    );
                }
                copy(device, srcs.iter().zip(dsts.iter_mut()))?;
                (combined, None)
            }
        } else {
            let combined =
                HbmBuffer::alloc(device, span_frames * frame_bytes).map_err(io::Error::other)?;
            let mut srcs = Vec::with_capacity(group.len() + 1);
            let mut dsts = Vec::with_capacity(group.len() + 1);
            let mut dst_frame = 0;
            for w in group {
                let bytes = w.win_len * frame_bytes;
                srcs.push(
                    latents_buf
                        .alias(w.start_global * frame_bytes..w.start_global * frame_bytes + bytes)
                        .map_err(io::Error::other)?,
                );
                dsts.push(
                    combined
                        .alias(dst_frame * frame_bytes..(dst_frame + w.win_len) * frame_bytes)
                        .map_err(io::Error::other)?,
                );
                dst_frame += w.win_len;
            }
            let pad_frames = span_frames - total_w;
            if pad_frames > 0 {
                let pad_bytes = pad_frames * frame_bytes;
                srcs.push(latents_buf.alias(0..pad_bytes).map_err(io::Error::other)?);
                dsts.push(
                    combined
                        .alias(total_w * frame_bytes..span_frames * frame_bytes)
                        .map_err(io::Error::other)?,
                );
            }
            copy(device, srcs.iter().zip(dsts.iter_mut()))?;
            (combined, None)
        };

        let wave = if use_span6 {
            let slice6: Signal<Latents6, First> = alias(&input_buf, ..)?;
            decode_span6_pe4(device, waveform, slice6)
                .await?
                .to_host::<m![Rows4_8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span8 {
            let slice8: Signal<Latents8, First> = alias(&input_buf, ..)?;
            decode_span8_pe4(device, waveform, slice8)
                .await?
                .to_host::<m![Rows4_8]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span16 {
            if is_pe4 {
                let slice16: Signal<Latents16, First> = alias(&input_buf, ..)?;
                decode_span16_pe4(device, waveform, slice16)
                    .await?
                    .to_host::<m![Rows4_16]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec()
            } else {
                let slice32: Signal<Latents32, First> = alias(&input_buf, ..)?;
                decode_span16(device, waveform, slice32)
                    .await?
                    .to_host::<m![Rows4_16]>(&mut device.pdma)
                    .await
                    .map_err(io::Error::other)?
                    .into_vec()
            }
        } else if use_span24 {
            let slice24: Signal<Latents24, First> = alias(&input_buf, ..)?;
            decode_span24_pe4(device, waveform, slice24)
                .await?
                .to_host::<m![Rows4]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span32 {
            let slice32: Signal<Latents32, First> = alias(&input_buf, ..)?;
            decode_span(device, waveform, slice32)
                .await?
                .to_host::<m![Rows4]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span48 {
            let slice48: Signal<Latents48, First> = alias(&input_buf, ..)?;
            decode_span48_pe4(device, waveform, slice48)
                .await?
                .to_host::<m![Rows4_64]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span64 {
            let slice64: Signal<Latents64, First> = alias(&input_buf, ..)?;
            decode_span64(device, waveform, slice64)
                .await?
                .to_host::<m![Rows4_64]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else if use_span80 {
            let slice80: Signal<Latents80, First> = alias(&input_buf, ..)?;
            decode_span80_pe4(device, waveform, slice80)
                .await?
                .to_host::<m![Rows4_96]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        } else {
            let slice96: Signal<Latents96, First> = alias(&input_buf, ..)?;
            decode_span96_pe4(device, waveform, slice96)
                .await?
                .to_host::<m![Rows4_96]>(&mut device.pdma)
                .await
                .map_err(io::Error::other)?
                .into_vec()
        };

        if let Some(base_frame) = zero_copy_base {
            let w = group[0];
            let from_global = w.start_global + w.from_offset;
            let lo = (from_global - base_frame) * SAMPLES;
            let hi = (from_global - base_frame + w.live_frames) * SAMPLES;
            out[w.slot] = wave[lo..hi].iter().map(|s| s.to_f32()).collect();
        } else {
            let mut offset_frame = 0;
            for w in group {
                let lo = (offset_frame + w.from_offset) * SAMPLES;
                let hi = (offset_frame + w.from_offset + w.live_frames) * SAMPLES;
                out[w.slot] = wave[lo..hi].iter().map(|s| s.to_f32()).collect();
                offset_frame += w.win_len;
            }
        }
        cursor = group_end;
    }
    Ok(out)
}

/// Packs two independent clips (`a` at `[0..32)` and `b` at `[32..64)`) into one 64-frame
/// offset table for [`speak_pair_2x32_pe4`].
fn offsets_pair_2x32(a: &[[i32; GROUPS]], b: &[[i32; GROUPS]]) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    if a.len() > 32 || b.len() > 32 {
        return Err(invalid("2x32 pair clips must fit in [0..32) and [32..64)"));
    }
    let row = Code::SIZE * size_of::<bf16>();
    let mut out = vec![0; FRAMES64 * GROUPS];
    for (at, offset) in out.iter_mut().enumerate() {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    let mut write_clip = |base: usize, codes: &[[i32; GROUPS]]| -> io::Result<()> {
        for (frame, entries) in codes.iter().enumerate() {
            for (group, &code) in entries.iter().enumerate() {
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&code| code < ENTRIES)
                    .ok_or_else(|| invalid("a code lies outside its codebook"))?;
                let at = (group * ENTRIES + code) * row;
                out[(base + frame) * GROUPS + group] =
                    i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
            }
        }
        Ok(())
    };
    write_clip(0, a)?;
    write_clip(32, b)?;
    Ok(out)
}

/// Decodes two independent small clips (`a`: `<= 30` frames, `b`: `<= 32` frames with
/// `skip_b >= HALO_UP`) in a 64-frame 4-PE `quantize -> pre_conv -> PreTransformer2x32Pe4 ->
/// upsample_and_convolve64` pass, halving front+upsample vs 128-frame 2x64.
async fn speak_pair_2x32_pe4(
    device: &mut Device,
    codec: &Codec,
    (a, skip_a): (&[[i32; GROUPS]], usize),
    (b, skip_b): (&[[i32; GROUPS]], usize),
) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let offs = offsets_pair_2x32(a, b)?;
    let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
    let offsets_t: HbmTensor<i32, Chip, m![Picks64]> = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .try_into()
        .map_err(io::Error::other)?;
    let q = codec
        .front
        .quantize_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE quantize_pe4 weights not loaded"))?;
    let mut dst: Signal<Frames64, Quantized> = window(&codec.front.framed, LEAD)?;
    let q_launch = QuantizeLaunch64Pe4 {
        codebooks: &codec.front.codebooks,
        quantize: q,
    };
    Function::new(q_launch, forward_pe4).forward_into(device, (), &mut (), &offsets_t, &mut dst)?;
    let q_row = Quantized::SIZE * size_of::<bf16>();
    let zeros2 = codec
        .front
        .framed
        .alias(0..2 * q_row)
        .map_err(io::Error::other)?;
    let pre_conv = codec
        .front
        .pre_conv_pe4
        .as_ref()
        .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
    let latent: Signal<Frames64, Latent> = if a.len() <= 30 {
        let mut boundary = codec
            .front
            .framed
            .alias((LEAD + 30) * q_row..(LEAD + 32) * q_row)
            .map_err(io::Error::other)?;
        copy(device, [(&zeros2, &mut boundary)])?;
        let starts = [LEAD - 2, LEAD - 1, LEAD];
        causal_dense::<Frames64, Quantized, Latent, Tap3, Tile64, 3, 1>(
            device,
            &codec.front.framed,
            pre_conv,
            starts,
        )
        .await?
    } else {
        // Clip A uses rows 30..32: run `pre_conv(32)` on Clip A first, then zero `[30..32)`
        // before running `pre_conv(32)` on Clip B for bit-exact isolation.
        let l_row = Latent::SIZE * size_of::<bf16>();
        let latent_buf = HbmBuffer::alloc(device, FRAMES64 * l_row).map_err(io::Error::other)?;
        let mut dst_a: Signal<Frames32, Latent> = alias(&latent_buf, 0..FRAMES32 * l_row)?;
        pre_conv_slice_pe4::<Frames32, Tile32>(
            device,
            &codec.front.framed,
            pre_conv,
            LEAD,
            &mut dst_a,
        )?;
        let mut boundary = codec
            .front
            .framed
            .alias((LEAD + 30) * q_row..(LEAD + 32) * q_row)
            .map_err(io::Error::other)?;
        copy(device, [(&zeros2, &mut boundary)])?;
        let mut dst_b: Signal<Frames32, Latent> =
            alias(&latent_buf, FRAMES32 * l_row..FRAMES64 * l_row)?;
        pre_conv_slice_pe4::<Frames32, Tile32>(
            device,
            &codec.front.framed,
            pre_conv,
            LEAD + 32,
            &mut dst_b,
        )?;
        alias(&latent_buf, ..)?
    };
    let latent = Function::new(
        PreTransformer64PackedPe4::pair_2x32(&codec.front.transformer),
        forward_pe4,
    )
    .forward(device, (), &mut (), &latent)
    .await?;
    let latents_buf =
        upsample_and_convolve64_buf(device, &codec.waveform, &latent.into_buffer(), 0)
            .await?
            .into_buffer();
    let from_a = skip_a.min(a.len());
    let to_a = a.len();
    let start_a = from_a.saturating_sub(HALO);
    let from_b = skip_b.min(b.len());
    let to_b = b.len();
    let start_b_local = from_b.saturating_sub(HALO);
    let wins = [
        PackedWindow {
            slot: 0,
            start_global: start_a,
            from_offset: from_a - start_a,
            live_frames: to_a - from_a,
            win_len: to_a.saturating_sub(start_a),
        },
        PackedWindow {
            slot: 1,
            start_global: 32 + start_b_local,
            from_offset: from_b - start_b_local,
            live_frames: to_b - from_b,
            win_len: to_b.saturating_sub(start_b_local),
        },
    ];
    let mut waves =
        decode_packed_windows(device, &codec.waveform, &latents_buf, UP_SPAN, &wins, 2).await?;
    let wave_b = waves.pop().unwrap_or_default();
    let wave_a = waves.pop().unwrap_or_default();
    Ok((wave_a, wave_b))
}

/// Packs up to 4 independent clips (`[0..32)`, `[32..64)`, `[64..96)`, `[96..128)`) into one
/// 128-frame offset table for [`speak_quad_4x32`].
fn offsets_quad(
    slots: [Option<&[[i32; GROUPS]]>; 4],
    allow_full_slots: bool,
) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    let row = Code::SIZE * size_of::<bf16>();
    let mut out = vec![0; FRAMES * GROUPS];
    for (at, offset) in out.iter_mut().enumerate() {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    for (slot, maybe_codes) in slots.iter().enumerate() {
        let Some(codes) = maybe_codes else {
            continue;
        };
        let max_len = if allow_full_slots || slot == 3 {
            32
        } else {
            30
        };
        if codes.len() > max_len {
            return Err(invalid("4x32 quad slot exceeded max frame count"));
        }
        let base = slot * 32;
        for (frame, entries) in codes.iter().enumerate() {
            for (group, &code) in entries.iter().enumerate() {
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&code| code < ENTRIES)
                    .ok_or_else(|| invalid("a code lies outside its codebook"))?;
                let at = (group * ENTRIES + code) * row;
                out[(base + frame) * GROUPS + group] =
                    i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
            }
        }
    }
    Ok(out)
}

/// Decodes 3 or 4 independent clips packed into 128 frames (`[0..30)`, `[32..62)`, `[64..94)`,
/// `[96..128)` with 2 zero rows before slots 1..3 and `skip >= HALO_UP` on slots 1..3) in ONE
/// shared `quantize -> pre_conv -> PreTransformer4x32 -> upsample_and_convolve` pass + packed
/// waveform launch(es) with bit-exact cross-clip isolation.
async fn speak_quad_4x32(
    device: &mut Device,
    codec: &Codec,
    slots: [Option<(&[[i32; GROUPS]], usize)>; 4],
) -> io::Result<[Vec<f32>; 4]> {
    let is_pe4 = device.topology().pes == 4;
    let offs = offsets_quad(slots.map(|s| s.map(|(c, _)| c)), is_pe4)?;
    let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
    let offsets_t: HbmTensor<i32, Chip, m![Picks]> = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .try_into()
        .map_err(io::Error::other)?;
    quantize_into_framed(device, &codec.front, &offsets_t).await?;
    let q_row = Quantized::SIZE * size_of::<bf16>();
    let zeros2 = codec
        .front
        .framed
        .alias(0..2 * q_row)
        .map_err(io::Error::other)?;
    let need_per_slot_preconv = is_pe4
        && slots[..3]
            .iter()
            .any(|s| s.is_some_and(|(c, _)| c.len() > 30));
    let latent: Signal<Frames, Latent> = if !need_per_slot_preconv {
        // Zero the three 2-row halo boundaries `[30..32)`, `[62..64)`, `[94..96)` so `pre_conv`
        // (width 3) sees exact zeros at frame 0 and 1 of slots 1, 2, and 3.
        let mut b1 = codec
            .front
            .framed
            .alias((LEAD + 30) * q_row..(LEAD + 32) * q_row)
            .map_err(io::Error::other)?;
        let mut b2 = codec
            .front
            .framed
            .alias((LEAD + 62) * q_row..(LEAD + 64) * q_row)
            .map_err(io::Error::other)?;
        let mut b3 = codec
            .front
            .framed
            .alias((LEAD + 94) * q_row..(LEAD + 96) * q_row)
            .map_err(io::Error::other)?;
        copy(
            device,
            [(&zeros2, &mut b1), (&zeros2, &mut b2), (&zeros2, &mut b3)],
        )?;
        pre_conv_framed(device, &codec.front).await?
    } else {
        let pre_conv = codec
            .front
            .pre_conv_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
        let l_row = Latent::SIZE * size_of::<bf16>();
        let latent_buf = HbmBuffer::alloc(device, FRAMES * l_row).map_err(io::Error::other)?;
        for slot in 0..4 {
            if slot > 0 {
                let b_start = LEAD + slot * 32 - 2;
                let mut boundary = codec
                    .front
                    .framed
                    .alias(b_start * q_row..(b_start + 2) * q_row)
                    .map_err(io::Error::other)?;
                copy(device, [(&zeros2, &mut boundary)])?;
            }
            let mut dst: Signal<Frames32, Latent> =
                alias(&latent_buf, slot * 32 * l_row..(slot + 1) * 32 * l_row)?;
            pre_conv_slice_pe4::<Frames32, Tile32>(
                device,
                &codec.front.framed,
                pre_conv,
                LEAD + slot * 32,
                &mut dst,
            )?;
        }
        alias(&latent_buf, ..)?
    };
    let latent = if device.topology().pes == 4 {
        let launch = PreTransformerPackedPe4::quad_4x32(&codec.front.transformer);
        Function::new(launch, forward_pe4)
            .forward(device, (), &mut (), &latent)
            .await?
    } else {
        Function::new(
            PreTransformerPacked::quad_4x32(&codec.front.transformer),
            forward,
        )
        .forward(device, (), &mut (), &latent)
        .await?
    };
    let latents_buf = upsample_and_convolve(device, &codec.waveform, &latent)
        .await?
        .into_buffer();
    let mut wins = Vec::with_capacity(4);
    for (slot, maybe) in slots.iter().enumerate() {
        let Some((codes, skip)) = *maybe else {
            continue;
        };
        let from = skip.min(codes.len());
        let to = codes.len();
        if from < to {
            let start_local = from.saturating_sub(HALO);
            wins.push(PackedWindow {
                slot,
                start_global: slot * 32 + start_local,
                from_offset: from - start_local,
                live_frames: to - from,
                win_len: to - start_local,
            });
        }
    }
    let waves =
        decode_packed_windows(device, &codec.waveform, &latents_buf, FRAMES, &wins, 4).await?;
    Ok(waves
        .try_into()
        .unwrap_or_else(|_| unreachable!("four quad outputs")))
}

/// Packs two independent clips (`a` at `[0..64)` and `b` at `[64..128)`) into one 128-frame
/// offset table for [`speak_pair_2x64`].
fn offsets_pair(
    a: &[[i32; GROUPS]],
    b: &[[i32; GROUPS]],
    allow_full_a: bool,
) -> io::Result<Vec<i32>> {
    let invalid = |reason: &str| io::Error::new(io::ErrorKind::InvalidInput, reason.to_string());
    let max_a = if allow_full_a { 64 } else { 62 };
    if a.len() > max_a || b.len() > 64 {
        return Err(invalid("2x64 pair clips must fit in [0..64) and [64..128)"));
    }
    let row = Code::SIZE * size_of::<bf16>();
    let mut out = vec![0; FRAMES * GROUPS];
    for (at, offset) in out.iter_mut().enumerate() {
        *offset = ((at % GROUPS) * ENTRIES * row) as i32;
    }
    let mut write_clip = |base: usize, codes: &[[i32; GROUPS]]| -> io::Result<()> {
        for (frame, entries) in codes.iter().enumerate() {
            for (group, &code) in entries.iter().enumerate() {
                let code = usize::try_from(code)
                    .ok()
                    .filter(|&code| code < ENTRIES)
                    .ok_or_else(|| invalid("a code lies outside its codebook"))?;
                let at = (group * ENTRIES + code) * row;
                out[(base + frame) * GROUPS + group] =
                    i32::try_from(at).map_err(|_| invalid("an offset exceeds I32"))?;
            }
        }
        Ok(())
    };
    write_clip(0, a)?;
    write_clip(64, b)?;
    Ok(out)
}

/// Decodes two independent clips (`a`: `<= 62` frames, `b`: `<= 64` frames with `skip_b >= HALO_UP`)
/// in a single shared `quantize -> pre_conv -> PreTransformer2x64 -> upsample_and_convolve` pass,
/// halving the 7.3 ms front+upsample cost per clip with bit-exact inter-clip isolation.
async fn speak_pair_2x64(
    device: &mut Device,
    codec: &Codec,
    (a, skip_a): (&[[i32; GROUPS]], usize),
    (b, skip_b): (&[[i32; GROUPS]], usize),
) -> io::Result<(Vec<f32>, Vec<f32>)> {
    let is_pe4 = device.topology().pes == 4;
    let offs = offsets_pair(a, b, is_pe4)?;
    let bytes: Vec<u8> = offs.iter().flat_map(|o| o.to_le_bytes()).collect();
    let offsets_t: HbmTensor<i32, Chip, m![Picks]> = HostBufferSlice::from(&bytes[..])
        .to_hbm(&mut device.pdma)
        .await
        .map_err(io::Error::other)?
        .try_into()
        .map_err(io::Error::other)?;
    quantize_into_framed(device, &codec.front, &offsets_t).await?;
    // Zero the 2 halo rows `[62..64)` immediately before Clip B (`[64..128)`) so `pre_conv`
    // (kernel width 3) sees exact zeros at Clip B frames 0 and 1.
    let q_row = Quantized::SIZE * size_of::<bf16>();
    let zeros2 = codec
        .front
        .framed
        .alias(0..2 * q_row)
        .map_err(io::Error::other)?;
    let latent: Signal<Frames, Latent> = if a.len() <= 62 || !is_pe4 {
        let mut boundary = codec
            .front
            .framed
            .alias((LEAD + 62) * q_row..(LEAD + 64) * q_row)
            .map_err(io::Error::other)?;
        copy(device, [(&zeros2, &mut boundary)])?;
        pre_conv_framed(device, &codec.front).await?
    } else {
        let pre_conv = codec
            .front
            .pre_conv_pe4
            .as_ref()
            .ok_or_else(|| io::Error::other("4-PE pre_conv_pe4 weights not loaded"))?;
        let l_row = Latent::SIZE * size_of::<bf16>();
        let latent_buf = HbmBuffer::alloc(device, FRAMES * l_row).map_err(io::Error::other)?;
        let mut dst_a: Signal<Frames64, Latent> = alias(&latent_buf, 0..FRAMES64 * l_row)?;
        pre_conv_slice_pe4::<Frames64, Tile64>(
            device,
            &codec.front.framed,
            pre_conv,
            LEAD,
            &mut dst_a,
        )?;
        let mut boundary = codec
            .front
            .framed
            .alias((LEAD + 62) * q_row..(LEAD + 64) * q_row)
            .map_err(io::Error::other)?;
        copy(device, [(&zeros2, &mut boundary)])?;
        let mut dst_b: Signal<Frames64, Latent> =
            alias(&latent_buf, FRAMES64 * l_row..FRAMES * l_row)?;
        pre_conv_slice_pe4::<Frames64, Tile64>(
            device,
            &codec.front.framed,
            pre_conv,
            LEAD + 64,
            &mut dst_b,
        )?;
        alias(&latent_buf, ..)?
    };
    let latent = if device.topology().pes == 4 {
        let launch = PreTransformerPackedPe4::pair_2x64(&codec.front.transformer);
        Function::new(launch, forward_pe4)
            .forward(device, (), &mut (), &latent)
            .await?
    } else {
        Function::new(
            PreTransformerPacked::pair_2x64(&codec.front.transformer),
            forward,
        )
        .forward(device, (), &mut (), &latent)
        .await?
    };
    let latents_buf = upsample_and_convolve(device, &codec.waveform, &latent)
        .await?
        .into_buffer();
    let from_a = skip_a.min(a.len());
    let to_a = a.len();
    let from_b = skip_b.min(b.len());
    let to_b = b.len();
    let start_a = from_a.saturating_sub(HALO);
    let start_b_local = from_b.saturating_sub(HALO);
    let wins = [
        PackedWindow {
            slot: 0,
            start_global: start_a,
            from_offset: from_a - start_a,
            live_frames: to_a - from_a,
            win_len: to_a.saturating_sub(start_a),
        },
        PackedWindow {
            slot: 1,
            start_global: 64 + start_b_local,
            from_offset: from_b - start_b_local,
            live_frames: to_b - from_b,
            win_len: to_b.saturating_sub(start_b_local),
        },
    ];
    let mut waves =
        decode_packed_windows(device, &codec.waveform, &latents_buf, FRAMES, &wins, 2).await?;
    let wave_b = waves.pop().unwrap_or_default();
    let wave_a = waves.pop().unwrap_or_default();
    Ok((wave_a, wave_b))
}

/// Frames of sixteen codes into 24 kHz samples, [`SAMPLES`] a frame, as [`speak`] decodes them.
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
            let mut results: Vec<Option<Vec<f32>>> = vec![None; parsed.len()];
            let is_pe4 = device.topology().pes == 4;
            let win_len = |idx: usize| -> usize {
                let (frames, context) = parsed[idx];
                let from = context.min(frames.len());
                frames.len().saturating_sub(from.saturating_sub(HALO))
            };
            // Partition into quad-eligible (<=30/<=32 frames), 2x64-eligible (<=62/<=64 frames),
            // and singles (>64 frames). On 4-PE, per-slot `pre_conv` lets full 32-frame and
            // 64-frame clips occupy ANY slot cleanly (e.g., `2x_c16_n16` in 2x32 and `4x_c16_n16`
            // in 4x32).
            let mut q_a_only: Vec<usize> = Vec::new();
            let mut q_s3_only: Vec<usize> = Vec::new();
            let mut q_any: Vec<usize> = Vec::new();
            let mut pairable_b: Vec<usize> = Vec::new();
            let mut pairable_a_only: Vec<usize> = Vec::new();
            let mut singles: Vec<usize> = Vec::new();
            let q_slot0_max = if is_pe4 { 32 } else { 30 };
            let p_slot0_max = if is_pe4 { 64 } else { 62 };
            for (idx, &(frames, context)) in parsed.iter().enumerate() {
                if frames.len() <= q_slot0_max && context >= HALO_UP {
                    q_any.push(idx);
                } else if frames.len() <= q_slot0_max {
                    q_a_only.push(idx);
                } else if frames.len() <= 32 && context >= HALO_UP {
                    q_s3_only.push(idx);
                } else if frames.len() <= p_slot0_max && context >= HALO_UP {
                    pairable_b.push(idx);
                } else if frames.len() <= p_slot0_max {
                    pairable_a_only.push(idx);
                } else if frames.len() <= 64 && context >= HALO_UP {
                    pairable_b.push(idx);
                } else {
                    singles.push(idx);
                }
            }
            q_any.sort_by_key(|&idx| win_len(idx));
            q_a_only.sort_by_key(|&idx| win_len(idx));
            q_s3_only.sort_by_key(|&idx| win_len(idx));

            // 1. Pack 4-clip (or 3-clip) quads into `speak_quad_4x32`.
            loop {
                let take_s0_a = !q_a_only.is_empty();
                let take_s3 = !q_s3_only.is_empty();
                let avail_total =
                    (if take_s0_a { 1 } else { 0 }) + (if take_s3 { 1 } else { 0 }) + q_any.len();
                if avail_total < 3 {
                    break;
                }
                let mut slot_idxs: [Option<usize>; 4] = [None; 4];
                if take_s0_a {
                    slot_idxs[0] = Some(q_a_only.remove(0));
                } else {
                    slot_idxs[0] = Some(q_any.remove(0));
                }
                if take_s3 {
                    slot_idxs[3] = Some(q_s3_only.remove(0));
                }
                for slot in [1, 2, 3] {
                    if slot_idxs[slot].is_none() && !q_any.is_empty() {
                        slot_idxs[slot] = Some(q_any.remove(0));
                    }
                }
                let slot_inputs = slot_idxs.map(|o| o.map(|i| parsed[i]));
                let waves = speak_quad_4x32(device, &self.0, slot_inputs).await?;
                for (maybe_idx, wave) in slot_idxs.into_iter().zip(waves.into_iter()) {
                    if let Some(idx) = maybe_idx {
                        results[idx] = Some(wave);
                    }
                }
            }

            // 2. Pack remaining 2 quad-eligible clips into 64-frame `speak_pair_2x32_pe4` on 4-PE.
            if is_pe4 {
                loop {
                    let has_slot0 = !q_a_only.is_empty() || !q_any.is_empty();
                    if !has_slot0 {
                        break;
                    }
                    let slot0_from_a = !q_a_only.is_empty();
                    let rem_for_slot1 = q_s3_only.len()
                        + q_any.len().saturating_sub(if slot0_from_a { 0 } else { 1 });
                    if rem_for_slot1 == 0 {
                        break;
                    }
                    let idx_a = if slot0_from_a {
                        q_a_only.remove(0)
                    } else {
                        q_any.remove(0)
                    };
                    let idx_b = if !q_s3_only.is_empty() {
                        q_s3_only.remove(0)
                    } else {
                        q_any.remove(0)
                    };
                    let (wa_vec, wb_vec) =
                        speak_pair_2x32_pe4(device, &self.0, parsed[idx_a], parsed[idx_b]).await?;
                    results[idx_a] = Some(wa_vec);
                    results[idx_b] = Some(wb_vec);
                }
            }

            // 3. Feed any leftover quad-eligible clips into the 2x64 pair pool.
            pairable_a_only.extend(q_a_only);
            pairable_b.extend(q_any);
            pairable_b.extend(q_s3_only);

            // Sort by waveform window length so <=16-frame windows pair into `decode_span` (32f)
            // and larger windows pack into the tightest single waveform launch (`SPAN48`..`SPAN96`).
            let max_pair_wave = if is_pe4 { SPAN96 } else { SPAN64 };
            pairable_b.sort_by_key(|&idx| win_len(idx));
            pairable_a_only.sort_by_key(|&idx| win_len(idx));
            while let Some(idx_a) = pairable_a_only.pop() {
                let wa = win_len(idx_a);
                let pick = pairable_b
                    .iter()
                    .rposition(|&ib| wa + win_len(ib) <= SPAN)
                    .or_else(|| {
                        is_pe4
                            .then(|| {
                                pairable_b
                                    .iter()
                                    .rposition(|&ib| wa + win_len(ib) <= SPAN48)
                            })
                            .flatten()
                    })
                    .or_else(|| {
                        pairable_b
                            .iter()
                            .rposition(|&ib| wa + win_len(ib) <= SPAN64)
                    })
                    .or_else(|| {
                        is_pe4
                            .then(|| {
                                pairable_b
                                    .iter()
                                    .rposition(|&ib| wa + win_len(ib) <= max_pair_wave)
                            })
                            .flatten()
                    })
                    .or_else(|| (!pairable_b.is_empty()).then_some(pairable_b.len() - 1));
                if let Some(pos) = pick {
                    let idx_b = pairable_b.remove(pos);
                    let (wa_vec, wb_vec) =
                        speak_pair_2x64(device, &self.0, parsed[idx_a], parsed[idx_b]).await?;
                    results[idx_a] = Some(wa_vec);
                    results[idx_b] = Some(wb_vec);
                } else {
                    singles.push(idx_a);
                }
            }
            let mut rem = pairable_b;
            while rem.len() >= 2 {
                // First greedily pair small clips that fit together in a single 32-frame span.
                if win_len(rem[0]) + win_len(rem[1]) <= SPAN {
                    let mut idx_a = rem.remove(0);
                    let mut idx_b = rem.remove(0);
                    if parsed[idx_a].0.len() > p_slot0_max {
                        if parsed[idx_b].0.len() <= p_slot0_max {
                            core::mem::swap(&mut idx_a, &mut idx_b);
                        } else {
                            singles.push(idx_a);
                            rem.insert(0, idx_b);
                            continue;
                        }
                    }
                    let (wa_vec, wb_vec) =
                        speak_pair_2x64(device, &self.0, parsed[idx_a], parsed[idx_b]).await?;
                    results[idx_a] = Some(wa_vec);
                    results[idx_b] = Some(wb_vec);
                    continue;
                }
                // Next pair the largest remaining clip with the largest partner fitting in one
                // waveform launch (`SPAN64` on 8-PE, `SPAN96` on 4-PE).
                let mut idx_b = rem.pop().unwrap();
                let wb = win_len(idx_b);
                let partner = rem
                    .iter()
                    .rposition(|&ia| {
                        win_len(ia) + wb <= max_pair_wave
                            && (parsed[ia].0.len() <= p_slot0_max
                                || parsed[idx_b].0.len() <= p_slot0_max)
                    })
                    .or_else(|| {
                        rem.iter().rposition(|&ia| {
                            parsed[ia].0.len() <= p_slot0_max
                                || parsed[idx_b].0.len() <= p_slot0_max
                        })
                    });
                if let Some(pos) = partner {
                    let mut idx_a = rem.remove(pos);
                    if parsed[idx_a].0.len() > p_slot0_max {
                        core::mem::swap(&mut idx_a, &mut idx_b);
                    }
                    let (wa_vec, wb_vec) =
                        speak_pair_2x64(device, &self.0, parsed[idx_a], parsed[idx_b]).await?;
                    results[idx_a] = Some(wa_vec);
                    results[idx_b] = Some(wb_vec);
                } else {
                    singles.push(idx_b);
                }
            }
            if let Some(last) = rem.pop() {
                singles.push(last);
            }
            for idx in singles {
                let (frames, context) = parsed[idx];
                results[idx] = Some(speak_with_context(device, &self.0, frames, context).await?);
            }
            Ok(results.into_iter().map(|r| r.unwrap_or_default()).collect())
        })
    }
}

/// The samples a second of the decoder's output holds.
pub const RATE: usize = 24000;
