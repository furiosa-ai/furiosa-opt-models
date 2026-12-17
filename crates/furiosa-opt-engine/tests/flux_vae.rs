//! FLUX.1-dev's VAE decoder on the chip, against diffusers' FP32 activations of seeded latents.
//!
//! The tests read the published checkpoint and a recorded reference, both local: set
//! `FURIOSA_FLUX_CHECKPOINT` to the pipeline's directory and `FURIOSA_FLUX_REFERENCES` to the
//! reference directory (`vae.safetensors`). Without them the tests are ignored: `cargo
//! furiosa-opt test -p furiosa-opt-engine --release --test flux_vae -- --ignored --test-threads 1`.

#![feature(adt_const_params, unsized_const_params, register_tool)]
#![register_tool(furiosa_opt)]

use std::path::PathBuf;

use furiosa_opt_engine::forward;
use furiosa_opt_models::load::Checkpoint;
use furiosa_opt_models::models::diffusion::flux::vae::{
    self, Activated, Bands1, Bordered, Bordered18, Bordered34, Bordered66, Bordered128, Colors,
    ConvIn, Decoder, Flat, GroupNorm, Half, Latent, Level128, Level256, Level512, Narrow,
    Padded128, Padded258, Padded514, Padded1026, Pixels, Sums, Upsample, Wide,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use safetensors::SafeTensors;

/// The VAE's latent scale and shift: `scaling_factor`, `shift_factor`.
const SCALE: f32 = 0.3611;
const SHIFT: f32 = 0.1159;

fn directory(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {variable}"))
}

/// The decoder's tensors under `prefix`, without it.
fn under(prefix: &str) -> Checkpoint {
    let vae = Checkpoint::new(directory("FURIOSA_FLUX_CHECKPOINT").join("vae"), None).unwrap();
    let mut part = Checkpoint::default();
    for name in vae.names() {
        if let Some(rest) = name.strip_prefix(prefix) {
            let view = vae.get(&name).unwrap();
            part.insert(rest, view.dtype(), view.shape(), view.data().to_vec())
                .unwrap();
        }
    }
    part
}

/// The recorded FP32 values of `name`.
fn recorded(name: &str) -> Vec<f32> {
    let bytes =
        std::fs::read(directory("FURIOSA_FLUX_REFERENCES").join("vae.safetensors")).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensors.tensor(name).unwrap_or_else(|_| panic!("{name}"));
    (view.data().as_chunks::<4>().0.iter())
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// The RMS of the difference over the RMS of the reference, and the worst row's.
fn relative(got: &[f32], expected: &[f32], width: usize) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let rms = |values: &mut dyn Iterator<Item = f64>| -> f64 {
        let (sum, count) = values.fold((0.0, 0usize), |(s, c), v| (s + v * v, c + 1));
        (sum / count as f64).sqrt()
    };
    let whole = rms(&mut got.iter().zip(expected).map(|(g, e)| f64::from(g - e)))
        / rms(&mut expected.iter().map(|e| f64::from(*e)));
    let worst = got
        .chunks_exact(width)
        .zip(expected.chunks_exact(width))
        .map(|(g, e)| {
            rms(&mut g.iter().zip(e).map(|(g, e)| f64::from(g - e)))
                / rms(&mut e.iter().map(|e| f64::from(*e))).max(1e-6)
        })
        .fold(0.0, f64::max);
    (whole, worst)
}

/// A Chrome trace of the device's kernels written to `path` while the guard lives.
fn trace(
    path: &std::ffi::OsStr,
) -> (
    tracing::subscriber::DefaultGuard,
    tracing_chrometrace::Trace<std::fs::File>,
) {
    use tracing_subscriber::prelude::*;
    let (layer, trace) =
        tracing_chrometrace::ChromeLayer::with_writer(std::fs::File::create(path).unwrap());
    (
        tracing::subscriber::set_default(tracing_subscriber::registry().with(layer)),
        trace,
    )
}

fn device() -> Device {
    furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 })
}

#[device(chip = 1)]
fn conv_in(
    device: &mut Device,
    conv: &ConvIn,
    border: &mut Bordered<Bordered128, Padded128, Latent>,
    zeros: &Flat<Latent>,
    latents: &Flat<Latent>,
) -> Flat<Wide> {
    conv.input(device, border, (zeros, latents))
}

/// `conv_in` of the scaled, shifted latents agrees with diffusers'.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn input_convolution_matches_diffusers() {
    let mut device = device();
    let conv: ConvIn = under("decoder.conv_in.").load(&mut device).unwrap();
    // [16, 128, 128] channel-first to [pixels, 64] with the channels zero-padded.
    let stored = recorded("latents");
    let pixels = 128 * 128;
    let mut latents = vec![bf16::from_f32(0.0); pixels * Latent::SIZE];
    for channel in 0..16 {
        for pixel in 0..pixels {
            latents[pixel * Latent::SIZE + channel] =
                bf16::from_f32(stored[channel * pixels + pixel] / SCALE + SHIFT);
        }
    }
    let latents = HostTensor::<bf16, m![Pixels, Latent]>::from_vec(latents)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let zeros = HostTensor::<bf16, m![Pixels, Latent]>::from_vec(vec![
        bf16::from_f32(0.0);
        pixels * Latent::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let mut border = vae::border::<Bordered128, Padded128, Latent>()
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let out = launch(conv_in, (&mut device, &conv, &mut border, &zeros, &latents))
        .await
        .unwrap();
    let out: Vec<f32> = out
        .to_host::<m![Pixels, Wide]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect();
    let error = relative(&out, &recorded("conv_in"), Wide::SIZE);
    eprintln!("conv_in: {error:?}");
    assert!(error.0 < 0.01, "{error:?}");
}

type Norm128 = GroupNorm<Bands1, Wide>;
type Vector = HbmTensor<f32, m![1], m![Wide]>;

#[device(chip = 1)]
fn norm_sums(device: &mut Device, norm: &Norm128, band: &Flat<Wide>) -> (Sums<Wide>, Sums<Wide>) {
    norm.sums(device, band)
}

#[device(chip = 1)]
fn norm_coefficients(
    device: &mut Device,
    norm: &Norm128,
    sums: &[Sums<Wide>; 1],
    squares: &[Sums<Wide>; 1],
) -> (Vector, Vector) {
    norm.coefficients(device, sums, squares)
}

#[device(chip = 1)]
fn norm_apply(
    device: &mut Device,
    scale: &Vector,
    shift: &Vector,
    band: &Flat<Wide>,
) -> Flat<Wide> {
    Norm128::apply::<false>(device, (scale, shift), band)
}

async fn flat(device: &mut Device, values: &[f32]) -> Flat<Wide> {
    let values: Vec<bf16> = values.iter().map(|v| bf16::from_f32(*v)).collect();
    HostTensor::<bf16, m![Pixels, Wide]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn host(device: &mut Device, flat: Flat<Wide>) -> Vec<f32> {
    flat.to_host::<m![Pixels, Wide]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect()
}

/// The first up block's first group norm agrees with diffusers'.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn group_norm_matches_diffusers() {
    let mut device = device();
    let norm: Norm128 = under("decoder.up_blocks.0.resnets.0.norm1.")
        .load(&mut device)
        .unwrap();
    let input = flat(&mut device, &recorded("up.0.resnets.0.norm1.input")).await;
    let (sums, squares) = launch(norm_sums, (&mut device, &norm, &input))
        .await
        .unwrap();
    let (scale, shift) = launch(norm_coefficients, (&mut device, &norm, &[sums], &[squares]))
        .await
        .unwrap();
    let out = launch(norm_apply, (&mut device, &scale, &shift, &input))
        .await
        .unwrap();
    let out = host(&mut device, out).await;
    let error = relative(&out, &recorded("up.0.resnets.0.norm1"), Wide::SIZE);
    eprintln!("group norm: {error:?}");
    assert!(error.0 < 0.01, "{error:?}");
}

/// Bands of zeros of `C` channels and a zero-bordered buffer, on the device.
async fn zeros<C: AxisName>(device: &mut Device) -> Flat<C> {
    HostTensor::<bf16, m![Pixels, C]>::from_vec(vec![bf16::from_f32(0.0); Pixels::SIZE * C::SIZE])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn border<B: AxisName, P: AxisName, C: AxisName>(device: &mut Device) -> Bordered<B, P, C> {
    vae::border::<B, P, C>()
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

/// The values of every band, in order, of the first `keep` of `C` channels.
async fn values<C: AxisName>(device: &mut Device, bands: &[Flat<C>], keep: usize) -> Vec<f32> {
    let mut all = Vec::new();
    for band in bands {
        let band = band
            .to_host::<m![Pixels, C]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for pixel in band.chunks_exact(C::SIZE) {
            all.extend(pixel[..keep].iter().map(|v| v.to_f32()));
        }
    }
    all
}

/// A 3x3 convolution over every band, each band's neighbours or zeros beside it, plus the
/// residual bands when given.
macro_rules! convolve {
    ($device:expr, $conv:expr, $border:expr, $zeros:expr, $bands:expr) => {{
        let bands = $bands;
        let mut out = Vec::new();
        for at in 0..bands.len() {
            let above = if at == 0 { $zeros } else { &bands[at - 1] };
            let below = if at + 1 == bands.len() {
                $zeros
            } else {
                &bands[at + 1]
            };
            out.push(
                launch(
                    forward,
                    (
                        $device,
                        $conv,
                        (),
                        &mut *$border,
                        (above, &bands[at], below),
                    ),
                )
                .await
                .unwrap(),
            );
        }
        out
    }};
    ($device:expr, $conv:expr, $border:expr, $zeros:expr, $bands:expr, $residual:expr) => {{
        let (bands, residual) = ($bands, $residual);
        let mut out = Vec::new();
        for at in 0..bands.len() {
            let above = if at == 0 { $zeros } else { &bands[at - 1] };
            let below = if at + 1 == bands.len() {
                $zeros
            } else {
                &bands[at + 1]
            };
            out.push(
                launch(
                    forward,
                    (
                        $device,
                        $conv,
                        (),
                        &mut *$border,
                        (above, &bands[at], below, &residual[at]),
                    ),
                )
                .await
                .unwrap(),
            );
        }
        out
    }};
}

/// A group norm over every band, then SiLU when `$env` is `Activated`.
macro_rules! normalize {
    ($device:expr, $norm:expr, $env:expr, $bands:expr, $n:literal) => {{
        let bands = $bands;
        let (mut sums, mut squares) = (Vec::new(), Vec::new());
        for band in bands.iter() {
            let (s, q) = launch(forward, ($device, $norm, (), &mut (), band))
                .await
                .unwrap();
            sums.push(s);
            squares.push(q);
        }
        let (sums, squares): ([_; $n], [_; $n]) = (
            sums.try_into().ok().unwrap(),
            squares.try_into().ok().unwrap(),
        );
        let (scale, shift) = launch(forward, ($device, $norm, (), &mut (), (&sums, &squares)))
            .await
            .unwrap();
        let mut out = Vec::new();
        for band in bands.iter() {
            out.push(
                launch(
                    forward,
                    ($device, $norm, $env, &mut (), (&scale, &shift, band)),
                )
                .await
                .unwrap(),
            );
        }
        out
    }};
}

/// A residual block of unchanged channels.
macro_rules! resnet {
    ($device:expr, $block:expr, $border:expr, $zeros:expr, $bands:expr, $n:literal) => {{
        let (block, x) = ($block, $bands);
        let y = normalize!($device, &block.norm1, Activated, &x, $n);
        let h = convolve!($device, &block.conv1, $border, $zeros, &y);
        let y = normalize!($device, &block.norm2, Activated, &h, $n);
        convolve!($device, &block.conv2, $border, $zeros, &y, &x)
    }};
}

/// A residual block narrowing its channels, through its pointwise shortcut.
macro_rules! narrowing {
    ($device:expr, $block:expr, ($wide_border:expr, $wide_zeros:expr), ($border:expr, $zeros:expr), $bands:expr, $n:literal) => {{
        let (block, x) = ($block, $bands);
        let y = normalize!($device, &block.norm1, Activated, &x, $n);
        let h = convolve!($device, &block.conv1, $wide_border, $wide_zeros, &y);
        let y = normalize!($device, &block.norm2, Activated, &h, $n);
        let c = convolve!($device, &block.conv2, $border, $zeros, &y);
        let mut out = Vec::new();
        for at in 0..c.len() {
            out.push(
                launch(
                    forward,
                    ($device, &block.conv_shortcut, (), &mut (), (&x[at], &c[at])),
                )
                .await
                .unwrap(),
            );
        }
        out
    }};
}

/// Every band up-sampled into four of the next level's.
macro_rules! upsample {
    ($device:expr, $level:expr, $bands:expr) => {{
        let mut out = Vec::new();
        for band in $bands.iter() {
            let (a, b, c, d) = launch(forward, ($device, &Upsample, $level, &mut (), band))
                .await
                .unwrap();
            out.extend([a, b, c, d]);
        }
        out
    }};
}

/// The whole decoder agrees with diffusers' at the mid block, after each up block and at the
/// image.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn decoder_matches_diffusers() {
    // Functions pick their profile when they load, so the trace starts before the first launch.
    let _trace = std::env::var_os("FURIOSA_FLUX_TRACE").map(|path| trace(&path));
    let mut device = device();
    let decoder: Decoder = under("decoder.").load(&mut device).unwrap();
    let stored = recorded("latents");
    let pixels = Pixels::SIZE;
    let mut latents = vec![bf16::from_f32(0.0); pixels * Latent::SIZE];
    for channel in 0..16 {
        for pixel in 0..pixels {
            latents[pixel * Latent::SIZE + channel] =
                bf16::from_f32(stored[channel * pixels + pixel] / SCALE + SHIFT);
        }
    }
    let latents: Flat<Latent> = HostTensor::<bf16, m![Pixels, Latent]>::from_vec(latents)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let device = &mut device;
    let (zero_latent, zero_wide, zero_half, zero_narrow) = (
        zeros::<Latent>(device).await,
        zeros::<Wide>(device).await,
        zeros::<Half>(device).await,
        zeros::<Narrow>(device).await,
    );
    let mut b128_latent = border::<Bordered128, Padded128, Latent>(device).await;
    let mut b128 = border::<Bordered128, Padded128, Wide>(device).await;
    let mut b256 = border::<Bordered66, Padded258, Wide>(device).await;
    let mut b512 = border::<Bordered34, Padded514, Wide>(device).await;
    let mut b512_half = border::<Bordered34, Padded514, Half>(device).await;
    let mut b1024_half = border::<Bordered18, Padded1026, Half>(device).await;
    let mut b1024 = border::<Bordered18, Padded1026, Narrow>(device).await;

    let started = std::time::Instant::now();
    let x = convolve!(
        device,
        &decoder.conv_in,
        &mut b128_latent,
        &zero_latent,
        [latents]
    );
    let x = resnet!(device, &decoder.mid[0], &mut b128, &zero_wide, x, 1);
    let (scale, shift) = {
        let norm = &decoder.attention.group_norm;
        let (s, q) = launch(forward, (&mut *device, norm, (), &mut (), &x[0]))
            .await
            .unwrap();
        launch(forward, (&mut *device, norm, (), &mut (), (&[s], &[q])))
            .await
            .unwrap()
    };
    let x = vec![
        launch(
            forward,
            (
                &mut *device,
                &decoder.attention,
                (),
                &mut (),
                (&scale, &shift, &x[0]),
            ),
        )
        .await
        .unwrap(),
    ];
    let x = resnet!(device, &decoder.mid[1], &mut b128, &zero_wide, x, 1);
    device.synchronize().await.unwrap();
    let mid = started.elapsed();
    let mid_error = relative(
        &values(device, &x, Wide::SIZE).await,
        &recorded("mid"),
        Wide::SIZE,
    );
    eprintln!("mid: {mid_error:?} at {mid:?}");

    let started = std::time::Instant::now();
    let mut x = x;
    for block in &decoder.up0 {
        x = resnet!(device, block, &mut b128, &zero_wide, x, 1);
    }
    let x = upsample!(device, Level128, x);
    let mut x = convolve!(device, &decoder.upsample0, &mut b256, &zero_wide, x);
    let up0_error = relative(
        &values(device, &x, Wide::SIZE).await,
        &recorded("up.0"),
        Wide::SIZE,
    );
    eprintln!("up 0: {up0_error:?}");
    for block in &decoder.up1 {
        x = resnet!(device, block, &mut b256, &zero_wide, x, 4);
    }
    let x = upsample!(device, Level256, x);
    let x = convolve!(device, &decoder.upsample1, &mut b512, &zero_wide, x);
    let up1_error = relative(
        &values(device, &x, Wide::SIZE).await,
        &recorded("up.1"),
        Wide::SIZE,
    );
    eprintln!("up 1: {up1_error:?}");
    let mut x = narrowing!(
        device,
        &decoder.narrow2,
        (&mut b512, &zero_wide),
        (&mut b512_half, &zero_half),
        x,
        16
    );
    for block in &decoder.up2 {
        x = resnet!(device, block, &mut b512_half, &zero_half, x, 16);
    }
    let x = upsample!(device, Level512, x);
    let x = convolve!(device, &decoder.upsample2, &mut b1024_half, &zero_half, x);
    let mut x = narrowing!(
        device,
        &decoder.narrow3,
        (&mut b1024_half, &zero_half),
        (&mut b1024, &zero_narrow),
        x,
        64
    );
    for block in &decoder.up3 {
        x = resnet!(device, block, &mut b1024, &zero_narrow, x, 64);
    }
    let y = normalize!(device, &decoder.norm_out, Activated, &x, 64);
    let image: Vec<Flat<Colors>> =
        convolve!(device, &decoder.conv_out, &mut b1024, &zero_narrow, &y);
    device.synchronize().await.unwrap();
    let rest = started.elapsed();
    let image = values(device, &image, 3).await;
    let error = relative(&image, &recorded("image"), 3);
    eprintln!("image: {error:?}, mid block {mid:?}, up blocks {rest:?}");
    assert!(error.0 < 0.03, "{error:?}");
}

/// The VAE's row projections over one band, timed alone.
mod timing {
    use super::*;
    use furiosa_opt_models::Op;
    use furiosa_opt_models::models::diffusion::flux::vae::{ChannelMajor, Taps, pixel_rows};
    use furiosa_opt_models::ops::linear::Affine;

    axes![Quarter = 4096];

    const REPEATS: usize = 8;

    type Dense<I, O> = Affine<HbmTensor<bf16, m![1], m![O, I]>, HbmTensor<f32, m![1], m![O]>>;

    #[device(chip = 1)]
    fn project<R: AxisName, I: AxisName, O: AxisName>(
        device: &mut Device,
        dense: &Dense<I, O>,
        rows: &HbmTensor<bf16, m![1], m![R, I]>,
    ) -> HbmTensor<bf16, m![1], m![R, O]> {
        dense.forward(device, rows)
    }

    async fn time<R: AxisName, I: AxisName, O: AxisName>(device: &mut Device) {
        let dense: Dense<I, O> = Affine::new(
            HostTensor::<bf16, m![O, I]>::from_vec(vec![bf16::from_f32(0.01); O::SIZE * I::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![O]>::from_vec(vec![0.0; O::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let rows: HbmTensor<bf16, m![1], m![R, I]> =
            HostTensor::<bf16, m![R, I]>::from_vec(vec![bf16::from_f32(0.5); R::SIZE * I::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let mut best = std::time::Duration::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            let mut outs = Vec::new();
            for _ in 0..REPEATS {
                outs.push(
                    launch(project, (&mut *device, &dense, &rows))
                        .await
                        .unwrap(),
                );
            }
            device.synchronize().await.unwrap();
            best = best.min(started.elapsed());
        }
        let each = best / REPEATS as u32;
        let flops = 2.0 * (R::SIZE * I::SIZE * O::SIZE) as f64;
        eprintln!(
            "{} rows, {} -> {}: {each:?} each, {:.1} TFLOPS",
            R::SIZE,
            I::SIZE,
            O::SIZE,
            flops / each.as_secs_f64() / 1e12
        );
    }

    #[tokio::test(flavor = "current_thread")]
    #[ignore = "timing only"]
    async fn projections() {
        let mut device = device();
        time::<Pixels, Half, Narrow>(&mut device).await;
        time::<Pixels, Taps<Narrow>, Narrow>(&mut device).await;
        time::<Pixels, Taps<Wide>, Wide>(&mut device).await;
        time::<Quarter, Half, Narrow>(&mut device).await;
        // Swapped: the output channels are the rows and the band's pixels the weight.
        time::<Narrow, Taps<Narrow>, Pixels>(&mut device).await;
        time::<Half, Taps<Half>, Pixels>(&mut device).await;
        time::<Wide, Taps<Wide>, Pixels>(&mut device).await;
    }

    /// One small projection under an instruction-level trace (`FURIOSA_OPT_PROFILE=trace`).
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "timing only"]
    async fn traced_projection() {
        let _trace = std::env::var_os("FURIOSA_FLUX_TRACE").map(|path| super::trace(&path));
        let mut device = device();
        time::<Quarter, Half, Narrow>(&mut device).await;
    }

    /// [`pixel_rows`] of one band, launched alone.
    #[device(chip = 1)]
    fn transpose(
        device: &mut Device,
        input: &ChannelMajor<Narrow>,
        bias: &HbmTensor<f32, m![1], m![Narrow]>,
    ) -> Flat<Narrow> {
        pixel_rows(device, input, bias)
    }

    /// A band's channel-major values as pixel rows plus their channel's bias, timed alone.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "timing only"]
    async fn transposes() {
        let mut device = device();
        let values: Vec<bf16> = (0..Narrow::SIZE * Pixels::SIZE)
            .map(|i| bf16::from_f32((i % 251) as f32))
            .collect();
        let input: HbmTensor<bf16, m![1], m![Narrow, Pixels]> =
            HostTensor::<bf16, m![Narrow, Pixels]>::from_vec(values.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let biases: Vec<f32> = (0..Narrow::SIZE).map(|c| c as f32 * 0.5).collect();
        let bias: HbmTensor<f32, m![1], m![Narrow]> =
            HostTensor::<f32, m![Narrow]>::from_vec(biases.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let mut best = std::time::Duration::MAX;
        let mut last = None;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            let mut outs = Vec::new();
            for _ in 0..REPEATS {
                outs.push(
                    launch(transpose, (&mut device, &input, &bias))
                        .await
                        .unwrap(),
                );
            }
            device.synchronize().await.unwrap();
            best = best.min(started.elapsed());
            last = outs.pop();
        }
        let out = last
            .unwrap()
            .to_host::<m![Pixels, Narrow]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for pixel in [0, 1, 777, Pixels::SIZE - 1] {
            for channel in [0, 5, Narrow::SIZE - 1] {
                assert_eq!(
                    out[pixel * Narrow::SIZE + channel],
                    bf16::from_f32(
                        values[channel * Pixels::SIZE + pixel].to_f32() + biases[channel]
                    )
                );
            }
        }
        eprintln!(
            "pixel rows of 128 x 16384: {:?} each",
            best / REPEATS as u32
        );
    }
}
