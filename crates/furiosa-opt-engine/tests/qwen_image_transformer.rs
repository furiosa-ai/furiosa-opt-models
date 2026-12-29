//! Qwen-Image's transformer on two chips against a recorded Diffusers run on the published
//! weights.
//!
//! The tests need recordings of Diffusers and the published transformer's folder, so they are
//! ignored by default:
//!
//! - `QWEN_IMAGE_REFS`: the directory of the recordings. `<tag>.safetensors` is a pipeline run: the
//!   first call's inputs, blocks and velocity, and the latents after every step.
//!   `forwards_<n>.safetensors` is single calls in FP32 and in BF16 on the same inputs.
//! - `QWEN_IMAGE_CHECKPOINT`: the `transformer` folder of `Qwen/Qwen-Image`.
//! - `QWEN_IMAGE_TAG`: the 1024×1024 run whose every step is reported, `r1024_s50_fp32` by default.
//! - `QWEN_IMAGE_TRACE`: a file for the Chrome trace of the first step, or of the first block where
//!   blocks run alone; kernel spans need `FURIOSA_OPT_PROFILE=info`.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]
#![feature(adt_const_params, unsized_const_params)]
#![feature(proc_macro_hygiene)]

use std::path::PathBuf;
use std::time::Instant;

use furiosa_opt_engine::Checkpoint;
use furiosa_opt_models::load::{Context as Loading, Load};
use furiosa_opt_models::models::diffusion::qwen_image::block::{
    Half, Image, Modulation, Rows, Shift, Stream, Text, dual_stream,
};
use furiosa_opt_models::models::diffusion::qwen_image::denoiser::{
    Modulations, Prompt, context, replicate, share,
};
use furiosa_opt_models::models::diffusion::qwen_image::host::{self, Grid};
use furiosa_opt_models::models::diffusion::qwen_image::weights::{Layer, Weights};
use furiosa_opt_models::models::diffusion::qwen_image::{Caption, Chips, Hidden, Latent};
use furiosa_opt_models::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use safetensors::SafeTensors;

/// The 1024×1024 image of the recorded runs.
const GRID: Grid = Grid {
    height: 64,
    width: 64,
};

/// The guidance scale of a recorded run that has a negative prompt.
const GUIDANCE: f32 = 4.0;

/// A recorded run.
struct Recorded(Vec<u8>);

impl Recorded {
    fn path(tag: &str) -> PathBuf {
        let directory = std::env::var_os("QWEN_IMAGE_REFS").expect("QWEN_IMAGE_REFS names it");
        PathBuf::from(directory).join(format!("{tag}.safetensors"))
    }

    fn new(tag: &str) -> Self {
        Self(std::fs::read(Self::path(tag)).unwrap())
    }

    fn holds(&self, name: &str) -> bool {
        let file = SafeTensors::deserialize(&self.0).unwrap();
        file.tensor(name).is_ok()
    }

    fn get(&self, name: &str) -> Vec<f32> {
        let file = SafeTensors::deserialize(&self.0).unwrap();
        let view = file.tensor(name).unwrap();
        match view.dtype() {
            safetensors::Dtype::F32 => (view.data().as_chunks::<4>().0.iter())
                .map(|&bytes| f32::from_le_bytes(bytes))
                .collect(),
            safetensors::Dtype::BF16 => (view.data().as_chunks::<2>().0.iter())
                .map(|&bytes| f32::from_bits(u32::from(u16::from_le_bytes(bytes)) << 16))
                .collect(),
            dtype => panic!("{name}: {dtype:?}"),
        }
    }
}

/// The published transformer, its values mapped from the files.
fn checkpoint() -> Checkpoint {
    let folder = std::env::var_os("QWEN_IMAGE_CHECKPOINT").expect("QWEN_IMAGE_CHECKPOINT names it");
    Checkpoint::new(PathBuf::from(folder), None).unwrap()
}

/// The cosine similarity and the root mean square error over the expected values' own.
fn agreement(got: &[f32], expected: &[f32]) -> (f64, f64) {
    assert_eq!(got.len(), expected.len());
    let (mut product, mut of_got, mut of_expected, mut error) = (0.0, 0.0, 0.0, 0.0);
    for (&got, &expected) in got.iter().zip(expected) {
        let (got, expected) = (f64::from(got), f64::from(expected));
        product += got * expected;
        of_got += got * got;
        of_expected += expected * expected;
        error += (got - expected) * (got - expected);
    }
    (
        product / (of_got * of_expected).sqrt(),
        (error / of_expected).sqrt(),
    )
}

/// The rows of both chips' halves, in order.
async fn read<R: AxisName, W: AxisName, D>(
    device: &mut Device,
    rows: &Rows<D, Half<R>, W>,
) -> Vec<D>
where
    D: MaterializableScalar,
{
    rows.to_host::<m![{ Chips }, { Symbol<Half<R>> }, W]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
}

/// A stream's modulation from the recorded six chunks of its block.
async fn modulation(device: &mut Device, chunks: &[f32]) -> Modulation {
    let chunks: Vec<&[f32]> = chunks.chunks_exact(Hidden::SIZE).collect();
    let shift = async |device: &mut Device, at: usize| {
        let shift: Vec<bf16> = chunks[at].iter().copied().map(bf16::from_f32).collect();
        let scale = chunks[at + 1]
            .iter()
            .map(|scale| bf16::from_f32(1.0 + scale))
            .collect::<Vec<_>>();
        Shift {
            shift: replicate(device, &shift).await.unwrap(),
            scale: replicate(device, &scale).await.unwrap(),
        }
    };
    Modulation {
        attention: shift(device, 0).await,
        attention_gate: replicate(device, chunks[2]).await.unwrap(),
        forward: shift(device, 3).await,
        forward_gate: replicate(device, chunks[5]).await.unwrap(),
    }
}

/// Records a Chrome trace into the file `QWEN_IMAGE_TRACE` names, if any, while the result lives.
fn trace() -> Option<impl Sized> {
    use tracing_subscriber::prelude::*;
    let path = std::env::var_os("QWEN_IMAGE_TRACE")?;
    let file = std::fs::File::create(path).unwrap();
    let (layer, trace) = tracing_chrometrace::ChromeLayer::with_writer(file);
    let registry = tracing_subscriber::registry().with(layer);
    Some((tracing::subscriber::set_default(registry), trace))
}

/// `rows` of text padded with zeros to the bucket.
async fn pad<const N: usize>(device: &mut Device, rows: &[f32]) -> Stream<Text<N>> {
    let mut rows = rows.to_vec();
    rows.resize(N * Hidden::SIZE, 0.0);
    share(device, rows).await.unwrap()
}

/// `(x - mean) / sqrt(var + 1e-6) * (1 + scale) + shift` of FP32 rows.
#[device(chip = 2)]
fn modulated<R: AxisName>(
    device: &mut Device,
    shift: &Shift,
    epsilon: &HbmTensor<f32, Chips, m![1]>,
    rows: &Stream<R>,
) -> Rows<bf16, Half<R>, Hidden> {
    shift.norm(device, epsilon, rows)
}

/// The host's rotation angles are the recorded ones within 1e-6.
#[test]
#[ignore = "reads the recorded reference run"]
fn host_tables_match_the_reference() {
    let near = |got: &[f32], expected: &[f32]| {
        assert_eq!(got.len(), expected.len());
        for (at, (got, expected)) in got.iter().zip(expected).enumerate() {
            let bound = 1e-6 * expected.abs().max(1.0);
            assert!((got - expected).abs() <= bound, "{at}: {got} vs {expected}");
        }
    };
    for (tag, side) in [("r256_s50_fp32", 16), ("r1024_s50_fp32", 64)] {
        let recorded = Recorded::new(tag);
        let grid = Grid {
            height: side,
            width: side,
        };
        let polar = |position| host::angles(position).map(|angle| [angle.cos(), angle.sin()]);
        let image: Vec<f32> = (0..grid.rows())
            .flat_map(|row| polar(grid.image(row)).concat())
            .collect();
        near(&image, &recorded.get("img_freqs"));
        let expected = recorded.get("txt_freqs");
        let text: Vec<f32> = (0..expected.len() / image.len().div_euclid(grid.rows()))
            .flat_map(|row| polar(grid.text(row)).concat())
            .collect();
        near(&text, &expected);
    }
}

/// The adaptive norm of the first block's recorded image rows is `n * w + b`, evaluated in FP64 on
/// the BF16 `w` and `b` the device reads, within the one rounding of its result and the FP32
/// rounding of its terms. It agrees with the recorded FP32 rows, whose operands are unrounded.
#[tokio::test]
#[ignore = "reads the recorded reference run"]
async fn adaptive_norm_matches_the_reference() {
    let recorded = Recorded::new("r1024_s2_fp32");
    let mut device = open(Topology { chips: 2, pes: 8 });
    let input = recorded.get("block0.in.image");
    let rows: Stream<Image> = share(&mut device, input.clone()).await.unwrap();
    let chunks = recorded.get("block0.img_mod.out");
    let of_image = modulation(&mut device, &chunks).await;
    let epsilon = replicate(&mut device, &[1e-6_f32]).await.unwrap();
    let got = launch(
        modulated,
        (&mut device, &of_image.attention, &epsilon, &rows),
    )
    .await
    .unwrap();
    let got: Vec<f32> = (read::<Image, _, _>(&mut device, &got).await.into_iter())
        .map(bf16::to_f32)
        .collect();
    let narrow = |value: f32| f64::from(bf16::from_f32(value).to_f32());
    let (shift, scale) = (&chunks[..Hidden::SIZE], &chunks[Hidden::SIZE..]);
    for (row, (got, input)) in (got.chunks_exact(Hidden::SIZE))
        .zip(input.chunks_exact(Hidden::SIZE))
        .enumerate()
    {
        let count = Hidden::SIZE as f64;
        let mean = input.iter().map(|&x| f64::from(x)).sum::<f64>() / count;
        let variance = (input.iter().map(|&x| (f64::from(x) - mean).powi(2))).sum::<f64>() / count;
        for (column, (&got, &x)) in got.iter().zip(input).enumerate() {
            let term =
                (f64::from(x) - mean) / (variance + 1e-6).sqrt() * narrow(1.0 + scale[column]);
            let shift = narrow(shift[column]);
            let expected = term + shift;
            let bound = expected.abs() / 256.0 + (term.abs() + shift.abs()) * 1e-5;
            assert!(
                (f64::from(got) - expected).abs() <= bound,
                "row {row} column {column}: {got} vs {expected}"
            );
        }
    }
    let (cosine, error) = agreement(&got, &recorded.get("block0.attn.in.image"));
    println!("adaptive norm: cosine {cosine:.8}, relative rms {error:.2e}");
    assert!(cosine > 0.999_99);
}

/// Four blocks on the recorded FP32 inputs of the first step, each stream's output at a cosine of
/// 0.9999. Diffusers' own BF16 run is printed beside it.
///
/// The image does not depend on how far the text is padded, bit for bit.
#[tokio::test]
#[ignore = "reads the recorded reference run and the checkpoint"]
async fn blocks_match_the_reference() {
    let recorded = Recorded::new("r1024_s2_fp32");
    let rounded = Recorded::new("r1024_s50_bf16");
    let mut device = open(Topology { chips: 2, pes: 8 });
    let checkpoint = checkpoint();
    let silu = |value: f32| value / (1.0 + (-value).exp());
    let condition = [recorded.get("temb").into_iter().map(silu).collect()];
    let tokens = recorded.get("block0.in.text").len() / Hidden::SIZE;
    let context = context(&mut device, GRID, tokens).await.unwrap();
    let mut failed = Vec::new();
    for block in [0, 1, 29, 59] {
        let name = format!("transformer_blocks.{block}");
        let layer: Layer = Loading::new(&mut device)
            .field(&name, &name, |cx| Layer::load(cx, &checkpoint))
            .unwrap();
        let modulations = (
            modulation(&mut device, &layer.image.0.apply(&condition)[0]).await,
            modulation(&mut device, &layer.text.0.apply(&condition)[0]).await,
        );
        let part = |part: &str| format!("block{block}.{part}");
        let image: Stream<Image> = share(&mut device, recorded.get(&part("in.image")))
            .await
            .unwrap();
        let text = recorded.get(&part("in.text"));
        let short = pad::<256>(&mut device, &text).await;
        let trace = (block == 0).then(trace);
        let (of_image, of_text) = launch(
            dual_stream,
            (
                &mut device,
                &layer.block,
                &context,
                &modulations,
                &image,
                &short,
            ),
        )
        .await
        .unwrap();
        drop(trace);
        let got = read::<Image, _, _>(&mut device, &of_image).await;
        let of_text = read::<Text<256>, _, _>(&mut device, &of_text).await;
        for (stream, got) in [
            ("image", &got[..]),
            ("text", &of_text[..tokens * Hidden::SIZE]),
        ] {
            let expected = recorded.get(&part(&format!("out.{stream}")));
            let (cosine, error) = agreement(got, &expected);
            let own = agreement(&rounded.get(&part(&format!("out.{stream}"))), &expected);
            println!(
                "block {block} {stream}: cosine {cosine:.6}, relative rms {error:.2e}; \
                 Diffusers in BF16 {:.6}, {:.2e}",
                own.0, own.1
            );
            if cosine < 0.9999 {
                failed.push(part(stream));
            }
        }

        let long = pad::<1024>(&mut device, &text).await;
        let (padded, _) = launch(
            dual_stream,
            (
                &mut device,
                &layer.block,
                &context,
                &modulations,
                &image,
                &long,
            ),
        )
        .await
        .unwrap();
        let padded = read::<Image, _, _>(&mut device, &padded).await;
        let differing = got.iter().zip(&padded).filter(|(a, b)| a != b).count();
        println!("block {block}: {differing} image values differ between text buckets");
        if differing > 0 {
            failed.push(part("padding"));
        }
    }
    assert!(failed.is_empty(), "{failed:?}");
}

/// The mean absolute error over the expected values' mean magnitude.
fn relative_l1(got: &[f32], expected: &[f32]) -> f64 {
    assert_eq!(got.len(), expected.len());
    let error: f64 = (got.iter().zip(expected))
        .map(|(&got, &expected)| (f64::from(got) - f64::from(expected)).abs())
        .sum();
    error
        / (expected.iter())
            .map(|&value| f64::from(value).abs())
            .sum::<f64>()
}

/// One call of the whole transformer on the latents, prompt and noise level of an early, a middle
/// and a late step of every recorded run: its error against Diffusers in FP32 is at most 1.15 times
/// that of Diffusers in BF16 on the same inputs. Latents of another shape are refused.
#[tokio::test]
#[ignore = "reads the recorded calls and the checkpoint"]
async fn errs_no_more_than_bf16() {
    let mut device = open(Topology { chips: 2, pes: 8 });
    let weights: Weights = checkpoint().load(&mut device).unwrap();
    let mut failed = Vec::new();
    let runs = (0..)
        .map(|run| format!("forwards_{run}"))
        .take_while(|tag| Recorded::path(tag).exists());
    let mut compared = 0;
    for (run, tag) in runs.enumerate() {
        compared += 1;
        let recorded = Recorded::new(&tag);
        let rows = recorded.get("prompt");
        let prompt = Prompt::<256>::new(&mut device, &weights, GRID, &rows)
            .await
            .unwrap();
        for name in ["early", "middle", "late"] {
            let get = |part: &str| recorded.get(&format!("{name}.{part}"));
            let level = get("level");
            let modulation = host::Modulation::schedule(&weights, &level);
            let modulations = Modulations::upload(&mut device, &modulation[0])
                .await
                .unwrap();
            let latents = get("latents");
            let short = &latents[Latent::SIZE..];
            let refused = prompt
                .velocity(&mut device, &weights, &modulations, short)
                .await;
            assert_eq!(
                refused.unwrap_err().kind(),
                std::io::ErrorKind::InvalidInput
            );
            let velocity = prompt
                .velocity(&mut device, &weights, &modulations, &latents)
                .await
                .unwrap();
            let expected = get("fp32");
            let error = relative_l1(&velocity, &expected);
            let own = relative_l1(&get("bf16"), &expected);
            let ratio = error / own;
            println!(
                "run {run}, {} prompt tokens, {name} (level {:.3}): relative L1 {error:.2e}, \
                 Diffusers in BF16 {own:.2e}, ratio {ratio:.3}",
                rows.len() / Caption::SIZE,
                level[0]
            );
            if ratio.is_nan() || ratio > 1.15 {
                failed.push((run, name, ratio));
            }
        }
    }
    assert!(compared > 0, "no recorded calls");
    assert!(failed.is_empty(), "{failed:?}");
}

/// The guided velocity, each patch scaled back to the conditional one's length, as Diffusers does.
fn guide(conditional: &[f32], unconditional: &[f32]) -> Vec<f32> {
    let norm = |patch: &[f32]| patch.iter().map(|value| value * value).sum::<f32>().sqrt();
    (conditional.chunks_exact(Latent::SIZE))
        .zip(unconditional.chunks_exact(Latent::SIZE))
        .flat_map(|(conditional, unconditional)| {
            let guided: Vec<f32> = (conditional.iter().zip(unconditional))
                .map(|(c, u)| u + GUIDANCE * (c - u))
                .collect();
            let ratio = norm(conditional) / norm(&guided);
            guided.into_iter().map(move |value| value * ratio)
        })
        .collect()
}

/// Reports how far the latents of a recorded run drift at every step, guided where the run has a
/// negative prompt. There is no bar: the steps amplify differences the size of a rounding, by an
/// amount that depends on the prompt and the starting noise.
#[tokio::test]
#[ignore = "reads the recorded reference run and the checkpoint"]
async fn reports_a_whole_run() {
    let tag = std::env::var("QWEN_IMAGE_TAG").unwrap_or("r1024_s50_fp32".into());
    let recorded = Recorded::new(&tag);
    let mut device = open(Topology { chips: 2, pes: 8 });
    let start = Instant::now();
    let weights: Weights = checkpoint().load(&mut device).unwrap();
    println!("loaded in {:.1?}", start.elapsed());

    let levels = recorded.get("sigmas");
    let steps = levels.len() - 1;
    let start = Instant::now();
    let schedule = host::Modulation::schedule(&weights, &levels[..steps]);
    println!("modulated {steps} steps in {:.1?}", start.elapsed());

    let rows = recorded.get("model.encoder_hidden_states");
    println!("{} prompt tokens", rows.len() / Caption::SIZE);
    let prompt = Prompt::<256>::new(&mut device, &weights, GRID, &rows)
        .await
        .unwrap();
    let name = "negative.encoder_hidden_states";
    let negative = if recorded.holds(name) {
        let rows = recorded.get(name);
        let prompt = Prompt::<256>::new(&mut device, &weights, GRID, &rows).await;
        Some(prompt.unwrap())
    } else {
        None
    };
    let mut latents = recorded.get("model.hidden_states");
    let start = Instant::now();
    let mut last = (0.0, 0.0);
    for (step, modulation) in schedule.iter().enumerate() {
        let modulations = Modulations::upload(&mut device, modulation).await.unwrap();
        let trace = (step == 0).then(trace);
        let mut velocity = prompt
            .velocity(&mut device, &weights, &modulations, &latents)
            .await
            .unwrap();
        drop(trace);
        if step == 0 {
            let first = agreement(&velocity, &recorded.get("velocity"));
            println!("velocity (cosine, relative rms): {first:?}");
        }
        if let Some(negative) = &negative {
            let unconditional = negative
                .velocity(&mut device, &weights, &modulations, &latents)
                .await
                .unwrap();
            velocity = guide(&velocity, &unconditional);
        }
        for (value, velocity) in latents.iter_mut().zip(&velocity) {
            *value += (levels[step + 1] - levels[step]) * velocity;
        }
        last = agreement(&latents, &recorded.get(&format!("latents.{step}")));
        println!(
            "step {step}: latents {last:?}, {:.1?} since the first step",
            start.elapsed()
        );
    }
    let expected = recorded.get(&format!("latents.{}", steps - 1));
    let (low, high) = expected
        .iter()
        .fold((f32::MAX, f32::MIN), |(low, high), &value| {
            (low.min(value), high.max(value))
        });
    let error = (latents.iter().zip(&expected))
        .map(|(got, expected)| f64::from(got - expected).powi(2))
        .sum::<f64>()
        / expected.len() as f64;
    let psnr = 10.0 * (f64::from(high - low).powi(2) / error).log10();
    println!("final latents: cosine {:.6}, PSNR {psnr:.2} dB", last.0);
    assert!(psnr.is_finite());
}
