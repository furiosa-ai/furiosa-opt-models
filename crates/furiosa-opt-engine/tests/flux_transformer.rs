//! FLUX.1-dev's transformer on the chip, its embeddings, blocks, output and whole step each
//! against diffusers' FP32 activations on the same inputs.
//!
//! The tests read the published checkpoint and a recorded reference, both local: set
//! `FURIOSA_FLUX_CHECKPOINT` to the pipeline's directory and `FURIOSA_FLUX_REFERENCES` to the
//! reference directory (`inputs.safetensors`, `outputs.safetensors`). Without them the tests
//! are ignored: `cargo furiosa-opt test -p furiosa-opt-engine --release --test flux_transformer
//! -- --ignored --test-threads 1`.

#![feature(adt_const_params, unsized_const_params, register_tool)]
#![register_tool(furiosa_opt)]

use std::path::PathBuf;

use furiosa_opt_engine::forward;
use furiosa_opt_models::load::Checkpoint;
use furiosa_opt_models::models::diffusion::flux::transformer::{
    self as flux, Batch, Conditioning, Frequencies, Hidden, Image, Latent, Operands, Rows,
    Sequence, Text,
};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use safetensors::SafeTensors;

/// FLUX.1-dev's rotary base.
const THETA: f32 = 10_000.0;

fn directory(variable: &str) -> PathBuf {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| panic!("set {variable}"))
}

/// The transformer's tensors under `prefix`, the prefix taken off their names.
fn part(prefix: &str) -> Checkpoint {
    select(|name| name.strip_prefix(prefix).map(str::to_owned))
}

/// The transformer's tensors under any of `prefixes`, their names kept.
fn under(prefixes: &[&str]) -> Checkpoint {
    select(|name| {
        prefixes
            .iter()
            .any(|p| name.starts_with(p))
            .then(|| name.to_owned())
    })
}

/// The transformer's tensors `rename` names, under the names it gives them.
fn select(rename: impl Fn(&str) -> Option<String>) -> Checkpoint {
    let transformer = Checkpoint::new(
        directory("FURIOSA_FLUX_CHECKPOINT").join("transformer"),
        None,
    )
    .unwrap();
    let mut part = Checkpoint::default();
    for name in transformer.names() {
        if let Some(renamed) = rename(&name) {
            let view = transformer.get(&name).unwrap();
            part.insert(&renamed, view.dtype(), view.shape(), view.data().to_vec())
                .unwrap();
        }
    }
    part
}

const EMBEDDINGS: &[&str] = &["x_embedder.", "context_embedder.", "time_text_embed."];
const OUTPUT: &[&str] = &["norm_out.", "proj_out."];

/// The recorded FP32 values of `name` in `file`.
fn recorded(file: &str, name: &str) -> Vec<f32> {
    let bytes = std::fs::read(directory("FURIOSA_FLUX_REFERENCES").join(file)).unwrap();
    let tensors = SafeTensors::deserialize(&bytes).unwrap();
    let view = tensors.tensor(name).unwrap();
    assert_eq!(view.dtype(), safetensors::Dtype::F32, "{name}");
    (view.data().as_chunks::<4>().0.iter())
        .map(|bytes| f32::from_le_bytes(*bytes))
        .collect()
}

/// Joint positions: every text row at the origin, image row `r * 64 + c` at `(0, r, c)`.
fn positions() -> Vec<[f32; 3]> {
    let image = recorded("inputs.safetensors", "image_ids");
    let mut positions = vec![[0.0; 3]; Text::SIZE];
    positions.extend(image.as_chunks::<3>().0.iter().copied());
    assert_eq!(positions.len(), Sequence::SIZE);
    positions
}

async fn rows<R: AxisName, W: AxisName>(device: &mut Device, values: &[f32]) -> Rows<R, W> {
    let values = values
        .iter()
        .map(|v| bf16::from_f32(*v))
        .collect::<Vec<_>>();
    HostTensor::<bf16, m![R, W]>::from_vec(values)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn conditioning(device: &mut Device, temb: &[f32]) -> Conditioning {
    rows::<flux::Batch, Hidden>(device, &temb.repeat(flux::Batch::SIZE)).await
}

/// `values` in every batch row.
async fn batch<W: AxisName>(device: &mut Device, values: &[f32]) -> Rows<Batch, W> {
    rows(device, &values.repeat(Batch::SIZE)).await
}

async fn host<R: AxisName, W: AxisName>(device: &mut Device, rows: Rows<R, W>) -> Vec<f32> {
    rows.to_host::<m![R, W]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec()
        .iter()
        .map(|v| v.to_f32())
        .collect()
}

/// The RMS of the difference over the RMS of the reference, and the worst hidden-width row's.
fn relative(got: &[f32], expected: &[f32]) -> (f64, f64) {
    relative_rows(got, expected, Hidden::SIZE)
}

/// The RMS of the difference over the RMS of the reference, and the worst `width`-feature row's.
fn relative_rows(got: &[f32], expected: &[f32], width: usize) -> (f64, f64) {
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

fn device() -> Device {
    furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 })
}

/// The first paired block's text and image rows agree with diffusers' within BF16's error.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn paired_block_matches_diffusers() {
    let _trace = std::env::var_os("FURIOSA_FLUX_TRACE").map(|path| trace(&path));
    let mut device = device();
    let block: flux::Paired = part("transformer_blocks.0.").load(&mut device).unwrap();
    let step = Operands::upload(&mut device, &positions(), THETA)
        .await
        .unwrap();
    let block_in = |key: &str| {
        recorded(
            "outputs.safetensors",
            &format!("transformer_blocks.0.in.{key}"),
        )
    };
    let conditioning = conditioning(&mut device, &block_in("temb")).await;
    let text: Rows<Text> = rows(&mut device, &block_in("encoder_hidden_states")).await;
    let image: Rows<Image> = rows(&mut device, &block_in("hidden_states")).await;
    let (text, image) = launch(
        forward,
        (
            &mut device,
            &block,
            (&step, &conditioning),
            &mut (),
            (&text, &image),
        ),
    )
    .await
    .unwrap();
    let text = host(&mut device, text).await;
    let image = host(&mut device, image).await;
    let text = relative(
        &text,
        &recorded("outputs.safetensors", "transformer_blocks.0.out.0"),
    );
    let image = relative(
        &image,
        &recorded("outputs.safetensors", "transformer_blocks.0.out.1"),
    );
    eprintln!("paired block 0: text {text:?}, image {image:?}");
    assert!(
        text.0 < 0.02 && image.0 < 0.02,
        "text {text:?}, image {image:?}"
    );
}

/// The first joint block's rows agree with diffusers' within BF16's error.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn joint_block_matches_diffusers() {
    let _trace = std::env::var_os("FURIOSA_FLUX_TRACE").map(|path| trace(&path));
    let mut device = device();
    let block: flux::Joint = part("single_transformer_blocks.0.")
        .load(&mut device)
        .unwrap();
    let step = Operands::upload(&mut device, &positions(), THETA)
        .await
        .unwrap();
    let block_in = |key: &str| {
        recorded(
            "outputs.safetensors",
            &format!("single_transformer_blocks.0.in.{key}"),
        )
    };
    let conditioning = conditioning(&mut device, &block_in("temb")).await;
    let mut joint = block_in("encoder_hidden_states");
    joint.extend(block_in("hidden_states"));
    let joint: Rows<Sequence> = rows(&mut device, &joint).await;
    let joint = launch(
        forward,
        (&mut device, &block, (&step, &conditioning), &mut (), &joint),
    )
    .await
    .unwrap();
    let joint = host(&mut device, joint).await;
    let (text, image) = joint.split_at(Text::SIZE * Hidden::SIZE);
    let text = relative(
        text,
        &recorded("outputs.safetensors", "single_transformer_blocks.0.out.0"),
    );
    let image = relative(
        image,
        &recorded("outputs.safetensors", "single_transformer_blocks.0.out.1"),
    );
    eprintln!("joint block 0: text {text:?}, image {image:?}");
    assert!(
        text.0 < 0.02 && image.0 < 0.02,
        "text {text:?}, image {image:?}"
    );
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

/// The sinusoids of the step's timestep and guidance scale, each times 1,000 as diffusers scales them.
fn sinusoids() -> (Vec<f32>, Vec<f32>) {
    let timestep = recorded("inputs.safetensors", "timestep")[0];
    let guidance = recorded("inputs.safetensors", "guidance")[0];
    (
        flux::sinusoid(timestep * 1000.0),
        flux::sinusoid(guidance * 1000.0),
    )
}

/// The embeddings' text rows, image rows and conditioning agree with diffusers'.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn embeddings_match_diffusers() {
    let mut device = device();
    let embeddings: flux::Embeddings = under(EMBEDDINGS).load(&mut device).unwrap();
    let latents: Rows<Image, Latent> =
        rows(&mut device, &recorded("inputs.safetensors", "sample")).await;
    let encoded: Rows<Text, flux::Encoded> =
        rows(&mut device, &recorded("outputs.safetensors", "t5_hidden")).await;
    let (timestep, guidance) = sinusoids();
    let timestep: Rows<Batch, Frequencies> = batch(&mut device, &timestep).await;
    let guidance: Rows<Batch, Frequencies> = batch(&mut device, &guidance).await;
    let pooled: Rows<Batch, flux::Pooled> =
        batch(&mut device, &recorded("outputs.safetensors", "clip_pooled")).await;
    let (text, image, conditioning) = launch(
        forward,
        (
            &mut device,
            &embeddings,
            (),
            &mut (),
            (&latents, &encoded, &timestep, &guidance, &pooled),
        ),
    )
    .await
    .unwrap();
    let text = relative(
        &host(&mut device, text).await,
        &recorded("outputs.safetensors", "context_embedder"),
    );
    let image = relative(
        &host(&mut device, image).await,
        &recorded("outputs.safetensors", "x_embedder"),
    );
    let conditioning = host(&mut device, conditioning).await;
    let temb = recorded("outputs.safetensors", "temb");
    let conditioning = relative(&conditioning, &temb.repeat(Batch::SIZE));
    eprintln!("embeddings: text {text:?}, image {image:?}, conditioning {conditioning:?}");
    assert!(
        text.0 < 0.02 && image.0 < 0.02 && conditioning.0 < 0.02,
        "text {text:?}, image {image:?}, conditioning {conditioning:?}"
    );
}

/// The output's velocity from the last joint block's rows agrees with diffusers'.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn output_matches_diffusers() {
    let mut device = device();
    let output: flux::Output = under(OUTPUT).load(&mut device).unwrap();
    let step = Operands::upload(&mut device, &positions(), THETA)
        .await
        .unwrap();
    let last = |key: &str| {
        recorded(
            "outputs.safetensors",
            &format!("single_transformer_blocks.37.{key}"),
        )
    };
    let conditioning = conditioning(&mut device, &last("in.temb")).await;
    let mut joint = last("out.0");
    joint.extend(last("out.1"));
    let joint: Rows<Sequence> = rows(&mut device, &joint).await;
    let velocity = launch(
        forward,
        (
            &mut device,
            &output,
            (&step, &conditioning),
            &mut (),
            &joint,
        ),
    )
    .await
    .unwrap();
    let velocity = host(&mut device, velocity).await;
    let velocity = relative_rows(
        &velocity,
        &recorded("outputs.safetensors", "velocity"),
        Latent::SIZE,
    );
    eprintln!("output: velocity {velocity:?}");
    assert!(velocity.0 < 0.02, "velocity {velocity:?}");
}

/// A whole step's velocity, every block in turn, agrees with diffusers' FP32 velocity.
#[tokio::test(flavor = "current_thread")]
#[ignore = "needs FURIOSA_FLUX_CHECKPOINT and FURIOSA_FLUX_REFERENCES"]
async fn transformer_matches_diffusers() {
    let mut device = device();
    let embeddings: flux::Embeddings = under(EMBEDDINGS).load(&mut device).unwrap();
    let output: flux::Output = under(OUTPUT).load(&mut device).unwrap();
    let paired: Vec<flux::Paired> = (0..19)
        .map(|i| {
            part(&format!("transformer_blocks.{i}."))
                .load(&mut device)
                .unwrap()
        })
        .collect();
    let joint: Vec<flux::Joint> = (0..38)
        .map(|i| {
            part(&format!("single_transformer_blocks.{i}."))
                .load(&mut device)
                .unwrap()
        })
        .collect();
    let step = Operands::upload(&mut device, &positions(), THETA)
        .await
        .unwrap();
    let latents: Rows<Image, Latent> =
        rows(&mut device, &recorded("inputs.safetensors", "sample")).await;
    let encoded: Rows<Text, flux::Encoded> =
        rows(&mut device, &recorded("outputs.safetensors", "t5_hidden")).await;
    let (timestep, guidance) = sinusoids();
    let timestep: Rows<Batch, Frequencies> = batch(&mut device, &timestep).await;
    let guidance: Rows<Batch, Frequencies> = batch(&mut device, &guidance).await;
    let pooled: Rows<Batch, flux::Pooled> =
        batch(&mut device, &recorded("outputs.safetensors", "clip_pooled")).await;
    // The first step loads every kernel; the later ones are the steady state.
    let _trace = std::env::var_os("FURIOSA_FLUX_TRACE").map(|path| trace(&path));
    let mut times = Vec::new();
    let mut last = None;
    for _ in 0..3 {
        let started = std::time::Instant::now();
        let (mut text, mut image, conditioning) = launch(
            forward,
            (
                &mut device,
                &embeddings,
                (),
                &mut (),
                (&latents, &encoded, &timestep, &guidance, &pooled),
            ),
        )
        .await
        .unwrap();
        for block in &paired {
            (text, image) = launch(
                forward,
                (
                    &mut device,
                    block,
                    (&step, &conditioning),
                    &mut (),
                    (&text, &image),
                ),
            )
            .await
            .unwrap();
        }
        let mut sequence = launch(
            forward,
            (&mut device, &flux::Join, (), &mut (), (&text, &image)),
        )
        .await
        .unwrap();
        for block in &joint {
            sequence = launch(
                forward,
                (
                    &mut device,
                    block,
                    (&step, &conditioning),
                    &mut (),
                    &sequence,
                ),
            )
            .await
            .unwrap();
        }
        let velocity = launch(
            forward,
            (
                &mut device,
                &output,
                (&step, &conditioning),
                &mut (),
                &sequence,
            ),
        )
        .await
        .unwrap();
        device.synchronize().await.unwrap();
        times.push(started.elapsed());
        last = Some(velocity);
    }
    let velocity = last.unwrap();
    let elapsed = times[1..].iter().min().unwrap();
    eprintln!("transformer steps: {times:?}");
    let velocity = host(&mut device, velocity).await;
    let velocity = relative_rows(
        &velocity,
        &recorded("outputs.safetensors", "velocity"),
        Latent::SIZE,
    );
    eprintln!("transformer: velocity {velocity:?} in {elapsed:?}");
    assert!(velocity.0 < 0.05, "velocity {velocity:?}");
}

mod timing {
    use super::*;
    use furiosa_opt_models::Op;
    use furiosa_opt_models::models::diffusion::flux::transformer::{
        Dense, Expanded, Fused, Projected,
    };
    use furiosa_opt_models::ops::linear::Affine;

    axes![Joined = 9216, Wide = 21504];

    const REPEATS: usize = 8;

    #[device(chip = 1)]
    fn project<I: AxisName, O: AxisName>(
        device: &mut Device,
        dense: &Affine<HbmTensor<bf16, m![1], m![O, I]>, HbmTensor<f32, m![1], m![O]>>,
        rows: &Rows<Sequence, I>,
    ) -> Rows<Sequence, O> {
        dense.forward(device, rows)
    }

    async fn time<I: AxisName, O: AxisName>(device: &mut Device) {
        let weight = vec![bf16::from_f32(0.01); O::SIZE * I::SIZE];
        let dense: Dense<I, O> = Affine::new(
            HostTensor::<bf16, m![O, I]>::from_vec(weight)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            HostTensor::<f32, m![O]>::from_vec(vec![0.0; O::SIZE])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );
        let rows: Rows<Sequence, I> =
            super::rows(device, &vec![0.5; Sequence::SIZE * I::SIZE]).await;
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
            drop(outs);
        }
        let each = best / REPEATS as u32;
        let flops = 2.0 * (Sequence::SIZE * I::SIZE * O::SIZE) as f64;
        eprintln!(
            "{} -> {}: {each:?} each, {:.0} TFLOPS",
            I::SIZE,
            O::SIZE,
            flops / each.as_secs_f64() / 1e12
        );
    }

    #[device(chip = 1)]
    fn gelu(device: &mut Device, rows: &Rows<Sequence, Expanded>) -> Rows<Sequence, Expanded> {
        furiosa_opt_models::ops::pointwise::activation::NewGelu.forward(device, rows)
    }

    /// The feed-forward GELU over the joint rows, timed alone.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "timing only"]
    async fn activation() {
        let mut device = device();
        let rows: Rows<Sequence, Expanded> =
            super::rows(&mut device, &vec![0.5; Sequence::SIZE * Expanded::SIZE]).await;
        let mut best = std::time::Duration::MAX;
        for _ in 0..3 {
            let started = std::time::Instant::now();
            let mut outs = Vec::new();
            for _ in 0..REPEATS {
                outs.push(launch(gelu, (&mut device, &rows)).await.unwrap());
            }
            device.synchronize().await.unwrap();
            best = best.min(started.elapsed());
        }
        eprintln!(
            "gelu over {} x {}: {:?} each",
            Sequence::SIZE,
            Expanded::SIZE,
            best / REPEATS as u32
        );
    }

    /// Each projection shape of a block over the joint rows, timed alone.
    #[tokio::test(flavor = "current_thread")]
    #[ignore = "timing only"]
    async fn projections() {
        let mut device = device();
        time::<Hidden, Projected>(&mut device).await;
        time::<Hidden, Joined>(&mut device).await;
        time::<Hidden, Expanded>(&mut device).await;
        time::<Hidden, Wide>(&mut device).await;
        time::<Expanded, Hidden>(&mut device).await;
        time::<Fused, Hidden>(&mut device).await;
    }
}
