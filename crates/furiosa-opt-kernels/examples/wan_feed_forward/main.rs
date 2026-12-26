//! One chip's Wan feed-forward residual, and the NVFP4 restoration under a tensor scale, against
//! FP64 host execution over synthetic weights.

#![feature(register_tool, proc_macro_hygiene, stmt_expr_attributes)]
#![register_tool(furiosa_opt)]

#[path = "../minimax_h3_v2_choice/trace.rs"]
#[allow(dead_code)]
mod trace;

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::models::diffusion::wan::{
    Expanded, FeedForward, Hidden, RowsHbm, StepHbm, Tokens, Vectors, feed_forward,
};
use furiosa_opt_kernels::ops::linear::restore::Restore;
use furiosa_opt_std::prelude::*;

type Failure = Box<dyn std::error::Error>;
type Chip = m![1];

const HIDDEN: usize = Hidden::SIZE;
const EXPANDED: usize = Expanded::SIZE;
/// Input groups whose partials sum with a bias.
const PARTS: f32 = 32.0;
const EPSILON: f64 = 1e-6;

// A slice holds 55296 codes, whose block scales take more than one register.
axes![Codes = 28311552];
type Clusters = m![Codes / 14155776];
type Slices = m![Codes % 14155776 / 55296];

/// Restores every slice's codes under one tensor scale.
#[device(chip = 1)]
fn restore(
    device: &mut Device,
    codes: &HbmTensor<f4e2m1, Chip, m![Codes]>,
    scales: &HbmTensor<f8e4m3, Chip, m![Codes / 16]>,
    factor: &HbmTensor<f32, Chip, m![1 # 8]>,
) -> HbmTensor<bf16, Chip, m![Codes]> {
    let codes: DmTensor<f4e2m1, Chip, Clusters, Slices, m![Codes % 55296]> =
        codes.to_dm(&mut device.tdma);
    let scales: DmTensor<f8e4m3, Chip, Clusters, Slices, m![Codes % 55296 / 16]> =
        scales.to_dm(&mut device.tdma);
    let factor: DmTensor<f32, Chip, Clusters, Slices, m![1 # 8]> = factor.to_dm(&mut device.tdma);
    let factor: VrfTensor<f32, Chip, Clusters, Slices, m![1 # 8]> = device
        .sub
        .begin(factor.view())
        .fetch::<m![1], m![1 # 8]>()
        .collect::<m![1], m![1 # 8]>()
        .to_vrf();
    Restore::<DmTensor<bf16, Chip, Clusters, Slices, m![Codes % 55296]>>::new()
        .forward(device, ((codes.view(), scales.view()), &factor))
        .to_hbm(&mut device.tdma)
}

/// A repeatable stream of values in `[-1, 1)`.
struct Noise(u64);

impl Noise {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn values(&mut self, count: usize, scale: f32) -> Vec<bf16> {
        let mut value = || ((self.bits() >> 40) as f32 / (1u32 << 23) as f32 - 1.0) * scale;
        (0..count).map(|_| bf16::from_f32(value())).collect()
    }
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> Result<HbmTensor<D, Chip, E>, Failure> {
    let host = HostTensor::<D, E>::from_vec(values);
    Ok(host.to_hbm::<Chip, E>(&mut device.pdma).await?)
}

fn wide(values: &[bf16]) -> Vec<f64> {
    values.iter().map(|v| f64::from(v.to_f32())).collect()
}

/// `matrix * row + bias`, over threads.
fn project(matrix: &[bf16], bias: &[f32], row: &[f64]) -> Vec<f64> {
    let mut output = vec![0.0; bias.len()];
    let chunk = bias.len().div_ceil(64);
    std::thread::scope(|scope| {
        for (at, output) in output.chunks_mut(chunk).enumerate() {
            scope.spawn(move || {
                for (out, value) in output.iter_mut().enumerate() {
                    let index = at * chunk + out;
                    let weights = &matrix[index * row.len()..][..row.len()];
                    let sum: f64 = weights
                        .iter()
                        .zip(row)
                        .map(|(w, x)| f64::from(w.to_f32()) * x)
                        .sum();
                    *value = sum + f64::from(bias[index]);
                }
            });
        }
    });
    output
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let spans = trace::SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;
    let mut noise = Noise(0x9e37_79b9_7f4a_7c15);
    let up = noise.values(EXPANDED * HIDDEN, 0.02);
    let down = noise.values(HIDDEN * EXPANDED, 0.02);
    let bias = |noise: &mut Noise, count| -> Vec<f32> {
        noise
            .values(count, 0.5)
            .iter()
            .map(|v| v.to_f32())
            .collect()
    };
    let (up_bias, down_bias) = (bias(&mut noise, EXPANDED), bias(&mut noise, HIDDEN));
    let mut step = bias(&mut noise, Vectors::SIZE * HIDDEN);
    for gain in &mut step[HIDDEN..2 * HIDDEN] {
        *gain += 1.0;
    }
    let rows = noise.values(Tokens::SIZE * HIDDEN, 3.0);
    let bytes: Vec<u8> = (0..Codes::SIZE / 2).map(|_| noise.bits() as u8).collect();
    let blocks: Vec<f8e4m3> = (noise.values(Codes::SIZE / 16, 100.0).iter())
        .map(|v| f8e4m3::from_f32(v.to_f32().abs() + 1.0))
        .collect();
    let factor = 0.001_234_567_f32;

    let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
    let parts = |bias: &[f32]| bias.iter().map(|b| b / PARTS).collect::<Vec<_>>();
    let weights = FeedForward {
        up: load(&mut device, up.clone()).await?,
        up_bias: load(&mut device, parts(&up_bias)).await?,
        down: load(&mut device, down.clone()).await?,
        down_bias: load(&mut device, parts(&down_bias)).await?,
    };
    let input: RowsHbm = load(&mut device, rows.clone()).await?;
    let modulation: StepHbm = load(&mut device, step.clone()).await?;
    let mut times = Vec::new();
    let mut output = None;
    for _ in 0..7 {
        spans.clear();
        let args = (&mut device, &weights, &input, &modulation);
        output = Some(launch(feed_forward, args).await?);
        let tasks: Vec<f64> = (spans.take().iter())
            .filter(|s| s.get("name").is_some_and(|n| n == "Task"))
            .map(|s| {
                let cycle = |key| -> f64 { s[key].parse().expect("cycle") };
                (cycle("end_cycle") - cycle("begin_cycle")) / (1e3 * trace::CYCLES_PER_US)
            })
            .collect();
        times.push(tasks.first().copied().unwrap_or(f64::NAN));
    }
    let output = output.expect("a launch ran");
    let output = output
        .to_host::<m![Tokens, Hidden]>(&mut device.pdma)
        .await?
        .into_vec();
    let mut worst: f64 = 0.0;
    for row in [0, 7, 63, 64, 300, 511] {
        let base = wide(&rows[row * HIDDEN..][..HIDDEN]);
        let mean = base.iter().sum::<f64>() / HIDDEN as f64;
        let variance = base.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / HIDDEN as f64;
        let normed: Vec<f64> = (base
            .iter()
            .zip(&step[..HIDDEN])
            .zip(&step[HIDDEN..2 * HIDDEN]))
        .map(|((x, shift), gain)| {
            (x - mean) / (variance + EPSILON).sqrt() * f64::from(*gain) + f64::from(*shift)
        })
        .collect();
        let active: Vec<f64> = (project(&up, &up_bias, &normed).iter())
            .map(|x| {
                let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3));
                0.5 * x * (1.0 + inner.tanh())
            })
            .collect();
        let branch = project(&down, &down_bias, &active);
        let want: Vec<f64> = (base.iter().zip(&branch).zip(&step[2 * HIDDEN..]))
            .map(|((x, y), gate)| x + f64::from(*gate) * y)
            .collect();
        let got = wide(&output[row * HIDDEN..][..HIDDEN]);
        let error: f64 = got.iter().zip(&want).map(|(g, w)| (g - w).powi(2)).sum();
        let norm: f64 = want.iter().map(|w| w * w).sum();
        worst = worst.max((error / norm).sqrt());
        println!("row {row}\trel_l2 {:.6}", (error / norm).sqrt());
    }
    let bad = output.iter().filter(|v| !v.to_f32().is_finite()).count();
    println!(
        "feed_forward ms {:.3}\tworst rel_l2 {worst:.6}\tnonfinite {bad}",
        trace::median(&mut times)
    );

    let host = HostTensor::<f4e2m1, m![Codes]>::try_from(HostBuffer::from_vec(bytes.clone()))?;
    let codes = host.to_hbm::<Chip, m![Codes]>(&mut device.pdma).await?;
    let scales = load(&mut device, blocks.clone()).await?;
    let scalar = load(&mut device, vec![factor; 8]).await?;
    let restored = launch(restore, (&mut device, &codes, &scales, &scalar)).await?;
    let restored = restored
        .to_host::<m![Codes]>(&mut device.pdma)
        .await?
        .into_vec();
    let value = |code: u8| {
        let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        if code & 8 == 0 { magnitude } else { -magnitude }
    };
    let wrong = (restored.iter().enumerate())
        .filter(|(at, got)| {
            let code = bytes[at / 2] >> (4 * (at % 2)) & 15;
            let want = value(code) * blocks[at / 16].to_f32() * factor;
            bf16::from_f32(want).to_f32() != got.to_f32()
        })
        .count();
    println!("restore: {wrong} of {} values differ", restored.len());
    match worst < 0.02 && bad == 0 && wrong == 0 {
        true => Ok(()),
        false => Err("a value missed its reference".into()),
    }
}
