//! Four chips' K-EXAONE dense feed-forward layer against FP64 host execution, over synthetic
//! NVFP4 weights at the published sizes.

#![feature(register_tool, proc_macro_hygiene, stmt_expr_attributes)]
#![register_tool(furiosa_opt)]

#[path = "../minimax_h3_v2_choice/trace.rs"]
#[allow(dead_code)]
mod trace;

use furiosa_opt_kernels::models::decoder::exaone_moe::{
    Chips, Coefficients, FeedForward, Hidden, Local, RowsHbm, Tokens, feed_forward,
};
use furiosa_opt_std::prelude::*;

type Failure = Box<dyn std::error::Error>;

const HIDDEN: usize = Hidden::SIZE;
const LOCAL: usize = Local::SIZE;
const CHIPS: usize = 4;
const INTERMEDIATE: usize = CHIPS * LOCAL;
/// Codes under one block scale.
const BLOCK: usize = 16;
/// The first and last row of a tile and of the batch.
const SAMPLES: [usize; 6] = [0, 7, 63, 64, 130, 255];

/// A repeatable stream of values in `[-1, 1)`.
struct Noise(u64);

impl Noise {
    fn bits(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn value(&mut self) -> f32 {
        (self.bits() >> 40) as f32 / (1u32 << 23) as f32 - 1.0
    }
}

/// One projection of every chip, in the order HBM holds it: clusters, output groups, input
/// groups, then a slice's outputs by inputs.
struct Matrix {
    codes: Vec<u8>,
    scales: Vec<f8e4m3>,
    factor: f32,
    /// A chip's outputs and inputs, and those of one slice.
    shape: [usize; 2],
    slice: [usize; 2],
}

impl Matrix {
    fn new(noise: &mut Noise, shape: [usize; 2], slice: [usize; 2]) -> Self {
        let count = CHIPS * shape[0] * shape[1];
        Self {
            codes: (0..count / 2).map(|_| noise.bits() as u8).collect(),
            scales: (0..count / BLOCK)
                .map(|_| f8e4m3::from_f32(noise.value().abs() * 100.0 + 1.0))
                .collect(),
            factor: 1.6e-4,
            shape,
            slice,
        }
    }

    /// The BF16 weight that `chip` restores for its output `row` and input `column`.
    fn weight(&self, chip: usize, row: usize, column: usize) -> f64 {
        let ([rows, columns], [height, width]) = (self.shape, self.slice);
        let group = (chip * rows + row) / height * (columns / width) + column / width;
        let at = (group * height + row % height) * width + column % width;
        let code = self.codes[at / 2] >> (4 * (at % 2)) & 15;
        let magnitude = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][usize::from(code & 7)];
        let signed = if code & 8 == 0 { magnitude } else { -magnitude };
        let value = signed * self.scales[at / BLOCK].to_f32() * self.factor;
        f64::from(bf16::from_f32(value).to_f32())
    }

    async fn load<Codes: M + 'static, Blocks: M + 'static>(
        &self,
        device: &mut Device,
    ) -> Result<Coefficients<Codes, Blocks>, Failure> {
        let codes: HostTensor<f4e2m1, m![{ Chips }, { Codes }]> =
            HostTensor::try_from(HostBuffer::from_vec(self.codes.clone()))?;
        Ok(Coefficients {
            codes: codes.to_hbm(&mut device.pdma).await?,
            scales: load(device, self.scales.clone()).await?,
            factor: load(device, vec![self.factor; 8 * CHIPS]).await?,
        })
    }
}

async fn load<D: MaterializableScalar, E: M + 'static>(
    device: &mut Device,
    values: Vec<D>,
) -> Result<HbmTensor<D, Chips, E>, Failure> {
    let host = HostTensor::<D, m![{ Chips }, { E }]>::from_vec(values);
    Ok(host.to_hbm::<Chips, E>(&mut device.pdma).await?)
}

/// `count` values of `at`, over threads.
fn parallel(count: usize, at: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut output = vec![0.0; count];
    let chunk = count.div_ceil(64);
    std::thread::scope(|scope| {
        for (part, output) in output.chunks_mut(chunk).enumerate() {
            let at = &at;
            scope.spawn(move || {
                for (index, value) in output.iter_mut().enumerate() {
                    *value = at(part * chunk + index);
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
    let gate = Matrix::new(&mut noise, [LOCAL, HIDDEN], [288, 192]);
    let up = Matrix::new(&mut noise, [LOCAL, HIDDEN], [288, 192]);
    let down = Matrix::new(&mut noise, [HIDDEN, LOCAL], [384, 144]);
    let mut values = |scale: f32| -> Vec<bf16> {
        (0..Tokens::SIZE * HIDDEN)
            .map(|_| bf16::from_f32(noise.value() * scale))
            .collect()
    };
    let (rows, residual) = (values(1.7), values(3.0));

    let mut device = Device::new(Topology {
        chips: CHIPS as u8,
        pes: 8,
    })?;
    let weights = FeedForward {
        gate: gate.load(&mut device).await?,
        up: up.load(&mut device).await?,
        down: down.load(&mut device).await?,
    };
    let input: RowsHbm = load(&mut device, rows.repeat(CHIPS)).await?;
    let base: RowsHbm = load(&mut device, residual.repeat(CHIPS)).await?;
    let mut times = Vec::new();
    let mut output = None;
    for _ in 0..7 {
        spans.clear();
        output = Some(launch(feed_forward, (&mut device, &weights, &base, &input)).await?);
        let tasks: Vec<f64> = (spans.take().iter())
            .filter(|s| s.get("name").is_some_and(|n| n == "Task"))
            .map(|s| {
                let cycle = |key| -> f64 { s[key].parse().expect("cycle") };
                (cycle("end_cycle") - cycle("begin_cycle")) / (1e3 * trace::CYCLES_PER_US)
            })
            .collect();
        println!("launch: {} task spans, ms {tasks:.3?}", tasks.len());
        times.push(tasks.iter().copied().fold(f64::NAN, f64::max));
    }
    let output = output.expect("a launch ran");
    let output = output
        .to_host::<m![{ Chips }, Tokens, Hidden]>(&mut device.pdma)
        .await?
        .into_vec();

    let row = |values: &[bf16], at: usize| -> Vec<f64> {
        (values[at * HIDDEN..][..HIDDEN].iter())
            .map(|v| f64::from(v.to_f32()))
            .collect()
    };
    let (mut cosine, mut worst) = (1.0_f64, 0.0_f64);
    for at in SAMPLES {
        let x = row(&rows, at);
        let gated = parallel(INTERMEDIATE, |feature| {
            let (chip, local) = (feature / LOCAL, feature % LOCAL);
            let (mut g, mut u) = (0.0, 0.0);
            for (column, x) in x.iter().enumerate() {
                g += gate.weight(chip, local, column) * x;
                u += up.weight(chip, local, column) * x;
            }
            g / (1.0 + (-g).exp()) * u
        });
        let base = row(&residual, at);
        let want = parallel(HIDDEN, |out| {
            let sum: f64 = (gated.iter().enumerate())
                .map(|(feature, x)| down.weight(feature / LOCAL, out, feature % LOCAL) * x)
                .sum();
            base[out] + sum
        });
        for chip in 0..CHIPS {
            let got = row(&output, chip * Tokens::SIZE + at);
            let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f64>();
            let error: f64 = got.iter().zip(&want).map(|(g, w)| (g - w).powi(2)).sum();
            let cos = dot(&got, &want) / (dot(&got, &got) * dot(&want, &want)).sqrt();
            let relative = (error / dot(&want, &want)).sqrt();
            let branch: Vec<f64> = want.iter().zip(&base).map(|(w, b)| w - b).collect();
            let share = (error / dot(&branch, &branch)).sqrt();
            println!(
                "row {at} chip {chip}\tcos {cos:.7}\trel_l2 {relative:.6}\tof branch {share:.6}"
            );
            (cosine, worst) = (cosine.min(cos), worst.max(relative));
        }
    }
    let bad = output.iter().filter(|v| !v.to_f32().is_finite()).count();
    println!(
        "feed_forward ms {:.3}\tmin cos {cosine:.7}\tworst rel_l2 {worst:.6}\tnonfinite {bad}",
        trace::median(&mut times)
    );
    match cosine >= 0.999 && bad == 0 {
        true => Ok(()),
        false => Err("a value missed its reference".into()),
    }
}
