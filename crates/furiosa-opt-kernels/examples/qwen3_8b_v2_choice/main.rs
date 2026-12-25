//! One-chip Qwen3-8B FP8: latency and FP64 parity of the selected plan and of each of its choices
//! flipped, over synthetic weights.
//!
//! `MODE=reference` writes the cells' FP64 rows to `REFERENCE_DIR` without a device; a run on the
//! chip compares with them. `CELLS=D1@1K,P1024` keeps the named cells, `ITERS=n` sets the timed
//! launches of an arm, and `TRACE_DIR=dir` writes each arm's last spans.
//!
//! `CHECKPOINT=dir IDS=ids.json OUTPUT_DIR=dir` runs prompts of the published checkpoint instead
//! and writes the selected plan's rows after the last layer, to compare with the official model.

#![feature(register_tool, proc_macro_hygiene, stmt_expr_attributes)]
#![register_tool(furiosa_opt)]

mod checkpoint;
mod model;
mod reference;
#[path = "../minimax_h3_v2_choice/trace.rs"]
mod trace;

use std::path::PathBuf;

use furiosa_opt_kernels::models::decoder::attention::qwen3::fp8::{
    Capacity, DEPTH, Hidden, Windows,
    entry::{flip_prefetch, flip_quantize, flip_split, selected},
    schedule::HiddenHbm,
};
use furiosa_opt_kernels::ops::attention::full::paged::chunks;
use furiosa_opt_std::prelude::*;

use checkpoint::Checkpoint;
use model::{
    CELLS, CellSpec, HIDDEN, SynthLayer, build_cell_state, build_stack, synth_inputs, upload_hbm,
};
use trace::{SpanCollector, SpanFields, median, write_tsv};

type Failure = Box<dyn std::error::Error>;

const WARMUP: usize = 2;
const MIN_COSINE: f64 = 0.9997;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Selected,
    FlipPrefetch,
    FlipSplit,
    FlipQuantize,
}

const ARMS: [Arm; 4] = [
    Arm::Selected,
    Arm::FlipPrefetch,
    Arm::FlipSplit,
    Arm::FlipQuantize,
];

/// One arm's timed launches of a cell and its last output.
struct Run {
    cell: CellSpec,
    arm: Arm,
    task_ms: Vec<f64>,
    tasks: usize,
    output: Vec<bf16>,
}

/// Milliseconds and number of the first cluster's tasks.
fn tasks(spans: &[SpanFields]) -> (f64, usize) {
    let cycle = |span: &SpanFields, key| -> f64 { span[key].parse().expect("cycle") };
    let found: Vec<f64> = spans
        .iter()
        .filter(|s| s.get("name").is_some_and(|n| n == "Task"))
        .filter(|s| s.get("tid").or(s.get("cluster")).is_none_or(|t| t == "0"))
        .map(|s| (cycle(s, "end_cycle") - cycle(s, "begin_cycle")) / (1e3 * trace::CYCLES_PER_US))
        .collect();
    (found.iter().sum(), found.len())
}

async fn measure(
    device: &mut Device,
    spans: &SpanCollector,
    layers: &[SynthLayer],
    inputs: &[bf16],
    cells: &[CellSpec],
) -> Result<Vec<Run>, Failure> {
    let iters = std::env::var("ITERS").map_or(Ok(7), |v| v.parse::<usize>())?;
    let stack = build_stack(device, layers).await;
    let input: HiddenHbm = upload_hbm::<bf16, m![Capacity, Hidden]>(device, inputs.to_vec()).await;
    let masks = chunks::Masks::<Windows>::new(device).await?;
    let mut runs = Vec::new();
    for &cell in cells {
        let (rows, rotation, mut blocks, slots, work) =
            build_cell_state(device, cell, &masks).await;
        let mut arms = ARMS.map(|arm| (arm, Vec::new(), 0, None));
        for iteration in 0..WARMUP + iters {
            for (arm, task_ms, count, output) in &mut arms {
                spans.clear();
                let args = (
                    &mut *device,
                    &stack,
                    &rows,
                    &input,
                    &rotation,
                    &mut blocks,
                    &slots,
                    &work,
                );
                let out = match arm {
                    Arm::Selected => launch(selected, args).await?,
                    Arm::FlipPrefetch => launch(flip_prefetch, args).await?,
                    Arm::FlipSplit => launch(flip_split, args).await?,
                    Arm::FlipQuantize => launch(flip_quantize, args).await?,
                };
                let taken = spans.take();
                if iteration >= WARMUP {
                    let (ms, found) = tasks(&taken);
                    task_ms.push(ms);
                    *count = found.max(*count);
                }
                if let Ok(dir) = std::env::var("TRACE_DIR") {
                    write_tsv(&format!("{dir}/{}_{arm:?}.tsv", cell.name), &taken)?;
                }
                *output = Some(out);
            }
        }
        for (arm, task_ms, tasks, output) in arms {
            let output = output
                .expect("a launch ran")
                .to_host::<m![Capacity, Hidden]>(&mut device.pdma)
                .await?
                .into_vec();
            runs.push(Run {
                cell,
                arm,
                task_ms,
                tasks,
                output,
            });
        }
    }
    Ok(runs)
}

/// Runs each prompt cell of the checkpoint in `directory` and writes its selected plan's rows.
async fn prompts(directory: PathBuf, spans: &SpanCollector) -> Result<(), Failure> {
    let checkpoint = Checkpoint::open(&directory)?;
    let inputs = checkpoint.rows(std::env::var("IDS")?.as_ref())?;
    let output = PathBuf::from(std::env::var("OUTPUT_DIR")?);
    let layers = std::thread::scope(|scope| {
        let checkpoint = &checkpoint;
        let read: Vec<_> = (0..DEPTH)
            .map(|l| scope.spawn(move || checkpoint.layer(l).map_err(|e| e.to_string())))
            .collect();
        (read.into_iter())
            .map(|r| r.join().expect("a layer reads"))
            .collect::<Result<Vec<_>, _>>()
    })?;
    let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
    let runs = measure(&mut device, spans, &layers, &inputs, &checkpoint::CELLS).await?;
    for mut run in runs.into_iter().filter(|r| r.arm == Arm::Selected) {
        let rows = &run.output[..run.cell.live * HIDDEN];
        let bytes: Vec<u8> = rows
            .iter()
            .flat_map(|v| v.to_bits().to_le_bytes())
            .collect();
        std::fs::write(output.join(format!("device_{}.bf16", run.cell.name)), bytes)?;
        println!("{}\t{:.3} ms", run.cell.name, median(&mut run.task_ms));
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let spans = SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;
    if let Ok(directory) = std::env::var("CHECKPOINT") {
        return prompts(directory.into(), &spans).await;
    }
    let names = std::env::var("CELLS").ok();
    let cells: Vec<CellSpec> = CELLS
        .into_iter()
        .filter(|c| {
            names
                .as_ref()
                .is_none_or(|w| w.split(',').any(|n| n == c.name))
        })
        .collect();
    let layers: Vec<SynthLayer> = std::thread::scope(|scope| {
        let made: Vec<_> = (0..DEPTH)
            .map(|l| scope.spawn(move || SynthLayer::generate(l)))
            .collect();
        made.into_iter()
            .map(|m| m.join().expect("synthetic layer"))
            .collect()
    });
    let inputs = synth_inputs(Capacity::SIZE);
    let dir = PathBuf::from(std::env::var("REFERENCE_DIR").unwrap_or_else(|_| ".".to_owned()));
    if std::env::var("MODE").is_ok_and(|mode| mode == "reference") {
        for &cell in &cells {
            let rows = reference::rows(cell, &layers, &inputs);
            let bytes: Vec<u8> = rows
                .into_iter()
                .flatten()
                .flat_map(f64::to_le_bytes)
                .collect();
            std::fs::write(dir.join(format!("{}.f64", cell.name)), bytes)?;
        }
        return Ok(());
    }
    let wanted = cells
        .iter()
        .map(|c| Ok(std::fs::read(dir.join(format!("{}.f64", c.name)))?))
        .collect::<Result<Vec<_>, Failure>>()?;

    let mut runs = {
        let mut device = Device::new(Topology { chips: 1, pes: 8 })?;
        measure(&mut device, &spans, &layers, &inputs, &cells).await?
    };

    let mut exact = true;
    println!("cell\tarm\ttask_ms\tmin\tmax\tgist\tfloor\tsol%\tcos\trel_l2\tnonfinite\ttasks");
    for (at, run) in runs.iter_mut().enumerate() {
        let cell = run.cell;
        let bad = run.output[..cell.live * HIDDEN]
            .iter()
            .filter(|v| !v.to_f32().is_finite())
            .count();
        let want: Vec<f64> = wanted[at / ARMS.len()]
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
            .collect();
        let (cos, error) = cell
            .sample_rows
            .iter()
            .zip(want.chunks(HIDDEN))
            .map(|(&row, want)| reference::compare(&run.output[row * HIDDEN..][..HIDDEN], want))
            .fold((1.0, 0.0), |(c, e), (cos, error)| {
                (f64::min(c, cos), f64::max(e, error))
            });
        exact &= bad == 0 && run.tasks == 1 && cos >= MIN_COSINE;
        let ms = median(&mut run.task_ms);
        println!(
            "{}\t{:?}\t{ms:.3}\t{:.3}\t{:.3}\t{:.2}\t{:.2}\t{:.1}\t{cos:.6}\t{error:.5}\t{bad}\t{}",
            cell.name,
            run.arm,
            run.task_ms[0],
            run.task_ms[run.task_ms.len() - 1],
            cell.gist_ms,
            cell.floor_ms,
            100.0 * cell.floor_ms / ms,
            run.tasks,
        );
    }
    let headline = || {
        runs.iter()
            .filter(|r| r.arm == Arm::Selected && r.cell.headline)
    };
    let wins = headline()
        .filter(|r| r.task_ms[r.task_ms.len() / 2] < r.cell.gist_ms)
        .count();
    println!(
        "headline wins {wins}/{} | exact {exact}",
        headline().count()
    );
    if exact {
        Ok(())
    } else {
        Err("a cell missed parity or ran more than one task".into())
    }
}
