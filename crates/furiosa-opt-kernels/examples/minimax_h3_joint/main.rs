//! Four-chip parity and latency of the joint block.
//!
//! `official.py` writes a real request's inputs of each block, and the published PyTorch block's
//! output for them, to `H3_REFERENCE_DIR`. Every token's row is compared with that output, then the
//! first block is timed.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod reference;
mod trace;
mod weights;

use std::path::Path;

use furiosa_opt_kernels::models::diffusion::minimax_h3::joint::{
    BlockWeights, Chip, HiddenHbm, Leave, PackedCap, PackedHbm, Request, TimeHbm, Width,
};
use furiosa_opt_kernels::{Module, Optimized};
use furiosa_opt_std::prelude::*;

use reference::Official;
use trace::{SpanCollector, device_wall_us, median, write_tsv};
use weights::{AUDIO, Checkpoint, DEFAULT_CKPT_DIR, Inputs, VIDEO, tokens, upload_inputs};

type Failure = Box<dyn std::error::Error>;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

#[device(chip = 4)]
fn joint(
    device: &mut Device,
    weights: &BlockWeights,
    request: &Request,
    input: &HiddenHbm,
    time: &TimeHbm,
) -> HiddenHbm {
    Optimized(weights).forward(device, (request, input, time))
}

#[device(chip = 4)]
fn leave(device: &mut Device, request: &Request, input: &HiddenHbm) -> PackedHbm {
    Optimized(Leave).forward(device, (request, input))
}

async fn run(device: &mut Device, w: &BlockWeights, x: &Inputs) -> Result<HiddenHbm, Error> {
    launch(joint, (device, w, &x.request, &x.hidden, &x.time)).await
}

/// Whether the output is finite and within the parity bound of the published block.
async fn check(
    device: &mut Device,
    block: usize,
    (w, x): (&BlockWeights, &Inputs),
    want: &Official,
) -> Result<bool, Failure> {
    let out = run(device, w, x).await?;
    let out = launch(leave, (&mut *device, &x.request, &out)).await?;
    let out = out
        .to_host::<m![{ Chip }, PackedCap, Width]>(&mut device.pdma)
        .await?
        .into_vec();
    let all: Vec<_> = tokens(&x.plan).collect();
    let text = all.len() - AUDIO - VIDEO;
    let parity = [
        ("text", 0..text),
        ("audio", text..text + AUDIO),
        ("video", text + AUDIO..all.len()),
        ("all", 0..all.len()),
    ]
    .map(|(name, rows)| {
        let parity = want.compare(&out, &all[rows.clone()], rows.start);
        println!(
            "PARITY block={block} {name} nonfinite={} cos={:.6} rel_l2={:.6} worst_row={:.6}",
            parity.nonfinite, parity.cosine, parity.rel_l2, parity.worst_row_rel_l2,
        );
        parity
    });
    let [.., all] = parity;
    Ok(all.nonfinite == 0 && all.rel_l2 < 1e-2 && all.cosine >= 0.999)
}

async fn bench(
    device: &mut Device,
    spans: &SpanCollector,
    w: &BlockWeights,
    x: &Inputs,
) -> Result<(), Failure> {
    let (warmup, iters) = (env_usize("WARMUP", 2), env_usize("ITERS", 5));
    let mut tasks = Vec::new();
    for iteration in 0..warmup + iters {
        spans.clear();
        run(device, w, x).await?;
        let spans = spans.take();
        let (wall, task) = device_wall_us(&spans);
        if iteration >= warmup {
            tasks.push(task.or(wall).unwrap_or(f64::NAN) / 1e3);
        }
        if let Ok(path) = std::env::var("TRACE_PATH") {
            write_tsv(&path, &spans)?;
        }
    }
    println!("BENCH task_ms={tasks:.3?} median={:.3}", median(&mut tasks));
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let ckpt = std::env::var("H3_CKPT_DIR").unwrap_or_else(|_| DEFAULT_CKPT_DIR.to_owned());
    let dir = std::env::var("H3_REFERENCE_DIR").unwrap_or_else(|_| "/dev/shm/w5h3".to_owned());
    let blocks: Vec<usize> = std::env::var("H3_BLOCKS")
        .unwrap_or_else(|_| "0,49".to_owned())
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;

    let spans = SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;
    let mut device = Device::new(Topology { chips: 4, pes: 8 })?;
    let mut exact = true;
    for (index, &block) in blocks.iter().enumerate() {
        let checkpoint = Checkpoint::load(Path::new(&ckpt), block)?;
        let model = BlockWeights::upload(&mut device, checkpoint.source()).await?;
        let inputs = upload_inputs(&mut device, Path::new(&dir), block).await?;
        if env_usize("H3_PARITY", 1) == 1 {
            let want = Official::open(Path::new(&dir), block)?;
            exact &= check(&mut device, block, (&model, &inputs), &want).await?;
        }
        if index == 0 {
            bench(&mut device, &spans, &model, &inputs).await?;
        }
    }
    if exact {
        Ok(())
    } else {
        Err("the block missed the parity bound".into())
    }
}
