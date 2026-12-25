//! Four-chip parity and latency of the joint block.
//!
//! `official.py` writes the published PyTorch block's output for the same inputs to
//! `H3_REFERENCE_DIR`; every live row is compared with it, then the first block is timed.

#![feature(register_tool, proc_macro_hygiene, stmt_expr_attributes)]
#![register_tool(furiosa_opt)]

mod reference;
mod trace;
mod weights;

use std::path::Path;

use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{
    BlockWeights, Chip, HiddenHbm, h3_v2_prod,
};
use furiosa_opt_std::prelude::*;

use reference::Official;
use trace::{SpanCollector, device_wall_us, median, write_tsv};
use weights::{DEFAULT_CKPT_DIR, Inputs, load_block_weights, upload_inputs, upload_model};

type Failure = Box<dyn std::error::Error>;

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

async fn run(device: &mut Device, w: &BlockWeights, x: &Inputs) -> Result<HiddenHbm, Error> {
    let args = (
        device,
        w,
        &x.hidden,
        &x.time,
        &x.cos,
        &x.sin,
        &x.visible,
        &x.local_rows,
        &x.joined_rows,
    );
    launch(h3_v2_prod, args).await
}

async fn host_rows<E: M>(
    device: &mut Device,
    rows: &HbmTensor<bf16, Chip, E>,
) -> Result<Vec<bf16>, Error> {
    Ok(rows
        .to_host::<Pair<Chip, E>>(&mut device.pdma)
        .await?
        .into_vec())
}

/// Whether the output is finite and within the parity bound of the published block.
fn check(block: usize, out: &[bf16], want: &Official) -> bool {
    let parity = want.compare(out);
    println!(
        "PARITY block={block} nonfinite={} cos={:.6} rel_l2={:.6} worst_row={:.6} chips={:.6?}",
        parity.nonfinite, parity.cosine, parity.rel_l2, parity.worst_row_rel_l2, parity.chip_rel_l2,
    );
    parity.nonfinite == 0 && parity.rel_l2 < 1e-2 && parity.cosine >= 0.999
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
    let rows = env_usize("H3_ROWS", 9472);

    let spans = SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;
    let mut device = Device::new(Topology { chips: 4, pes: 8 })?;
    let inputs = upload_inputs(&mut device, rows).await?;
    let mut exact = true;
    for (index, &block) in blocks.iter().enumerate() {
        let checkpoint = load_block_weights(Path::new(&ckpt), block)?;
        let model = upload_model(&mut device, &checkpoint).await?;
        if env_usize("H3_PARITY", 1) == 1 {
            let want = Official::open(Path::new(&dir), block, rows)?;
            let out = run(&mut device, &model, &inputs).await?;
            exact &= check(block, &host_rows(&mut device, &out).await?, &want);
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
