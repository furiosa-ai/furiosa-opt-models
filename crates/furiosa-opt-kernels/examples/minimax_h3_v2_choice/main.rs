//! Four-chip parity and latency of the joint block's two strategy plans.
//!
//! `H3_MODE=reference` writes the FP64 outputs of the sampled rows; `H3_MODE=npu` runs both plans
//! on the chips, compares them with those files, and times the plans alternately.

#![feature(register_tool, proc_macro_hygiene, stmt_expr_attributes)]
#![register_tool(furiosa_opt)]

mod reference;
mod trace;
mod weights;

use std::path::{Path, PathBuf};

use furiosa_opt_kernels::models::diffusion::minimax_h3::joint_v2::{
    BlockWeights, Chip, HiddenHbm, h3_v2_prod, h3_v2_tdma,
};
use furiosa_opt_std::prelude::*;

use reference::{SAMPLE_LOCAL_ROWS, compare, compute_reference};
use trace::{SpanCollector, device_wall_us, median, write_tsv};
use weights::{
    CHIPS, DEFAULT_CKPT_DIR, Inputs, WIDTH, hidden_row, load_block_weights, make_pattern_bank,
    make_rotation, make_time_silu, upload_inputs, upload_model,
};

type Failure = Box<dyn std::error::Error>;

#[derive(Clone, Copy, Debug)]
enum Plan {
    Tdma,
    Floor,
}

const PLANS: [Plan; 2] = [Plan::Tdma, Plan::Floor];

fn env_usize(name: &str, default: usize) -> usize {
    std::env::var(name)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(default)
}

fn reference_path(dir: &Path, block: usize, rows: usize) -> PathBuf {
    dir.join(format!("reference_{block}_{rows}.bin"))
}

/// Writes `max_logit` followed by the FP64 outputs of the sampled rows.
fn write_reference(ckpt: &Path, dir: &Path, block: usize, rows: usize) -> Result<(), Failure> {
    let (cos, sin) = make_rotation();
    let (want, max_logit) = compute_reference(
        &load_block_weights(ckpt, block)?,
        &make_pattern_bank(),
        &make_time_silu(),
        (&cos, &sin),
        rows,
    );
    let bytes: Vec<u8> = std::iter::once(max_logit)
        .chain(want)
        .flat_map(f64::to_le_bytes)
        .collect();
    std::fs::write(reference_path(dir, block, rows), bytes)?;
    println!("REFERENCE block={block} rows={rows} max_logit={max_logit:.2}");
    Ok(())
}

fn read_reference(dir: &Path, block: usize, rows: usize) -> Result<(f64, Vec<f64>), Failure> {
    let mut values = std::fs::read(reference_path(dir, block, rows))?
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>();
    let max_logit = values.remove(0);
    Ok((max_logit, values))
}

async fn run(
    device: &mut Device,
    plan: Plan,
    w: &BlockWeights,
    x: &Inputs,
) -> Result<HiddenHbm, Error> {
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
    match plan {
        Plan::Tdma => launch(h3_v2_tdma, args).await,
        Plan::Floor => launch(h3_v2_prod, args).await,
    }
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

fn check(plan: Plan, block: usize, rows: usize, out: &[bf16], want: &(f64, Vec<f64>)) -> bool {
    let bad = (0..CHIPS)
        .flat_map(|chip| (0..rows).map(move |r| (chip, r)))
        .map(|(chip, r)| {
            hidden_row(out, chip, r)
                .iter()
                .filter(|v| !v.to_f32().is_finite())
                .count()
        })
        .sum::<usize>();
    let samples = |chip: usize| -> Vec<bf16> {
        SAMPLE_LOCAL_ROWS
            .iter()
            .flat_map(|&r| hidden_row(out, chip, r))
            .collect()
    };
    let per_chip: Vec<_> = want
        .1
        .chunks(SAMPLE_LOCAL_ROWS.len() * WIDTH)
        .enumerate()
        .map(|(chip, want_chip)| compare(&samples(chip), want_chip, want.0).rel_l2)
        .collect();
    let all: Vec<bf16> = (0..CHIPS).flat_map(samples).collect();
    let m = compare(&all, &want.1, want.0);
    let spread = per_chip.iter().copied().fold(0.0, f64::max)
        - per_chip.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "PARITY plan={plan:?} block={block} rows={rows} nonfinite_all_rows={bad} cos={:.6} \
         rel_l2={:.6} max_abs={:.4} max_logit={:.2} chip_rel_l2={per_chip:.6?} \
         max_chip_diff={spread:.6}",
        m.cosine, m.rel_l2, m.max_abs, m.max_logit,
    );
    bad == 0 && m.rel_l2 < 1e-2 && m.cosine >= 0.999
}

async fn bench(
    device: &mut Device,
    spans: &SpanCollector,
    w: &BlockWeights,
    x: &Inputs,
    rows: usize,
) -> Result<(), Failure> {
    let (warmup, iters) = (env_usize("WARMUP", 2), env_usize("ITERS", 5));
    let mut tasks = [Vec::new(), Vec::new()];
    for iteration in 0..warmup + iters {
        for (plan, tasks) in PLANS.into_iter().zip(&mut tasks) {
            spans.clear();
            run(device, plan, w, x).await?;
            let spans = spans.take();
            let (wall, task) = device_wall_us(&spans);
            if iteration >= warmup {
                tasks.push(task.or(wall).unwrap_or(f64::NAN) / 1e3);
            }
            if let Ok(dir) = std::env::var("TRACE_DIR") {
                write_tsv(
                    &format!("{dir}/h3_v2_{plan:?}_trace.tsv").to_lowercase(),
                    &spans,
                )?;
            }
        }
    }
    for (plan, tasks) in PLANS.into_iter().zip(&mut tasks) {
        println!(
            "BENCH plan={plan:?} rows={rows} task_ms={tasks:.3?} median={:.3}",
            median(tasks)
        );
    }
    Ok(())
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> Result<(), Failure> {
    let ckpt = std::env::var("H3_CKPT_DIR").unwrap_or_else(|_| DEFAULT_CKPT_DIR.to_owned());
    let dir = std::env::var("H3_REFERENCE_DIR").unwrap_or_else(|_| "/tmp/opencode/h3v2".to_owned());
    let (ckpt, dir) = (Path::new(&ckpt), Path::new(&dir));
    let blocks: Vec<usize> = std::env::var("H3_BLOCKS")
        .unwrap_or_else(|_| "0,49".to_owned())
        .split(',')
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let rows = env_usize("H3_ROWS", 9472);
    if std::env::var("H3_MODE").is_ok_and(|mode| mode == "reference") {
        return blocks
            .iter()
            .try_for_each(|&block| write_reference(ckpt, dir, block, rows));
    }

    let spans = SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;
    let checkpoints = blocks
        .iter()
        .map(|&block| {
            Ok((
                block,
                load_block_weights(ckpt, block)?,
                read_reference(dir, block, rows)?,
            ))
        })
        .collect::<Result<Vec<_>, Failure>>()?;
    let mut device = Device::new(Topology { chips: 4, pes: 8 })?;
    let inputs = upload_inputs(&mut device, rows).await?;
    let mut exact = true;
    for (index, (block, checkpoint, want)) in checkpoints.iter().enumerate() {
        let model = upload_model(&mut device, checkpoint).await?;
        if env_usize("H3_PARITY", 1) == 1 {
            for plan in PLANS {
                let out = run(&mut device, plan, &model, &inputs).await?;
                let host = host_rows(&mut device, &out).await?;
                exact &= check(plan, *block, rows, &host, want);
            }
        }
        if index == 0 {
            bench(&mut device, &spans, &model, &inputs, rows).await?;
        }
    }
    if exact {
        Ok(())
    } else {
        Err("a plan missed the parity bound".into())
    }
}
