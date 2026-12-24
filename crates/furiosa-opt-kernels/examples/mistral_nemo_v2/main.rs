//! Two-chip Mistral-NeMo 12B FP8 on the real checkpoint: parity against an FP64 reference, then the
//! latency of decode and prefill cells as device `Task` time.
//!
//! `NEMO_REFERENCE_DIR` holds the reference of one 2048-token text: `input.f32` (embedded rows) and
//! `hidden_<cache>.f64` (rows after the last layer). Causal rows do not depend on later rows, so it
//! serves every prefix.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

#[path = "../minimax_h3_v2_choice/trace.rs"]
mod trace;
mod weights;

use std::path::{Path, PathBuf};
use std::time::Instant;

use furiosa_opt_kernels::models::decoder::attention::mistral::{
    Groups, Head, Hidden,
    nemo::{
        self, AttnBlocks, AttnPages, AttnWindows, CachePool, Chips, DEPTH, DecodeItems, HalfHidden,
        HalfRows, Layers, LocalKvHeads, MaxRows, PLAN, RotRows, SlotTable, StepPlan, Wide,
    },
};
use furiosa_opt_kernels::ops::attention::full::paged::{
    CausalChunkMasks, CausalChunkPages, Items, Plan, ReachRows, Tiling, Waves, WideTime128,
};
use furiosa_opt_kernels::ops::rotary::Rotation;
use furiosa_opt_kernels::tensor::cache::{Block, KeyValue};
use furiosa_opt_kernels::tensor::memory::Hbm;
use furiosa_opt_kernels::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice, launch};

use trace::{SpanCollector, device_wall_us, median, write_tsv};
use weights::{Checkpoint, Failure, upload};

axes![CacheBlocks = 4096];
/// Blocks before this one hold the prompt that prefill cells and parity write.
const DECODE_BLOCKS: usize = 1024;
const CHIPS: usize = 2;
const HIDDEN: usize = Hidden::SIZE;
const HALF: usize = HIDDEN / CHIPS;
const THETA: f32 = 1e6;
const CHECKPOINT: &str = "/root/.cache/huggingface/hub/models--RedHatAI--Mistral-Nemo-Instruct-2407-FP8/snapshots/2545394475682e98b69596fde20b7fa7b43789e1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Selected,
    Tdma,
    SubVe,
    TdmaSubVe,
}
const ARMS: [Arm; 4] = [Arm::Selected, Arm::Tdma, Arm::SubVe, Arm::TdmaSubVe];

/// One launch of the selected plan: a prompt chunk when `pages` has rows, else decoded rows.
#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
fn nemo_v2_prod(
    device: &mut Device,
    stack: &Layers<Hbm, DEPTH>,
    live: &Value<Chips>,
    input: &HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: &mut AttnBlocks,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let request = (live, input, (rot_low, rot_high), slots, items, pages);
    launched(device, PLAN, stack, cache, request)
}

/// The selected plan with its gathers on `Tdma`.
#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
fn nemo_v2_tdma(
    device: &mut Device,
    stack: &Layers<Hbm, DEPTH>,
    live: &Value<Chips>,
    input: &HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: &mut AttnBlocks,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let request = (live, input, (rot_low, rot_high), slots, items, pages);
    launched(
        device,
        StepPlan {
            gather_pdma: false,
            ..PLAN
        },
        stack,
        cache,
        request,
    )
}

/// The selected plan with its vector work on `Sub`.
#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
fn nemo_v2_sub(
    device: &mut Device,
    stack: &Layers<Hbm, DEPTH>,
    live: &Value<Chips>,
    input: &HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: &mut AttnBlocks,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let request = (live, input, (rot_low, rot_high), slots, items, pages);
    launched(
        device,
        StepPlan {
            ve_sub: true,
            ..PLAN
        },
        stack,
        cache,
        request,
    )
}

/// The selected plan with its gathers on `Tdma` and its vector work on `Sub`.
#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
fn nemo_v2_tdma_sub(
    device: &mut Device,
    stack: &Layers<Hbm, DEPTH>,
    live: &Value<Chips>,
    input: &HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: &mut AttnBlocks,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
) -> HalfRows {
    let request = (live, input, (rot_low, rot_high), slots, items, pages);
    launched(
        device,
        StepPlan {
            gather_pdma: false,
            ve_sub: true,
        },
        stack,
        cache,
        request,
    )
}

/// The prefill step with its plan read at launch, for `optimize-visa` to price both choices.
#[device(chip = 2)]
#[allow(clippy::too_many_arguments)]
fn nemo_v2_capture(
    device: &mut Device,
    stack: &Layers<Hbm, DEPTH>,
    live: &Value<Chips>,
    input: &HalfRows,
    rot_low: &RotRows,
    rot_high: &RotRows,
    cache: &mut AttnBlocks,
    slots: &SlotTable,
    items: &DecodeItems,
    pages: &AttnPages,
    sel_gather_pdma: &HbmScalar<bool>,
    sel_ve_sub: &HbmScalar<bool>,
) -> HalfRows {
    let gather_pdma = device.scope("choice:gather_pdma", |d| {
        sel_gather_pdma.to_spm(&mut d.tdma)
    });
    let ve_sub = device.scope("choice:ve_sub", |d| sel_ve_sub.to_spm(&mut d.tdma));
    let plan = StepPlan {
        gather_pdma,
        ve_sub,
    };
    // Only prefill reads the plan, so the capture holds no decode tile.
    let _ = items;
    let rows = live.extent::<m![MaxRows]>();
    let stride = cache.tokens.len() / DEPTH;
    // SAFETY: the step only reads its input rows.
    let input = unsafe { input.view().alias() };
    let cache = CachePool {
        blocks: cache,
        stride,
    };
    let (out, _) = nemo::run_prefill::<DEPTH>(
        device, plan, rows, stack, input, rot_low, rot_high, cache, slots, pages,
    );
    out
}

type Launched<'a> = (
    &'a Value<Chips>,
    &'a HalfRows,
    (&'a RotRows, &'a RotRows),
    &'a SlotTable,
    &'a DecodeItems,
    &'a AttnPages,
);

fn launched(
    device: &mut Device,
    plan: StepPlan,
    stack: &Layers<Hbm, DEPTH>,
    cache: &mut AttnBlocks,
    (live, input, (rot_low, rot_high), slots, items, pages): Launched,
) -> HalfRows {
    let rows = live.extent::<m![MaxRows]>();
    let causal_rows = pages.rows.extent::<m![MaxRows]>();
    let stride = cache.tokens.len() / DEPTH;
    // SAFETY: the step only reads its input rows.
    let input = unsafe { input.view().alias() };
    let cache = CachePool {
        blocks: cache,
        stride,
    };
    nemo::run::<DEPTH>(
        device,
        plan,
        rows,
        causal_rows,
        stack,
        input,
        rot_low,
        rot_high,
        cache,
        slots,
        items,
        pages,
    )
}

/// What one launch runs.
#[derive(Clone, Copy, Debug)]
enum Work {
    /// `rows` prompt rows after `history` cached ones.
    Prefill { rows: usize, history: usize },
    /// `rows` rows, each the last of its own `keys` keys.
    Decode { rows: usize, keys: usize },
    /// The `rows` prompt rows before `end`, each over the cached prompt up to itself.
    Replay { rows: usize, end: usize },
}

struct Cell {
    name: &'static str,
    work: Work,
    gist: Option<f64>,
    v20: f64,
}

const fn cell(name: &'static str, work: Work, gist: Option<f64>, v20: f64) -> Cell {
    Cell {
        name,
        work,
        gist,
        v20,
    }
}

const CELLS: [Cell; 15] = [
    cell(
        "D1@1.5K",
        Work::Decode {
            rows: 1,
            keys: 1536,
        },
        Some(8.00),
        7.813,
    ),
    cell(
        "D8@1.5K",
        Work::Decode {
            rows: 8,
            keys: 1536,
        },
        Some(8.29),
        8.255,
    ),
    cell(
        "D1@8.7K",
        Work::Decode {
            rows: 1,
            keys: 8704,
        },
        Some(8.92),
        8.282,
    ),
    cell(
        "D32@1.5K",
        Work::Decode {
            rows: 32,
            keys: 1536,
        },
        Some(11.18),
        11.078,
    ),
    cell(
        "D32@8.7K",
        Work::Decode {
            rows: 32,
            keys: 8704,
        },
        Some(19.86),
        19.012,
    ),
    cell(
        "D64@1.5K",
        Work::Decode {
            rows: 64,
            keys: 1536,
        },
        Some(14.21),
        13.789,
    ),
    cell(
        "D64@8.7K",
        Work::Decode {
            rows: 64,
            keys: 8704,
        },
        Some(29.71),
        29.639,
    ),
    cell(
        "D128@1.5K",
        Work::Decode {
            rows: 128,
            keys: 1536,
        },
        Some(22.14),
        20.160,
    ),
    cell(
        "D256@1.5K",
        Work::Decode {
            rows: 256,
            keys: 1536,
        },
        Some(37.47),
        32.193,
    ),
    cell(
        "P128@0",
        Work::Prefill {
            rows: 128,
            history: 0,
        },
        None,
        13.241,
    ),
    cell(
        "P256@0",
        Work::Prefill {
            rows: 256,
            history: 0,
        },
        None,
        18.355,
    ),
    cell(
        "P1024@0",
        Work::Prefill {
            rows: 1024,
            history: 0,
        },
        Some(49.30),
        47.141,
    ),
    cell(
        "P2048@0",
        Work::Prefill {
            rows: 2048,
            history: 0,
        },
        Some(91.06),
        90.516,
    ),
    cell(
        "P2048@2K",
        Work::Prefill {
            rows: 2048,
            history: 2048,
        },
        Some(99.23),
        98.474,
    ),
    cell(
        "P2048@4K",
        Work::Prefill {
            rows: 2048,
            history: 4096,
        },
        Some(105.83),
        105.148,
    ),
];

fn number(name: &str, default: usize) -> usize {
    std::env::var(name).map_or(default, |v| v.parse().expect("a count"))
}

/// Copies `words` to every chip's prefix of an `len`-word table.
async fn table(device: &mut Device, words: &[i32], len: usize) -> Result<HbmBuffer, Error> {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let mut buffer = HbmBuffer::alloc_shared(device, len * size_of::<i32>())?;
    if !bytes.is_empty() {
        for chip in 0..CHIPS {
            let target = buffer.slice_mut(chip..chip + 1, ..bytes.len())?;
            device
                .pdma
                .to_hbm([(HostBufferSlice::from(&bytes[..]), target)])
                .await?;
        }
    }
    Ok(buffer)
}

/// The launch metadata of one [`Work`].
struct Request {
    live: Value<Chips>,
    slots: SlotTable,
    items: DecodeItems,
    pages: AttnPages,
    /// Prompt position of each live row.
    positions: Vec<usize>,
}

impl Request {
    async fn new(
        device: &mut Device,
        masks: &CausalChunkMasks<AttnWindows>,
        work: Work,
    ) -> Result<Self, Failure> {
        // Each live row's key count, then the block that holds each of its keys.
        let (rows, keys): (usize, Vec<usize>) = match work {
            Work::Prefill { rows, history } => (rows, (1..=rows).map(|r| history + r).collect()),
            Work::Decode { rows, keys } => (rows, vec![keys; rows]),
            Work::Replay { rows, end } => (rows, (end - rows + 1..=end).collect()),
        };
        let block = |row: usize, at: usize| match work {
            Work::Decode { .. } => {
                DECODE_BLOCKS + (row * 61 + at) % (CacheBlocks::SIZE - DECODE_BLOCKS)
            }
            Work::Prefill { .. } | Work::Replay { .. } => at,
        };
        let slots: Vec<i32> = keys
            .iter()
            .enumerate()
            .map(|(row, &keys)| {
                let last = keys - 1;
                block(row, last / Block::SIZE) as i32 * AttnBlocks::BLOCK_STRIDE
                    + (last % Block::SIZE) as i32 * AttnBlocks::ROW_STRIDE
            })
            .collect();
        let (causal, history) = match work {
            Work::Prefill { rows, history } => (rows, history),
            Work::Decode { .. } | Work::Replay { .. } => (0, 0),
        };
        let mut segments = Vec::new();
        let mut ids: Vec<i32> = Vec::new();
        if causal == 0 {
            for (row, &keys) in keys.iter().enumerate() {
                let (start, blocks) = (ids.len() as i32, keys.div_ceil(Block::SIZE));
                ids.extend((0..blocks).map(|at| block(row, at) as i32));
                ids.resize(ids.len().next_multiple_of(16), 0);
                segments.push([row as i32, 1, keys as i32 - 1, start, blocks as i32]);
            }
        } else {
            // An idle item list still reads one valid record.
            segments.push([0, 1, 0, 0, 1]);
            ids.resize(16, 0);
        }
        let plan = Plan::<f8e4m3>::new_records::<
            LocalKvHeads,
            Groups,
            Head,
            Waves<64>,
            ReachRows<Wide>,
            WideTime128,
        >(&segments, &ids, Tiling::Adaptive);
        let mut buffers = Vec::new();
        for (words, len) in plan.reads() {
            buffers.push(table(device, words, len).await?);
        }
        let mut buffers = buffers.into_iter();
        let blocks: Vec<i32> = (0..(history + causal).div_ceil(Block::SIZE))
            .map(|at| at as i32 * AttnBlocks::BLOCK_STRIDE)
            .collect();
        let pages = match causal {
            0 => CausalChunkPages::empty(device, masks).await?,
            _ => CausalChunkPages::upload(device, masks, causal, history, &blocks).await?,
        };
        Ok(Self {
            live: Value::try_from(table(device, &[rows as i32], 1).await?)?,
            slots: SlotTable::try_from(table(device, &slots, MaxRows::SIZE).await?)?,
            items: Items::bind(|| Ok(buffers.next().expect("a buffer per read")))?,
            pages,
            positions: keys.iter().map(|&keys| keys - 1).collect(),
        })
    }
}

/// Rows and rotary coefficients at given prompt positions.
struct Rows {
    input: HalfRows,
    low: RotRows,
    high: RotRows,
}

impl Rows {
    async fn new(device: &mut Device, text: &[f32], positions: &[usize]) -> Result<Self, Error> {
        let mut input = vec![bf16::from_bits(0); CHIPS * MaxRows::SIZE * HALF];
        let mut low = vec![bf16::from_bits(0); CHIPS * MaxRows::SIZE * Head::SIZE];
        let mut high = low.clone();
        let prompt = text.len() / HIDDEN;
        for (row, &position) in positions.iter().enumerate() {
            let (cos, sin) = Rotation::<Head>::coefficients(position, THETA);
            let from = &text[position % prompt * HIDDEN..][..HIDDEN];
            for chip in 0..CHIPS {
                let at = chip * MaxRows::SIZE + row;
                for (to, &x) in input[at * HALF..][..HALF]
                    .iter_mut()
                    .zip(&from[chip * HALF..])
                {
                    *to = bf16::from_f32(x);
                }
                low[at * Head::SIZE..][..Head::SIZE].copy_from_slice(&cos);
                high[at * Head::SIZE..][..Head::SIZE].copy_from_slice(&sin);
            }
        }
        Ok(Self {
            input: HostTensor::<bf16, m![{ Chips }, MaxRows, { HalfHidden }]>::from_vec(input)
                .to_hbm(&mut device.pdma)
                .await?,
            low: HostTensor::<bf16, m![{ Chips }, MaxRows, Head]>::from_vec(low)
                .to_hbm(&mut device.pdma)
                .await?,
            high: HostTensor::<bf16, m![{ Chips }, MaxRows, Head]>::from_vec(high)
                .to_hbm(&mut device.pdma)
                .await?,
        })
    }
}

async fn step(
    device: &mut Device,
    arm: Arm,
    stack: &Layers<Hbm, DEPTH>,
    rows: &Rows,
    cache: &mut AttnBlocks,
    r: &Request,
) -> Result<HalfRows, Error> {
    let args = (
        device,
        stack,
        &r.live,
        &rows.input,
        &rows.low,
        &rows.high,
        cache,
        &r.slots,
        &r.items,
        &r.pages,
    );
    match arm {
        Arm::Selected => launch(nemo_v2_prod, args).await,
        Arm::Tdma => launch(nemo_v2_tdma, args).await,
        Arm::SubVe => launch(nemo_v2_sub, args).await,
        Arm::TdmaSubVe => launch(nemo_v2_tdma_sub, args).await,
    }
}

/// A cache whose decode blocks hold small nonzero codes, so that no key is degenerate.
async fn cache(device: &mut Device) -> Result<AttnBlocks, Failure> {
    type Layer = m![CacheBlocks, Block, KeyValue, { Symbol<LocalKvHeads> }, Head];
    let codes: Vec<f8e4m3> = (0..CHIPS * Layer::SIZE)
        .map(|at| f8e4m3::from_f32(((at * 31 % 17) as f32 - 8.0) / 16.0))
        .collect();
    let mut layers = Vec::with_capacity(DEPTH);
    for _ in 0..DEPTH {
        layers.push(
            HostTensor::<f8e4m3, Pair<Chips, Layer>>::from_vec(codes.clone())
                .to_hbm::<Chips, Layer>(&mut device.pdma)
                .await?
                .into_buffer(),
        );
    }
    Ok(AttnBlocks::from_buffers(layers)?)
}

/// Device rows as `[row][Hidden]` in FP64.
async fn host(device: &mut Device, out: &HalfRows, rows: usize) -> Result<Vec<f64>, Error> {
    let raw = out
        .to_host::<m![{ Chips }, MaxRows, { HalfHidden }]>(&mut device.pdma)
        .await?
        .into_vec();
    Ok((0..rows)
        .flat_map(|row| (0..CHIPS).map(move |chip| (chip * MaxRows::SIZE + row) * HALF))
        .flat_map(|at| raw[at..at + HALF].iter().map(|x| f64::from(x.to_f32())))
        .collect())
}

/// Cosine similarity and relative L2 error.
fn compare(got: &[f64], want: &[f64]) -> (f64, f64) {
    let (mut dot, mut gg, mut ww, mut dd) = (0.0, 0.0, 0.0, 0.0);
    for (g, w) in got.iter().zip(want) {
        dot += g * w;
        gg += g * g;
        ww += w * w;
        dd += (g - w) * (g - w);
    }
    (dot / (gg * ww).sqrt(), (dd / ww).sqrt())
}

fn doubles(path: PathBuf) -> Result<Vec<f64>, Failure> {
    Ok(std::fs::read(path)?
        .chunks_exact(8)
        .map(|b| f64::from_le_bytes(b.try_into().expect("8 bytes")))
        .collect())
}

fn main() -> Result<(), Failure> {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?
        .block_on(run())
}

async fn run() -> Result<(), Failure> {
    let dir = std::env::var("NEMO_REFERENCE_DIR").map_err(|_| "set NEMO_REFERENCE_DIR")?;
    let dir = Path::new(&dir);
    let checkpoint = std::env::var("NEMO_CHECKPOINT").unwrap_or_else(|_| CHECKPOINT.to_owned());
    let text: Vec<f32> = std::fs::read(dir.join("input.f32"))?
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().expect("4 bytes")))
        .collect();
    let spans = SpanCollector::default();
    tracing::subscriber::set_global_default(spans.clone())?;

    let mut device = Device::new(nemo_v2_prod.topology())?;
    let start = Instant::now();
    let stack = upload(&mut device, &Checkpoint::open(Path::new(&checkpoint))?).await?;
    let mut cache = cache(&mut device).await?;
    let masks = CausalChunkMasks::<AttnWindows>::new(&mut device).await?;
    println!("SETUP {:.1}s", start.elapsed().as_secs_f64());

    let mut passed = true;
    if number("NEMO_PARITY", 1) == 1 {
        let references = [
            ("fp8", doubles(dir.join("hidden_fp8.f64"))?),
            ("bf16", doubles(dir.join("hidden_bf16.f64"))?),
        ];
        // The first launch fills the prompt's cache, which the replayed rows read.
        for work in [
            Work::Prefill {
                rows: 2048,
                history: 0,
            },
            Work::Replay { rows: 1, end: 264 },
            Work::Replay { rows: 32, end: 264 },
            Work::Replay {
                rows: 256,
                end: 2048,
            },
            Work::Prefill {
                rows: 264,
                history: 0,
            },
            Work::Prefill {
                rows: 1024,
                history: 0,
            },
        ] {
            let request = Request::new(&mut device, &masks, work).await?;
            let rows = Rows::new(&mut device, &text, &request.positions).await?;
            for arm in ARMS {
                let out = step(&mut device, arm, &stack, &rows, &mut cache, &request).await?;
                let got = host(&mut device, &out, request.positions.len()).await?;
                let bad = got.iter().filter(|x| !x.is_finite()).count();
                for (kind, reference) in &references {
                    let want: Vec<f64> = request
                        .positions
                        .iter()
                        .flat_map(|&p| reference[p * HIDDEN..][..HIDDEN].iter().copied())
                        .collect();
                    let (cos, rel) = compare(&got, &want);
                    let worst = got
                        .chunks(HIDDEN)
                        .zip(want.chunks(HIDDEN))
                        .map(|(g, w)| compare(g, w).0)
                        .fold(1.0, f64::min);
                    println!(
                        "PARITY arm={arm:?} work={work:?} cache={kind} cos={cos:.6} rel_l2={rel:.6} \
                         worst_row_cos={worst:.6} nonfinite={bad}"
                    );
                    passed &= bad == 0 && (*kind != "fp8" || cos >= 0.9999);
                }
                if let Ok(out) = std::env::var("NEMO_DUMP_DIR") {
                    let bytes: Vec<u8> = got.iter().flat_map(|x| x.to_le_bytes()).collect();
                    std::fs::write(
                        format!("{out}/{arm:?}_{work:?}.f64").replace(' ', ""),
                        bytes,
                    )?;
                }
            }
        }
    }

    let only = std::env::var("NEMO_CELLS").unwrap_or_default();
    let (warmup, iters) = (number("WARMUP", 2), number("ITERS", 6));
    let mut wins = [0; ARMS.len()];
    for cell in CELLS
        .iter()
        .filter(|c| only.is_empty() || only.split(',').any(|name| name == c.name))
    {
        let request = Request::new(&mut device, &masks, cell.work).await?;
        let rows = Rows::new(&mut device, &text, &request.positions).await?;
        let mut samples = vec![(Vec::new(), Vec::new()); ARMS.len()];
        for iteration in 0..warmup + iters {
            for (arm, (task, wall)) in ARMS.into_iter().zip(&mut samples) {
                spans.clear();
                let start = Instant::now();
                step(&mut device, arm, &stack, &rows, &mut cache, &request).await?;
                let elapsed = start.elapsed().as_secs_f64() * 1e3;
                let spans = spans.take();
                if iteration >= warmup {
                    let us = device_wall_us(&spans)
                        .1
                        .ok_or("the launch left no Task span")?;
                    task.push(us / 1e3);
                    wall.push(elapsed);
                }
                if let Ok(dir) = std::env::var("TRACE_DIR") {
                    write_tsv(&format!("{dir}/{arm:?}_{}.tsv", cell.name), &spans)?;
                }
            }
        }
        for ((arm, (mut task, mut wall)), wins) in ARMS.into_iter().zip(samples).zip(&mut wins) {
            let ms = median(&mut task);
            let gist = cell.gist.map_or("-".to_owned(), |gist| {
                *wins += usize::from(ms <= gist);
                format!("{gist:.2} ({:+.3})", ms - gist)
            });
            println!(
                "CELL {:<10} arm={arm:?} task_ms={ms:.3} [{:.3}..{:.3}] host_ms={:.3} us_per_layer={:.1} \
                 gist={gist} v20={:.3} ({:+.3})",
                cell.name,
                task[0],
                task[task.len() - 1],
                median(&mut wall),
                ms * 1e3 / DEPTH as f64,
                cell.v20,
                ms - cell.v20,
            );
        }
    }
    println!("WINS {:?} of 13 against Gist, by arm {ARMS:?}", wins);
    if passed {
        Ok(())
    } else {
        Err("an arm missed the parity bound".into())
    }
}
