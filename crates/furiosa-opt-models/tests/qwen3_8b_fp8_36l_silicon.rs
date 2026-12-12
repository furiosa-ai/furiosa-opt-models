//! Bucket-free 1-chip Qwen3-8B FP8 (`W8A8`) real rolled 36-layer silicon benchmark across all 12 Gist cells.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use furiosa_opt_models::models::decoder::attention::qwen3::fp8_block::{
    AttnBlocks, AttnPages, AttnRotation, BlockRows, ContextWindows, Fp8Layer, Fp8Linear, GateUp,
    Head, Hidden, Intermediate, KvHeads, KvRows, KvWidth, QkvWidth, Queries, Rows, Step36L,
};
use furiosa_opt_models::models::decoder::attention::{Geometry, qwen3};
use furiosa_opt_models::ops::attention::full::HeadNorm;
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::{
    ColumnSlice, Linear, QuantizeRows, Quantized, ReadLive, StoreDmRows,
};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory::{self, Dm};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

const EPSILON: usize = <qwen3::Size<"8B"> as Geometry>::EPSILON;
const EPS_F64: f64 = 1e-6;
const POOL_BLOCKS: usize = 8192;

axes![PoolBlocks = 8192];

#[derive(Clone, Default)]
struct NpuSpan {
    name: String,
    kind: String,
    tid: u64,
    begin: u64,
    end: u64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        if f.name() == "name" && self.name.is_empty() {
            self.name = format!("{v:?}");
        } else if f.name() == "kind" && self.kind.is_empty() {
            self.kind = format!("{v:?}");
        }
    }
    fn record_str(&mut self, f: &Field, v: &str) {
        match f.name() {
            "name" => self.name = v.to_owned(),
            "kind" => self.kind = v.to_owned(),
            _ => {}
        }
    }
    fn record_u64(&mut self, f: &Field, v: u64) {
        match f.name() {
            "begin_cycle" => self.begin = v,
            "end_cycle" => self.end = v,
            "tid" | "cluster" => self.tid = v,
            _ => {}
        }
    }
    fn record_i64(&mut self, f: &Field, v: i64) {
        self.record_u64(f, v as u64);
    }
}

struct NpuSubscriber {
    spans: Arc<Mutex<Vec<NpuSpan>>>,
    next_id: AtomicU64,
}

impl tracing::Subscriber for NpuSubscriber {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "span::npu"
    }
    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut sp = NpuSpan::default();
            attrs.record(&mut sp);
            if let Ok(mut g) = self.spans.lock() {
                g.push(sp);
            }
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn task_total_ms(spans: &[NpuSpan]) -> Option<(f64, usize)> {
    let mut sum_ticks = 0u64;
    let mut cl0_tasks = 0usize;
    for s in spans {
        if s.name == "Task" && s.end >= s.begin && s.tid == 0 {
            sum_ticks += s.end - s.begin;
            cl0_tasks += 1;
        }
    }
    if cl0_tasks > 0 {
        Some((sum_ticks as f64 / 2_000_000.0, cl0_tasks))
    } else {
        let max_ms = spans
            .iter()
            .filter(|s| s.name == "Task" && s.end >= s.begin)
            .map(|s| (s.end - s.begin) as f64 / 2_000_000.0)
            .reduce(f64::max)?;
        Some((max_ms, 1))
    }
}

#[device(chip = 1)]
fn run_qwen3_fp8_36l(
    device: &mut Device,
    model: &Step36L,
    k_out: &mut KvRows,
    x: &BlockRows,
    rotation: &AttnRotation,
    cache: &AttnBlocks,
    pages: &AttnPages,
    live: &Value,
) -> BlockRows {
    model.forward_scheduled(device, k_out, x, rotation, cache, pages, live)
}

fn weight_code(o: usize, i: usize, seed: usize) -> f8e4m3 {
    let v = (((o * 17 + i * 7 + seed * 13) % 15) as f32 - 7.0) * 0.25;
    f8e4m3::from_f32(v)
}

fn weight_scale(o: usize, seed: usize) -> f32 {
    0.004 + (((o * 11 + seed * 5) % 9) as f32) * 0.0005
}

fn norm_gain(c: usize, seed: usize) -> f32 {
    0.85 + (((c * 7 + seed * 3) % 13) as f32) * 0.025
}

fn input_val(r: usize, c: usize) -> bf16 {
    let v = (((r * 13 + c * 5) % 29) as f32 - 14.0) * 0.04;
    bf16::from_f32(v)
}

fn kv_val(blk: usize, slot: usize, kv: usize, h: usize, d: usize) -> bf16 {
    let v = (((blk * 19 + slot * 7 + kv * 11 + h * 5 + d * 3) % 23) as f32 - 11.0) * 0.05;
    bf16::from_f32(v)
}

async fn upload_fp8<In: AxisName, Out: AxisName>(
    device: &mut Device,
    seed: usize,
) -> Fp8Linear<In, Out> {
    let mut raw = Vec::with_capacity(Out::SIZE * In::SIZE);
    for o in 0..Out::SIZE {
        for i in 0..In::SIZE {
            raw.push(weight_code(o, i, seed));
        }
    }
    let codes = grouped::pack_packets::<In, Out, Chip, grouped::DefaultTile>(HostTensor::<
        f8e4m3,
        m![{ Chip }, Out, In],
    >::from_vec(raw))
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let scales_vec: Vec<f32> = (0..Out::SIZE).map(|o| weight_scale(o, seed)).collect();
    let scales = HostTensor::<f32, m![Out]>::from_vec(scales_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_norm(device: &mut Device, seed: usize) -> RmsNorm<Hidden, EPSILON, Chip> {
    let vals: Vec<bf16> = (0..Hidden::SIZE)
        .map(|c| bf16::from_f32(norm_gain(c, seed)))
        .collect();
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(vals)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    RmsNorm::new(Weight::new(w))
}

async fn upload_head_norm(
    device: &mut Device,
    seed: usize,
) -> HeadNorm<Head, Chip, HbmTensor<f32, Chip, m![Head]>, HbmTensor<f32, Chip, m![1]>, EPSILON, Head>
{
    let w = HostTensor::<f32, m![Head]>::from_vec((0..Head::SIZE).map(|c| norm_gain(c, seed)))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let eps = HostTensor::<f32, m![1]>::from_vec([1e-6_f32])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    HeadNorm {
        weight: w,
        epsilon: eps,
        head: PhantomData,
    }
}

struct CellSpec {
    name: &'static str,
    live: usize,
    ctx: usize,
    history: usize,
    shared_prefix: bool,
    gist_ms: f64,
    floor_ms: f64,
}

fn cpu_rms_quant(x: &[f64], seed: usize) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (ms + EPS_F64).sqrt();
    let normed: Vec<f64> = x
        .iter()
        .enumerate()
        .map(|(c, &v)| v * inv * f64::from(bf16::from_f32(norm_gain(c, seed)).to_f32()))
        .collect();
    let amax = normed.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let scale = (amax / 448.0).max(1.0 / (448.0 * 512.0));
    normed
        .iter()
        .map(|&v| f64::from(f8e4m3::from_f32((v / scale) as f32).to_f32()) * scale)
        .collect()
}

fn cpu_quant(x: &[f64]) -> Vec<f64> {
    let amax = x.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
    let scale = (amax / 448.0).max(1.0 / (448.0 * 512.0));
    x.iter()
        .map(|&v| f64::from(f8e4m3::from_f32((v / scale) as f32).to_f32()) * scale)
        .collect()
}

fn cpu_linear(x: &[f64], out_dim: usize, seed: usize) -> Vec<f64> {
    let in_dim = x.len();
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32)
        .min(out_dim.max(1));
    let chunk = out_dim.div_ceil(workers);
    let mut out = vec![0.0_f64; out_dim];
    std::thread::scope(|s| {
        for (idx, dst) in out.chunks_mut(chunk).enumerate() {
            let base = idx * chunk;
            s.spawn(move || {
                for (offset, slot) in dst.iter_mut().enumerate() {
                    let o = base + offset;
                    let dot: f64 = (0..in_dim)
                        .map(|i| x[i] * f64::from(weight_code(o, i, seed).to_f32()))
                        .sum();
                    *slot = f64::from(
                        bf16::from_f32((dot * f64::from(weight_scale(o, seed))) as f32).to_f32(),
                    );
                }
            });
        }
    });
    out
}

fn cpu_head_norm_rotary(v: &[f64], heads: usize, seed: usize, cos_v: f64, sin_v: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; heads * Head::SIZE];
    for h in 0..heads {
        let base = h * Head::SIZE;
        let sl = &v[base..base + Head::SIZE];
        let ms = sl.iter().map(|x| x * x).sum::<f64>() / (Head::SIZE as f64);
        let inv = 1.0 / (ms + EPS_F64).sqrt();
        let normed: Vec<f64> = (0..Head::SIZE)
            .map(|c| {
                f64::from(
                    bf16::from_f32((sl[c] * inv * f64::from(norm_gain(c, seed))) as f32).to_f32(),
                )
            })
            .collect();
        let half = Head::SIZE / 2;
        for j in 0..half {
            let (a, b) = (normed[j], normed[j + half]);
            out[base + j] = f64::from(bf16::from_f32((a * cos_v - b * sin_v) as f32).to_f32());
            out[base + j + half] =
                f64::from(bf16::from_f32((a * sin_v + b * cos_v) as f32).to_f32());
        }
    }
    out
}

fn cpu_ref_36l_row(cell: &CellSpec, row: usize, row_blocks: &[usize]) -> Vec<f64> {
    let mut res: Vec<f64> = (0..Hidden::SIZE)
        .map(|c| f64::from(input_val(row, c).to_f32()))
        .collect();
    let mut norm_q = cpu_rms_quant(&res, 1);
    let (cos_v, sin_v) = (0.8_f64, 0.6_f64);
    let active_keys = if cell.shared_prefix {
        cell.history + row + 1
    } else {
        cell.ctx
    };
    let inv_sqrt = 1.0 / (Head::SIZE as f64).sqrt();

    for layer in 0..36 {
        let qkv = cpu_linear(&norm_q, QkvWidth::SIZE, 2);
        let q_rot = cpu_head_norm_rotary(&qkv[0..Queries::SIZE], 32, 3, cos_v, sin_v);
        let mut attn = vec![0.0_f64; Queries::SIZE];
        for kh in 0..KvHeads::SIZE {
            for g in 0..4 {
                let qh = kh * 4 + g;
                let q_sl = &q_rot[qh * Head::SIZE..(qh + 1) * Head::SIZE];
                let mut logits = Vec::with_capacity(active_keys);
                let mut m = f64::NEG_INFINITY;
                for tok in 0..active_keys {
                    let blk = row_blocks[tok / Block::SIZE];
                    let slot = tok % Block::SIZE;
                    let mut dot = 0.0_f64;
                    for d in 0..Head::SIZE {
                        dot += q_sl[d] * f64::from(kv_val(blk, slot, 0, kh, d).to_f32());
                    }
                    let s = dot * inv_sqrt;
                    if s > m {
                        m = s;
                    }
                    logits.push(s);
                }
                let mut sum = 1e-6_f64;
                let weights: Vec<f64> = logits
                    .iter()
                    .map(|&s| {
                        let w = (s - m).exp();
                        sum += w;
                        w
                    })
                    .collect();
                for d in 0..Head::SIZE {
                    let mut acc = 0.0_f64;
                    for tok in 0..active_keys {
                        let blk = row_blocks[tok / Block::SIZE];
                        let slot = tok % Block::SIZE;
                        acc += weights[tok] * f64::from(kv_val(blk, slot, 1, kh, d).to_f32());
                    }
                    attn[qh * Head::SIZE + d] =
                        f64::from(bf16::from_f32((acc / sum) as f32).to_f32());
                }
            }
        }
        let attn_q = cpu_quant(&attn);
        let o = cpu_linear(&attn_q, Hidden::SIZE, 5);
        let res1: Vec<f64> = (0..Hidden::SIZE)
            .map(|c| f64::from(bf16::from_f32((res[c] + o[c]) as f32).to_f32()))
            .collect();
        let norm2_q = cpu_rms_quant(&res1, 6);
        let gu = cpu_linear(&norm2_q, GateUp::SIZE, 7);
        let act: Vec<f64> = (0..Intermediate::SIZE)
            .map(|i| {
                let g = gu[i];
                let u = gu[Intermediate::SIZE + i];
                let silu = f64::from(bf16::from_f32((g / (1.0 + (-g).exp())) as f32).to_f32());
                silu * u
            })
            .collect();
        let act_q = cpu_quant(&act);
        let down = cpu_linear(&act_q, Hidden::SIZE, 8);
        res = (0..Hidden::SIZE)
            .map(|c| f64::from(bf16::from_f32((res1[c] + down[c]) as f32).to_f32()))
            .collect();
        if layer < 35 {
            norm_q = cpu_rms_quant(&res, 9);
        }
    }
    res
}

#[tokio::test(flavor = "current_thread")]
async fn qwen3_8b_fp8_36l_all_12_cells() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });

    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let model = Step36L {
        read_live: ReadLive::new(),
        entry_norm: Quantized(Dm(upload_norm(&mut device, 1).await)),
        layer: Fp8Layer {
            qkv_proj: upload_fp8::<Hidden, QkvWidth>(&mut device, 2).await,
            q_norm_rotary: ColumnSlice::new((
                upload_head_norm(&mut device, 3).await,
                Rotary::default(),
            )),
            k_norm_rotary: ColumnSlice::new((
                upload_head_norm(&mut device, 4).await,
                Rotary::default(),
            )),
            attend: Dm(Windowed::default()),
            quant_o: Dm(QuantizeRows::new()),
            o_proj: Dm(upload_fp8::<Queries, Hidden>(&mut device, 5).await),
            post_norm: Quantized(upload_norm(&mut device, 6).await),
            gate_up: furiosa_opt_models::ops::swiglu::Sharded(
                upload_fp8::<Hidden, GateUp>(&mut device, 7).await,
            ),
            swiglu_quant: furiosa_opt_models::ops::swiglu::Sharded(
                furiosa_opt_models::ops::pointwise::SwiGlu,
            ),
            down_proj: Dm(furiosa_opt_models::ops::swiglu::Sharded(
                upload_fp8::<Intermediate, Hidden>(&mut device, 8).await,
            )),
            next_norm: Quantized(upload_norm(&mut device, 9).await),
        },
        exit_store: StoreDmRows::new(),
    };

    let mut x_vec = Vec::with_capacity(Rows::SIZE * Hidden::SIZE);
    for r in 0..Rows::SIZE {
        for c in 0..Hidden::SIZE {
            x_vec.push(input_val(r, c));
        }
    }
    let x = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(x_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let half = Head::SIZE / 2;
    let mut low_vec = Vec::with_capacity(Rows::SIZE * Head::SIZE);
    let mut high_vec = Vec::with_capacity(Rows::SIZE * Head::SIZE);
    for _ in 0..Rows::SIZE {
        for j in 0..Head::SIZE {
            low_vec.push(bf16::from_f32(if j < half { 0.8 } else { 0.6 }));
            high_vec.push(bf16::from_f32(if j < half { -0.6 } else { 0.8 }));
        }
    }
    let rotation = AttnRotation {
        low: HostTensor::<bf16, m![Rows, Head]>::from_vec(low_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        high: HostTensor::<bf16, m![Rows, Head]>::from_vec(high_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    };

    let kv_elems = <m![PoolBlocks, Block, KeyValue, KvHeads, Head] as M>::SIZE;
    let mut kv_host = Vec::with_capacity(kv_elems);
    for blk in 0..POOL_BLOCKS {
        for slot in 0..Block::SIZE {
            for kv in 0..2 {
                for h in 0..KvHeads::SIZE {
                    for d in 0..Head::SIZE {
                        kv_host.push(kv_val(blk, slot, kv, h, d));
                    }
                }
            }
        }
    }
    let kv_buf =
        HostTensor::<bf16, m![PoolBlocks, Block, KeyValue, KvHeads, Head]>::from_vec(kv_host)
            .to_hbm::<Chip, m![PoolBlocks, Block, KeyValue, KvHeads, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(kv_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;

    let cells = [
        CellSpec {
            name: "D1@1K",
            live: 1,
            ctx: 1024,
            history: 0,
            shared_prefix: false,
            gist_ms: 8.67,
            floor_ms: 6.71,
        },
        CellSpec {
            name: "D8@1K",
            live: 8,
            ctx: 1024,
            history: 0,
            shared_prefix: false,
            gist_ms: 9.65,
            floor_ms: 7.57,
        },
        CellSpec {
            name: "D32@1K",
            live: 32,
            ctx: 1024,
            history: 0,
            shared_prefix: false,
            gist_ms: 14.01,
            floor_ms: 10.52,
        },
        CellSpec {
            name: "D64(25k)",
            live: 64,
            ctx: 25,
            history: 0,
            shared_prefix: false,
            gist_ms: 10.54,
            floor_ms: 6.78,
        },
        CellSpec {
            name: "D128(25k)",
            live: 128,
            ctx: 25,
            history: 0,
            shared_prefix: false,
            gist_ms: 12.36,
            floor_ms: 6.98,
        },
        CellSpec {
            name: "D128@1K",
            live: 128,
            ctx: 1024,
            history: 0,
            shared_prefix: false,
            gist_ms: 29.18,
            floor_ms: 22.34,
        },
        CellSpec {
            name: "D1@4K",
            live: 1,
            ctx: 4096,
            history: 0,
            shared_prefix: false,
            gist_ms: 9.06,
            floor_ms: 7.07,
        },
        CellSpec {
            name: "D32@4K",
            live: 32,
            ctx: 4096,
            history: 0,
            shared_prefix: false,
            gist_ms: 25.48,
            floor_ms: 22.15,
        },
        CellSpec {
            name: "D1@16K",
            live: 1,
            ctx: 16384,
            history: 0,
            shared_prefix: false,
            gist_ms: 10.64,
            floor_ms: 8.52,
        },
        CellSpec {
            name: "P128",
            live: 128,
            ctx: 128,
            history: 0,
            shared_prefix: true,
            gist_ms: 11.70,
            floor_ms: 6.60,
        },
        CellSpec {
            name: "P1024",
            live: 1024,
            ctx: 1024,
            history: 0,
            shared_prefix: true,
            gist_ms: 51.60,
            floor_ms: 28.66,
        },
        CellSpec {
            name: "P1024+1K",
            live: 1024,
            ctx: 2048,
            history: 1024,
            shared_prefix: true,
            gist_ms: 55.88,
            floor_ms: 31.05,
        },
    ];

    eprintln!(
        "\n=== Qwen3-8B FP8 Rolled 36-Layer Silicon Proof (1 RNGD, 2.0 GHz, bucket-free Rows=1024) ==="
    );
    eprintln!(
        "{:<10} | {:>4} | {:>5} | {:>9} | {:>9} | {:>9} | {:>7} | {:>10}",
        "Cell", "Live", "Ctx", "36L(ms)", "Gist(ms)", "Floor(ms)", "vsGist", "Parity"
    );

    let mut k_out: KvRows = HostTensor::<bf16, m![Rows, KvWidth]>::from_vec(vec![
        bf16::from_f32(0.0);
        Rows::SIZE * KvWidth::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();

    for cell in &cells {
        let total_ctx = if cell.shared_prefix {
            cell.history + cell.live
        } else {
            cell.ctx
        };
        let n_win = total_ctx.div_ceil(Cache::SIZE);
        let rest_val = n_win - 1;
        let blocks_per_row = total_ctx.div_ceil(Block::SIZE);

        let mut table_vec = vec![0i32; Rows::SIZE * ContextWindows::SIZE * BlockIndex::SIZE];
        let mut len_vec = vec![0i32; ContextWindows::SIZE * Rows::SIZE];
        let mut bias_vec = vec![f32::NEG_INFINITY; Rows::SIZE * ContextWindows::SIZE * Cache::SIZE];

        let last_row = cell.live - 1;
        let mut row0_blocks = Vec::with_capacity(blocks_per_row);
        let mut last_row_blocks = Vec::with_capacity(blocks_per_row);
        for r in 0..cell.live {
            for w in 0..n_win {
                let win_tokens = total_ctx.saturating_sub(w * Cache::SIZE).min(Cache::SIZE);
                let win_blks = win_tokens.div_ceil(Block::SIZE);
                len_vec[w * Rows::SIZE + r] = win_blks as i32;
                for b in 0..BlockIndex::SIZE {
                    let logical_blk = w * BlockIndex::SIZE + b.min(win_blks.saturating_sub(1));
                    let phys = if cell.shared_prefix {
                        logical_blk % POOL_BLOCKS
                    } else {
                        (r * blocks_per_row + logical_blk) % POOL_BLOCKS
                    };
                    table_vec[(r * ContextWindows::SIZE + w) * BlockIndex::SIZE + b] =
                        (phys as i32) * stride;
                    if r == 0 && w * BlockIndex::SIZE + b < blocks_per_row {
                        row0_blocks.push(phys);
                    }
                    if r == last_row && w * BlockIndex::SIZE + b < blocks_per_row {
                        last_row_blocks.push(phys);
                    }
                }
                let valid = if cell.shared_prefix {
                    (cell.history + r + 1)
                        .saturating_sub(w * Cache::SIZE)
                        .min(Cache::SIZE)
                } else {
                    win_tokens
                };
                let base = (r * ContextWindows::SIZE + w) * Cache::SIZE;
                for k in 0..valid {
                    bias_vec[base + k] = 0.0;
                }
            }
        }

        let pages: AttnPages = Pages {
            table: HostTensor::<i32, m![Rows, ContextWindows, BlockIndex]>::from_vec(table_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            lengths: BlockCounts::from(
                HostTensor::<i32, m![ContextWindows, Rows]>::from_vec(len_vec)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
            bias: HostTensor::<f32, m![Rows, ContextWindows, Cache]>::from_vec(bias_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            rest: Value::from(
                HostTensor::<i32, m![1]>::from_vec([rest_val as i32])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
            ),
        };
        let live_val = Value::from(
            HostTensor::<i32, m![1]>::from_vec([cell.live as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        );

        let mut last_out = None;
        for _ in 0..2 {
            last_out = Some(
                launch(
                    run_qwen3_fp8_36l,
                    (
                        &mut device,
                        &model,
                        &mut k_out,
                        &x,
                        &rotation,
                        &cache,
                        &pages,
                        &live_val,
                    ),
                )
                .await
                .expect("warmup launch"),
            );
        }
        let mut times = Vec::with_capacity(7);
        let mut last_tasks = 0usize;
        for _ in 0..7 {
            spans.lock().unwrap().clear();
            let out = launch(
                run_qwen3_fp8_36l,
                (
                    &mut device,
                    &model,
                    &mut k_out,
                    &x,
                    &rotation,
                    &cache,
                    &pages,
                    &live_val,
                ),
            )
            .await
            .expect("timed launch");
            let sp = spans.lock().unwrap();
            if let Some((ms, ntasks)) = task_total_ms(&sp) {
                times.push(ms);
                last_tasks = ntasks;
            }
            last_out = Some(out);
        }
        times.sort_by(|a, b| a.total_cmp(b));
        let med_ms = times[times.len() / 2];

        let out_hbm = last_out.unwrap();
        let out_host = out_hbm
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let mut nans = 0usize;
        let mut infs = 0usize;
        for r in 0..cell.live {
            for c in 0..Hidden::SIZE {
                let v = out_host[r * Hidden::SIZE + c].to_f32();
                if v.is_nan() {
                    nans += 1;
                } else if v.is_infinite() {
                    infs += 1;
                }
            }
        }
        let (ref0, ref_last) = std::thread::scope(|s| {
            let h0 = s.spawn(|| cpu_ref_36l_row(cell, 0, &row0_blocks));
            let h1 = (last_row > 0)
                .then(|| s.spawn(|| cpu_ref_36l_row(cell, last_row, &last_row_blocks)));
            let r0 = h0.join().unwrap();
            let r1 = h1.map(|h| h.join().unwrap());
            (r0, r1)
        });
        let rel_err = |row: usize, expected: &[f64]| -> f64 {
            let mut err2 = 0.0_f64;
            let mut ref2 = 0.0_f64;
            for c in 0..Hidden::SIZE {
                let actual = f64::from(out_host[row * Hidden::SIZE + c].to_f32());
                let d = actual - expected[c];
                err2 += d * d;
                ref2 += expected[c] * expected[c];
            }
            (err2 / ref2.max(1e-12)).sqrt()
        };
        let rel0 = rel_err(0, &ref0);
        let rel_last = ref_last.as_deref().map_or(rel0, |e| rel_err(last_row, e));
        let rel_l2 = rel0.max(rel_last);
        let ratio = cell.gist_ms / med_ms;
        eprintln!(
            "{:<10} | {:>4} | {:>5} | {:>9.2} | {:>9.2} | {:>9.2} | {:>6.2}x | tasks={} rel0={:.2e} relN={:.2e} nan={}",
            cell.name,
            cell.live,
            total_ctx,
            med_ms,
            cell.gist_ms,
            cell.floor_ms,
            ratio,
            last_tasks,
            rel0,
            rel_last,
            nans
        );
        assert_eq!(last_tasks, 1, "tasks != 1 in {}", cell.name);
        assert_eq!(nans, 0, "NaN in {}", cell.name);
        assert_eq!(infs, 0, "Inf in {}", cell.name);
        assert!(
            rel_l2 < 1.5e-2,
            "{} 36L multi-row parity failed: rel0 = {:.4e}, relN = {:.4e}",
            cell.name,
            rel0,
            rel_last
        );
    }
}
