//! Bucket-free 1-chip Pixtral-12B FP8 (`W8A8`) 1-layer and rolled 40-layer silicon proofs.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::collections::BTreeMap;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use furiosa_opt_models::models::decoder::attention::Geometry;
use furiosa_opt_models::models::decoder::attention::pixtral_12b::{
    Block as Fp8Layer, Size, Step as Step40L,
};
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::{ColumnSlice, Linear, QuantizeRows, Quantized};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::schedule::decoder::fp8_block::{
    AttnBlocks, AttnPages, AttnRotation, BlockRows, DefaultRows as Rows,
    DefaultWindows as ContextWindows, Fp8DecoderSingle, Fp8Linear, GateUp, KvRows, QkvWidth,
};
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory::{self, Dm};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

type G = Size<"Pixtral-12B">;
type Hidden = <G as Geometry>::Hidden;
type Queries = <G as Geometry>::Queries;
type Intermediate = <G as Geometry>::Intermediate;
type KvHeads = <G as Geometry>::KvHeads;
type Groups = <G as Geometry>::Groups;
type Head = <G as Geometry>::Head;
const LAYERS: usize = G::LAYERS;
const EPSILON: usize = G::EPSILON;

type SingleLayer = Fp8DecoderSingle<G, 64>;

#[device(chip = 1)]
fn step_1l(
    device: &mut Device,
    model: &SingleLayer,
    x: &BlockRows<G>,
    rotation: &AttnRotation<G>,
    cache: &AttnBlocks<G>,
    pages: &AttnPages,
    live: &Value,
) -> (BlockRows<G>, KvRows<G>) {
    model.forward_one(device, (x, rotation, cache, pages, live))
}

#[device(chip = 1)]
fn step_40l(
    device: &mut Device,
    model: &Step40L,
    x: &BlockRows<G>,
    rotation: &AttnRotation<G>,
    caches: &[AttnBlocks<G>; LAYERS],
    pages: &AttnPages,
    live: &Value,
) -> (BlockRows<G>, KvRows<G>) {
    model.forward_scheduled(device, (x, rotation, caches, pages, live))
}

const EPS_F64: f64 = 1e-5;
const POOL_BLOCKS: usize = 4096;
const POOL_BLOCKS_40L: usize = 2048;
const WARMUP: usize = 3;
const ITERS: usize = 10;
const RNGD_HBM3_GBPS: f64 = 1536.0;
const RNGD_FP8_TFLOPS: f64 = 512.0;
const RNGD_BF16_TFLOPS: f64 = 256.0;

axes![PoolBlocks = 4096, PoolBlocks40 = 2048];

#[derive(Clone, Default)]
struct NpuSpan {
    name: String,
    kind: String,
    instruction: String,
    tid: u64,
    begin: u64,
    end: u64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        match f.name() {
            "name" if self.name.is_empty() => self.name = format!("{v:?}"),
            "kind" if self.kind.is_empty() => self.kind = format!("{v:?}"),
            "instruction" if self.instruction.is_empty() => self.instruction = format!("{v:?}"),
            _ => {}
        }
    }
    fn record_str(&mut self, f: &Field, v: &str) {
        match f.name() {
            "name" => self.name = v.to_owned(),
            "kind" => self.kind = v.to_owned(),
            "instruction" => self.instruction = v.to_owned(),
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

fn task_total_us(spans: &[NpuSpan]) -> Option<(f64, usize)> {
    let mut sum_ticks = 0u64;
    let mut cl0_tasks = 0usize;
    for s in spans {
        if s.name == "Task" && s.end >= s.begin && s.tid == 0 {
            sum_ticks += s.end - s.begin;
            cl0_tasks += 1;
        }
    }
    if cl0_tasks > 0 {
        Some((sum_ticks as f64 / 2000.0, cl0_tasks))
    } else {
        let max_us = spans
            .iter()
            .filter(|s| s.name == "Task" && s.end >= s.begin)
            .map(|s| (s.end - s.begin) as f64 / 2000.0)
            .reduce(f64::max)?;
        Some((max_us, 1))
    }
}

fn print_trace(tag: &str, spans: &[NpuSpan], show_timeline: bool) {
    let mut by_eng: BTreeMap<String, (usize, f64)> = BTreeMap::new();
    for s in spans {
        if s.tid == 0 && s.end >= s.begin && s.name != "Task" {
            let us = (s.end - s.begin) as f64 / 2000.0;
            let key = format!("{}:{}", s.kind, s.name);
            let e = by_eng.entry(key).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += us;
        }
    }
    eprintln!("  [TRACE {tag}] cluster-0 engine totals:");
    for (k, (cnt, tot)) in &by_eng {
        eprintln!("    {:<24} count={:>5} sum={:>9.1} us", k, cnt, tot);
    }
    if show_timeline {
        let t0 = spans
            .iter()
            .filter(|s| s.tid == 0 && s.name != "Task" && s.end > s.begin)
            .map(|s| s.begin)
            .min()
            .unwrap_or(0);
        let min_ticks: u64 = 20_000;
        let mut big: Vec<(f64, f64, f64, String)> = spans
            .iter()
            .filter(|s| {
                s.tid == 0 && s.name != "Task" && s.end >= s.begin && (s.end - s.begin) >= min_ticks
            })
            .map(|s| {
                (
                    (s.begin.saturating_sub(t0)) as f64 / 2000.0,
                    (s.end.saturating_sub(t0)) as f64 / 2000.0,
                    (s.end - s.begin) as f64 / 2000.0,
                    format!("{}:{}:{}", s.kind, s.name, s.instruction),
                )
            })
            .collect();
        big.sort_by(|a, b| a.0.total_cmp(&b.0));
        eprintln!(
            "  [TIMELINE {tag}] cl0 spans >= {:.0} us (showing up to 240):",
            min_ticks as f64 / 2000.0
        );
        for (st, en, dur, k) in big.iter().take(240) {
            eprintln!("    {:>7.1}..{:>7.1} ({:>6.1} us) {}", st, en, dur, k);
        }
    }
}

fn weight_scale(o: usize, seed: usize, scale_mul: f32) -> f32 {
    (0.008 + (((o * 11 + seed * 5) % 9) as f32) * 0.001) * scale_mul
}

fn norm_gain(c: usize, seed: usize) -> f32 {
    0.85 + (((c * 7 + seed * 3) % 13) as f32) * 0.025
}

fn input_val(r: usize, c: usize) -> bf16 {
    let v = (((r * 13 + c * 5) % 29) as f32 - 14.0) * 0.04;
    bf16::from_f32(v)
}

fn kv_val(layer: usize, blk: usize, slot: usize, kv: usize, h: usize, d: usize) -> bf16 {
    let v =
        (((blk * 19 + slot * 7 + kv * 11 + h * 5 + d * 3 + layer * 3) % 23) as f32 - 11.0) * 0.05;
    bf16::from_f32(v)
}

fn pack_fp8_phase<In: AxisName, Out: AxisName>(seed: usize) -> Vec<f8e4m3> {
    let mut lut = [f8e4m3::from_f32(0.0); 15];
    for (k, slot) in lut.iter_mut().enumerate() {
        *slot = f8e4m3::from_f32(((k as f32) - 7.0) * 0.25);
    }
    let seed_off = (seed * 13) % 15;
    let total = Out::SIZE * In::SIZE;
    let mut raw = vec![f8e4m3::from_f32(0.0); total];
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(32)
        .min(Out::SIZE.max(1));
    let rows_per = Out::SIZE.div_ceil(workers);
    std::thread::scope(|s| {
        for (chunk_idx, slice) in raw.chunks_mut(rows_per * In::SIZE).enumerate() {
            let start_o = chunk_idx * rows_per;
            s.spawn(move || {
                for (offset, row) in slice.chunks_exact_mut(In::SIZE).enumerate() {
                    let o_off = ((start_o + offset) * 17 + seed_off) % 15;
                    for (i, slot) in row.iter_mut().enumerate() {
                        *slot = lut[(o_off + i * 7) % 15];
                    }
                }
            });
        }
    });
    grouped::pack_packets::<In, Out, Chip, grouped::DefaultTile>(HostTensor::<
        f8e4m3,
        m![{ Chip }, Out, In],
    >::from_vec(raw))
    .into_vec()
}

async fn upload_fp8_packed<In: AxisName, Out: AxisName>(
    device: &mut Device,
    packed: Vec<f8e4m3>,
    seed: usize,
    scale_mul: f32,
) -> Fp8Linear<In, Out> {
    let codes = HostTensor::<f8e4m3, m![{ Chip }, { grouped::Packets<In, Out> }]>::from_vec(packed)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = HostTensor::<f32, m![Out]>::from_vec(
        (0..Out::SIZE).map(|o| weight_scale(o, seed, scale_mul)),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_fp8<In: AxisName, Out: AxisName>(
    device: &mut Device,
    seed: usize,
) -> Fp8Linear<In, Out> {
    let packed = pack_fp8_phase::<In, Out>(seed);
    upload_fp8_packed::<In, Out>(device, packed, seed, 1.0).await
}

async fn upload_norm(device: &mut Device, seed: usize) -> RmsNorm<Hidden, EPSILON, Chip> {
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(
        (0..Hidden::SIZE).map(|c| bf16::from_f32(norm_gain(c, seed))),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    RmsNorm::new(Weight::new(w))
}

struct CellSpec {
    name: &'static str,
    live: usize,
    ctx: usize,
    shared_prefix: bool,
}

fn cpu_quant(v: &[f64]) -> Vec<f64> {
    let max_abs = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
    let scale = (max_abs / 448.0).max(1.0 / (448.0 * 512.0));
    v.iter()
        .map(|&x| f64::from(f8e4m3::from_f32((x / scale) as f32).to_f32()) * scale)
        .collect()
}

fn cpu_rms_quant(x: &[f64], seed: usize) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (ms + EPS_F64).sqrt();
    let normed: Vec<f64> = (0..x.len())
        .map(|c| x[c] * inv * f64::from(bf16::from_f32(norm_gain(c, seed)).to_f32()))
        .collect();
    cpu_quant(&normed)
}

fn cpu_linear_fp8(x: &[f64], out_dim: usize, seed: usize, scale_mul: f32) -> Vec<f64> {
    let mut lut = [0.0_f64; 15];
    for (k, slot) in lut.iter_mut().enumerate() {
        *slot = f64::from(f8e4m3::from_f32(((k as f32) - 7.0) * 0.25).to_f32());
    }
    let mut bucket = [0.0_f64; 15];
    for (i, &v) in x.iter().enumerate() {
        bucket[i % 15] += v;
    }
    let mut dot_class = [0.0_f64; 15];
    for c in 0..15 {
        let mut s = 0.0_f64;
        for r in 0..15 {
            s += bucket[r] * lut[(c + r * 7) % 15];
        }
        dot_class[c] = s;
    }
    let seed_off = (seed * 13) % 15;
    (0..out_dim)
        .map(|o| {
            let dot = dot_class[(o * 17 + seed_off) % 15];
            f64::from(
                bf16::from_f32((dot * f64::from(weight_scale(o, seed, scale_mul))) as f32).to_f32(),
            )
        })
        .collect()
}

fn cpu_rotary(v: &[f64], heads: usize, cos_v: f64, sin_v: f64) -> Vec<f64> {
    let mut out = vec![0.0_f64; heads * Head::SIZE];
    let half = Head::SIZE / 2;
    for h in 0..heads {
        let base = h * Head::SIZE;
        for j in 0..half {
            let (a, b) = (v[base + j], v[base + j + half]);
            out[base + j] = f64::from(bf16::from_f32((a * cos_v - b * sin_v) as f32).to_f32());
            out[base + j + half] =
                f64::from(bf16::from_f32((a * sin_v + b * cos_v) as f32).to_f32());
        }
    }
    out
}

fn cpu_ref_layers(
    row: usize,
    cell: &CellSpec,
    row_blocks: &[usize],
    layers: usize,
    scale_mul: f32,
) -> Vec<f64> {
    let mut kv_lut = [0.0_f64; 23];
    for (k, slot) in kv_lut.iter_mut().enumerate() {
        *slot = f64::from(bf16::from_f32(((k as f32) - 11.0) * 0.05).to_f32());
    }
    let mut res: Vec<f64> = (0..Hidden::SIZE)
        .map(|c| f64::from(input_val(row, c).to_f32()))
        .collect();
    let mut norm_q = cpu_rms_quant(&res, 1);
    let active_keys = if cell.shared_prefix {
        row + 1
    } else {
        cell.ctx
    };
    let inv_sqrt = 1.0 / (Head::SIZE as f64).sqrt();

    for layer in 0..layers {
        let base_seed = layer * 5;
        let qkv = cpu_linear_fp8(&norm_q, QkvWidth::<G>::SIZE, base_seed + 2, scale_mul);
        let q_rot = cpu_rotary(
            &qkv[0..Queries::SIZE],
            KvHeads::SIZE * Groups::SIZE,
            0.8,
            0.6,
        );
        let mut attn = vec![0.0_f64; Queries::SIZE];
        let layer_off = (layer * 3) % 23;
        for kh in 0..KvHeads::SIZE {
            let kh_off = (kh * 5 + layer_off) % 23;
            let v_kh_off = (kh_off + 11) % 23;
            for g in 0..Groups::SIZE {
                let qh = kh * Groups::SIZE + g;
                let q_sl = &q_rot[qh * Head::SIZE..(qh + 1) * Head::SIZE];
                let mut k_dot = [0.0_f64; 23];
                for p in 0..23 {
                    let mut dot = 0.0_f64;
                    for d in 0..Head::SIZE {
                        dot += q_sl[d] * kv_lut[(p + d * 3) % 23];
                    }
                    k_dot[p] = dot * inv_sqrt;
                }
                let mut logits = Vec::with_capacity(active_keys);
                let mut m = f64::NEG_INFINITY;
                for tok in 0..active_keys {
                    let blk = row_blocks[tok / Block::SIZE];
                    let slot = tok % Block::SIZE;
                    let s = k_dot[(blk * 19 + slot * 7 + kh_off) % 23];
                    if s > m {
                        m = s;
                    }
                    logits.push(s);
                }
                let mut sum = 1e-6_f64;
                let mut v_w = [0.0_f64; 23];
                for (tok, &s) in logits.iter().enumerate() {
                    let w = (s - m).exp();
                    sum += w;
                    let blk = row_blocks[tok / Block::SIZE];
                    let slot = tok % Block::SIZE;
                    v_w[(blk * 19 + slot * 7) % 23] += w;
                }
                for d in 0..Head::SIZE {
                    let d_off = (v_kh_off + d * 3) % 23;
                    let mut acc = 0.0_f64;
                    for p in 0..23 {
                        acc += v_w[p] * kv_lut[(p + d_off) % 23];
                    }
                    attn[qh * Head::SIZE + d] =
                        f64::from(bf16::from_f32((acc / sum) as f32).to_f32());
                }
            }
        }
        let attn_q = cpu_quant(&attn);
        let o = cpu_linear_fp8(&attn_q, Hidden::SIZE, base_seed + 5, scale_mul);
        let res1: Vec<f64> = (0..Hidden::SIZE)
            .map(|c| f64::from(bf16::from_f32((res[c] + o[c]) as f32).to_f32()))
            .collect();
        let norm2_q = cpu_rms_quant(&res1, base_seed + 6);
        let gu = cpu_linear_fp8(&norm2_q, GateUp::<G>::SIZE, base_seed + 7, scale_mul);
        let act: Vec<f64> = (0..Intermediate::SIZE)
            .map(|i| {
                let g = gu[i];
                let u = gu[Intermediate::SIZE + i];
                let silu = f64::from(bf16::from_f32((g / (1.0 + (-g).exp())) as f32).to_f32());
                silu * u
            })
            .collect();
        let act_q = cpu_quant(&act);
        let down = cpu_linear_fp8(&act_q, Hidden::SIZE, base_seed + 8, scale_mul);
        res = (0..Hidden::SIZE)
            .map(|c| f64::from(bf16::from_f32((res1[c] + down[c]) as f32).to_f32()))
            .collect();
        if layer + 1 < layers {
            norm_q = cpu_rms_quant(&res, base_seed + 9);
        }
    }
    res
}

fn theoretical_sol_us(cell: &CellSpec) -> (f64, f64, f64) {
    let fp8_weights = (Hidden::SIZE * QkvWidth::<G>::SIZE
        + Queries::SIZE * Hidden::SIZE
        + Hidden::SIZE * GateUp::<G>::SIZE
        + Intermediate::SIZE * Hidden::SIZE) as f64;
    let weight_bytes = fp8_weights;
    let kv_tokens = if cell.shared_prefix {
        cell.ctx
    } else {
        cell.live * cell.ctx
    };
    let kv_bytes = (kv_tokens * 2 * KvHeads::SIZE * Head::SIZE * 2) as f64;
    let hbm_us = (weight_bytes + kv_bytes) / (RNGD_HBM3_GBPS * 1e3);
    let fp8_flops = 2.0 * (cell.live as f64) * fp8_weights;
    let attn_tokens = if cell.shared_prefix {
        (cell.live * (cell.live + 1)) as f64 / 2.0
    } else {
        (cell.live * cell.ctx) as f64
    };
    let attn_flops = 4.0 * attn_tokens * (KvHeads::SIZE * Groups::SIZE * Head::SIZE) as f64;
    let compute_us = fp8_flops / (RNGD_FP8_TFLOPS * 1e6) + attn_flops / (RNGD_BF16_TFLOPS * 1e6);
    (hbm_us, compute_us, hbm_us.max(compute_us))
}

async fn build_inputs(device: &mut Device) -> (BlockRows<G>, AttnRotation<G>) {
    let mut x_vec = Vec::with_capacity(Rows::SIZE * Hidden::SIZE);
    for r in 0..Rows::SIZE {
        for c in 0..Hidden::SIZE {
            x_vec.push(input_val(r, c));
        }
    }
    let x: BlockRows<G> = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(x_vec)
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
    let rotation: AttnRotation<G> = AttnRotation::<G> {
        low: HostTensor::<bf16, m![Rows, Head]>::from_vec(low_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        high: HostTensor::<bf16, m![Rows, Head]>::from_vec(high_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    };
    (x, rotation)
}

fn fill_kv_host(layer: usize, pool_blocks: usize) -> Vec<bf16> {
    let block_elems = Block::SIZE * 2 * KvHeads::SIZE * Head::SIZE;
    let mut kv_host = vec![bf16::from_f32(0.0); pool_blocks * block_elems];
    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(32)
        .min(pool_blocks.max(1));
    let blks_per = pool_blocks.div_ceil(workers);
    std::thread::scope(|s| {
        for (chunk_idx, slice) in kv_host.chunks_mut(blks_per * block_elems).enumerate() {
            let start_blk = chunk_idx * blks_per;
            s.spawn(move || {
                for (offset, blk_slice) in slice.chunks_exact_mut(block_elems).enumerate() {
                    let blk = start_blk + offset;
                    let mut idx = 0;
                    for slot in 0..Block::SIZE {
                        for kv in 0..2 {
                            for h in 0..KvHeads::SIZE {
                                for d in 0..Head::SIZE {
                                    blk_slice[idx] = kv_val(layer, blk, slot, kv, h, d);
                                    idx += 1;
                                }
                            }
                        }
                    }
                }
            });
        }
    });
    kv_host
}

const CELLS: [CellSpec; 4] = [
    CellSpec {
        name: "D1@1K",
        live: 1,
        ctx: 1024,
        shared_prefix: false,
    },
    CellSpec {
        name: "D32@1K",
        live: 32,
        ctx: 1024,
        shared_prefix: false,
    },
    CellSpec {
        name: "P128",
        live: 128,
        ctx: 128,
        shared_prefix: true,
    },
    CellSpec {
        name: "P1024",
        live: 1024,
        ctx: 1024,
        shared_prefix: true,
    },
];

async fn build_pages(
    device: &mut Device,
    cell: &CellSpec,
    pool_blocks: usize,
) -> (AttnPages, Value, Vec<Vec<usize>>) {
    let stride = AttnBlocks::<G>::BLOCK_STRIDE;
    let n_win = cell.ctx.div_ceil(Cache::SIZE);
    let rest_val = n_win - 1;
    let blocks_per_row = cell.ctx.div_ceil(Block::SIZE);

    let mut table_vec = vec![0_i32; Rows::SIZE * ContextWindows::SIZE * BlockIndex::SIZE];
    let mut len_vec = vec![1_i32; ContextWindows::SIZE * Rows::SIZE];
    let mut bias_vec = vec![f32::NEG_INFINITY; Rows::SIZE * ContextWindows::SIZE * Cache::SIZE];
    let mut all_row_blocks = vec![Vec::with_capacity(blocks_per_row); cell.live];

    for r in 0..cell.live {
        for w in 0..n_win {
            let win_tokens = cell.ctx.saturating_sub(w * Cache::SIZE).min(Cache::SIZE);
            let win_blks = win_tokens.div_ceil(Block::SIZE);
            len_vec[w * Rows::SIZE + r] = win_blks as i32;
            for b in 0..BlockIndex::SIZE {
                let logical_blk = w * BlockIndex::SIZE + b.min(win_blks.saturating_sub(1));
                let phys = if cell.shared_prefix {
                    logical_blk % pool_blocks
                } else {
                    (r * blocks_per_row + logical_blk) % pool_blocks
                };
                table_vec[(r * ContextWindows::SIZE + w) * BlockIndex::SIZE + b] =
                    (phys as i32) * stride;
                if w * BlockIndex::SIZE + b < blocks_per_row {
                    all_row_blocks[r].push(phys);
                }
            }
            let valid = if cell.shared_prefix {
                (r + 1).saturating_sub(w * Cache::SIZE).min(Cache::SIZE)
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
    (pages, live_val, all_row_blocks)
}

fn verify_parity(
    out_host: &[bf16],
    k_host: &[bf16],
    cell: &CellSpec,
    all_row_blocks: &[Vec<usize>],
    layers: usize,
    scale_mul: f32,
) -> (f64, f64) {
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
        for c in 0..(KvHeads::SIZE * Head::SIZE) {
            let v = k_host[r * KvHeads::SIZE * Head::SIZE + c].to_f32();
            if v.is_nan() {
                nans += 1;
            } else if v.is_infinite() {
                infs += 1;
            }
        }
    }
    assert_eq!(nans, 0, "{}: {nans} NaNs in output/k_rot", cell.name);
    assert_eq!(infs, 0, "{}: {infs} Infs in output/k_rot", cell.name);

    let workers = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(64)
        .min(all_row_blocks.len().max(1));
    let chunk_len = all_row_blocks.len().div_ceil(workers);
    let (err_sq, ref_sq, max_row_rel_l2) = std::thread::scope(|s| {
        let handles: Vec<_> = all_row_blocks
            .chunks(chunk_len)
            .enumerate()
            .map(|(chunk_idx, chunk)| {
                s.spawn(move || {
                    let mut c_err_sq = 0.0_f64;
                    let mut c_ref_sq = 0.0_f64;
                    let mut c_max_rel = 0.0_f64;
                    for (offset, row_blocks) in chunk.iter().enumerate() {
                        let r = chunk_idx * chunk_len + offset;
                        let expected = cpu_ref_layers(r, cell, row_blocks, layers, scale_mul);
                        let mut row_err_sq = 0.0_f64;
                        let mut row_ref_sq = 0.0_f64;
                        let row_base = r * Hidden::SIZE;
                        for c in 0..Hidden::SIZE {
                            let got = f64::from(out_host[row_base + c].to_f32());
                            let want = expected[c];
                            row_err_sq += (got - want) * (got - want);
                            row_ref_sq += want * want;
                        }
                        c_max_rel = c_max_rel.max((row_err_sq / row_ref_sq.max(1e-12)).sqrt());
                        c_err_sq += row_err_sq;
                        c_ref_sq += row_ref_sq;
                    }
                    (c_err_sq, c_ref_sq, c_max_rel)
                })
            })
            .collect();
        handles
            .into_iter()
            .fold((0.0_f64, 0.0_f64, 0.0_f64), |acc, h| {
                let (e, r, m) = h.join().unwrap();
                (acc.0 + e, acc.1 + r, acc.2.max(m))
            })
    });
    ((err_sq / ref_sq.max(1e-12)).sqrt(), max_row_rel_l2)
}

#[tokio::test(flavor = "current_thread")]
async fn pixtral_12b_fp8_1l_scaleout_silicon() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });

    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let model = SingleLayer {
        entry_norm: Quantized(upload_norm(&mut device, 1).await),
        layer: Fp8Layer {
            qkv_proj: upload_fp8::<Hidden, QkvWidth<G>>(&mut device, 2).await,
            q_front: ColumnSlice::new(Rotary::default()),
            k_front: ColumnSlice::new(Rotary::default()),
            attend: Windowed::default(),
            quant_o: QuantizeRows::new(),
            o_proj: upload_fp8::<Queries, Hidden>(&mut device, 5).await,
            post_norm: Quantized(upload_norm(&mut device, 6).await),
            gate_up_swiglu: Quantized(Dm(upload_fp8::<Hidden, GateUp<G>>(&mut device, 7).await)),
            down_proj: upload_fp8::<Intermediate, Hidden>(&mut device, 8).await,
            next_norm: Quantized(upload_norm(&mut device, 9).await),
            envelope: PhantomData,
        },
    };

    let (x, rotation) = build_inputs(&mut device).await;
    let kv_buf = HostTensor::<bf16, m![PoolBlocks, Block, KeyValue, KvHeads, Head]>::from_vec(
        fill_kv_host(0, POOL_BLOCKS),
    )
    .to_hbm::<Chip, m![PoolBlocks, Block, KeyValue, KvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks<G> = Blocks {
        tokens: memory::blocks(kv_buf, AttnBlocks::<G>::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };

    eprintln!(
        "\n=== Pixtral-12B FP8 1-Layer Silicon Scale-Out Proof (1 RNGD, 2.0 GHz, WARMUP={WARMUP}, ITERS={ITERS}) ==="
    );
    eprintln!(
        "{:<8} | {:>4} | {:>5} | {:>9} | {:>9} | {:>9} | {:>8} | {:>5} | {:>10}",
        "Cell", "Live", "Ctx", "1L(us)", "40x(ms)", "SOL(us)", "SOL%", "Tasks", "RelL2"
    );

    for cell in &CELLS {
        let (pages, live_val, all_row_blocks) = build_pages(&mut device, cell, POOL_BLOCKS).await;

        let mut last_out = None;
        for _ in 0..WARMUP {
            last_out = Some(
                launch(
                    step_1l,
                    (
                        &mut device,
                        &model,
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
        let mut times = Vec::with_capacity(ITERS);
        let mut last_tasks = 0usize;
        let mut last_spans = Vec::new();
        for iter in 0..ITERS {
            spans.lock().unwrap().clear();
            let out = launch(
                step_1l,
                (
                    &mut device,
                    &model,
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
            if let Some((us, ntasks)) = task_total_us(&sp) {
                times.push(us);
                last_tasks = ntasks;
            }
            if iter + 1 == ITERS {
                last_spans = sp.clone();
            }
            last_out = Some(out);
        }
        assert!(
            !times.is_empty(),
            "{}: missing Task span in NPU trace",
            cell.name
        );
        times.sort_by(|a, b| a.total_cmp(b));
        let med_us = times[times.len() / 2];

        let (out_hbm, k_hbm) = last_out.unwrap();
        let out_host = out_hbm
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let k_host = k_hbm
            .to_host::<m![Rows, { Symbol<furiosa_opt_models::schedule::decoder::fp8_block::KvWidth<G>> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let (rel_l2, max_row_rel_l2) =
            verify_parity(&out_host, &k_host, cell, &all_row_blocks, 1, 1.0);
        let (hbm_us, compute_us, sol_us) = theoretical_sol_us(cell);
        let sol_pct = 100.0 * sol_us / med_us;
        eprintln!(
            "{:<8} | {:>4} | {:>5} | {:>9.1} | {:>9.2} | {:>9.1} | {:>7.1}% | {:>5} | {:>10.5} (max_row={:.5}, hbm={:.1}us, cmp={:.1}us)",
            cell.name,
            cell.live,
            cell.ctx,
            med_us,
            med_us * (LAYERS as f64) / 1000.0,
            sol_us,
            sol_pct,
            last_tasks,
            rel_l2,
            max_row_rel_l2,
            hbm_us,
            compute_us,
        );
        print_trace(
            &format!("1L {}", cell.name),
            &last_spans,
            cell.name == "P1024",
        );
        assert!(
            sol_us <= med_us,
            "{}: HW floor soundness violated sol_us={sol_us:.1} > med_us={med_us:.1}",
            cell.name
        );
        assert!(
            rel_l2 < 2e-2 && max_row_rel_l2 < 1e-1,
            "{}: CPU FP64/W8A8 full-row parity failed rel_l2={rel_l2:.5} max_row_rel_l2={max_row_rel_l2:.5}",
            cell.name
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn pixtral_12b_fp8_40l_scaleout_silicon() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });

    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let scale_mul = 0.05_f32;
    let qkv_phases: [Vec<f8e4m3>; 3] = [
        pack_fp8_phase::<Hidden, QkvWidth<G>>(2),
        pack_fp8_phase::<Hidden, QkvWidth<G>>(7),
        pack_fp8_phase::<Hidden, QkvWidth<G>>(12),
    ];
    let o_phases: [Vec<f8e4m3>; 3] = [
        pack_fp8_phase::<Queries, Hidden>(5),
        pack_fp8_phase::<Queries, Hidden>(10),
        pack_fp8_phase::<Queries, Hidden>(15),
    ];
    let gu_phases: [Vec<f8e4m3>; 3] = [
        pack_fp8_phase::<Hidden, GateUp<G>>(7),
        pack_fp8_phase::<Hidden, GateUp<G>>(12),
        pack_fp8_phase::<Hidden, GateUp<G>>(17),
    ];
    let down_phases: [Vec<f8e4m3>; 3] = [
        pack_fp8_phase::<Intermediate, Hidden>(8),
        pack_fp8_phase::<Intermediate, Hidden>(13),
        pack_fp8_phase::<Intermediate, Hidden>(18),
    ];

    let entry_norm = Quantized(upload_norm(&mut device, 1).await);
    let mut layer_vec = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        let base = layer * 5;
        let phase = layer % 3;
        layer_vec.push(Fp8Layer {
            qkv_proj: upload_fp8_packed::<Hidden, QkvWidth<G>>(
                &mut device,
                qkv_phases[phase].clone(),
                base + 2,
                scale_mul,
            )
            .await,
            q_front: ColumnSlice::new(Rotary::default()),
            k_front: ColumnSlice::new(Rotary::default()),
            attend: Windowed::default(),
            quant_o: QuantizeRows::new(),
            o_proj: upload_fp8_packed::<Queries, Hidden>(
                &mut device,
                o_phases[phase].clone(),
                base + 5,
                scale_mul,
            )
            .await,
            post_norm: Quantized(upload_norm(&mut device, base + 6).await),
            gate_up_swiglu: Quantized(Dm(upload_fp8_packed::<Hidden, GateUp<G>>(
                &mut device,
                gu_phases[phase].clone(),
                base + 7,
                scale_mul,
            )
            .await)),
            down_proj: upload_fp8_packed::<Intermediate, Hidden>(
                &mut device,
                down_phases[phase].clone(),
                base + 8,
                scale_mul,
            )
            .await,
            next_norm: Quantized(upload_norm(&mut device, base + 9).await),
            envelope: PhantomData,
        });
    }
    let layers: [Fp8Layer; LAYERS] = layer_vec.try_into().ok().unwrap();
    let model = Step40L { entry_norm, layers };

    let (x, rotation) = build_inputs(&mut device).await;
    let mut cache_vec = Vec::with_capacity(LAYERS);
    for layer in 0..LAYERS {
        let kv_buf =
            HostTensor::<bf16, m![PoolBlocks40, Block, KeyValue, KvHeads, Head]>::from_vec(
                fill_kv_host(layer, POOL_BLOCKS_40L),
            )
            .to_hbm::<Chip, m![PoolBlocks40, Block, KeyValue, KvHeads, Head]>(&mut device.pdma)
            .await
            .unwrap()
            .into_buffer();
        cache_vec.push(Blocks {
            tokens: memory::blocks(kv_buf, AttnBlocks::<G>::BLOCK_STRIDE as usize)
                .unwrap()
                .into(),
        });
    }
    let caches: [AttnBlocks<G>; LAYERS] = cache_vec.try_into().ok().unwrap();

    eprintln!(
        "\n=== Pixtral-12B FP8 Rolled 40-Layer Silicon Proof (1 RNGD, 2.0 GHz, WARMUP={WARMUP}, ITERS={ITERS}) ==="
    );
    eprintln!(
        "{:<8} | {:>4} | {:>5} | {:>9} | {:>9} | {:>9} | {:>8} | {:>5} | {:>10}",
        "Cell", "Live", "Ctx", "40L(ms)", "PerL(us)", "SOL(ms)", "SOL%", "Tasks", "RelL2"
    );

    for cell in &CELLS {
        let (pages, live_val, all_row_blocks) =
            build_pages(&mut device, cell, POOL_BLOCKS_40L).await;

        let mut last_out = None;
        for _ in 0..WARMUP {
            last_out = Some(
                launch(
                    step_40l,
                    (
                        &mut device,
                        &model,
                        &x,
                        &rotation,
                        &caches,
                        &pages,
                        &live_val,
                    ),
                )
                .await
                .expect("warmup launch 40L"),
            );
        }
        let mut times_us = Vec::with_capacity(ITERS);
        let mut last_tasks = 0usize;
        let mut last_spans = Vec::new();
        for iter in 0..ITERS {
            spans.lock().unwrap().clear();
            let out = launch(
                step_40l,
                (
                    &mut device,
                    &model,
                    &x,
                    &rotation,
                    &caches,
                    &pages,
                    &live_val,
                ),
            )
            .await
            .expect("timed launch 40L");
            let sp = spans.lock().unwrap();
            if let Some((us, ntasks)) = task_total_us(&sp) {
                times_us.push(us);
                last_tasks = ntasks;
            }
            if iter + 1 == ITERS {
                last_spans = sp.clone();
            }
            last_out = Some(out);
        }
        assert!(
            !times_us.is_empty(),
            "{}: missing Task span in 40L NPU trace",
            cell.name
        );
        times_us.sort_by(|a, b| a.total_cmp(b));
        let med_us = times_us[times_us.len() / 2];
        let med_ms = med_us / 1000.0;

        let (out_hbm, k_hbm) = last_out.unwrap();
        let out_host = out_hbm
            .to_host::<m![Rows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let k_host = k_hbm
            .to_host::<m![Rows, { Symbol<furiosa_opt_models::schedule::decoder::fp8_block::KvWidth<G>> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let (rel_l2, max_row_rel_l2) =
            verify_parity(&out_host, &k_host, cell, &all_row_blocks, LAYERS, scale_mul);
        let (hbm_us, compute_us, sol_1l_us) = theoretical_sol_us(cell);
        let sol_40l_ms = sol_1l_us * (LAYERS as f64) / 1000.0;
        let sol_pct = 100.0 * sol_40l_ms / med_ms;
        eprintln!(
            "{:<8} | {:>4} | {:>5} | {:>9.2} | {:>9.1} | {:>9.2} | {:>7.1}% | {:>5} | {:>10.5} (max_row={:.5}, hbm={:.2}ms, cmp={:.2}ms)",
            cell.name,
            cell.live,
            cell.ctx,
            med_ms,
            med_us / (LAYERS as f64),
            sol_40l_ms,
            sol_pct,
            last_tasks,
            rel_l2,
            max_row_rel_l2,
            hbm_us * (LAYERS as f64) / 1000.0,
            compute_us * (LAYERS as f64) / 1000.0,
        );
        print_trace(&format!("40L {}", cell.name), &last_spans, false);
        assert!(
            sol_40l_ms <= med_ms,
            "{}: 40L HW floor soundness violated sol_40l_ms={sol_40l_ms:.2} > med_ms={med_ms:.2}",
            cell.name
        );
        assert!(
            rel_l2 < 2e-2 && max_row_rel_l2 < 1e-1,
            "{}: 40L CPU FP64/W8A8 full-row parity failed rel_l2={rel_l2:.5} max_row_rel_l2={max_row_rel_l2:.5}",
            cell.name
        );
    }
}
