//! Single-layer FLUX dual-stream BF16 adaptive-norm diffusion block (`Hidden = 1024,
//! Intermediate = 4096, M = 64, ctx = 1024`) `@generated` silicon runner with parallel CPU ref.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

use common::{NpuSpan, NpuSubscriber, env_usize, fill_bf16, matrix};
use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::models::diffusion::flux;
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::normalization::LayerNorm;
use furiosa_opt_models::ops::pointwise::activation::NewGelu;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, KvRows, Rows, StageIn,
};
use furiosa_opt_models::schedule::diffusion::adaptive::{
    AdaptiveState, DitBlock, GateAddMlp, GateAddMsa, ImgStream, ModulateMlp, ModulateMsa, Stream,
    StreamAttention, StreamTag, TxtStream,
};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries, SpreadActivation,
};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks, KeyValue};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};

type FluxRows = BlockRows<EncoderHidden>;
type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type PageTable = HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>;
type Queries = EncoderQueries;

#[derive(DeviceSend)]
struct ModFactors {
    scale_msa: FluxRows,
    shift_msa: FluxRows,
    gate_msa: FluxRows,
    scale_mlp: FluxRows,
    shift_mlp: FluxRows,
    gate_mlp: FluxRows,
}

#[derive(DeviceSend)]
struct DualMods {
    img: ModFactors,
    txt: ModFactors,
}

#[derive(DeviceSend)]
struct DualKvOut {
    img_k: KvRows<KvWidth>,
    img_v: KvRows<KvWidth>,
    txt_k: KvRows<KvWidth>,
    txt_v: KvRows<KvWidth>,
}

struct StreamSeeds {
    ln1: u64,
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    ln2: u64,
    up: u64,
    dn: u64,
    mods: u64,
    input: u64,
}

fn fill_offset(len: usize, seed: u64, offset: f32, scale: f32) -> Vec<bf16> {
    fill_bf16(len, seed, scale)
        .into_iter()
        .map(|v| bf16::from_f32(offset + v.to_f32()))
        .collect()
}

async fn layer_norm(device: &mut Device, seed: u64) -> EncoderLayerNorm {
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(fill_offset(Hidden::SIZE, seed, 1.0, 0.25))
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload ln weight");
    let b = HostTensor::<bf16, m![Hidden]>::from_vec(fill_bf16(Hidden::SIZE, seed ^ 0x55, 0.05))
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload ln bias");
    let eps = HostTensor::<f32, m![1]>::from_vec(vec![1e-5_f32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload ln eps");
    LayerNorm::new(w, b, eps)
}

async fn upload_rows(device: &mut Device, vals: Vec<bf16>) -> FluxRows {
    HostTensor::<bf16, m![Rows, Hidden]>::from_vec(vals)
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("upload rows")
}

async fn build_stream<S: StreamTag>(
    device: &mut Device,
    seeds: &StreamSeeds,
) -> (DitBlock<Hidden, Intermediate, S>, ModFactors) {
    let block = DitBlock {
        stage_in: Stream::new(StageIn),
        norm1: layer_norm(device, seeds.ln1).await,
        mod_attn: Stream::new(ModulateMsa),
        self_attn: StreamAttention::<S, Hidden, Queries, KvWidth, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(device, seeds.q).await,
            k_proj: matrix::<KvWidth, Hidden>(device, seeds.k).await,
            v_proj: matrix::<KvWidth, Hidden>(device, seeds.v).await,
            attend: Stream::new(Default::default()),
            o_proj: matrix::<Hidden, Queries>(device, seeds.o).await,
        },
        gate_attn: Stream::new(GateAddMsa),
        norm2: layer_norm(device, seeds.ln2).await,
        mod_mlp: Stream::new(ModulateMlp),
        mlp: EncoderMlp {
            up_proj: matrix::<Intermediate, Hidden>(device, seeds.up).await,
            act: SpreadActivation(NewGelu),
            down_proj: matrix::<Hidden, Intermediate>(device, seeds.dn).await,
        },
        gate_mlp: Stream::new(GateAddMlp),
        stage_out: Default::default(),
    };
    let n = Rows::SIZE * Hidden::SIZE;
    let mods = ModFactors {
        scale_msa: upload_rows(device, fill_offset(n, seeds.mods, 1.0, 0.1)).await,
        shift_msa: upload_rows(device, fill_offset(n, seeds.mods + 1, 0.0, 0.05)).await,
        gate_msa: upload_rows(device, fill_offset(n, seeds.mods + 2, 0.5, 0.1)).await,
        scale_mlp: upload_rows(device, fill_offset(n, seeds.mods + 3, 1.0, 0.1)).await,
        shift_mlp: upload_rows(device, fill_offset(n, seeds.mods + 4, 0.0, 0.05)).await,
        gate_mlp: upload_rows(device, fill_offset(n, seeds.mods + 5, 0.5, 0.1)).await,
    };
    (block, mods)
}

#[device(chip = 1)]
fn run_flux_block(
    device: &mut Device,
    block: &flux::Block,
    img_in: &FluxRows,
    txt_in: &FluxRows,
    mods: &DualMods,
    kv_blocks: &Blocks<KvHeads, Head>,
    table: &PageTable,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    live: &Value,
    kv_out: &mut DualKvOut,
) -> (FluxRows, FluxRows) {
    let mut state = flux::BlockState {
        img: AdaptiveState {
            attn: BlockState {
                paged: gqa::Paged {
                    blocks: kv_blocks,
                    table,
                    lengths,
                },
                bias,
                rest,
                k_out: &mut kv_out.img_k,
                v_out: &mut kv_out.img_v,
            },
            scale_msa: &mods.img.scale_msa,
            shift_msa: &mods.img.shift_msa,
            gate_msa: &mods.img.gate_msa,
            scale_mlp: &mods.img.scale_mlp,
            shift_mlp: &mods.img.shift_mlp,
            gate_mlp: &mods.img.gate_mlp,
        },
        txt: AdaptiveState {
            attn: BlockState {
                paged: gqa::Paged {
                    blocks: kv_blocks,
                    table,
                    lengths,
                },
                bias,
                rest,
                k_out: &mut kv_out.txt_k,
                v_out: &mut kv_out.txt_v,
            },
            scale_msa: &mods.txt.scale_msa,
            shift_msa: &mods.txt.shift_msa,
            gate_msa: &mods.txt.gate_msa,
            scale_mlp: &mods.txt.scale_mlp,
            shift_mlp: &mods.txt.shift_mlp,
            gate_mlp: &mods.txt.gate_mlp,
        },
    };
    block.forward_scheduled(device, &mut state, img_in, txt_in, live)
}

fn matvec(x: &[f64], w: &[bf16], out_dim: usize, in_dim: usize) -> Vec<f64> {
    (0..out_dim)
        .map(|o| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            x.iter()
                .zip(row)
                .map(|(&a, &b)| a * f64::from(b.to_f32()))
                .sum()
        })
        .collect()
}

fn ln_row(x: &[f64], w: &[bf16], b: &[bf16]) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = (var + 1e-5).sqrt().recip();
    (0..x.len())
        .map(|i| (x[i] - mean) * inv * f64::from(w[i].to_f32()) + f64::from(b[i].to_f32()))
        .collect()
}

fn new_gelu(x: f64) -> f64 {
    let c = (2.0_f64 / std::f64::consts::PI).sqrt();
    0.5 * x * (1.0 + (c * (x + 0.044_715 * x * x * x)).tanh())
}

fn cpu_stream_ref(
    seeds: &StreamSeeds,
    kv_host: &[Vec<bf16>],
    live_rows: usize,
    windows: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let (h, inter, hd, kh) = (Hidden::SIZE, Intermediate::SIZE, Head::SIZE, KvHeads::SIZE);
    let active_blocks = windows * Cache::SIZE / KvBlock::SIZE;
    let x_all = fill_bf16(Rows::SIZE * h, seeds.input, 0.5);
    let ln1_w = fill_offset(h, seeds.ln1, 1.0, 0.25);
    let ln1_b = fill_bf16(h, seeds.ln1 ^ 0x55, 0.05);
    let ln2_w = fill_offset(h, seeds.ln2, 1.0, 0.25);
    let ln2_b = fill_bf16(h, seeds.ln2 ^ 0x55, 0.05);
    let (wq, wk, wv, wo) = (
        fill_bf16(h * h, seeds.q, 0.02),
        fill_bf16(h * h, seeds.k, 0.02),
        fill_bf16(h * h, seeds.v, 0.02),
        fill_bf16(h * h, seeds.o, 0.02),
    );
    let (wup, wdn) = (
        fill_bf16(inter * h, seeds.up, 0.02),
        fill_bf16(h * inter, seeds.dn, 0.02),
    );
    let n = Rows::SIZE * h;
    let sc1 = fill_offset(n, seeds.mods, 1.0, 0.1);
    let sh1 = fill_offset(n, seeds.mods + 1, 0.0, 0.05);
    let gt1 = fill_offset(n, seeds.mods + 2, 0.5, 0.1);
    let sc2 = fill_offset(n, seeds.mods + 3, 1.0, 0.1);
    let sh2 = fill_offset(n, seeds.mods + 4, 0.0, 0.05);
    let gt2 = fill_offset(n, seeds.mods + 5, 0.5, 0.1);
    let scale = (hd as f64).sqrt().recip();
    let ctx = windows * Cache::SIZE;
    let mut out_all = vec![0.0_f64; live_rows * h];
    let mut k_all = vec![0.0_f64; live_rows * h];
    let mut v_all = vec![0.0_f64; live_rows * h];

    thread::scope(|s| {
        let out_chunks = out_all.chunks_mut(h);
        let k_chunks = k_all.chunks_mut(h);
        let v_chunks = v_all.chunks_mut(h);
        for (r, ((o_dst, k_dst), v_dst)) in out_chunks.zip(k_chunks).zip(v_chunks).enumerate() {
            let x_row = &x_all[r * h..(r + 1) * h];
            let (s1, h1, g1) = (
                &sc1[r * h..(r + 1) * h],
                &sh1[r * h..(r + 1) * h],
                &gt1[r * h..(r + 1) * h],
            );
            let (s2, h2, g2) = (
                &sc2[r * h..(r + 1) * h],
                &sh2[r * h..(r + 1) * h],
                &gt2[r * h..(r + 1) * h],
            );
            let (ln1_w, ln1_b, ln2_w, ln2_b) = (&ln1_w, &ln1_b, &ln2_w, &ln2_b);
            let (wq, wk, wv, wo, wup, wdn) = (&wq, &wk, &wv, &wo, &wup, &wdn);
            s.spawn(move || {
                let x: Vec<f64> = x_row.iter().map(|v| f64::from(v.to_f32())).collect();
                let n1 = ln_row(&x, ln1_w, ln1_b);
                let m1: Vec<f64> = (0..h)
                    .map(|i| n1[i] * f64::from(s1[i].to_f32()) + f64::from(h1[i].to_f32()))
                    .collect();
                let q = matvec(&m1, wq, h, h);
                let k = matvec(&m1, wk, h, h);
                let v = matvec(&m1, wv, h, h);
                k_dst.copy_from_slice(&k);
                v_dst.copy_from_slice(&v);
                let mut att = vec![0.0_f64; h];
                let mut scores = vec![0.0_f64; ctx];
                for head in 0..kh {
                    let qh = &q[head * hd..(head + 1) * hd];
                    let mut max_s = f64::NEG_INFINITY;
                    for w in 0..windows {
                        for b in 0..BlockIndex::SIZE {
                            let blk = &kv_host[(w * BlockIndex::SIZE + b + r) % active_blocks];
                            for t in 0..KvBlock::SIZE {
                                let base = ((t * KeyValue::SIZE) * kh + head) * hd;
                                let dot: f64 = (0..hd)
                                    .map(|d| qh[d] * f64::from(blk[base + d].to_f32()))
                                    .sum::<f64>()
                                    * scale;
                                let idx = w * Cache::SIZE + b * KvBlock::SIZE + t;
                                scores[idx] = dot;
                                if dot > max_s {
                                    max_s = dot;
                                }
                            }
                        }
                    }
                    let mut denom = 0.0_f64;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        denom += *sc;
                    }
                    let inv = denom.recip();
                    let oh = &mut att[head * hd..(head + 1) * hd];
                    for w in 0..windows {
                        for b in 0..BlockIndex::SIZE {
                            let blk = &kv_host[(w * BlockIndex::SIZE + b + r) % active_blocks];
                            for t in 0..KvBlock::SIZE {
                                let p = scores[w * Cache::SIZE + b * KvBlock::SIZE + t] * inv;
                                let base = ((t * KeyValue::SIZE + 1) * kh + head) * hd;
                                for d in 0..hd {
                                    oh[d] += p * f64::from(blk[base + d].to_f32());
                                }
                            }
                        }
                    }
                }
                let o = matvec(&att, wo, h, h);
                let r1: Vec<f64> = (0..h)
                    .map(|i| x[i] + o[i] * f64::from(g1[i].to_f32()))
                    .collect();
                let n2 = ln_row(&r1, ln2_w, ln2_b);
                let m2: Vec<f64> = (0..h)
                    .map(|i| n2[i] * f64::from(s2[i].to_f32()) + f64::from(h2[i].to_f32()))
                    .collect();
                let act: Vec<f64> = matvec(&m2, wup, inter, h)
                    .into_iter()
                    .map(new_gelu)
                    .collect();
                let dn = matvec(&act, wdn, h, inter);
                for i in 0..h {
                    o_dst[i] = r1[i] + dn[i] * f64::from(g2[i].to_f32());
                }
            });
        }
    });
    (out_all, k_all, v_all)
}

fn rel_l2(got: &[bf16], expected: &[f64]) -> f64 {
    let (mut err, mut norm) = (0.0_f64, 0.0_f64);
    for (g, &e) in got.iter().zip(expected) {
        let d = f64::from(g.to_f32()) - e;
        err += d * d;
        norm += e * e;
    }
    err.sqrt() / norm.sqrt().max(1e-12)
}

fn write_bf16_bin(path: &Path, values: &[bf16]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    File::create(path)
        .expect("create dump")
        .write_all(&bytes)
        .expect("write dump");
}

#[tokio::test(flavor = "current_thread")]
async fn flux_dual_generated_adaptive_block_m64_ctx1k() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let img_seeds = StreamSeeds {
        ln1: 0x111,
        q: 0x211,
        k: 0x212,
        v: 0x213,
        o: 0x214,
        ln2: 0x311,
        up: 0x411,
        dn: 0x412,
        mods: 0x701,
        input: 0x511,
    };
    let txt_seeds = StreamSeeds {
        ln1: 0x911,
        q: 0xa11,
        k: 0xa12,
        v: 0xa13,
        o: 0xa14,
        ln2: 0xb11,
        up: 0xc11,
        dn: 0xc12,
        mods: 0xf01,
        input: 0xd11,
    };
    let (img_blk, img_mods) = build_stream::<ImgStream>(&mut device, &img_seeds).await;
    let (txt_blk, txt_mods) = build_stream::<TxtStream>(&mut device, &txt_seeds).await;
    let block = flux::Block {
        img: img_blk,
        txt: txt_blk,
    };
    let mods = DualMods {
        img: img_mods,
        txt: txt_mods,
    };
    let img_in = upload_rows(
        &mut device,
        fill_bf16(Rows::SIZE * Hidden::SIZE, img_seeds.input, 0.5),
    )
    .await;
    let txt_in = upload_rows(
        &mut device,
        fill_bf16(Rows::SIZE * Hidden::SIZE, txt_seeds.input, 0.5),
    )
    .await;

    let live_rows = env_usize("FLUX_LIVE", 64).min(Rows::SIZE);
    let windows = env_usize("FLUX_WINDOWS", 2).clamp(1, ContextWindows::SIZE);
    let active_blocks = windows * Cache::SIZE / KvBlock::SIZE;
    let (warmup, iters) = (env_usize("FLUX_WARMUP", 1), env_usize("FLUX_ITERS", 1));

    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let kv_buf = HbmBuffer::alloc(&device, active_blocks * stride).expect("alloc KV HBM");
    let mut kv_blocks = Blocks::<KvHeads, Head>::from_buffers([kv_buf]).expect("wrap KV blocks");
    let mut kv_host = Vec::with_capacity(active_blocks);
    for b in 0..active_blocks {
        let vals = fill_bf16(stride / size_of::<bf16>(), 0x610 + b as u64, 0.125);
        kv_host.push(vals.clone());
        HostTensor::<bf16, m![KvBlock, KeyValue, KvHeads, Head]>::from_vec(vals)
            .to_hbm(&mut device.pdma)
            .output(&mut kv_blocks.tokens[b])
            .await
            .expect("upload KV");
    }
    let mut table_vals = vec![0i32; Rows::SIZE * ContextWindows::SIZE * BlockIndex::SIZE];
    let mut length_vals = vec![0i32; ContextWindows::SIZE * Rows::SIZE];
    let mut bias_vals = vec![f32::NEG_INFINITY; Rows::SIZE * ContextWindows::SIZE * Cache::SIZE];
    for r in 0..live_rows {
        for w in 0..windows {
            length_vals[w * Rows::SIZE + r] = BlockIndex::SIZE as i32;
            let t_base = (r * ContextWindows::SIZE + w) * BlockIndex::SIZE;
            for b in 0..BlockIndex::SIZE {
                let i = w * BlockIndex::SIZE + b;
                table_vals[t_base + b] =
                    ((i + r) % active_blocks) as i32 * Blocks::<KvHeads, Head>::BLOCK_STRIDE;
            }
            let b_base = (r * ContextWindows::SIZE + w) * Cache::SIZE;
            for t in 0..Cache::SIZE {
                bias_vals[b_base + t] = 0.0;
            }
        }
    }
    let table = HostTensor::<i32, m![Rows, ContextWindows, BlockIndex]>::from_vec(table_vals)
        .to_hbm::<Chip, m![Rows, ContextWindows, BlockIndex]>(&mut device.pdma)
        .await
        .expect("upload table");
    let lengths = HostTensor::<i32, m![ContextWindows, Rows]>::from_vec(length_vals)
        .to_hbm::<Chip, m![ContextWindows, Rows]>(&mut device.pdma)
        .await
        .expect("upload lengths");
    let bias = HostTensor::<f32, m![Rows, ContextWindows, Cache]>::from_vec(bias_vals)
        .to_hbm::<Chip, m![Rows, ContextWindows, Cache]>(&mut device.pdma)
        .await
        .expect("upload bias");
    let rest = HostTensor::<i32, m![1]>::from_vec(vec![(windows - 1) as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload rest");
    let live = HostTensor::<i32, m![1]>::from_vec(vec![live_rows as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload live");
    let mut kv_out = DualKvOut {
        img_k: HostTensor::<bf16, m![Rows, KvWidth]>::zero()
            .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
            .await
            .expect("alloc img_k"),
        img_v: HostTensor::<bf16, m![Rows, KvWidth]>::zero()
            .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
            .await
            .expect("alloc img_v"),
        txt_k: HostTensor::<bf16, m![Rows, KvWidth]>::zero()
            .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
            .await
            .expect("alloc txt_k"),
        txt_v: HostTensor::<bf16, m![Rows, KvWidth]>::zero()
            .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
            .await
            .expect("alloc txt_v"),
    };

    let (mut host_ms, mut task_ms, mut last_spans, mut last_out) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
        None,
    );
    for step in 0..warmup + iters {
        spans.lock().expect("lock").clear();
        let t0 = Instant::now();
        let out = launch(
            run_flux_block,
            (
                &mut device,
                &block,
                &img_in,
                &txt_in,
                &mods,
                &kv_blocks,
                &table,
                &lengths,
                &bias,
                &rest,
                &live,
                &mut kv_out,
            ),
        )
        .await
        .expect("launch");
        if step >= warmup {
            host_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let cap = spans.lock().expect("lock").clone();
            let cyc = cap
                .iter()
                .filter(|s| s.name == "Task")
                .map(|s| s.end.saturating_sub(s.begin))
                .max()
                .unwrap_or(0);
            task_ms.push(cyc as f64 / 2e6);
            if step + 1 == warmup + iters {
                last_spans = cap;
            }
        }
        last_out = Some(out);
    }
    let (img_out, txt_out) = last_out.expect("out");
    let img_h = img_out
        .to_host::<m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("img_h")
        .into_vec();
    let txt_h = txt_out
        .to_host::<m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("txt_h")
        .into_vec();
    let img_k_h = kv_out
        .img_k
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("img_k")
        .into_vec();
    let img_v_h = kv_out
        .img_v
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("img_v")
        .into_vec();
    let txt_k_h = kv_out
        .txt_k
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("txt_k")
        .into_vec();
    let txt_v_h = kv_out
        .txt_v
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("txt_v")
        .into_vec();

    let n_live = live_rows * Hidden::SIZE;
    let (img_live, txt_live) = (&img_h[..n_live], &txt_h[..n_live]);
    let (ik_live, iv_live) = (&img_k_h[..n_live], &img_v_h[..n_live]);
    let (tk_live, tv_live) = (&txt_k_h[..n_live], &txt_v_h[..n_live]);
    assert!(
        img_live
            .iter()
            .chain(txt_live)
            .chain(ik_live)
            .chain(iv_live)
            .chain(tk_live)
            .chain(tv_live)
            .all(|v| v.to_f32().is_finite())
    );
    let (img_ref, ik_ref, iv_ref) = cpu_stream_ref(&img_seeds, &kv_host, live_rows, windows);
    let (txt_ref, tk_ref, tv_ref) = cpu_stream_ref(&txt_seeds, &kv_host, live_rows, windows);
    let (img_err, txt_err) = (rel_l2(img_live, &img_ref), rel_l2(txt_live, &txt_ref));
    let (ik_err, iv_err) = (rel_l2(ik_live, &ik_ref), rel_l2(iv_live, &iv_ref));
    let (tk_err, tv_err) = (
        rel_l2(txt_k_h.get(..n_live).expect("tk"), &tk_ref),
        rel_l2(tv_live, &tv_ref),
    );
    assert!(img_err < 5e-3, "img rel_l2={img_err:.6e} >= 5e-3");
    assert!(txt_err < 5e-3, "txt rel_l2={txt_err:.6e} >= 5e-3");
    assert!(
        ik_err < 5e-3 && iv_err < 5e-3,
        "img kv rel_l2=({ik_err:.6e},{iv_err:.6e})"
    );
    assert!(
        tk_err < 5e-3 && tv_err < 5e-3,
        "txt kv rel_l2=({tk_err:.6e},{tv_err:.6e})"
    );
    let img_l2: f64 = img_live
        .iter()
        .map(|v| f64::from(v.to_f32()).powi(2))
        .sum::<f64>()
        .sqrt();
    let txt_l2: f64 = txt_live
        .iter()
        .map(|v| f64::from(v.to_f32()).powi(2))
        .sum::<f64>()
        .sqrt();
    eprintln!(
        "FLUX_ABBA_SUMMARY live={live_rows} ctx={} host_ms={host_ms:?} task_ms={task_ms:?} spans={} img_l2={img_l2:.6} txt_l2={txt_l2:.6} rel_l2_img={img_err:.6e} rel_l2_txt={txt_err:.6e}",
        windows * Cache::SIZE,
        last_spans.len()
    );
    if let Ok(dump) = std::env::var("FLUX_DUMP_DIR") {
        let dir = Path::new(&dump);
        fs::create_dir_all(dir).expect("mkdir");
        write_bf16_bin(&dir.join("img_out.bin"), img_live);
        write_bf16_bin(&dir.join("txt_out.bin"), txt_live);
        write_bf16_bin(&dir.join("img_k.bin"), ik_live);
        write_bf16_bin(&dir.join("img_v.bin"), iv_live);
        write_bf16_bin(&dir.join("txt_k.bin"), tk_live);
        write_bf16_bin(&dir.join("txt_v.bin"), tv_live);
        let mut f = File::create(dir.join("spans.tsv")).expect("spans");
        writeln!(f, "name\tkind\tpid\ttid\tbegin\tend\tdur_us").expect("hdr");
        for s in &last_spans {
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}",
                s.name,
                s.kind,
                s.pid,
                s.tid,
                s.begin,
                s.end,
                s.end.saturating_sub(s.begin) as f64 / 2e3
            )
            .expect("row");
        }
        writeln!(
            File::create(dir.join("timing.json")).expect("timing"),
            "{{\"host_ms\":{host_ms:?},\"task_ms\":{task_ms:?},\"img_l2\":{img_l2:.8},\"txt_l2\":{txt_l2:.8},\"rel_l2_img\":{img_err:.8e},\"rel_l2_txt\":{txt_err:.8e},\"rel_l2_ik\":{ik_err:.8e},\"rel_l2_iv\":{iv_err:.8e},\"rel_l2_tk\":{tk_err:.8e},\"rel_l2_tv\":{tv_err:.8e},\"span_count\":{}}}",
            last_spans.len()
        )
        .expect("t");
    }
}
