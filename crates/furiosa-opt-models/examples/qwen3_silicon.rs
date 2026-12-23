//! Real RNGD `L=5`/`L=36` silicon benchmark and offline parallel FP64 CPU parity harness for Qwen3-8B.

#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Instant;

use furiosa_opt_models::models::qwen3::{
    DownWeightHbm, Groups, Head, Hidden, HiddenHbm, Inter, KvCache, KvHeads, KvWeightHbm,
    MlpWeightHbm, OWeightHbm, PagedAttn, PagedWork, QWeightHbm, Queries, Qwen3, Qwen3Attn,
    Qwen3Layer, Qwen3Mlp, Reach, RowCap, Sequences, Windows, run_qwen3,
};
use furiosa_opt_models::modules::attention::{Attention as AttnModule, NormalizedQkv, Projection};
use furiosa_opt_models::modules::feedforward::GatedMlp;
use furiosa_opt_models::modules::generic::Sequential;
use furiosa_opt_models::modules::residual::Residual;
use furiosa_opt_models::ops::attention::full::paged::{self, Plan, Tiling, Waves, chunks};
use furiosa_opt_models::ops::index::table::FIELDS;
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{SwiGlu, add::Add};
use furiosa_opt_models::ops::rotary::{Rotary, Rotation};
use furiosa_opt_models::ops::scaled::Scaled;
use furiosa_opt_models::specialize::attention::WAVES;
use furiosa_opt_models::tensor::cache::{Block, Blocks};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice, launch};

const HIDDEN: usize = 4096;
const INTER: usize = 12288;
const KV_HEADS: usize = 8;
const GROUPS: usize = 4;
const Q_HEADS: usize = KV_HEADS * GROUPS;
const HEAD_DIM: usize = 128;
const ROPE_THETA: f64 = 1_000_000.0;
const EPS: f64 = 1e-6;
const WARMUP: usize = 2;
const ITERS: usize = 7;

#[derive(Clone, Copy)]
struct CellSpec {
    name: &'static str,
    live: usize,
    ctx: usize,
    is_decode: bool,
    gist_36l: f64,
    floor_36l: Option<f64>,
    sample_rows: &'static [usize],
}

const CELLS: [CellSpec; 4] = [
    CellSpec {
        name: "D1@1K",
        live: 1,
        ctx: 1024,
        is_decode: true,
        gist_36l: 8.67,
        floor_36l: Some(6.71),
        sample_rows: &[0],
    },
    CellSpec {
        name: "D32@4K",
        live: 32,
        ctx: 4096,
        is_decode: true,
        gist_36l: 25.48,
        floor_36l: Some(22.15),
        sample_rows: &[0, 31],
    },
    CellSpec {
        name: "P128",
        live: 128,
        ctx: 128,
        is_decode: false,
        gist_36l: 11.70,
        floor_36l: None,
        sample_rows: &[0, 15, 64, 127],
    },
    CellSpec {
        name: "P1024",
        live: 1024,
        ctx: 1024,
        is_decode: false,
        gist_36l: 51.60,
        floor_36l: Some(28.66),
        sample_rows: &[0, 15, 64, 511, 1023],
    },
];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

struct SynthWeight {
    codes: Vec<f8e4m3>,
    scales: Vec<f32>,
    out_dim: usize,
    in_dim: usize,
}

impl SynthWeight {
    fn generate(seed: u64, out_dim: usize, in_dim: usize, std: f32) -> Self {
        let mut rng = Rng::new(seed);
        let scales: Vec<f32> = (0..out_dim)
            .map(|_| (std / 448.0) * (0.75 + 0.5 * ((rng.next_u64() & 0xff) as f32 / 255.0)))
            .collect();
        let codes: Vec<f8e4m3> = (0..out_dim * in_dim)
            .map(|_| f8e4m3::from_f32(rng.next_f32(224.0)))
            .collect();
        Self {
            codes,
            scales,
            out_dim,
            in_dim,
        }
    }

    fn dequant_all(&self) -> Vec<f64> {
        let mut out = vec![0.0f64; self.out_dim * self.in_dim];
        for row in 0..self.out_dim {
            let sc = f64::from(self.scales[row]);
            let base = row * self.in_dim;
            for j in 0..self.in_dim {
                out[base + j] = (self.codes[base + j].to_f32() as f64) * sc;
            }
        }
        out
    }
}

fn linear_dequant(x: &[f64], w: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..][..in_dim];
        let mut acc = 0.0f64;
        for (a, b) in x.iter().zip(row) {
            acc += a * b;
        }
        y[o] = acc;
    }
    y
}

struct SynthLayer {
    in_norm: Vec<bf16>,
    post_norm: Vec<bf16>,
    q_norm: Vec<bf16>,
    k_norm: Vec<bf16>,
    q: SynthWeight,
    k: SynthWeight,
    v: SynthWeight,
    o: SynthWeight,
    gate: SynthWeight,
    up: SynthWeight,
    down: SynthWeight,
}

impl SynthLayer {
    fn generate(layer: usize) -> Self {
        let s = |tag: u64| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul((layer as u64 + 1) * 17 + tag);
        let mk_norm = |seed: u64, len: usize| -> Vec<bf16> {
            let mut rng = Rng::new(seed);
            (0..len)
                .map(|_| bf16::from_f32(1.0 + rng.next_f32(0.1)))
                .collect()
        };
        let inv_h = (1.0 / (HIDDEN as f32).sqrt()) * 0.5;
        let inv_i = (1.0 / (INTER as f32).sqrt()) * 0.5;
        Self {
            in_norm: mk_norm(s(1), HIDDEN),
            post_norm: mk_norm(s(2), HIDDEN),
            q_norm: mk_norm(s(3), HEAD_DIM),
            k_norm: mk_norm(s(4), HEAD_DIM),
            q: SynthWeight::generate(s(5), HIDDEN, HIDDEN, inv_h),
            k: SynthWeight::generate(s(6), KV_HEADS * HEAD_DIM, HIDDEN, inv_h),
            v: SynthWeight::generate(s(7), KV_HEADS * HEAD_DIM, HIDDEN, inv_h),
            o: SynthWeight::generate(s(8), HIDDEN, HIDDEN, inv_h),
            gate: SynthWeight::generate(s(9), INTER, HIDDEN, inv_h),
            up: SynthWeight::generate(s(10), INTER, HIDDEN, inv_h),
            down: SynthWeight::generate(s(11), HIDDEN, INTER, inv_i),
        }
    }
}

fn synth_inputs(rows: usize) -> Vec<bf16> {
    let mut rng = Rng::new(0x1234_5678_9abc_def0);
    (0..rows * HIDDEN)
        .map(|_| bf16::from_f32(rng.next_f32(0.5)))
        .collect()
}

fn rope_tables(positions: &[usize]) -> (Vec<bf16>, Vec<bf16>) {
    let rows = RowCap::SIZE;
    let half = HEAD_DIM / 2;
    let mut low = vec![bf16::from_f32(0.0); rows * HEAD_DIM];
    let mut high = vec![bf16::from_f32(0.0); rows * HEAD_DIM];
    for (r, &pos) in positions.iter().enumerate().take(rows) {
        for i in 0..half {
            let freq = 1.0 / ROPE_THETA.powf((2 * i) as f64 / HEAD_DIM as f64);
            let angle = (pos as f64) * freq;
            let (sin, cos) = (angle.sin() as f32, angle.cos() as f32);
            low[r * HEAD_DIM + i] = bf16::from_f32(cos);
            low[r * HEAD_DIM + half + i] = bf16::from_f32(sin);
            high[r * HEAD_DIM + i] = bf16::from_f32(-sin);
            high[r * HEAD_DIM + half + i] = bf16::from_f32(cos);
        }
    }
    (low, high)
}

fn synth_kv_block(layer: usize, blk: usize) -> Vec<bf16> {
    let mut rng = Rng::new(0x55aa_1337u64.wrapping_mul((layer as u64 + 1) * 997 + blk as u64 + 1));
    let n = Block::SIZE * 2 * KV_HEADS * HEAD_DIM;
    (0..n).map(|_| bf16::from_f32(rng.next_f32(0.3))).collect()
}

fn rms_norm_f64(x: &[f64], w: &[bf16]) -> Vec<f64> {
    let mean_sq = x.iter().map(|v| v * v).sum::<f64>() / (x.len() as f64);
    let inv = 1.0 / (mean_sq + EPS).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &g)| v * inv * f64::from(g.to_f32()))
        .collect()
}

fn linear_f64(x: &[f64], w: &SynthWeight) -> Vec<f64> {
    let mat = w.dequant_all();
    linear_dequant(x, &mat, w.out_dim, w.in_dim)
}

fn apply_rope_f64(head: &[f64], pos: usize) -> Vec<f64> {
    let half = HEAD_DIM / 2;
    let mut out = vec![0.0f64; HEAD_DIM];
    for i in 0..half {
        let freq = 1.0 / ROPE_THETA.powf((2 * i) as f64 / HEAD_DIM as f64);
        let angle = (pos as f64) * freq;
        let (sin, cos) = (angle.sin(), angle.cos());
        let (x0, x1) = (head[i], head[half + i]);
        out[i] = x0 * cos - x1 * sin;
        out[half + i] = x0 * sin + x1 * cos;
    }
    out
}

fn verify_cell(cell: CellSpec, layers: &[SynthLayer], dir: &PathBuf) {
    let path = dir.join(format!("{}.bin", cell.name));
    let raw = fs::read(&path).unwrap_or_else(|e| panic!("reading {}: {e}", path.display()));
    assert_eq!(raw.len(), RowCap::SIZE * HIDDEN * 2);
    let dev_bf16: Vec<bf16> = raw
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes(&[b[0], b[1]]))
        .collect();

    let inp = synth_inputs(RowCap::SIZE);
    let inp_ref = &inp;
    let dev_ref = &dev_bf16;

    if cell.is_decode {
        let cached = cell.ctx - 1;
        let full_blocks = cached / Block::SIZE;
        let results: Vec<(usize, f64, f64, usize)> = std::thread::scope(|scope| {
            let handles: Vec<_> = cell
                .sample_rows
                .iter()
                .map(|&row| {
                    scope.spawn(move || {
                        let mut h: Vec<f64> = inp_ref[row * HIDDEN..][..HIDDEN]
                            .iter()
                            .map(|v| f64::from(v.to_f32()))
                            .collect();
                        for (l_idx, l) in layers.iter().enumerate() {
                            let x = rms_norm_f64(&h, &l.in_norm);
                            let q_flat = linear_f64(&x, &l.q);
                            let k_flat = linear_f64(&x, &l.k);
                            let v_flat = linear_f64(&x, &l.v);

                            let mut q_heads = vec![vec![0.0f64; HEAD_DIM]; Q_HEADS];
                            for h_i in 0..Q_HEADS {
                                let qn =
                                    rms_norm_f64(&q_flat[h_i * HEAD_DIM..][..HEAD_DIM], &l.q_norm);
                                q_heads[h_i] = apply_rope_f64(&qn, cached);
                            }
                            let mut k_new = vec![vec![0.0f64; HEAD_DIM]; KV_HEADS];
                            let mut v_new = vec![vec![0.0f64; HEAD_DIM]; KV_HEADS];
                            for kv_i in 0..KV_HEADS {
                                let kn =
                                    rms_norm_f64(&k_flat[kv_i * HEAD_DIM..][..HEAD_DIM], &l.k_norm);
                                k_new[kv_i] = apply_rope_f64(&kn, cached);
                                v_new[kv_i] = v_flat[kv_i * HEAD_DIM..][..HEAD_DIM].to_vec();
                            }

                            let mut att_flat = vec![0.0f64; HIDDEN];
                            let scale = 1.0 / (HEAD_DIM as f64).sqrt();
                            let blk_cache: Vec<Vec<bf16>> =
                                (0..full_blocks).map(|b| synth_kv_block(l_idx, b)).collect();
                            let tail_blk = synth_kv_block(l_idx, full_blocks + row);

                            for kv_i in 0..KV_HEADS {
                                for g in 0..GROUPS {
                                    let qh = &q_heads[kv_i * GROUPS + g];
                                    let mut scores = Vec::with_capacity(cell.ctx);
                                    for tok in 0..cell.ctx {
                                        let dot = if tok == cached {
                                            qh.iter()
                                                .zip(&k_new[kv_i])
                                                .map(|(a, b)| a * b)
                                                .sum::<f64>()
                                        } else {
                                            let b_idx = tok / Block::SIZE;
                                            let slot = tok % Block::SIZE;
                                            let blk = if b_idx < full_blocks {
                                                &blk_cache[b_idx]
                                            } else {
                                                &tail_blk
                                            };
                                            let off = ((slot * 2) * KV_HEADS + kv_i) * HEAD_DIM;
                                            qh.iter()
                                                .zip(&blk[off..off + HEAD_DIM])
                                                .map(|(a, b)| a * f64::from(b.to_f32()))
                                                .sum::<f64>()
                                        };
                                        scores.push(dot * scale);
                                    }
                                    let max_s =
                                        scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    let exps: Vec<f64> =
                                        scores.iter().map(|s| (s - max_s).exp()).collect();
                                    let denom: f64 = exps.iter().sum();
                                    let mut out_h = vec![0.0f64; HEAD_DIM];
                                    for (tok, &e) in exps.iter().enumerate() {
                                        let w = e / denom;
                                        if tok == cached {
                                            for d in 0..HEAD_DIM {
                                                out_h[d] += w * v_new[kv_i][d];
                                            }
                                        } else {
                                            let b_idx = tok / Block::SIZE;
                                            let slot = tok % Block::SIZE;
                                            let blk = if b_idx < full_blocks {
                                                &blk_cache[b_idx]
                                            } else {
                                                &tail_blk
                                            };
                                            let off = ((slot * 2 + 1) * KV_HEADS + kv_i) * HEAD_DIM;
                                            for d in 0..HEAD_DIM {
                                                out_h[d] += w * f64::from(blk[off + d].to_f32());
                                            }
                                        }
                                    }
                                    let dst = (kv_i * GROUPS + g) * HEAD_DIM;
                                    att_flat[dst..dst + HEAD_DIM].copy_from_slice(&out_h);
                                }
                            }

                            let o_out = linear_f64(&att_flat, &l.o);
                            let h1: Vec<f64> = h.iter().zip(&o_out).map(|(a, b)| a + b).collect();
                            let pn = rms_norm_f64(&h1, &l.post_norm);
                            let g_out = linear_f64(&pn, &l.gate);
                            let u_out = linear_f64(&pn, &l.up);
                            let mid: Vec<f64> = g_out
                                .iter()
                                .zip(&u_out)
                                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                                .collect();
                            let d_out = linear_f64(&mid, &l.down);
                            h = h1.iter().zip(&d_out).map(|(a, b)| a + b).collect();
                        }

                        compare_row(&dev_ref[row * HIDDEN..][..HIDDEN], &h, row)
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for (row, cos, rel_l2, nf) in results {
            println!(
                "{:<8} row={:<4} | cos={:.6} | rel_l2={:.3e} | non_finite={}",
                cell.name, row, cos, rel_l2, nf
            );
            assert_eq!(nf, 0, "{} row {} has non-finite values", cell.name, row);
            assert!(
                cos >= 0.99,
                "{} row {} cosine similarity too low: {cos}",
                cell.name,
                row
            );
        }
    } else {
        let live = cell.live;
        let mut h_rows: Vec<Vec<f64>> = (0..live)
            .map(|r| {
                inp[r * HIDDEN..][..HIDDEN]
                    .iter()
                    .map(|v| f64::from(v.to_f32()))
                    .collect()
            })
            .collect();

        let workers = std::thread::available_parallelism()
            .map(|n| n.get().min(32))
            .unwrap_or(8);

        for l in layers {
            let wq = l.q.dequant_all();
            let wk = l.k.dequant_all();
            let wv = l.v.dequant_all();
            let wo = l.o.dequant_all();
            let wg = l.gate.dequant_all();
            let wu = l.up.dequant_all();
            let wd = l.down.dequant_all();
            let chunk_sz = live.div_ceil(workers);
            let qkv: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> =
                std::thread::scope(|scope| {
                    let (wq, wk, wv) = (&wq, &wk, &wv);
                    let handles: Vec<_> = h_rows
                        .chunks(chunk_sz)
                        .enumerate()
                        .map(|(ci, chunk)| {
                            let start = ci * chunk_sz;
                            scope.spawn(move || {
                                let mut out = Vec::with_capacity(chunk.len());
                                for (off, h) in chunk.iter().enumerate() {
                                    let pos = start + off;
                                    let x = rms_norm_f64(h, &l.in_norm);
                                    let q_flat = linear_dequant(&x, wq, HIDDEN, HIDDEN);
                                    let k_flat =
                                        linear_dequant(&x, wk, KV_HEADS * HEAD_DIM, HIDDEN);
                                    let v_flat =
                                        linear_dequant(&x, wv, KV_HEADS * HEAD_DIM, HIDDEN);
                                    let q_h: Vec<Vec<f64>> = (0..Q_HEADS)
                                        .map(|hi| {
                                            let qn = rms_norm_f64(
                                                &q_flat[hi * HEAD_DIM..][..HEAD_DIM],
                                                &l.q_norm,
                                            );
                                            apply_rope_f64(&qn, pos)
                                        })
                                        .collect();
                                    let k_h: Vec<Vec<f64>> = (0..KV_HEADS)
                                        .map(|ki| {
                                            let kn = rms_norm_f64(
                                                &k_flat[ki * HEAD_DIM..][..HEAD_DIM],
                                                &l.k_norm,
                                            );
                                            apply_rope_f64(&kn, pos)
                                        })
                                        .collect();
                                    let v_h: Vec<Vec<f64>> = (0..KV_HEADS)
                                        .map(|ki| v_flat[ki * HEAD_DIM..][..HEAD_DIM].to_vec())
                                        .collect();
                                    out.push((q_h, k_h, v_h));
                                }
                                out
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                });

            let scale = 1.0 / (HEAD_DIM as f64).sqrt();
            h_rows = std::thread::scope(|scope| {
                let (wo, wg, wu, wd) = (&wo, &wg, &wu, &wd);
                let handles: Vec<_> = (0..live)
                    .collect::<Vec<_>>()
                    .chunks(chunk_sz)
                    .map(|rows| {
                        let qkv_ref = &qkv;
                        let h_ref = &h_rows;
                        let rows = rows.to_vec();
                        scope.spawn(move || {
                            let mut next_h = Vec::with_capacity(rows.len());
                            for r in rows {
                                let mut att_flat = vec![0.0f64; HIDDEN];
                                for kv_i in 0..KV_HEADS {
                                    for g in 0..GROUPS {
                                        let qh = &qkv_ref[r].0[kv_i * GROUPS + g];
                                        let mut scores = Vec::with_capacity(r + 1);
                                        for k_pos in 0..=r {
                                            let dot: f64 = qh
                                                .iter()
                                                .zip(&qkv_ref[k_pos].1[kv_i])
                                                .map(|(a, b)| a * b)
                                                .sum();
                                            scores.push(dot * scale);
                                        }
                                        let max_s = scores
                                            .iter()
                                            .copied()
                                            .fold(f64::NEG_INFINITY, f64::max);
                                        let exps: Vec<f64> =
                                            scores.iter().map(|s| (s - max_s).exp()).collect();
                                        let denom: f64 = exps.iter().sum();
                                        let mut out_h = vec![0.0f64; HEAD_DIM];
                                        for (k_pos, &e) in exps.iter().enumerate() {
                                            let w = e / denom;
                                            let vh = &qkv_ref[k_pos].2[kv_i];
                                            for d in 0..HEAD_DIM {
                                                out_h[d] += w * vh[d];
                                            }
                                        }
                                        let dst = (kv_i * GROUPS + g) * HEAD_DIM;
                                        att_flat[dst..dst + HEAD_DIM].copy_from_slice(&out_h);
                                    }
                                }
                                let o_out = linear_dequant(&att_flat, wo, HIDDEN, HIDDEN);
                                let h1: Vec<f64> =
                                    h_ref[r].iter().zip(&o_out).map(|(a, b)| a + b).collect();
                                let pn = rms_norm_f64(&h1, &l.post_norm);
                                let g_out = linear_dequant(&pn, wg, INTER, HIDDEN);
                                let u_out = linear_dequant(&pn, wu, INTER, HIDDEN);
                                let mid: Vec<f64> = g_out
                                    .iter()
                                    .zip(&u_out)
                                    .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                                    .collect();
                                let d_out = linear_dequant(&mid, wd, HIDDEN, INTER);
                                next_h.push(h1.iter().zip(&d_out).map(|(a, b)| a + b).collect());
                            }
                            next_h
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            });
        }

        for &row in cell.sample_rows {
            let (r, cos, rel_l2, nf) =
                compare_row(&dev_bf16[row * HIDDEN..][..HIDDEN], &h_rows[row], row);
            println!(
                "{:<8} row={:<4} | cos={:.6} | rel_l2={:.3e} | non_finite={}",
                cell.name, r, cos, rel_l2, nf
            );
            assert_eq!(nf, 0, "{} row {} has non-finite values", cell.name, r);
            assert!(
                cos >= 0.99,
                "{} row {} cosine similarity too low: {cos}",
                cell.name,
                r
            );
        }
    }
}

fn compare_row(dev: &[bf16], reference: &[f64], row: usize) -> (usize, f64, f64, usize) {
    let mut dot = 0.0f64;
    let mut nd = 0.0f64;
    let mut nr = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut non_finite = 0usize;
    for (&d, &r) in dev.iter().zip(reference) {
        let df = f64::from(d.to_f32());
        if !df.is_finite() {
            non_finite += 1;
            continue;
        }
        dot += df * r;
        nd += df * df;
        nr += r * r;
        let e = df - r;
        diff_sq += e * e;
    }
    let cos = if nd > 0.0 && nr > 0.0 {
        dot / (nd.sqrt() * nr.sqrt())
    } else {
        0.0
    };
    let rel_l2 = if nr > 0.0 {
        (diff_sq / nr).sqrt()
    } else {
        diff_sq.sqrt()
    };
    (row, cos, rel_l2, non_finite)
}

async fn upload_hbm<D: MaterializableScalar, E: M>(
    device: &mut Device,
    data: Vec<D>,
) -> HbmTensor<D, Chip, E> {
    HostTensor::<D, E>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
        .expect("upload HbmTensor")
}

async fn upload_channel_weight<SrcC: M, SrcS: M, DstC: M, DstS: M>(
    device: &mut Device,
    w: &SynthWeight,
) -> Scaled<
    HbmTensor<f8e4m3, Chip, DstC>,
    HbmTensor<f32, Chip, DstS>,
    furiosa_opt_models::ops::scaled::Fp8Channel,
> {
    let codes = HostTensor::<f8e4m3, SrcC>::from_vec(w.codes.clone())
        .to_hbm::<Chip, DstC>(&mut device.pdma)
        .await
        .expect("upload channel weight codes");
    let scales = HostTensor::<f32, SrcS>::from_vec(w.scales.clone())
        .to_hbm::<Chip, DstS>(&mut device.pdma)
        .await
        .expect("upload channel weight scales");
    Scaled::new(codes, scales)
}

async fn build_model<const L: usize>(device: &mut Device, synth: &[SynthLayer]) -> Qwen3<L> {
    let mut layers = Vec::with_capacity(L);
    for l in synth {
        let in_norm = RmsNorm::new(Weight::new(
            upload_hbm::<bf16, m![Hidden]>(device, l.in_norm.clone()).await,
        ));
        let post_norm = RmsNorm::new(Weight::new(
            upload_hbm::<bf16, m![Hidden]>(device, l.post_norm.clone()).await,
        ));
        let q_norm = RmsNorm::new(Weight::new(
            upload_hbm::<bf16, m![Head]>(device, l.q_norm.clone()).await,
        ));
        let k_norm = RmsNorm::new(Weight::new(
            upload_hbm::<bf16, m![Head]>(device, l.k_norm.clone()).await,
        ));

        let q_proj: QWeightHbm = upload_channel_weight::<
            m![KvHeads, Groups, Head, Hidden],
            m![KvHeads, Groups, Head],
            _,
            _,
        >(device, &l.q)
        .await;
        let k_proj: KvWeightHbm =
            upload_channel_weight::<m![KvHeads, Head, Hidden], m![KvHeads, Head], _, _>(
                device, &l.k,
            )
            .await;
        let v_proj: KvWeightHbm =
            upload_channel_weight::<m![KvHeads, Head, Hidden], m![KvHeads, Head], _, _>(
                device, &l.v,
            )
            .await;
        let o_proj: OWeightHbm =
            upload_channel_weight::<m![Hidden, Queries], m![Hidden], _, _>(device, &l.o).await;
        let gate_proj: MlpWeightHbm =
            upload_channel_weight::<m![Inter, Hidden], m![Inter], _, _>(device, &l.gate).await;
        let up_proj: MlpWeightHbm =
            upload_channel_weight::<m![Inter, Hidden], m![Inter], _, _>(device, &l.up).await;
        let down_proj: DownWeightHbm =
            upload_channel_weight::<m![Hidden, Inter], m![Hidden], _, _>(device, &l.down).await;

        let attn: Qwen3Attn = AttnModule {
            qkv: NormalizedQkv {
                projection: Projection {
                    query: q_proj,
                    key: k_proj,
                    value: v_proj,
                },
                query_norm: q_norm,
                key_norm: k_norm,
            },
            cache: Rotary::new(),
            attend: PagedAttn::default(),
            output: o_proj,
        };
        let mlp: Qwen3Mlp = GatedMlp {
            gate: gate_proj,
            up: up_proj,
            act: SwiGlu::new(),
            down: down_proj,
        };
        let layer: Qwen3Layer = Sequential(
            Residual(in_norm, attn, Add::new()),
            Residual(post_norm, mlp, Add::new()),
        );
        layers.push(layer);
    }
    Qwen3::new(layers.try_into().ok().expect("layer count"))
}

async fn place_words(device: &mut Device, reads: Vec<(Vec<i32>, usize)>) -> Vec<HbmBuffer> {
    let mut buffers = Vec::with_capacity(reads.len());
    for (read, words) in reads {
        let mut buf = HbmBuffer::alloc(device, words * size_of::<i32>()).expect("alloc work buf");
        let bytes: Vec<u8> = read.iter().flat_map(|w| w.to_le_bytes()).collect();
        let target = buf.slice_mut(.., ..bytes.len()).expect("slice work buf");
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&bytes[..]), target)])
            .await
            .expect("upload work buf");
        buffers.push(buf);
    }
    buffers
}

async fn build_cell_state<const L: usize>(
    device: &mut Device,
    cell: CellSpec,
    masks: &chunks::Masks<Windows>,
) -> (Value, Rotation<Head, Chip, RowCap>, KvCache<L>, PagedWork) {
    let rows_val: Value = upload_hbm::<i32, m![1]>(device, vec![cell.live as i32]).await;

    let positions: Vec<usize> = if cell.is_decode {
        vec![cell.ctx - 1; cell.live]
    } else {
        (0..cell.live).collect()
    };
    let (low, high) = rope_tables(&positions);
    let rotation = Rotation {
        low: upload_hbm::<bf16, m![RowCap, Head]>(device, low).await,
        high: upload_hbm::<bf16, m![RowCap, Head]>(device, high).await,
    };

    let full_blocks = if cell.is_decode {
        (cell.ctx - 1) / Block::SIZE
    } else {
        0
    };
    let total_blocks = (full_blocks + cell.live).max(16);

    let blk_stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let mut layer_blocks = Vec::with_capacity(L);
    for l_idx in 0..L {
        let mut layer_buf =
            HbmBuffer::alloc(device, total_blocks * blk_stride).expect("alloc layer kv pool");
        let mut raw_bytes = Vec::with_capacity(total_blocks * blk_stride);
        for b in 0..total_blocks {
            if cell.is_decode {
                for v in synth_kv_block(l_idx, b) {
                    raw_bytes.extend_from_slice(&v.to_bits().to_le_bytes());
                }
            } else {
                raw_bytes.resize(raw_bytes.len() + blk_stride, 0);
            }
        }
        let target = layer_buf
            .slice_mut(.., ..raw_bytes.len())
            .expect("slice layer kv pool");
        device
            .pdma
            .to_hbm([(HostBufferSlice::from(&raw_bytes[..]), target)])
            .await
            .expect("upload layer kv pool");
        let blocks =
            Blocks::<KvHeads, Head>::from_buffers([layer_buf]).expect("Blocks::from_buffers");
        layer_blocks.push(blocks);
    }

    let mut slot_offsets = vec![0i32; Reach::SIZE];
    if cell.is_decode {
        let token_in_blk = (cell.ctx - 1) % Block::SIZE;
        let row_stride = Blocks::<KvHeads, Head>::ROW_STRIDE;
        let blk_stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE;
        for r in 0..cell.live {
            let blk = full_blocks + r;
            slot_offsets[r] = blk as i32 * blk_stride + token_in_blk as i32 * row_stride;
        }
    }
    let slots = upload_hbm::<i32, m![Reach]>(device, slot_offsets).await;
    let cache = KvCache {
        blocks: layer_blocks.try_into().ok().expect("layer blocks"),
        slots,
    };

    let mut reads: Vec<(Vec<i32>, usize)> = Vec::new();
    if cell.is_decode {
        let used = cell.ctx.div_ceil(Block::SIZE);
        let mut segments: Vec<[i32; FIELDS]> = Vec::with_capacity(cell.live);
        let mut ids: Vec<i32> = Vec::new();
        for r in 0..cell.live {
            segments.push([
                r as i32,
                1,
                (cell.ctx - 1) as i32,
                ids.len() as i32,
                used as i32,
            ]);
            let pad_len = used.next_multiple_of(16);
            for b in 0..pad_len {
                let blk = if b < full_blocks { b } else { full_blocks + r };
                ids.push(blk as i32);
            }
        }
        let item_plan = Plan::new::<KvHeads, Groups, Head, Waves<{ WAVES }>, Reach>(
            &segments,
            &ids,
            Tiling::Adaptive,
        );
        reads.extend(item_plan.reads().map(|(s, w)| (s.to_vec(), w)));
        let chunk_plan = chunks::Plan::<Windows>::new::<Sequences>();
        reads.extend(chunk_plan.reads().expect("chunks reads"));
    } else {
        let item_plan = Plan::new::<KvHeads, Groups, Head, Waves<{ WAVES }>, Reach>(
            &[],
            &[0; 16],
            Tiling::Adaptive,
        );
        reads.extend(item_plan.reads().map(|(s, w)| (s.to_vec(), w)));
        let mut chunk_plan = chunks::Plan::<Windows>::new::<Sequences>();
        chunk_plan.count = 1;
        chunk_plan.q[0] = cell.live as i32;
        chunk_plan.h[0] = 0;
        chunk_plan.start[0] = 0;
        reads.extend(chunk_plan.reads().expect("chunks reads"));
    }
    let mut bufs = place_words(device, reads).await.into_iter();
    let work =
        paged::Work::bind(|| Ok(bufs.next().expect("work buffer")), masks).expect("Work::bind");

    (rows_val, rotation, cache, work)
}

static TASK_SPANS: AtomicU64 = AtomicU64::new(0);
static LOST_HITS: AtomicU64 = AtomicU64::new(0);
static CAPTURE_SPANS: AtomicBool = AtomicBool::new(false);
static RECORDED_SPANS: Mutex<Vec<BTreeMap<&'static str, String>>> = Mutex::new(Vec::new());

struct ProfCounter;

struct SpanVisitor {
    is_task: bool,
    cluster: u64,
    recorded: u64,
    attempted: u64,
    fields: Option<BTreeMap<&'static str, String>>,
}

impl tracing::field::Visit for SpanVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "kind" && value == "task" {
            self.is_task = true;
        }
        if let Some(ref mut map) = self.fields {
            map.insert(field.name(), value.to_owned());
        }
    }

    fn record_u64(&mut self, field: &tracing::field::Field, value: u64) {
        match field.name() {
            "cluster" => self.cluster = value,
            "recorded" => self.recorded = value,
            "attempted" => self.attempted = value,
            _ => {}
        }
        if let Some(ref mut map) = self.fields {
            map.insert(field.name(), value.to_string());
        }
    }

    fn record_i64(&mut self, field: &tracing::field::Field, value: i64) {
        if value >= 0 {
            self.record_u64(field, value as u64);
        } else if let Some(ref mut map) = self.fields {
            map.insert(field.name(), value.to_string());
        }
    }

    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        let text = format!("{value:?}");
        if field.name() == "kind" && text.contains("task") {
            self.is_task = true;
        }
        if let Some(ref mut map) = self.fields {
            map.insert(field.name(), text);
        }
    }
}

impl tracing::Subscriber for ProfCounter {
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "span::npu"
    }

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        let capture = CAPTURE_SPANS.load(Ordering::Relaxed);
        let mut v = SpanVisitor {
            is_task: false,
            cluster: u64::MAX,
            recorded: 0,
            attempted: 0,
            fields: capture.then(BTreeMap::new),
        };
        attrs.record(&mut v);
        if v.is_task && v.cluster == 0 {
            TASK_SPANS.fetch_add(1, Ordering::Relaxed);
            if v.attempted > v.recorded {
                LOST_HITS.fetch_add(v.attempted - v.recorded, Ordering::Relaxed);
            }
        }
        if let Some(map) = v.fields
            && let Ok(mut guard) = RECORDED_SPANS.lock()
        {
            guard.push(map);
        }
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

trait Qwen3Entry<const L: usize> {
    async fn run(
        device: &mut Device,
        model: &Qwen3<L>,
        rows_val: &Value,
        input_hbm: &HiddenHbm,
        rotation: &Rotation<Head, Chip, RowCap>,
        cache: &mut KvCache<L>,
        work: &PagedWork,
    ) -> HiddenHbm;
}

#[device(chip = 1)]
fn qwen3_8b_fp8_l5(
    device: &mut Device,
    model: &Qwen3<5>,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, RowCap>,
    cache: &mut KvCache<5>,
    work: &PagedWork,
) -> HiddenHbm {
    run_qwen3(device, model, rows, input, rotation, cache, work)
}

#[device(chip = 1)]
fn qwen3_8b_fp8_l36(
    device: &mut Device,
    model: &Qwen3<36>,
    rows: &Value,
    input: &HiddenHbm,
    rotation: &Rotation<Head, Chip, RowCap>,
    cache: &mut KvCache<36>,
    work: &PagedWork,
) -> HiddenHbm {
    run_qwen3(device, model, rows, input, rotation, cache, work)
}

struct EntryL5;
struct EntryL36;

impl Qwen3Entry<5> for EntryL5 {
    async fn run(
        device: &mut Device,
        model: &Qwen3<5>,
        rows_val: &Value,
        input_hbm: &HiddenHbm,
        rotation: &Rotation<Head, Chip, RowCap>,
        cache: &mut KvCache<5>,
        work: &PagedWork,
    ) -> HiddenHbm {
        launch(
            qwen3_8b_fp8_l5,
            (device, model, rows_val, input_hbm, rotation, cache, work),
        )
        .await
        .expect("qwen3_8b_fp8_l5 launch")
    }
}

impl Qwen3Entry<36> for EntryL36 {
    async fn run(
        device: &mut Device,
        model: &Qwen3<36>,
        rows_val: &Value,
        input_hbm: &HiddenHbm,
        rotation: &Rotation<Head, Chip, RowCap>,
        cache: &mut KvCache<36>,
        work: &PagedWork,
    ) -> HiddenHbm {
        launch(
            qwen3_8b_fp8_l36,
            (device, model, rows_val, input_hbm, rotation, cache, work),
        )
        .await
        .expect("qwen3_8b_fp8_l36 launch")
    }
}

async fn run_silicon<const L: usize, E: Qwen3Entry<L>>(
    synth_layers: &[SynthLayer],
    dump_out: Option<&PathBuf>,
    trace_out: Option<&PathBuf>,
) {
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open RNGD device");
    let model = build_model::<L>(&mut device, synth_layers).await;
    let input_hbm: HiddenHbm =
        upload_hbm::<bf16, m![RowCap, Hidden]>(&mut device, synth_inputs(RowCap::SIZE)).await;
    let masks = chunks::Masks::<Windows>::new(&mut device)
        .await
        .expect("init causal masks");

    println!(
        "\n=== qwen3_8b clean greenfield FP8 (SingleRegime) L={L} Silicon (1x RNGD, fixed scheduler) ==="
    );
    println!(
        "{:<8} | {:>4} | {:>4} | {:>12} | {:>8} | {:>8} | {:>7} | {:>5} | {:>4} | {:>7}",
        "Cell",
        "Live",
        "Ctx",
        "L_med(ms)",
        "36L_est",
        "Gist36L",
        "SOL %",
        "Tasks",
        "Lost",
        "NaN/Inf"
    );

    for cell in CELLS {
        let (rows_val, rotation, mut cache, work) =
            build_cell_state::<L>(&mut device, cell, &masks).await;

        let mut last_out: Option<HiddenHbm> = None;
        for _ in 0..WARMUP {
            let out = E::run(
                &mut device,
                &model,
                &rows_val,
                &input_hbm,
                &rotation,
                &mut cache,
                &work,
            )
            .await;
            last_out = Some(out);
        }

        let iters = if trace_out.is_some() { 1 } else { ITERS };
        let mut times_ms = Vec::with_capacity(iters);
        let mut last_tasks = 0u64;
        let mut last_lost = 0u64;
        for iter in 0..iters {
            TASK_SPANS.store(0, Ordering::Relaxed);
            LOST_HITS.store(0, Ordering::Relaxed);
            if trace_out.is_some() && iter + 1 == iters {
                RECORDED_SPANS.lock().expect("lock spans").clear();
                CAPTURE_SPANS.store(true, Ordering::Relaxed);
            }
            let t0 = Instant::now();
            let out = E::run(
                &mut device,
                &model,
                &rows_val,
                &input_hbm,
                &rotation,
                &mut cache,
                &work,
            )
            .await;
            times_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            if trace_out.is_some() && iter + 1 == iters {
                CAPTURE_SPANS.store(false, Ordering::Relaxed);
            }
            last_tasks = TASK_SPANS.load(Ordering::Relaxed);
            last_lost = LOST_HITS.load(Ordering::Relaxed);
            last_out = Some(out);
        }

        if let Some(dir) = trace_out {
            let spans = RECORDED_SPANS.lock().expect("lock spans");
            let lines: Vec<String> = spans
                .iter()
                .map(|m| {
                    let parts: Vec<String> = m.iter().map(|(k, v)| format!("{k}={v}")).collect();
                    parts.join("\t")
                })
                .collect();
            fs::write(dir.join(format!("{}.tsv", cell.name)), lines.join("\n"))
                .expect("write trace");
        }

        times_ms.sort_by(|a, b| a.total_cmp(b));
        let med = times_ms[times_ms.len() / 2];
        let noise = (times_ms[times_ms.len() - 1] - times_ms[0]) * 0.5;
        let est_36l = med / (L as f64) * 36.0;
        let sol_str = match cell.floor_36l {
            Some(f) => format!("{:.1}%", 100.0 * f / est_36l),
            None => "—".to_owned(),
        };

        let host_out = last_out
            .expect("output")
            .to_host::<m![RowCap, Hidden]>(&mut device.pdma)
            .await
            .expect("download output")
            .into_vec();

        let (mut nans, mut infs) = (0usize, 0usize);
        for &v in &host_out[..cell.live * HIDDEN] {
            let f = v.to_f32();
            if f.is_nan() {
                nans += 1;
            } else if f.is_infinite() {
                infs += 1;
            }
        }

        if let Some(dir) = dump_out {
            let bytes: Vec<u8> = host_out
                .iter()
                .flat_map(|v| v.to_bits().to_le_bytes())
                .collect();
            fs::write(dir.join(format!("{}.bin", cell.name)), bytes).expect("dump output");
        }

        println!(
            "{:<8} | {:>4} | {:>4} | {:>6.3}±{:>5.3} | {:>8.2} | {:>8.2} | {:>7} | {:>5} | {:>4} | {}/{}",
            cell.name,
            cell.live,
            cell.ctx,
            med,
            noise,
            est_36l,
            cell.gist_36l,
            sol_str,
            last_tasks,
            last_lost,
            nans,
            infs
        );
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let _ = tracing::subscriber::set_global_default(ProfCounter);
    let mut layers = 5usize;
    let mut dump_out: Option<PathBuf> = None;
    let mut verify_out: Option<PathBuf> = None;
    let mut trace_out: Option<PathBuf> = None;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--layers" => {
                layers = args
                    .next()
                    .expect("--layers requires 5 or 36")
                    .parse()
                    .expect("invalid --layers");
            }
            "--dump-out" => dump_out = Some(PathBuf::from(args.next().expect("--dump-out path"))),
            "--verify-out" => {
                verify_out = Some(PathBuf::from(args.next().expect("--verify-out path")))
            }
            "--trace-out" => {
                trace_out = Some(PathBuf::from(args.next().expect("--trace-out path")))
            }
            other => panic!("unknown argument: {other}"),
        }
    }

    let synth_layers: Vec<SynthLayer> = (0..layers).map(SynthLayer::generate).collect();

    if let Some(dir) = verify_out {
        println!(
            "\n=== Host Parallel FP64 CPU Ref Verification (qwen3_8b clean rewrite, L={layers}) ==="
        );
        for cell in CELLS {
            verify_cell(cell, &synth_layers, &dir);
        }
        return;
    }

    if let Some(ref dir) = dump_out {
        fs::create_dir_all(dir).expect("create dump dir");
    }
    if let Some(ref dir) = trace_out {
        fs::create_dir_all(dir).expect("create trace dir");
    }

    match layers {
        5 => run_silicon::<5, EntryL5>(&synth_layers, dump_out.as_ref(), trace_out.as_ref()).await,
        36 => {
            run_silicon::<36, EntryL36>(&synth_layers, dump_out.as_ref(), trace_out.as_ref()).await
        }
        _ => panic!("unsupported --layers={layers}; use 5 or 36"),
    }
}
