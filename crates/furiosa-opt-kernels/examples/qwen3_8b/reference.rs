//! FP64 host execution of the layer stack, and the device's distance from it.

use furiosa_opt_kernels::tensor::cache::Block;
use furiosa_opt_std::prelude::*;

use crate::model::{
    CellSpec, EPS, GROUPS, HEAD_DIM, HIDDEN, INTER, KV_HEADS, Q_HEADS, ROPE_THETA, SynthLayer,
    SynthWeight, synth_kv_block,
};

fn rms_norm_f64(x: &[f64], gain: &[bf16]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + EPS).sqrt();
    x.iter()
        .zip(gain)
        .map(|(&v, g)| v * inv * f64::from(g.to_f32()))
        .collect()
}

fn linear_f64(x: &[f64], w: &SynthWeight) -> Vec<f64> {
    let mut y = vec![0.0f64; w.out_dim];
    for (o, out) in y.iter_mut().enumerate() {
        let sc = f64::from(w.scales[o]);
        let row = &w.codes[o * w.in_dim..][..w.in_dim];
        let mut acc = 0.0f64;
        for (a, c) in x.iter().zip(row) {
            acc += a * f64::from(c.to_f32());
        }
        *out = acc * sc;
    }
    y
}

fn linear_dequant(x: &[f64], w: &[f64], out_dim: usize, in_dim: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out_dim];
    for (o, out) in y.iter_mut().enumerate() {
        let row = &w[o * in_dim..][..in_dim];
        let mut acc = 0.0f64;
        for (a, b) in x.iter().zip(row) {
            acc += a * b;
        }
        *out = acc;
    }
    y
}

fn apply_rope_f64(x: &[f64], pos: usize) -> Vec<f64> {
    let half = HEAD_DIM / 2;
    let mut out = vec![0.0f64; HEAD_DIM];
    for d in 0..half {
        let freq = 1.0 / ROPE_THETA.powf((2 * d) as f64 / HEAD_DIM as f64);
        let (s, c) = (pos as f64 * freq).sin_cos();
        out[d] = x[d] * c - x[half + d] * s;
        out[half + d] = x[d] * s + x[half + d] * c;
    }
    out
}

/// The cosine and the relative L2 error of `got`.
pub fn compare(got: &[bf16], want: &[f64]) -> (f64, f64) {
    let [mut dot, mut got_square, mut want_square, mut error] = [0.0f64; 4];
    for (g, &w) in got.iter().zip(want) {
        let g = f64::from(g.to_f32());
        dot += g * w;
        got_square += g * g;
        want_square += w * w;
        error += (g - w) * (g - w);
    }
    (
        dot / (got_square * want_square).sqrt(),
        (error / want_square).sqrt(),
    )
}

/// The cell's sampled rows after the last layer.
pub fn rows(cell: CellSpec, layers: &[SynthLayer], inp: &[bf16]) -> Vec<Vec<f64>> {
    if cell.is_decode {
        let cached = cell.ctx - 1;
        let full_blocks = cached / Block::SIZE;
        std::thread::scope(|scope| {
            let handles: Vec<_> = cell
                .sample_rows
                .iter()
                .map(|&row| {
                    scope.spawn(move || {
                        let mut h: Vec<f64> = inp[row * HIDDEN..][..HIDDEN]
                            .iter()
                            .map(|v| f64::from(v.to_f32()))
                            .collect();
                        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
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

                            let blk_cache: Vec<Vec<bf16>> =
                                (0..full_blocks).map(|b| synth_kv_block(l_idx, b)).collect();
                            let tail_blk = synth_kv_block(l_idx, full_blocks + row);
                            let mut att_flat = vec![0.0f64; HIDDEN];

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
                        h
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        })
    } else {
        let live = cell.live;
        let hist = cell.history;
        let hist_blocks = hist / Block::SIZE;
        let mut h_rows: Vec<Vec<f64>> = (0..live)
            .map(|r| {
                inp[r * HIDDEN..][..HIDDEN]
                    .iter()
                    .map(|v| f64::from(v.to_f32()))
                    .collect()
            })
            .collect();
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().min(96))
            .unwrap_or(8);

        for (l_idx, l) in layers.iter().enumerate() {
            let wq = l.q.dequant_all();
            let wk = l.k.dequant_all();
            let wv = l.v.dequant_all();
            let wo = l.o.dequant_all();
            let wg = l.gate.dequant_all();
            let wu = l.up.dequant_all();
            let wd = l.down.dequant_all();
            let hist_kv: Vec<Vec<bf16>> =
                (0..hist_blocks).map(|b| synth_kv_block(l_idx, b)).collect();

            let qkv_rows: Vec<(Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<Vec<f64>>)> =
                std::thread::scope(|scope| {
                    let chunk = live.div_ceil(workers);
                    let mut handles = Vec::new();
                    for w_id in 0..workers {
                        let start = w_id * chunk;
                        let end = (start + chunk).min(live);
                        if start >= end {
                            continue;
                        }
                        let slice = &h_rows[start..end];
                        let (wq, wk, wv) = (&wq, &wk, &wv);
                        handles.push(scope.spawn(move || {
                            let mut part = Vec::with_capacity(end - start);
                            for (off, h) in slice.iter().enumerate() {
                                let pos = hist + start + off;
                                let x = rms_norm_f64(h, &l.in_norm);
                                let qf = linear_dequant(&x, wq, HIDDEN, HIDDEN);
                                let kf = linear_dequant(&x, wk, KV_HEADS * HEAD_DIM, HIDDEN);
                                let vf = linear_dequant(&x, wv, KV_HEADS * HEAD_DIM, HIDDEN);
                                let qs: Vec<Vec<f64>> = (0..Q_HEADS)
                                    .map(|hi| {
                                        let qn = rms_norm_f64(
                                            &qf[hi * HEAD_DIM..][..HEAD_DIM],
                                            &l.q_norm,
                                        );
                                        apply_rope_f64(&qn, pos)
                                    })
                                    .collect();
                                let ks: Vec<Vec<f64>> = (0..KV_HEADS)
                                    .map(|ki| {
                                        let kn = rms_norm_f64(
                                            &kf[ki * HEAD_DIM..][..HEAD_DIM],
                                            &l.k_norm,
                                        );
                                        apply_rope_f64(&kn, pos)
                                    })
                                    .collect();
                                let vs: Vec<Vec<f64>> = (0..KV_HEADS)
                                    .map(|ki| vf[ki * HEAD_DIM..][..HEAD_DIM].to_vec())
                                    .collect();
                                part.push((qs, ks, vs));
                            }
                            part
                        }));
                    }
                    handles
                        .into_iter()
                        .flat_map(|h| h.join().unwrap())
                        .collect()
                });

            let scale = 1.0 / (HEAD_DIM as f64).sqrt();
            h_rows = std::thread::scope(|scope| {
                let chunk = live.div_ceil(workers);
                let mut handles = Vec::new();
                for w_id in 0..workers {
                    let start = w_id * chunk;
                    let end = (start + chunk).min(live);
                    if start >= end {
                        continue;
                    }
                    let h_slice = &h_rows[start..end];
                    let qkv_ref = &qkv_rows;
                    let hist_ref = &hist_kv;
                    let (wo, wg, wu, wd) = (&wo, &wg, &wu, &wd);
                    handles.push(scope.spawn(move || {
                        let mut out_part = Vec::with_capacity(end - start);
                        for (off, h) in h_slice.iter().enumerate() {
                            let r = start + off;
                            let mut att_flat = vec![0.0f64; HIDDEN];
                            let total_keys = hist + r + 1;
                            for kv_i in 0..KV_HEADS {
                                for g in 0..GROUPS {
                                    let qh = &qkv_ref[r].0[kv_i * GROUPS + g];
                                    let mut scores = Vec::with_capacity(total_keys);
                                    for tok in 0..hist {
                                        let blk = &hist_ref[tok / Block::SIZE];
                                        let slot = tok % Block::SIZE;
                                        let base = ((slot * 2) * KV_HEADS + kv_i) * HEAD_DIM;
                                        let dot: f64 = qh
                                            .iter()
                                            .zip(&blk[base..base + HEAD_DIM])
                                            .map(|(a, b)| a * f64::from(b.to_f32()))
                                            .sum();
                                        scores.push(dot * scale);
                                    }
                                    for tok in 0..=r {
                                        let dot: f64 = qh
                                            .iter()
                                            .zip(&qkv_ref[tok].1[kv_i])
                                            .map(|(a, b)| a * b)
                                            .sum();
                                        scores.push(dot * scale);
                                    }
                                    let max_s =
                                        scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                                    let exps: Vec<f64> =
                                        scores.iter().map(|s| (s - max_s).exp()).collect();
                                    let denom: f64 = exps.iter().sum();
                                    let mut out_h = vec![0.0f64; HEAD_DIM];
                                    for tok in 0..hist {
                                        let w = exps[tok] / denom;
                                        let blk = &hist_ref[tok / Block::SIZE];
                                        let slot = tok % Block::SIZE;
                                        let base = ((slot * 2 + 1) * KV_HEADS + kv_i) * HEAD_DIM;
                                        for d in 0..HEAD_DIM {
                                            out_h[d] += w * f64::from(blk[base + d].to_f32());
                                        }
                                    }
                                    for tok in 0..=r {
                                        let w = exps[hist + tok] / denom;
                                        for d in 0..HEAD_DIM {
                                            out_h[d] += w * qkv_ref[tok].2[kv_i][d];
                                        }
                                    }
                                    let dst = (kv_i * GROUPS + g) * HEAD_DIM;
                                    att_flat[dst..dst + HEAD_DIM].copy_from_slice(&out_h);
                                }
                            }
                            let o_out = linear_dequant(&att_flat, wo, HIDDEN, HIDDEN);
                            let h1: Vec<f64> = h.iter().zip(&o_out).map(|(a, b)| a + b).collect();
                            let pn = rms_norm_f64(&h1, &l.post_norm);
                            let g_out = linear_dequant(&pn, wg, INTER, HIDDEN);
                            let u_out = linear_dequant(&pn, wu, INTER, HIDDEN);
                            let mid: Vec<f64> = g_out
                                .iter()
                                .zip(&u_out)
                                .map(|(&g, &u)| (g / (1.0 + (-g).exp())) * u)
                                .collect();
                            let d_out = linear_dequant(&mid, wd, HIDDEN, INTER);
                            out_part.push(h1.iter().zip(&d_out).map(|(a, b)| a + b).collect());
                        }
                        out_part
                    }));
                }
                handles
                    .into_iter()
                    .flat_map(|h| h.join().unwrap())
                    .collect()
            });
        }
        cell.sample_rows
            .iter()
            .map(|&row| h_rows[row].clone())
            .collect()
    }
}
