//! Parallel FP64 host reference for sampled rows across all 4 chips following the published block.

use furiosa_opt_std::prelude::bf16;

use crate::weights::{
    ANGLES, CHIPS, Checkpoint, HEAD, INTER_DIM, PATTERN_ROWS, REAL_HEADS, TIME_DIM, WIDTH,
    pattern_index,
};

pub const SAMPLE_LOCAL_ROWS: [usize; 8] = [0, 1, 63, 512, 2048, 4096, 7168, 9471];

#[derive(Debug)]
pub struct ParityMetrics {
    pub checked_elems: usize,
    pub nans: usize,
    pub infs: usize,
    pub rel_l2: f64,
    pub cosine: f64,
    pub max_abs: f64,
    pub max_logit: f64,
}

fn bf(v: bf16) -> f64 {
    f64::from(v.to_f32())
}

/// Computes exact FP64 block output for `(chip, local_row)` samples over `local_rows` per chip.
pub fn compute_reference(
    w: &Checkpoint,
    bank: &[bf16],
    time_silu: &[bf16],
    (cos, sin): (&[bf16], &[bf16]),
    local_rows: usize,
) -> (Vec<f64>, f64) {
    let h_dim = WIDTH;
    let eps = 1e-5_f64;
    let scale = 1.0_f64 / (HEAD as f64).sqrt();

    // 1. Modulation chunks (6 x 5376) in FP64.
    let mut mods = vec![0.0_f64; 6 * h_dim];
    std::thread::scope(|s| {
        let threads = 32usize;
        let chunk = (6 * h_dim).div_ceil(threads);
        for (tid, out_slice) in mods.chunks_mut(chunk).enumerate() {
            let base = tid * chunk;
            s.spawn(move || {
                for (i, dst) in out_slice.iter_mut().enumerate() {
                    let row = base + i;
                    let mut acc = bf(w.adaln_bias[row]);
                    let wrow = &w.adaln_weight[row * TIME_DIM..(row + 1) * TIME_DIM];
                    for k in 0..TIME_DIM {
                        acc += bf(time_silu[k]) * bf(wrow[k]);
                    }
                    *dst = acc;
                }
            });
        }
    });
    let shift1 = &mods[0..h_dim];
    let scale1 = &mods[h_dim..2 * h_dim];
    let gate1 = &mods[2 * h_dim..3 * h_dim];
    let shift2 = &mods[3 * h_dim..4 * h_dim];
    let scale2 = &mods[4 * h_dim..5 * h_dim];
    let gate2 = &mods[5 * h_dim..6 * h_dim];

    // 2. Adaptive RMSNorm 1 + Q/K/V + Q/K HeadNorm on the 256 unique pattern rows.
    let mut norm1_bank = vec![0.0_f64; PATTERN_ROWS * h_dim];
    for p in 0..PATTERN_ROWS {
        let xrow = &bank[p * h_dim..(p + 1) * h_dim];
        let ss: f64 = xrow.iter().map(|&v| bf(v) * bf(v)).sum();
        let inv = (ss / h_dim as f64 + eps).sqrt().recip();
        let dst = &mut norm1_bank[p * h_dim..(p + 1) * h_dim];
        for h in 0..h_dim {
            dst[h] = bf(xrow[h]) * inv * (bf(w.norm1[h]) * (1.0 + scale1[h])) + shift1[h];
        }
    }

    let attn_dim = REAL_HEADS * HEAD;
    let mut q_bank = vec![0.0_f64; PATTERN_ROWS * attn_dim];
    let mut k_bank = vec![0.0_f64; PATTERN_ROWS * attn_dim];
    let mut v_bank = vec![0.0_f64; PATTERN_ROWS * attn_dim];
    let n1_ref = &norm1_bank;
    std::thread::scope(|s| {
        let threads = 32usize;
        let chunk = PATTERN_ROWS.div_ceil(threads);
        for (tid, ((qc, kc), vc)) in q_bank
            .chunks_mut(chunk * attn_dim)
            .zip(k_bank.chunks_mut(chunk * attn_dim))
            .zip(v_bank.chunks_mut(chunk * attn_dim))
            .enumerate()
        {
            let p0 = tid * chunk;
            s.spawn(move || {
                let rows = qc.len() / attn_dim;
                for pr in 0..rows {
                    let n1 = &n1_ref[(p0 + pr) * h_dim..(p0 + pr + 1) * h_dim];
                    for head in 0..REAL_HEADS {
                        let base_out = pr * attn_dim + head * HEAD;
                        for part in 0..3 {
                            let mut buf = [0.0_f64; 128];
                            for d in 0..HEAD {
                                let wrow =
                                    &w.qkv[((head * 3 + part) * HEAD + d) * h_dim..][..h_dim];
                                let mut acc = 0.0_f64;
                                for k in 0..h_dim {
                                    acc += n1[k] * bf(wrow[k]);
                                }
                                buf[d] = acc;
                            }
                            if part < 2 {
                                let ss: f64 = buf.iter().map(|v| v * v).sum();
                                let inv = (ss / HEAD as f64 + eps).sqrt().recip();
                                let hn = if part == 0 { &w.q_norm } else { &w.k_norm };
                                for d in 0..HEAD {
                                    buf[d] = buf[d] * inv * bf(hn[d]);
                                }
                            }
                            let dst = match part {
                                0 => &mut qc[base_out..base_out + HEAD],
                                1 => &mut kc[base_out..base_out + HEAD],
                                _ => &mut vc[base_out..base_out + HEAD],
                            };
                            dst.copy_from_slice(&buf);
                        }
                    }
                }
            });
        }
    });

    // Rotates channels `i` and `48 + i` by angle `i` and passes the last 32 through.
    let apply_rope = |src: &[f64], g_row: usize, dst: &mut [f64]| {
        dst.copy_from_slice(src);
        for i in 0..ANGLES {
            let (c, s) = (
                bf(cos[g_row * (HEAD / 2) + i]),
                bf(sin[g_row * (HEAD / 2) + i]),
            );
            dst[i] = src[i] * c - src[ANGLES + i] * s;
            dst[ANGLES + i] = src[ANGLES + i] * c + src[i] * s;
        }
    };

    // 3. Exact FP64 attention + OutProj + GatedAdd + Norm2 + SwiGLU MLP + GatedAdd on 32 sampled rows.
    let mut samples = Vec::with_capacity(CHIPS * SAMPLE_LOCAL_ROWS.len());
    for c in 0..CHIPS {
        for &lr in &SAMPLE_LOCAL_ROWS {
            samples.push((c, lr));
        }
    }
    let mut ref_out = vec![0.0_f64; samples.len() * h_dim];
    let mut max_logits = vec![0.0_f64; samples.len()];
    let qb_ref = &q_bank;
    let kb_ref = &k_bank;
    let vb_ref = &v_bank;
    let samples_ref = &samples;
    let total_k = CHIPS * local_rows;

    std::thread::scope(|s| {
        for (idx, (out_row, ml_slot)) in ref_out
            .chunks_mut(h_dim)
            .zip(max_logits.iter_mut())
            .enumerate()
        {
            s.spawn(move || {
                let (chip, local_row) = samples_ref[idx];
                let g_row = chip * local_rows + local_row;
                let pat = pattern_index(chip, local_row);
                let mut att = vec![0.0_f64; attn_dim];
                let mut local_max_logit = 0.0_f64;

                for head in 0..REAL_HEADS {
                    let mut q_rot = [0.0_f64; 128];
                    apply_rope(
                        &qb_ref[pat * attn_dim + head * HEAD..][..HEAD],
                        g_row,
                        &mut q_rot,
                    );
                    let mut m = f64::NEG_INFINITY;
                    let mut l = 0.0_f64;
                    let mut o = [0.0_f64; 128];
                    let mut k_rot = [0.0_f64; 128];
                    for kr in 0..total_k {
                        let kc = kr / local_rows;
                        let klr = kr % local_rows;
                        let kpat = pattern_index(kc, klr);
                        apply_rope(
                            &kb_ref[kpat * attn_dim + head * HEAD..][..HEAD],
                            kr,
                            &mut k_rot,
                        );
                        let mut dot = 0.0_f64;
                        for d in 0..HEAD {
                            dot += q_rot[d] * k_rot[d];
                        }
                        let s_val = dot * scale;
                        local_max_logit = local_max_logit.max(s_val.abs());
                        let m_new = m.max(s_val);
                        let alpha = if m.is_finite() {
                            (m - m_new).exp()
                        } else {
                            0.0
                        };
                        let p_val = (s_val - m_new).exp();
                        l = l * alpha + p_val;
                        let v_src = &vb_ref[kpat * attn_dim + head * HEAD..][..HEAD];
                        for d in 0..HEAD {
                            o[d] = o[d] * alpha + p_val * v_src[d];
                        }
                        m = m_new;
                    }
                    let inv_l = l.recip();
                    for d in 0..HEAD {
                        att[head * HEAD + d] = o[d] * inv_l;
                    }
                }
                *ml_slot = local_max_logit;

                // OutProj + GatedAdd 1
                let x_orig = &bank[pat * h_dim..(pat + 1) * h_dim];
                let mut h1 = vec![0.0_f64; h_dim];
                for h in 0..h_dim {
                    let wrow = &w.out_proj[h * attn_dim..(h + 1) * attn_dim];
                    let mut acc = 0.0_f64;
                    for k in 0..attn_dim {
                        acc += att[k] * bf(wrow[k]);
                    }
                    h1[h] = bf(x_orig[h]) + gate1[h] * acc;
                }

                // Adaptive RMSNorm 2
                let ss2: f64 = h1.iter().map(|v| v * v).sum();
                let inv2 = (ss2 / h_dim as f64 + eps).sqrt().recip();
                let mut n2 = vec![0.0_f64; h_dim];
                for h in 0..h_dim {
                    n2[h] = h1[h] * inv2 * (bf(w.norm2[h]) * (1.0 + scale2[h])) + shift2[h];
                }

                // SwiGLU MLP
                let mut mid = vec![0.0_f64; INTER_DIM];
                for inter in 0..INTER_DIM {
                    let gw = &w.fc1[inter * h_dim..(inter + 1) * h_dim];
                    let uw = &w.fc1[(INTER_DIM + inter) * h_dim..(INTER_DIM + inter + 1) * h_dim];
                    let mut g_acc = 0.0_f64;
                    let mut u_acc = 0.0_f64;
                    for k in 0..h_dim {
                        g_acc += n2[k] * bf(gw[k]);
                        u_acc += n2[k] * bf(uw[k]);
                    }
                    let silu = g_acc / (1.0 + (-g_acc).exp());
                    mid[inter] = silu * u_acc;
                }

                // DownProj + GatedAdd 2
                for h in 0..h_dim {
                    let wrow = &w.fc2[h * INTER_DIM..(h + 1) * INTER_DIM];
                    let mut acc = 0.0_f64;
                    for k in 0..INTER_DIM {
                        acc += mid[k] * bf(wrow[k]);
                    }
                    out_row[h] = h1[h] + gate2[h] * acc;
                }
            });
        }
    });

    let global_max_logit = max_logits.into_iter().fold(0.0_f64, f64::max);
    (ref_out, global_max_logit)
}

pub fn compare(got_bf16: &[bf16], want_f64: &[f64], max_logit: f64) -> ParityMetrics {
    assert_eq!(got_bf16.len(), want_f64.len());
    let mut nans = 0usize;
    let mut infs = 0usize;
    let mut err2 = 0.0_f64;
    let mut ref2 = 0.0_f64;
    let mut got2 = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut max_abs = 0.0_f64;
    for (&g, &w) in got_bf16.iter().zip(want_f64.iter()) {
        let gf = g.to_f32();
        if gf.is_nan() {
            nans += 1;
            continue;
        }
        if gf.is_infinite() {
            infs += 1;
            continue;
        }
        let gd = f64::from(gf);
        let d = (gd - w).abs();
        err2 += d * d;
        ref2 += w * w;
        got2 += gd * gd;
        dot += gd * w;
        max_abs = max_abs.max(d);
    }
    ParityMetrics {
        checked_elems: got_bf16.len(),
        nans,
        infs,
        rel_l2: (err2 / ref2.max(1e-30)).sqrt(),
        cosine: dot / (got2.sqrt() * ref2.sqrt()).max(1e-30),
        max_abs,
        max_logit,
    }
}
