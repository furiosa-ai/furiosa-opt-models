//! Scalar-FP8 TP4 `VocabShard` + `hc_head` tail weight loader.

use furiosa_opt_models::models::decoder::attention::deepseek_v4::exact_43l::{
    Exact43TailWeights,
    types::{ACT_FP8_SCALE, REAL_VOCAB},
};
use furiosa_opt_std::prelude::*;

use crate::pack::{
    HEAD_SHARD, HIDDEN, MmapCkpt, NUM_CHIPS, PAD_VOCAB, bytes_to_f32, f32_to_bytes, i32_to_bytes,
    par, raw, upload_bytes_rep, upload_bytes_sharded,
};

fn f32_to_fp8(x: f32) -> u8 {
    let clamped = x.clamp(-448.0_f32, 448.0_f32);
    let bits = clamped.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7fff_ffff;
    if abs_bits == 0 {
        return sign;
    }
    let exp = ((abs_bits >> 23) & 0xff) as i32 - 127;
    let mant = abs_bits & 0x7f_ffff;
    let e8 = exp + 7;
    if e8 >= 15 {
        let m = ((mant + (1 << 19)) >> 20).min(6);
        return sign | (15 << 3) | (m as u8);
    }
    if e8 > 0 {
        let round = (mant >> 19) & 1;
        let sticky = (mant & ((1 << 19) - 1)) != 0;
        let lsb = (mant >> 20) & 1;
        let inc = if round != 0 && (sticky || lsb != 0) {
            1
        } else {
            0
        };
        let m = (mant >> 20) + inc;
        if m >= 8 {
            let ne = e8 + 1;
            return if ne >= 15 {
                sign | 0x7e
            } else {
                sign | ((ne as u8) << 3)
            };
        }
        return sign | ((e8 as u8) << 3) | (m as u8);
    }
    let shift = 1 - e8;
    if shift > 4 {
        return sign;
    }
    let full = (1u32 << 23) | mant;
    let total_shift = 20 + shift;
    let half = 1u32 << (total_shift - 1);
    let rem = full & ((1u32 << total_shift) - 1);
    let q = full >> total_shift;
    let inc = if rem > half || (rem == half && (q & 1) != 0) {
        1
    } else {
        0
    };
    let res = q + inc;
    if res >= 8 {
        return sign | (1 << 3);
    }
    sign | (res as u8)
}

pub async fn load_tail(device: &mut Device, cp: &MmapCkpt) -> Exact43TailWeights {
    let fn_raw = bytes_to_f32(raw(cp, "hc_head_fn"));
    let mut hc_fn = vec![0.0_f32; 256 * 4 * 64];
    for h in 0..4 {
        for blk in 0..256 {
            let dst = (blk * 4 + h) * 64;
            let src = h * 16384 + blk * 64;
            hc_fn[dst..dst + 64].copy_from_slice(&fn_raw[src..src + 64]);
        }
    }
    let sc = bytes_to_f32(raw(cp, "hc_head_scale"))[0];
    let hc_scale = [sc; 4];
    let hc_base = raw(cp, "hc_head_base");
    let norm = raw(cp, "norm.weight");

    let head_raw = raw(cp, "head.weight");
    let mut amax_all = 0.0_f32;
    for chunk in head_raw.chunks_exact(2) {
        let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
        amax_all = amax_all.max(f32::from_bits((bits as u32) << 16).abs());
    }
    let w_sc_scalar = (amax_all / 448.0_f32).max(1e-6_f32);
    let inv_w_scalar = 1.0_f32 / w_sc_scalar;
    let dequant_sc = w_sc_scalar / ACT_FP8_SCALE;
    let sc_vec = [dequant_sc; 8];
    let mut head_sh: [Vec<u8>; NUM_CHIPS] = std::array::from_fn(|_| Vec::new());
    let mut mask_sh: [Vec<u8>; NUM_CHIPS] = std::array::from_fn(|_| Vec::new());
    let mut rev_sh: [Vec<u8>; NUM_CHIPS] = std::array::from_fn(|_| Vec::new());
    let packed = par(NUM_CHIPS, |c| {
        let v_base = c * HEAD_SHARD;
        let mut w = vec![0u8; HEAD_SHARD * HIDDEN];
        let mut m = vec![0.0_f32; 2048 * 8];
        let mut r = vec![0i32; 2048 * 8];
        for tile in 0..16 {
            for og in 0..4 {
                for oi in 0..512 {
                    let local_v = tile * 2048 + og * 512 + oi;
                    let global_v = v_base + local_v;
                    let is_real = global_v < REAL_VOCAB;
                    if tile == 15 {
                        let mv = if is_real { 0.0_f32 } else { f32::MIN / 32.0 };
                        let idx = (og * 512 + oi) * 8;
                        for lane in 0..8 {
                            m[idx + lane] = mv;
                        }
                    }
                    if tile == 0 {
                        let rv = (PAD_VOCAB as i32 - 1) - global_v as i32;
                        let idx = (og * 512 + oi) * 8;
                        for lane in 0..8 {
                            r[idx + lane] = rv;
                        }
                    }
                    if is_real {
                        let src_row = global_v * HIDDEN * 2;
                        for kg in 0..64 {
                            let dst = (((tile * 4 + og) * 64 + kg) * 512 + oi) * 64;
                            for ki in 0..64 {
                                let k = kg * 64 + ki;
                                let bits = u16::from_le_bytes([
                                    head_raw[src_row + k * 2],
                                    head_raw[src_row + k * 2 + 1],
                                ]);
                                let val = f32::from_bits((bits as u32) << 16);
                                w[dst + ki] = f32_to_fp8(val * inv_w_scalar);
                            }
                        }
                    }
                }
            }
        }
        (w, f32_to_bytes(&m), i32_to_bytes(&r))
    });
    for (c, (w, m, r)) in packed.into_iter().enumerate() {
        head_sh[c] = w;
        mask_sh[c] = m;
        rev_sh[c] = r;
    }

    Exact43TailWeights {
        hc_head_fn: upload_bytes_rep(device, &f32_to_bytes(&hc_fn)).await,
        hc_head_scale: upload_bytes_rep(device, &f32_to_bytes(&hc_scale)).await,
        hc_head_base: upload_bytes_rep(device, hc_base).await,
        norm: upload_bytes_rep(device, norm).await,
        head_w: upload_bytes_sharded(device, &head_sh).await,
        head_scale: upload_bytes_rep(device, &f32_to_bytes(&sc_vec)).await,
        head_mask: upload_bytes_sharded(device, &mask_sh).await,
        head_rev_id: upload_bytes_sharded(device, &rev_sh).await,
    }
}
