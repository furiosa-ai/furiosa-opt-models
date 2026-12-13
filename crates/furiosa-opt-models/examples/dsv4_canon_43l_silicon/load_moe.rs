//! Parallel NVFP4 `TP4 E8` MoE + shared expert + `PlanBuilderE8` constant loader.

use furiosa_opt_models::{
    models::decoder::attention::deepseek_v4::{
        Chips,
        exact_43l::{C4LocalRows, C4MaxRows, C4SlotRows, types::Exact43MoeWeights},
    },
    ops::routing::PlanBuilderE8Constants,
};
use furiosa_opt_std::prelude::*;

use crate::pack::{
    DN_EXPERT_BYTES, GU_EXPERT_BYTES, HIDDEN, INTER, MmapCkpt, NUM_CHIPS, PAD_VOCAB,
    UNSCALED_LAYER, bytes_to_f32, bytes_to_u16, eighth_rne, i32_to_bytes, pack_bf16_u16,
    pack_fp8_s, pack_fp8_w, par, raw, upload_bytes_rep,
};

fn stack_par(layers: &[usize], f: impl Fn(usize) -> Vec<u8> + Sync) -> Vec<u8> {
    let items = par(layers.len(), |i| f(layers[i]));
    let total: usize = items.iter().map(Vec::len).sum();
    let mut out = Vec::with_capacity(total);
    for it in items {
        out.extend_from_slice(&it);
    }
    out
}

fn pack_one_expert(
    cp: &MmapCkpt,
    layer: usize,
    e: usize,
    chip: usize,
    gu_dst: &mut [u8],
    dn_dst: &mut [u8],
) {
    let p = |s: &str| raw(cp, &format!("layers.{layer}.ffn.experts.{e}.{s}"));
    let (w1, w3, w2) = (p("w1.weight"), p("w3.weight"), p("w2.weight"));
    let (s1, s3, s2) = (
        p("w1.weight_scale"),
        p("w3.weight_scale"),
        p("w2.weight_scale"),
    );
    let f1 = bytes_to_f32(p("w1.weight_scale_2"))[0] * (8.0 / 8.0);
    let f3 = bytes_to_f32(p("w3.weight_scale_2"))[0] * (8.0 / 8.0);
    let f2 = bytes_to_f32(p("w2.weight_scale_2"))[0] * (8.0 / 4.0);

    let mut hdr = [0u8; 1024];
    for lane in 0..8 {
        hdr[lane * 4..lane * 4 + 4].copy_from_slice(&f1.to_le_bytes());
        hdr[32 + lane * 4..32 + lane * 4 + 4].copy_from_slice(&f3.to_le_bytes());
        hdr[64 + lane * 4..64 + lane * 4 + 4].copy_from_slice(&f2.to_le_bytes());
    }

    let f_base = 512 * chip;
    for (kh, slice) in gu_dst.chunks_exact_mut(37 * 1024).enumerate() {
        for f in 0..512 {
            let sc = ((f_base + f) * 64 + kh) * 32;
            slice[f * 32..f * 32 + 32].copy_from_slice(&w1[sc..sc + 32]);
            slice[16384 + f * 32..16384 + f * 32 + 32].copy_from_slice(&w3[sc..sc + 32]);
            let ss = ((f_base + f) * 64 + kh) * 4;
            for b in 0..4 {
                slice[32768 + f * 4 + b] = eighth_rne(s1[ss + b]);
                slice[34816 + f * 4 + b] = eighth_rne(s3[ss + b]);
            }
        }
        slice[36864..37888].copy_from_slice(&hdr);
    }

    let _ = UNSCALED_LAYER;
    for own in 0..8 {
        for fh in 0..8 {
            let sl = &mut dn_dst[(own * 8 + fh) * 18 * 1024..(own * 8 + fh + 1) * 18 * 1024];
            let cc = 256 * chip + 32 * fh;
            let cs = 32 * chip + 4 * fh;
            for o in 0..512 {
                let (o2, o1) = (o / 2, o % 2);
                let rc = (own * 512 + o) * (INTER / 2);
                let rs = (own * 512 + o) * 128;
                for half in 0..2 {
                    let dc = ((o2 * 2 + half) * 2 + o1) * 16;
                    sl[dc..dc + 16]
                        .copy_from_slice(&w2[rc + cc + 16 * half..rc + cc + 16 * half + 16]);
                    let ds = 16384 + ((o2 * 2 + half) * 2 + o1) * 2;
                    for b in 0..2 {
                        sl[ds + b] = eighth_rne(s2[rs + cs + 2 * half + b]);
                    }
                }
            }
        }
    }
}

async fn upload_experts<L: AxisName, E: AxisName>(
    device: &mut Device,
    cp: &MmapCkpt,
    layers: &[usize],
) -> (
    furiosa_opt_models::ops::linear::grouped_moe::LayeredGuE8<L, E, Chips>,
    furiosa_opt_models::ops::linear::grouped_moe::LayeredDnE8<L, E, Chips>,
) {
    let n_l = layers.len();
    let n_e = E::SIZE;
    let gu_per = n_l * n_e * GU_EXPERT_BYTES;
    let dn_per = n_l * n_e * DN_EXPERT_BYTES;

    let mut gu_buf = HbmBuffer::alloc(device, gu_per).expect("alloc gu");
    let mut dn_buf = HbmBuffer::alloc(device, dn_per).expect("alloc dn");

    // Stage one layer-batch at a time into reusable HostBuffer to keep peak host RAM <= 16 GiB.
    let layer_gu_bytes = n_e * GU_EXPERT_BYTES;
    let layer_dn_bytes = n_e * DN_EXPERT_BYTES;
    let mut gu_host = HostBuffer::zero(NUM_CHIPS * layer_gu_bytes);
    let mut dn_host = HostBuffer::zero(NUM_CHIPS * layer_dn_bytes);

    for (li, &layer) in layers.iter().enumerate() {
        let tasks = par(NUM_CHIPS * n_e, |idx| {
            let (c, e) = (idx / n_e, idx % n_e);
            let mut g = vec![0u8; GU_EXPERT_BYTES];
            let mut d = vec![0u8; DN_EXPERT_BYTES];
            pack_one_expert(cp, layer, e, c, &mut g, &mut d);
            (g, d)
        });
        for (idx, (g, d)) in tasks.into_iter().enumerate() {
            let (c, e) = (idx / n_e, idx % n_e);
            let go = c * layer_gu_bytes + e * GU_EXPERT_BYTES;
            let doff = c * layer_dn_bytes + e * DN_EXPERT_BYTES;
            gu_host[go..go + GU_EXPERT_BYTES].copy_from_slice(&g);
            dn_host[doff..doff + DN_EXPERT_BYTES].copy_from_slice(&d);
        }
        let g_dst = gu_buf
            .slice_mut(.., li * layer_gu_bytes..(li + 1) * layer_gu_bytes)
            .unwrap();
        let d_dst = dn_buf
            .slice_mut(.., li * layer_dn_bytes..(li + 1) * layer_dn_bytes)
            .unwrap();
        device
            .pdma
            .to_hbm([
                (gu_host.slice(..).unwrap(), g_dst),
                (dn_host.slice(..).unwrap(), d_dst),
            ])
            .await
            .unwrap();
    }
    (
        HbmTensor::try_from(gu_buf).unwrap(),
        HbmTensor::try_from(dn_buf).unwrap(),
    )
}

async fn upload_plan_consts<E: AxisName, G: AxisName>(
    device: &mut Device,
) -> PlanBuilderE8Constants<E, G, C4MaxRows, C4LocalRows, Chips> {
    let dump_base = (4 * C4LocalRows::SIZE * 6) as i32;
    let dump_span = ((C4SlotRows::SIZE - 4 * C4LocalRows::SIZE) * 6) as i32;
    let mut chip_row_base = Vec::with_capacity(NUM_CHIPS * 8);
    for c in 0..NUM_CHIPS {
        for _ in 0..8 {
            chip_row_base.push((c * C4LocalRows::SIZE) as i32);
        }
    }
    let pack_row_iota: Vec<i32> = (0..C4LocalRows::SIZE as i32).collect();
    let mut expert_shift = Vec::with_capacity(E::SIZE * 8);
    let mut expert_dump_base = Vec::with_capacity(E::SIZE * 8);
    let mut expert_iota = Vec::with_capacity(E::SIZE);
    let mut expert_grid = Vec::with_capacity(E::SIZE * 8);
    for e in 0..E::SIZE {
        expert_iota.push(e as i32);
        for _ in 0..8 {
            expert_shift.push((e as i32) << 16);
            expert_dump_base.push(dump_base + ((e & 7) as i32) * 48);
        }
        for b in 0..8 {
            expert_grid.push(b as i32);
        }
    }
    let row_dump_off: Vec<i32> = (0..64)
        .map(|r| ((r & 31) + (((r >> 5) & 1) << 4)) as i32)
        .collect();
    let blank_gather = vec![0i32; G::SIZE * 8 * 512];
    let mut blank_scatter = Vec::with_capacity(G::SIZE * 8 * 512);
    for g in 0..G::SIZE {
        for e8 in 0..8 {
            for ri in 0..512 {
                let (blk64, in64) = (ri / 64, ri % 64);
                let slot = dump_base + (((g * 64 + blk64 * 8 + e8) * 48 + in64) as i32 % dump_span);
                blank_scatter.push(slot * HIDDEN as i32);
            }
        }
    }
    let blank_words = vec![0i32; (G::SIZE + 1) * 8 * 64];

    let crb_sh: [Vec<u8>; NUM_CHIPS] =
        std::array::from_fn(|c| i32_to_bytes(&chip_row_base[c * 8..(c + 1) * 8]));
    PlanBuilderE8Constants {
        chip_row_base: crate::pack::upload_bytes_sharded(device, &crb_sh).await,
        pack_row_iota: upload_bytes_rep(device, &i32_to_bytes(&pack_row_iota)).await,
        expert_shift: upload_bytes_rep(device, &i32_to_bytes(&expert_shift)).await,
        expert_dump_base: upload_bytes_rep(device, &i32_to_bytes(&expert_dump_base)).await,
        row_dump_off: upload_bytes_rep(device, &i32_to_bytes(&row_dump_off)).await,
        expert_iota: upload_bytes_rep(device, &i32_to_bytes(&expert_iota)).await,
        expert_grid: upload_bytes_rep(device, &i32_to_bytes(&expert_grid)).await,
        blank_gather: upload_bytes_rep(device, &i32_to_bytes(&blank_gather)).await,
        blank_scatter: upload_bytes_rep(device, &i32_to_bytes(&blank_scatter)).await,
        blank_words: upload_bytes_rep(device, &i32_to_bytes(&blank_words)).await,
    }
}

pub async fn load_moe_43(device: &mut Device, cp: &MmapCkpt) -> Exact43MoeWeights {
    let all: Vec<usize> = (0..43).collect();
    let hash_l: Vec<usize> = (0..3).collect();
    let rout_l: Vec<usize> = (3..43).collect();

    let shared_w1 = stack_par(&all, |l| {
        pack_fp8_w(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w1.weight")),
            INTER,
            HIDDEN,
        )
    });
    let shared_w1_sc = stack_par(&all, |l| {
        pack_fp8_s(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w1.scale")),
            INTER,
            HIDDEN,
        )
    });
    let shared_w3 = stack_par(&all, |l| {
        pack_fp8_w(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w3.weight")),
            INTER,
            HIDDEN,
        )
    });
    let shared_w3_sc = stack_par(&all, |l| {
        pack_fp8_s(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w3.scale")),
            INTER,
            HIDDEN,
        )
    });
    let shared_w2 = stack_par(&all, |l| {
        pack_fp8_w(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w2.weight")),
            HIDDEN,
            INTER,
        )
    });
    let shared_w2_sc = stack_par(&all, |l| {
        pack_fp8_s(
            raw(cp, &format!("layers.{l}.ffn.shared_experts.w2.scale")),
            HIDDEN,
            INTER,
        )
    });

    let hash_table = stack_par(&hash_l, |l| {
        let r = raw(cp, &format!("layers.{l}.ffn.gate.tid2eid"));
        let mut padded = vec![0i32; PAD_VOCAB * 6 * 2];
        for (i, c) in r.chunks_exact(4).enumerate() {
            padded[i * 2] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        i32_to_bytes(&padded)
    });
    let hash_gate_w = stack_par(&hash_l, |l| {
        pack_bf16_u16(
            &bytes_to_u16(raw(cp, &format!("layers.{l}.ffn.gate.weight"))),
            256,
            HIDDEN,
        )
    });
    let hash_iota: Vec<i32> = (0..256).collect();

    let routed_gate_w = stack_par(&rout_l, |l| {
        pack_bf16_u16(
            &bytes_to_u16(raw(cp, &format!("layers.{l}.ffn.gate.weight"))),
            64,
            HIDDEN,
        )
    });
    let routed_bias = stack_par(&rout_l, |l| {
        raw(cp, &format!("layers.{l}.ffn.gate.bias")).to_vec()
    });
    let routed_ranks: Vec<i32> = (0..64).map(|i| (63 - i) as i32).collect();

    let (hash_gu, hash_dn) = upload_experts(device, cp, &hash_l).await;
    let (routed_gu, routed_dn) = upload_experts(device, cp, &rout_l).await;

    Exact43MoeWeights {
        shared_w1: upload_bytes_rep(device, &shared_w1).await,
        shared_w1_sc: upload_bytes_rep(device, &shared_w1_sc).await,
        shared_w3: upload_bytes_rep(device, &shared_w3).await,
        shared_w3_sc: upload_bytes_rep(device, &shared_w3_sc).await,
        shared_w2: upload_bytes_rep(device, &shared_w2).await,
        shared_w2_sc: upload_bytes_rep(device, &shared_w2_sc).await,
        hash_table: upload_bytes_rep(device, &hash_table).await,
        hash_gate_w: upload_bytes_rep(device, &hash_gate_w).await,
        hash_iota: upload_bytes_rep(device, &i32_to_bytes(&hash_iota)).await,
        hash_gu,
        hash_dn,
        routed_gate_w: upload_bytes_rep(device, &routed_gate_w).await,
        routed_bias: upload_bytes_rep(device, &routed_bias).await,
        routed_ranks: upload_bytes_rep(device, &i32_to_bytes(&routed_ranks)).await,
        routed_gu,
        routed_dn,
        plan_c256: upload_plan_consts(device).await,
        plan_c64: upload_plan_consts(device).await,
    }
}
