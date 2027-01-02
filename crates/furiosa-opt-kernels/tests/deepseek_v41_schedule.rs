//! Step 4 silicon verification and 8-chip SOL benchmark for DeepSeek-V4.1 `schedule.rs`.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::time::Instant;

use furiosa_opt_kernels::functional::collective::{Shard, all_reduce};
use furiosa_opt_kernels::functional::elementwise::mul;
use furiosa_opt_kernels::functional::linear::linear;
use furiosa_opt_kernels::functional::normalization::rms_norm;
use furiosa_opt_kernels::models::decoder::deepseek_v41::{
    Codes46080, Csa2Attention, EPSILON, Expert, Four4, GateUp, GroupInput, Groups8, Half2, Head,
    Heads, Hidden, Intermediate, LayerAttn, Local2, Mxfp4Weight, Mxfp8Weight, OutputRank,
    OutputWidth, PackedE2RoutedPair, PackedE4RoutedQuad, PackedMxfp4, PackedMxfp8, PackedOutput,
    PackedQkv, PackedRoutedExpert, PackedSharedExpert, Pair2, QueryRank, QueryWidth, RoutedExpert,
    SWIGLU_LOWER, SWIGLU_UPPER, ScaleRows, Scales1440, SharedExpert, Six6, Slices256, Three,
    forward_packed_shared, prefill_routed_64, project_output_fused, project_output_fused_packed,
    project_output_group, project_output_merge, project_qkv, project_qkv_packed, sweep_e2_routed,
    sweep_e4_routed, sweep_packed_routed, sweep_routed_experts,
};
use furiosa_opt_kernels::modules::activation::SwiGlu;
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::normalization::RmsNorm;
use furiosa_opt_kernels::tensor::layout::Eight;
use furiosa_opt_kernels::tensor::memory::Dram;
use furiosa_opt_kernels::tensor::prelude::Cells;
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_kernels::tensor::{Parameter, scalar::F32, view};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_kernels::{Module, Scheduled};
use furiosa_opt_std::prelude::f8e5m2;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{Device, launch};

type Chips = Symbol<Shard<8>>;
type Norm8<W> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, HbmTensor<bf16, Chips, m![W]>>,
    EPSILON,
>;

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / (1u32 << 24) as f32;
    (bits - 0.5) * 0.05
}

fn make_bf16(n: usize, seed: u64) -> Vec<bf16> {
    let mut s = seed;
    (0..n).map(|_| bf16::from_f32(lcg(&mut s))).collect()
}

fn make_mxfp4_codes(n: usize, seed: u64) -> Vec<f4e2m1> {
    let mut s = seed;
    (0..n)
        .map(|_| f4e2m1::from_f32(lcg(&mut s) * 80.0))
        .collect()
}

fn make_mxfp8_codes(n: usize, seed: u64) -> Vec<f8e4m3> {
    let mut s = seed;
    (0..n)
        .map(|_| f8e4m3::from_f32(lcg(&mut s) * 40.0))
        .collect()
}

fn make_ue8m0_bf16_scales(n: usize, seed: u64) -> Vec<bf16> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            let _ = lcg(&mut s);
            let exp: u16 = 123 + ((s >> 56) as u16 % 5);
            bf16::from_bits(exp << 7)
        })
        .collect()
}

async fn upload_repl_bf16<E: M>(device: &mut Device, vals: &[bf16]) -> HbmTensor<bf16, Chips, E> {
    let mut rep = Vec::with_capacity(8 * vals.len());
    for _ in 0..8 {
        rep.extend_from_slice(vals);
    }
    HostTensor::<bf16, m![{ Chips }, { E }]>::from_vec(rep)
        .to_hbm::<Chips, E>(&mut device.pdma)
        .await
        .unwrap()
}

fn pack_tile_2d<T: Copy>(
    src: &[T],
    out_total: usize,
    in_total: usize,
    cl: usize,
    out_sl: usize,
    k_sl: usize,
    out_elem: usize,
    in_elem: usize,
    out_padded: usize,
    pad: T,
) -> Vec<T> {
    assert_eq!(out_total, cl * out_sl * out_elem);
    assert_eq!(in_total, k_sl * in_elem);
    let mut dst = Vec::with_capacity(cl * out_sl * k_sl * out_padded * in_elem);
    for c in 0..cl {
        for os in 0..out_sl {
            for ks in 0..k_sl {
                let row0 = (c * out_sl + os) * out_elem;
                let col0 = ks * in_elem;
                for r in 0..out_padded {
                    if r < out_elem {
                        let base = (row0 + r) * in_total + col0;
                        dst.extend_from_slice(&src[base..base + in_elem]);
                    } else {
                        for _ in 0..in_elem {
                            dst.push(pad);
                        }
                    }
                }
            }
        }
    }
    dst
}

async fn upload_packed_mxfp4<Cl: M, S: Cells, Out: Cells, In: Cells>(
    device: &mut Device,
    out_total: usize,
    in_total: usize,
    cl: usize,
    out_sl: usize,
    k_sl: usize,
    seed: u64,
) -> PackedMxfp4<Chips, Cl, S, Out, In> {
    let out_elem = out_total / (cl * out_sl);
    let in_elem = in_total / k_sl;
    let raw_c = make_mxfp4_codes(out_total * in_total, seed);
    let raw_s = make_ue8m0_bf16_scales(out_total * (in_total / 32), seed ^ 0x55AA);
    let pc = pack_tile_2d(
        &raw_c,
        out_total,
        in_total,
        cl,
        out_sl,
        k_sl,
        out_elem,
        in_elem,
        out_elem,
        f4e2m1::from_f32(0.0),
    );
    let ps = pack_tile_2d(
        &raw_s,
        out_total,
        in_total / 32,
        cl,
        out_sl,
        k_sl,
        out_elem,
        in_elem / 32,
        out_elem,
        bf16::from_f32(0.0),
    );
    let mut rep_c = Vec::with_capacity(8 * pc.len());
    let mut rep_s = Vec::with_capacity(8 * ps.len());
    for _ in 0..8 {
        rep_c.extend_from_slice(&pc);
        rep_s.extend_from_slice(&ps);
    }
    PackedMxfp4 {
        codes: HostTensor::<f4e2m1, m![{ Chips }, { Cl }, { S }, { Out }, { In }]>::from_vec(rep_c)
            .to_hbm::<Chips, m![{ Cl }, { S }, { Out }, { In }]>(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![{ Chips }, { Cl }, { S }, { Out }, { In } / 32]>::from_vec(
            rep_s,
        )
        .to_hbm::<Chips, m![{ Cl }, { S }, { Out }, { In } / 32]>(&mut device.pdma)
        .await
        .unwrap(),
    }
}

fn pack_e4_quad_vecs(seeds: [u64; 4]) -> (Vec<f4e2m1>, Vec<f4e2m1>, Vec<f8e5m2>) {
    let mut w13_codes = Vec::with_capacity(2 * 256 * 4 * 46_080);
    let mut w2_codes = Vec::with_capacity(2 * 256 * 2 * 46_080);
    let mut scales = Vec::with_capacity(2 * 256 * 6 * 1440);
    let to_f8 =
        |v: &[bf16]| -> Vec<f8e5m2> { v.iter().map(|&x| f8e5m2::from_f32(x.to_f32())).collect() };
    for base in seeds {
        let w1_c = make_mxfp4_codes(Intermediate::SIZE * Hidden::SIZE, base);
        let w1_s = to_f8(&make_ue8m0_bf16_scales(
            Intermediate::SIZE * (Hidden::SIZE / 32),
            base ^ 0x55AA,
        ));
        let w3_c = make_mxfp4_codes(Intermediate::SIZE * Hidden::SIZE, base + 2);
        let w3_s = to_f8(&make_ue8m0_bf16_scales(
            Intermediate::SIZE * (Hidden::SIZE / 32),
            (base + 2) ^ 0x55AA,
        ));
        let w2_c = make_mxfp4_codes(Hidden::SIZE * Intermediate::SIZE, base + 1);
        let w2_s = to_f8(&make_ue8m0_bf16_scales(
            Hidden::SIZE * (Intermediate::SIZE / 32),
            (base + 1) ^ 0x55AA,
        ));
        let p_w1_c = pack_tile_2d(
            &w1_c,
            Intermediate::SIZE,
            Hidden::SIZE,
            1,
            8,
            32,
            288,
            160,
            288,
            f4e2m1::from_f32(0.0),
        );
        let p_w1_s = pack_tile_2d(
            &w1_s,
            Intermediate::SIZE,
            Hidden::SIZE / 32,
            1,
            8,
            32,
            288,
            5,
            288,
            f8e5m2::from_f32(0.0),
        );
        let p_w3_c = pack_tile_2d(
            &w3_c,
            Intermediate::SIZE,
            Hidden::SIZE,
            1,
            8,
            32,
            288,
            160,
            288,
            f4e2m1::from_f32(0.0),
        );
        let p_w3_s = pack_tile_2d(
            &w3_s,
            Intermediate::SIZE,
            Hidden::SIZE / 32,
            1,
            8,
            32,
            288,
            5,
            288,
            f8e5m2::from_f32(0.0),
        );
        let p_w2_c = pack_tile_2d(
            &w2_c,
            Hidden::SIZE,
            Intermediate::SIZE,
            1,
            32,
            8,
            160,
            288,
            160,
            f4e2m1::from_f32(0.0),
        );
        let p_w2_s = pack_tile_2d(
            &w2_s,
            Hidden::SIZE,
            Intermediate::SIZE / 32,
            1,
            32,
            8,
            160,
            9,
            160,
            f8e5m2::from_f32(0.0),
        );
        for s_loc in 0..128usize {
            let (i_up, h_up) = (s_loc / 16, s_loc % 16);
            let s_up0 = i_up * 32 + 2 * h_up;
            let s_up1 = s_up0 + 1;
            let (h_dn, i_dn) = (s_loc / 8, s_loc % 8);
            let s_dn0 = (2 * h_dn) * 8 + i_dn;
            let s_dn1 = (2 * h_dn + 1) * 8 + i_dn;
            w13_codes.extend_from_slice(&p_w1_c[s_up0 * 46_080..(s_up0 + 1) * 46_080]);
            w13_codes.extend_from_slice(&p_w1_c[s_up1 * 46_080..(s_up1 + 1) * 46_080]);
            w13_codes.extend_from_slice(&p_w3_c[s_up0 * 46_080..(s_up0 + 1) * 46_080]);
            w13_codes.extend_from_slice(&p_w3_c[s_up1 * 46_080..(s_up1 + 1) * 46_080]);
            w2_codes.extend_from_slice(&p_w2_c[s_dn0 * 46_080..(s_dn0 + 1) * 46_080]);
            w2_codes.extend_from_slice(&p_w2_c[s_dn1 * 46_080..(s_dn1 + 1) * 46_080]);
            scales.extend_from_slice(&p_w1_s[s_up0 * 1440..(s_up0 + 1) * 1440]);
            scales.extend_from_slice(&p_w1_s[s_up1 * 1440..(s_up1 + 1) * 1440]);
            scales.extend_from_slice(&p_w3_s[s_up0 * 1440..(s_up0 + 1) * 1440]);
            scales.extend_from_slice(&p_w3_s[s_up1 * 1440..(s_up1 + 1) * 1440]);
            scales.extend_from_slice(&p_w2_s[s_dn0 * 1440..(s_dn0 + 1) * 1440]);
            scales.extend_from_slice(&p_w2_s[s_dn1 * 1440..(s_dn1 + 1) * 1440]);
        }
    }
    (w13_codes, w2_codes, scales)
}

async fn upload_e4_quad_from_vecs(
    device: &mut Device,
    w13_one: &[f4e2m1],
    w2_one: &[f4e2m1],
    scales_one: &[f8e5m2],
) -> PackedE4RoutedQuad<Chips> {
    let mut rep_13 = Vec::with_capacity(8 * w13_one.len());
    let mut rep_2 = Vec::with_capacity(8 * w2_one.len());
    let mut rep_s = Vec::with_capacity(8 * scales_one.len());
    for _ in 0..8 {
        rep_13.extend_from_slice(w13_one);
        rep_2.extend_from_slice(w2_one);
        rep_s.extend_from_slice(scales_one);
    }
    PackedE4RoutedQuad {
        w13_codes:
            HostTensor::<f4e2m1, m![{ Chips }, Pair2, Slices256, Four4, Codes46080]>::from_vec(
                rep_13,
            )
            .to_hbm::<Chips, m![Pair2, Slices256, Four4, Codes46080]>(&mut device.pdma)
            .await
            .unwrap(),
        w2_codes:
            HostTensor::<f4e2m1, m![{ Chips }, Pair2, Slices256, Half2, Codes46080]>::from_vec(
                rep_2,
            )
            .to_hbm::<Chips, m![Pair2, Slices256, Half2, Codes46080]>(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<f8e5m2, m![{ Chips }, Pair2, Slices256, Six6, Scales1440]>::from_vec(
            rep_s,
        )
        .to_hbm::<Chips, m![Pair2, Slices256, Six6, Scales1440]>(&mut device.pdma)
        .await
        .unwrap(),
    }
}

fn pack_e2_pair_vecs(seed0: u64, seed1: u64) -> (Vec<f4e2m1>, Vec<f4e2m1>, Vec<f8e5m2>) {
    let mut w13_codes = Vec::with_capacity(2 * 256 * 2 * 46_080);
    let mut w2_codes = Vec::with_capacity(2 * 256 * 46_080);
    let mut scales = Vec::with_capacity(2 * 256 * 3 * 1440);
    let to_f8 =
        |v: &[bf16]| -> Vec<f8e5m2> { v.iter().map(|&x| f8e5m2::from_f32(x.to_f32())).collect() };
    for base in [seed0, seed1] {
        let w1_c = make_mxfp4_codes(Intermediate::SIZE * Hidden::SIZE, base);
        let w1_s = to_f8(&make_ue8m0_bf16_scales(
            Intermediate::SIZE * (Hidden::SIZE / 32),
            base ^ 0x55AA,
        ));
        let w3_c = make_mxfp4_codes(Intermediate::SIZE * Hidden::SIZE, base + 2);
        let w3_s = to_f8(&make_ue8m0_bf16_scales(
            Intermediate::SIZE * (Hidden::SIZE / 32),
            (base + 2) ^ 0x55AA,
        ));
        let w2_c = make_mxfp4_codes(Hidden::SIZE * Intermediate::SIZE, base + 1);
        let w2_s = to_f8(&make_ue8m0_bf16_scales(
            Hidden::SIZE * (Intermediate::SIZE / 32),
            (base + 1) ^ 0x55AA,
        ));
        let p_w1_c = pack_tile_2d(
            &w1_c,
            Intermediate::SIZE,
            Hidden::SIZE,
            1,
            8,
            32,
            288,
            160,
            288,
            f4e2m1::from_f32(0.0),
        );
        let p_w1_s = pack_tile_2d(
            &w1_s,
            Intermediate::SIZE,
            Hidden::SIZE / 32,
            1,
            8,
            32,
            288,
            5,
            288,
            f8e5m2::from_f32(0.0),
        );
        let p_w3_c = pack_tile_2d(
            &w3_c,
            Intermediate::SIZE,
            Hidden::SIZE,
            1,
            8,
            32,
            288,
            160,
            288,
            f4e2m1::from_f32(0.0),
        );
        let p_w3_s = pack_tile_2d(
            &w3_s,
            Intermediate::SIZE,
            Hidden::SIZE / 32,
            1,
            8,
            32,
            288,
            5,
            288,
            f8e5m2::from_f32(0.0),
        );
        let p_w2_c = pack_tile_2d(
            &w2_c,
            Hidden::SIZE,
            Intermediate::SIZE,
            1,
            32,
            8,
            160,
            288,
            160,
            f4e2m1::from_f32(0.0),
        );
        let p_w2_s = pack_tile_2d(
            &w2_s,
            Hidden::SIZE,
            Intermediate::SIZE / 32,
            1,
            32,
            8,
            160,
            9,
            160,
            f8e5m2::from_f32(0.0),
        );
        for s in 0..256usize {
            let cs = s * 46_080;
            let ss = s * 1440;
            w13_codes.extend_from_slice(&p_w1_c[cs..cs + 46_080]);
            w13_codes.extend_from_slice(&p_w3_c[cs..cs + 46_080]);
            w2_codes.extend_from_slice(&p_w2_c[cs..cs + 46_080]);
            scales.extend_from_slice(&p_w1_s[ss..ss + 1440]);
            scales.extend_from_slice(&p_w3_s[ss..ss + 1440]);
            scales.extend_from_slice(&p_w2_s[ss..ss + 1440]);
        }
    }
    (w13_codes, w2_codes, scales)
}

async fn upload_e2_pair_from_vecs(
    device: &mut Device,
    w13_one: &[f4e2m1],
    w2_one: &[f4e2m1],
    scales_one: &[f8e5m2],
) -> PackedE2RoutedPair<Chips> {
    let mut rep_13 = Vec::with_capacity(8 * w13_one.len());
    let mut rep_2 = Vec::with_capacity(8 * w2_one.len());
    let mut rep_s = Vec::with_capacity(8 * scales_one.len());
    for _ in 0..8 {
        rep_13.extend_from_slice(w13_one);
        rep_2.extend_from_slice(w2_one);
        rep_s.extend_from_slice(scales_one);
    }
    PackedE2RoutedPair {
        w13_codes:
            HostTensor::<f4e2m1, m![{ Chips }, Pair2, Slices256, GateUp, Codes46080]>::from_vec(
                rep_13,
            )
            .to_hbm::<Chips, m![Pair2, Slices256, GateUp, Codes46080]>(&mut device.pdma)
            .await
            .unwrap(),
        w2_codes: HostTensor::<f4e2m1, m![{ Chips }, Pair2, Slices256, Codes46080]>::from_vec(
            rep_2,
        )
        .to_hbm::<Chips, m![Pair2, Slices256, Codes46080]>(&mut device.pdma)
        .await
        .unwrap(),
        scales: HostTensor::<f8e5m2, m![{ Chips }, Pair2, Slices256, Three, Scales1440]>::from_vec(
            rep_s,
        )
        .to_hbm::<Chips, m![Pair2, Slices256, Three, Scales1440]>(&mut device.pdma)
        .await
        .unwrap(),
    }
}

fn pack_k_contig_bf16(src: &[bf16], rows: usize, cols: usize, chunk: usize) -> Vec<bf16> {
    let k_sl = cols / chunk;
    let mut dst = Vec::with_capacity(rows * cols);
    for ks in 0..k_sl {
        for r in 0..rows {
            let base = r * cols + ks * chunk;
            dst.extend_from_slice(&src[base..base + chunk]);
        }
    }
    dst
}

async fn upload_packed_mxfp8<Cl: M, S: Cells, Out: Cells + 'static, In: Cells + 'static>(
    device: &mut Device,
    out_total: usize,
    in_total: usize,
    cl: usize,
    out_sl: usize,
    k_sl: usize,
    seed: u64,
) -> PackedMxfp8<Chips, Cl, S, Out, In> {
    let out_elem = out_total / (cl * out_sl);
    let in_elem = in_total / k_sl;
    let sr = ScaleRows::<Out, In>::SIZE;
    let raw_c = make_mxfp8_codes(out_total * in_total, seed);
    let raw_s = make_ue8m0_bf16_scales((out_total / 32) * (in_total / 32), seed ^ 0xAA55);
    let pc = pack_tile_2d(
        &raw_c,
        out_total,
        in_total,
        cl,
        out_sl,
        k_sl,
        out_elem,
        in_elem,
        out_elem,
        f8e4m3::from_f32(0.0),
    );
    let ps = pack_tile_2d(
        &raw_s,
        out_total / 32,
        in_total / 32,
        cl,
        out_sl,
        k_sl,
        out_elem / 32,
        in_elem / 32,
        sr,
        bf16::from_f32(0.0),
    );
    let mut rep_c = Vec::with_capacity(8 * pc.len());
    let mut rep_s = Vec::with_capacity(8 * ps.len());
    for _ in 0..8 {
        rep_c.extend_from_slice(&pc);
        rep_s.extend_from_slice(&ps);
    }
    PackedMxfp8 {
        codes: HostTensor::<f8e4m3, m![{ Chips }, { Cl }, { S }, { Out }, { In }]>::from_vec(rep_c)
            .to_hbm::<Chips, m![{ Cl }, { S }, { Out }, { In }]>(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<
            bf16,
            m![{ Chips }, { Cl }, { S }, { Symbol<ScaleRows<Out, In>> }, { In } / 32],
        >::from_vec(rep_s)
        .to_hbm::<Chips, m![{ Cl }, { S }, { Symbol<ScaleRows<Out, In>> }, { In } / 32]>(
            &mut device.pdma,
        )
        .await
        .unwrap(),
    }
}

async fn upload_mxfp4<In: AxisName, Out: AxisName>(
    device: &mut Device,
    seed: u64,
) -> Mxfp4Weight<In, Out, Dram, Chips> {
    let codes_one = make_mxfp4_codes(Out::SIZE * In::SIZE, seed);
    let scales_one = make_ue8m0_bf16_scales(Out::SIZE * (In::SIZE / 32), seed ^ 0x55AA);
    let mut codes = Vec::with_capacity(8 * codes_one.len());
    let mut scales = Vec::with_capacity(8 * scales_one.len());
    for _ in 0..8 {
        codes.extend_from_slice(&codes_one);
        scales.extend_from_slice(&scales_one);
    }
    Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: HostTensor::<f4e2m1, m![{ Chips }, Out, In]>::from_vec(codes)
            .to_hbm::<Chips, m![Out, In]>(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![{ Chips }, Out, In / 32]>::from_vec(scales)
            .to_hbm::<Chips, m![Out, In / 32]>(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    }
}

async fn upload_mxfp8<In: AxisName, Out: AxisName>(
    device: &mut Device,
    seed: u64,
) -> Mxfp8Weight<In, Out, Dram, Chips> {
    let codes_one = make_mxfp8_codes(Out::SIZE * In::SIZE, seed);
    let scales_one = make_ue8m0_bf16_scales((Out::SIZE / 32) * (In::SIZE / 32), seed ^ 0xAA55);
    let mut codes = Vec::with_capacity(8 * codes_one.len());
    let mut scales = Vec::with_capacity(8 * scales_one.len());
    for _ in 0..8 {
        codes.extend_from_slice(&codes_one);
        scales.extend_from_slice(&scales_one);
    }
    Scaled::<_, _, { Quantization::MXFP8 }> {
        codes: HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(codes)
            .to_hbm::<Chips, m![Out, In]>(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![{ Chips }, Out / 32, In / 32]>::from_vec(scales)
            .to_hbm::<Chips, m![Out / 32, In / 32]>(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    }
}

#[device(chip = 8)]
fn k_seq_routed_1(
    device: &mut Device,
    expert: &RoutedExpert<Dram, Chips>,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
    w: &HbmTensor<bf16, Chips, m![Intermediate]>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    let g = linear(&mut *device, (x, &expert.w1.weight, &()));
    let u = linear(&mut *device, (x, &expert.w3.weight, &()));
    let m = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    let wm = mul(&mut *device, (&m, w));
    linear(device, (&wm, &expert.w2.weight, &()))
}

#[device(chip = 8)]
fn k_sched_routed(
    device: &mut Device,
    expert: &Scheduled<RoutedExpert<Dram, Chips>>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    w: &HbmTensor<bf16, Chips, m![Eight, Intermediate]>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    expert.forward(device, (x, w))
}

#[device(chip = 8)]
fn k_sched_routed_sweep4(
    device: &mut Device,
    experts: &[RoutedExpert<Dram, Chips>; 4],
    xs: &[HbmTensor<bf16, Chips, m![Eight, Hidden]>; 4],
    ws: &[HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 4],
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    sweep_routed_experts(device, experts, xs, ws)
}

#[device(chip = 8)]
fn k_sched_routed_sweep48(
    device: &mut Device,
    experts: &[RoutedExpert<Dram, Chips>; 48],
    xs: &[HbmTensor<bf16, Chips, m![Eight, Hidden]>; 48],
    ws: &[HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 48],
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    sweep_routed_experts(device, experts, xs, ws)
}

#[device(chip = 8)]
fn k_sched_packed_sweep4(
    device: &mut Device,
    experts: &[PackedRoutedExpert<Chips>; 4],
    xs: &[HbmTensor<bf16, Chips, m![Eight, Hidden]>; 4],
    ws: &[HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 4],
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    sweep_packed_routed(device, experts, xs, ws)
}

#[device(chip = 8)]
fn k_sched_packed_sweep48(
    device: &mut Device,
    experts: &[PackedRoutedExpert<Chips>; 48],
    xs: &[HbmTensor<bf16, Chips, m![Eight, Hidden]>; 48],
    ws: &[HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 48],
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    sweep_packed_routed(device, experts, xs, ws)
}

#[device(chip = 8)]
fn k_sched_packed_shared(
    device: &mut Device,
    expert: &PackedSharedExpert<Chips>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    forward_packed_shared(device, expert, x)
}

#[device(chip = 8)]
fn k_sched_packed_qkv(
    device: &mut Device,
    qkv: &PackedQkv<Chips>,
    q_norm: &HbmTensor<bf16, Chips, m![QueryRank]>,
    kv_norm: &HbmTensor<bf16, Chips, m![Head]>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
) -> (
    HbmTensor<bf16, Chips, m![Eight, QueryRank]>,
    HbmTensor<bf16, Chips, m![Eight, QueryWidth]>,
    HbmTensor<bf16, Chips, m![Eight, Head]>,
) {
    project_qkv_packed(device, qkv, q_norm, kv_norm, x)
}

#[device(chip = 8)]
fn k_sched_packed_wo_fused(
    device: &mut Device,
    inputs: &HbmTensor<bf16, Chips, m![Groups8, GroupInput / 256, Eight, GroupInput % 256]>,
    out_w: &PackedOutput<Chips>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    project_output_fused_packed(device, inputs, out_w)
}

#[device(chip = 8)]
fn k_sched_e2_sweep4(
    device: &mut Device,
    pairs: &[PackedE2RoutedPair<Chips>; 2],
    xs: &[HbmTensor<bf16, Chips, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; 2],
    ws: &[HbmTensor<bf16, Chips, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>; 2],
) -> HbmTensor<bf16, Chips, m![Pair2, Eight, Hidden]> {
    sweep_e2_routed(device, pairs, xs, ws)
}

#[device(chip = 8)]
fn k_sched_e2_sweep48(
    device: &mut Device,
    pairs: &[PackedE2RoutedPair<Chips>; 24],
    xs: &[HbmTensor<bf16, Chips, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; 24],
    ws: &[HbmTensor<bf16, Chips, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>; 24],
) -> HbmTensor<bf16, Chips, m![Pair2, Eight, Hidden]> {
    sweep_e2_routed(device, pairs, xs, ws)
}

#[device(chip = 8)]
fn k_v41_layer_b512(
    device: &mut Device,
    qkv: &PackedQkv<Chips>,
    q_norm: &HbmTensor<bf16, Chips, m![QueryRank]>,
    kv_norm: &HbmTensor<bf16, Chips, m![Head]>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    wo_in: &HbmTensor<bf16, Chips, m![Groups8, GroupInput / 256, Eight, GroupInput % 256]>,
    out_w: &PackedOutput<Chips>,
    shared: &PackedSharedExpert<Chips>,
    pairs: &[PackedE2RoutedPair<Chips>; 24],
    r_xs: &[HbmTensor<bf16, Chips, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; 24],
    r_ws: &[HbmTensor<bf16, Chips, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>; 24],
) -> (
    HbmTensor<bf16, Chips, m![Eight, QueryWidth]>,
    HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    HbmTensor<bf16, Chips, m![Pair2, Eight, Hidden]>,
) {
    let (_, q, _) = project_qkv_packed(device, qkv, q_norm, kv_norm, x);
    let wo = project_output_fused_packed(device, wo_in, out_w);
    let sh = forward_packed_shared(device, shared, x);
    let moe = sweep_e2_routed(device, pairs, r_xs, r_ws);
    (q, wo, sh, moe)
}

#[device(chip = 8)]
fn k_sched_e4_sweep8(
    device: &mut Device,
    quads: &[PackedE4RoutedQuad<Chips>; 2],
    inputs: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>;
         2],
    weights: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>;
         2],
) -> (
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
) {
    sweep_e4_routed(device, quads, inputs, weights)
}

#[device(chip = 8)]
fn k_sched_e4_sweep48(
    device: &mut Device,
    quads: &[PackedE4RoutedQuad<Chips>; 12],
    inputs: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>;
         12],
    weights: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>;
         12],
) -> (
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
) {
    sweep_e4_routed(device, quads, inputs, weights)
}

#[device(chip = 8)]
#[allow(clippy::too_many_arguments)]
fn k_v41_layer_e4_b512(
    device: &mut Device,
    qkv: &PackedQkv<Chips>,
    q_norm: &HbmTensor<bf16, Chips, m![QueryRank]>,
    kv_norm: &HbmTensor<bf16, Chips, m![Head]>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    wo_in: &HbmTensor<bf16, Chips, m![Groups8, GroupInput / 256, Eight, GroupInput % 256]>,
    out_w: &PackedOutput<Chips>,
    shared: &PackedSharedExpert<Chips>,
    quads: &[PackedE4RoutedQuad<Chips>; 12],
    r_xs: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>;
         12],
    r_ws: &[HbmTensor<bf16, Chips, m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>;
         12],
) -> (
    HbmTensor<bf16, Chips, m![Eight, QueryWidth]>,
    HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    HbmTensor<bf16, Chips, m![Eight, Hidden]>,
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
    HbmTensor<bf16, Chips, m![Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>,
) {
    let (_, q, _) = project_qkv_packed(device, qkv, q_norm, kv_norm, x);
    let wo = project_output_fused_packed(device, wo_in, out_w);
    let sh = forward_packed_shared(device, shared, x);
    let (m0, m1) = sweep_e4_routed(device, quads, r_xs, r_ws);
    (q, wo, sh, m0, m1)
}

// Groups8 imported from deepseek_v41 above

#[device(chip = 8)]
fn k_sched_prefill_routed_64(
    device: &mut Device,
    expert: &RoutedExpert<Dram, Chips>,
    xs: &[HbmTensor<bf16, Chips, m![Eight, Hidden]>; 8],
    ws: &[HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 8],
) -> HbmTensor<bf16, Chips, m![Groups8, Eight, Hidden]> {
    view::relabel(prefill_routed_64(device, expert, xs, ws))
}

#[device(chip = 8)]
fn k_all_reduce_8x5120(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    all_reduce(device, x)
}

#[device(chip = 8)]
fn k_seq_shared_1(
    device: &mut Device,
    expert: &SharedExpert<Dram, Chips>,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    let g = linear(&mut *device, (x, &expert.w1.weight, &()));
    let u = linear(&mut *device, (x, &expert.w3.weight, &()));
    let m = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    linear(device, (&m, &expert.w2.weight, &()))
}

#[device(chip = 8)]
fn k_sched_shared(
    device: &mut Device,
    expert: &Scheduled<SharedExpert<Dram, Chips>>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    expert.forward(device, x)
}

#[device(chip = 8)]
fn k_seq_qkv_1(
    device: &mut Device,
    attn: &LayerAttn<(), (), Dram, Chips>,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
) -> (
    HbmTensor<bf16, Chips, m![QueryRank]>,
    HbmTensor<bf16, Chips, m![QueryWidth]>,
    HbmTensor<bf16, Chips, m![Head]>,
) {
    let qa = linear(&mut *device, (x, &attn.wq_a.weight, &()));
    let qr = rms_norm(
        &mut *device,
        (&qa, &attn.q_norm.weight.tensor, F32::<EPSILON>),
    );
    let q = linear(&mut *device, (&qr, &attn.wq_b.weight, &()));
    let kv_pre = linear(&mut *device, (x, &attn.wkv.weight, &()));
    let kv = rms_norm(
        device,
        (&kv_pre, &attn.kv_norm.weight.tensor, F32::<EPSILON>),
    );
    (qr, q, kv)
}

#[device(chip = 8)]
fn k_sched_qkv(
    device: &mut Device,
    attn: &LayerAttn<(), (), Dram, Chips>,
    x: &HbmTensor<bf16, Chips, m![Eight, Hidden]>,
) -> (
    HbmTensor<bf16, Chips, m![Eight, QueryRank]>,
    HbmTensor<bf16, Chips, m![Eight, QueryWidth]>,
    HbmTensor<bf16, Chips, m![Eight, Head]>,
) {
    project_qkv(device, attn, x)
}

#[device(chip = 8)]
fn k_seq_wo_a_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![GroupInput]>,
    w: &Mxfp8Weight<GroupInput, OutputRank, Dram, Chips>,
) -> HbmTensor<bf16, Chips, m![OutputRank]> {
    linear(device, (x, w, &()))
}

#[device(chip = 8)]
fn k_sched_wo_a(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Eight, GroupInput]>,
    w: &Mxfp8Weight<GroupInput, OutputRank, Dram, Chips>,
) -> HbmTensor<bf16, Chips, m![Eight, OutputRank]> {
    project_output_group(device, x, w)
}

#[device(chip = 8)]
fn k_seq_wo_b_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![OutputWidth]>,
    w: &Mxfp8Weight<OutputWidth, Hidden, Dram, Chips>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    linear(device, (x, w, &()))
}

#[device(chip = 8)]
fn k_sched_wo_b(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Eight, OutputWidth]>,
    w: &Mxfp8Weight<OutputWidth, Hidden, Dram, Chips>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    project_output_merge(device, x, w)
}

#[device(chip = 8)]
fn k_sched_wo_fused(
    device: &mut Device,
    xs: &[HbmTensor<bf16, Chips, m![Eight, GroupInput]>; 8],
    wo_a_groups: &[Mxfp8Weight<GroupInput, OutputRank, Dram, Chips>; 8],
    wo_b: &Mxfp8Weight<OutputWidth, Hidden, Dram, Chips>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    project_output_fused(device, xs, wo_a_groups, wo_b)
}

fn check_parity(name: &str, got: &[bf16], want: &[bf16], max_rel_tol: f64) {
    let (mut dot, mut na, mut nb, mut max_abs, mut max_mag, mut diff_sq) =
        (0.0f64, 0.0f64, 0.0f64, 0.0f32, 0.0f32, 0.0f64);
    let mut exact = 0usize;
    for (&a, &b) in got.iter().zip(want.iter()) {
        if a.to_bits() == b.to_bits() {
            exact += 1;
        }
        let af = a.to_f32();
        let bf = b.to_f32();
        dot += f64::from(af) * f64::from(bf);
        na += f64::from(af) * f64::from(af);
        nb += f64::from(bf) * f64::from(bf);
        let d = (af - bf).abs();
        max_abs = max_abs.max(d);
        max_mag = max_mag.max(bf.abs());
        diff_sq += f64::from(d) * f64::from(d);
    }
    let cos = dot / (na.sqrt() * nb.sqrt() + 1e-12);
    let rel_l2 = (diff_sq / (nb + 1e-12)).sqrt();
    let exact_pct = 100.0 * exact as f64 / got.len() as f64;
    eprintln!(
        "PARITY [{name}]: cos={cos:.6} rel_l2={rel_l2:.6} max_abs={max_abs:.6} max_mag={max_mag:.4} exact_bits={exact_pct:.2}% (rel_tol={max_rel_tol})"
    );
    if rel_l2 > 0.01 {
        eprintln!(
            "  sample[0..6]: got={:?} want={:?}",
            got[..6].iter().map(|v| v.to_f32()).collect::<Vec<_>>(),
            want[..6].iter().map(|v| v.to_f32()).collect::<Vec<_>>()
        );
    }
    assert!(cos > 0.998, "{name} cosine too low: {cos}");
    assert!(
        rel_l2 <= max_rel_tol,
        "{name} rel_l2 {rel_l2} > {max_rel_tol}"
    );
}

fn median_us(mut times: Vec<f64>) -> f64 {
    times.sort_by(|a, b| a.total_cmp(b));
    times[times.len() / 2]
}

#[tokio::test(flavor = "current_thread")]
async fn deepseek_v41_schedule_parity_and_sol_benchmark() {
    let mut device = open(k_sched_routed.topology());
    let x_vec = make_bf16(8 * Hidden::SIZE, 0x101);
    let w_vec = make_bf16(8 * Intermediate::SIZE, 0x202);
    let x_h = upload_repl_bf16::<m![Eight, Hidden]>(&mut device, &x_vec).await;
    let w_h = upload_repl_bf16::<m![Eight, Intermediate]>(&mut device, &w_vec).await;

    let routed: RoutedExpert<Dram, Chips> = Expert {
        w1: Linear::new(
            upload_mxfp4::<Hidden, Intermediate>(&mut device, 11).await,
            (),
        ),
        w2: Linear::new(
            upload_mxfp4::<Intermediate, Hidden>(&mut device, 12).await,
            (),
        ),
        w3: Linear::new(
            upload_mxfp4::<Hidden, Intermediate>(&mut device, 13).await,
            (),
        ),
    };
    let mut seq_r = Vec::with_capacity(8 * Hidden::SIZE);
    for r in 0..8usize {
        let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
        let wr =
            view::alias_tile::<m![Eight], 1, m![Intermediate], m![Intermediate], _, _, _>(&w_h, r);
        let y = launch(k_seq_routed_1, (&mut device, &routed, &*xr, &*wr))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        seq_r.extend_from_slice(&y[..Hidden::SIZE]);
    }
    let sched_routed = Scheduled::of(&routed);
    let sch_r = launch(k_sched_routed, (&mut device, sched_routed, &x_h, &w_h))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "routed_mxfp4_8rows",
        &sch_r[..8 * Hidden::SIZE],
        &seq_r,
        0.05,
    );

    let mut t_seq_r = Vec::new();
    let xr0 = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, 0);
    let wr0 =
        view::alias_tile::<m![Eight], 1, m![Intermediate], m![Intermediate], _, _, _>(&w_h, 0);
    for _ in 0..3 {
        let _ = launch(k_seq_routed_1, (&mut device, &routed, &*xr0, &*wr0))
            .await
            .unwrap();
    }
    for _ in 0..10 {
        let t0 = Instant::now();
        for r in 0..8usize {
            let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
            let wr = view::alias_tile::<m![Eight], 1, m![Intermediate], m![Intermediate], _, _, _>(
                &w_h, r,
            );
            let _ = launch(k_seq_routed_1, (&mut device, &routed, &*xr, &*wr))
                .await
                .unwrap();
        }
        t_seq_r.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mut t_sch_r = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_routed, (&mut device, sched_routed, &x_h, &w_h))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_routed, (&mut device, sched_routed, &x_h, &w_h))
            .await
            .unwrap();
        t_sch_r.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let seq_r_us = median_us(t_seq_r);
    let sch_r_us = median_us(t_sch_r);
    let exp_floor_us = 19.90656 / 1.536;
    eprintln!(
        "BENCH [1x Routed MXFP4, 8 rows]: seq={seq_r_us:.1} us vs sched={sch_r_us:.1} us ({:.2}x speedup) | HW Floor={exp_floor_us:.2} us ({:.1}% SOL)",
        seq_r_us / sch_r_us,
        100.0 * exp_floor_us / sch_r_us
    );

    let mut exps4: Vec<RoutedExpert<Dram, Chips>> = Vec::with_capacity(4);
    let mut xs4 = Vec::with_capacity(4);
    let mut ws4 = Vec::with_capacity(4);
    for i in 0..4usize {
        exps4.push(Expert {
            w1: Linear::new(
                upload_mxfp4::<Hidden, Intermediate>(&mut device, 100 + i as u64 * 3).await,
                (),
            ),
            w2: Linear::new(
                upload_mxfp4::<Intermediate, Hidden>(&mut device, 101 + i as u64 * 3).await,
                (),
            ),
            w3: Linear::new(
                upload_mxfp4::<Hidden, Intermediate>(&mut device, 102 + i as u64 * 3).await,
                (),
            ),
        });
        xs4.push(
            upload_repl_bf16::<m![Eight, Hidden]>(
                &mut device,
                &make_bf16(8 * Hidden::SIZE, 200 + i as u64),
            )
            .await,
        );
        ws4.push(
            upload_repl_bf16::<m![Eight, Intermediate]>(
                &mut device,
                &make_bf16(8 * Intermediate::SIZE, 300 + i as u64),
            )
            .await,
        );
    }
    let mut want_sum = vec![0.0f32; 8 * Hidden::SIZE];
    for i in 0..4 {
        let p = launch(
            k_sched_routed,
            (&mut device, Scheduled::of(&exps4[i]), &xs4[i], &ws4[i]),
        )
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
        for j in 0..8 * Hidden::SIZE {
            want_sum[j] += p[j].to_f32();
        }
    }
    let want_bf16: Vec<bf16> = want_sum.iter().map(|&v| bf16::from_f32(v)).collect();
    let exps4: [RoutedExpert<Dram, Chips>; 4] = exps4.try_into().ok().unwrap();
    let xs4: [HbmTensor<bf16, Chips, m![Eight, Hidden]>; 4] = xs4.try_into().ok().unwrap();
    let ws4: [HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 4] = ws4.try_into().ok().unwrap();
    let got_sw4 = launch(k_sched_routed_sweep4, (&mut device, &exps4, &xs4, &ws4))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "routed_sweep4_1plusnplus1",
        &got_sw4[..8 * Hidden::SIZE],
        &want_bf16,
        0.05,
    );

    let mut exps48: Vec<RoutedExpert<Dram, Chips>> = Vec::with_capacity(48);
    let mut xs48 = Vec::with_capacity(48);
    let mut ws48 = Vec::with_capacity(48);
    for i in 0..48usize {
        exps48.push(Expert {
            w1: Linear::new(
                upload_mxfp4::<Hidden, Intermediate>(&mut device, 400 + i as u64 * 3).await,
                (),
            ),
            w2: Linear::new(
                upload_mxfp4::<Intermediate, Hidden>(&mut device, 401 + i as u64 * 3).await,
                (),
            ),
            w3: Linear::new(
                upload_mxfp4::<Hidden, Intermediate>(&mut device, 402 + i as u64 * 3).await,
                (),
            ),
        });
        xs48.push(upload_repl_bf16::<m![Eight, Hidden]>(&mut device, &x_vec).await);
        ws48.push(upload_repl_bf16::<m![Eight, Intermediate]>(&mut device, &w_vec).await);
    }
    let exps48: [RoutedExpert<Dram, Chips>; 48] = exps48.try_into().ok().unwrap();
    let xs48: [HbmTensor<bf16, Chips, m![Eight, Hidden]>; 48] = xs48.try_into().ok().unwrap();
    let ws48: [HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 48] = ws48.try_into().ok().unwrap();
    for _ in 0..3 {
        let _ = launch(k_sched_routed_sweep48, (&mut device, &exps48, &xs48, &ws48))
            .await
            .unwrap();
    }
    let mut t_sw48 = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(k_sched_routed_sweep48, (&mut device, &exps48, &xs48, &ws48))
            .await
            .unwrap();
        t_sw48.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let sw48_us = median_us(t_sw48);
    let sw48_layer_ms = sw48_us / 1000.0;
    let sw48_40l_ms = sw48_layer_ms * 40.0;
    let floor_48_40l_ms = 23.50;
    eprintln!(
        "BENCH [48x Routed MXFP4 STRIDED 1+n+1, 1 launch/layer]: {sw48_us:.1} us ({:.2} us/exp) -> 48E/layer={sw48_layer_ms:.3} ms, 40L={sw48_40l_ms:.2} ms | HW Floor={floor_48_40l_ms:.2} ms ({:.1}% SOL)",
        sw48_us / 48.0,
        100.0 * floor_48_40l_ms / sw48_40l_ms
    );

    type UpCl = m![Intermediate / 144 / 8];
    type UpSl = m![Intermediate / 144 % 8, Hidden / 160];
    type DnCl = m![Hidden / 80 / 32];
    type DnSl = m![Hidden / 80 % 32, Intermediate / 288];
    // Bit-exact parity verification of PackedRoutedExpert (4-expert sweep) vs strided RoutedExpert
    let mut p_exps4 = Vec::with_capacity(4);
    for e in 0..4usize {
        let base = 100 + e as u64 * 3;
        p_exps4.push(PackedRoutedExpert {
            w1: upload_packed_mxfp4::<UpCl, UpSl, m![Intermediate % 144], m![Hidden % 160]>(
                &mut device,
                Intermediate::SIZE,
                Hidden::SIZE,
                2,
                8,
                32,
                base,
            )
            .await,
            w3: upload_packed_mxfp4::<UpCl, UpSl, m![Intermediate % 144], m![Hidden % 160]>(
                &mut device,
                Intermediate::SIZE,
                Hidden::SIZE,
                2,
                8,
                32,
                base + 2,
            )
            .await,
            w2: upload_packed_mxfp4::<DnCl, DnSl, m![Hidden % 80], m![Intermediate % 288]>(
                &mut device,
                Hidden::SIZE,
                Intermediate::SIZE,
                2,
                32,
                8,
                base + 1,
            )
            .await,
        });
    }
    let p_exps4: [PackedRoutedExpert<Chips>; 4] = p_exps4.try_into().ok().unwrap();
    let got_psweep4 = launch(k_sched_packed_sweep4, (&mut device, &p_exps4, &xs4, &ws4))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "routed_packed_sweep4_vs_strided",
        &got_psweep4[..8 * Hidden::SIZE],
        &got_sw4[..8 * Hidden::SIZE],
        0.01,
    );

    let mut p_exps48: Vec<PackedRoutedExpert<Chips>> = Vec::with_capacity(48);
    let up_c_proto = make_mxfp4_codes(Intermediate::SIZE * Hidden::SIZE, 701);
    let up_s_proto = make_ue8m0_bf16_scales(Intermediate::SIZE * (Hidden::SIZE / 32), 702);
    let dn_c_proto = make_mxfp4_codes(Hidden::SIZE * Intermediate::SIZE, 703);
    let dn_s_proto = make_ue8m0_bf16_scales(Hidden::SIZE * (Intermediate::SIZE / 32), 704);
    let mut up_c_rep = Vec::with_capacity(8 * up_c_proto.len());
    let mut up_s_rep = Vec::with_capacity(8 * up_s_proto.len());
    let mut dn_c_rep = Vec::with_capacity(8 * dn_c_proto.len());
    let mut dn_s_rep = Vec::with_capacity(8 * dn_s_proto.len());
    for _ in 0..8 {
        up_c_rep.extend_from_slice(&up_c_proto);
        up_s_rep.extend_from_slice(&up_s_proto);
        dn_c_rep.extend_from_slice(&dn_c_proto);
        dn_s_rep.extend_from_slice(&dn_s_proto);
    }
    for _ in 0..48usize {
        let w1 = PackedMxfp4 {
            codes: HostTensor::<
                f4e2m1,
                m![
                    { Chips },
                    { UpCl },
                    { UpSl },
                    Intermediate % 144,
                    Hidden % 160
                ],
            >::from_vec(up_c_rep.clone())
            .to_hbm::<Chips, m![{ UpCl }, { UpSl }, Intermediate % 144, Hidden % 160]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
            scales: HostTensor::<
                bf16,
                m![
                    { Chips },
                    { UpCl },
                    { UpSl },
                    Intermediate % 144,
                    (Hidden % 160) / 32
                ],
            >::from_vec(up_s_rep.clone())
            .to_hbm::<Chips, m![{ UpCl }, { UpSl }, Intermediate % 144, (Hidden % 160) / 32]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
        };
        let w3 = PackedMxfp4 {
            codes: HostTensor::<
                f4e2m1,
                m![
                    { Chips },
                    { UpCl },
                    { UpSl },
                    Intermediate % 144,
                    Hidden % 160
                ],
            >::from_vec(up_c_rep.clone())
            .to_hbm::<Chips, m![{ UpCl }, { UpSl }, Intermediate % 144, Hidden % 160]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
            scales: HostTensor::<
                bf16,
                m![
                    { Chips },
                    { UpCl },
                    { UpSl },
                    Intermediate % 144,
                    (Hidden % 160) / 32
                ],
            >::from_vec(up_s_rep.clone())
            .to_hbm::<Chips, m![{ UpCl }, { UpSl }, Intermediate % 144, (Hidden % 160) / 32]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
        };
        let w2 = PackedMxfp4 {
            codes: HostTensor::<
                f4e2m1,
                m![
                    { Chips },
                    { DnCl },
                    { DnSl },
                    Hidden % 80,
                    Intermediate % 288
                ],
            >::from_vec(dn_c_rep.clone())
            .to_hbm::<Chips, m![{ DnCl }, { DnSl }, Hidden % 80, Intermediate % 288]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
            scales: HostTensor::<
                bf16,
                m![
                    { Chips },
                    { DnCl },
                    { DnSl },
                    Hidden % 80,
                    (Intermediate % 288) / 32
                ],
            >::from_vec(dn_s_rep.clone())
            .to_hbm::<Chips, m![{ DnCl }, { DnSl }, Hidden % 80, (Intermediate % 288) / 32]>(
                &mut device.pdma,
            )
            .await
            .unwrap(),
        };
        p_exps48.push(PackedRoutedExpert { w1, w3, w2 });
    }
    let p_exps48: [PackedRoutedExpert<Chips>; 48] = p_exps48.try_into().ok().unwrap();
    for _ in 0..3 {
        let _ = launch(
            k_sched_packed_sweep48,
            (&mut device, &p_exps48, &xs48, &ws48),
        )
        .await
        .unwrap();
    }
    let mut t_psw48 = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_packed_sweep48,
            (&mut device, &p_exps48, &xs48, &ws48),
        )
        .await
        .unwrap();
        t_psw48.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let psw48_us = median_us(t_psw48);
    let psw48_layer_ms = psw48_us / 1000.0;
    let psw48_40l_ms = psw48_layer_ms * 40.0;
    eprintln!(
        "BENCH [48x Routed MXFP4 PACKED 1+n+1, 1 launch/layer]: {psw48_us:.1} us ({:.2} us/exp) -> 48E/layer={psw48_layer_ms:.3} ms, 40L={psw48_40l_ms:.2} ms | HW Floor={floor_48_40l_ms:.2} ms ({:.1}% SOL)",
        psw48_us / 48.0,
        100.0 * floor_48_40l_ms / psw48_40l_ms
    );

    for _ in 0..5 {
        let _ = launch(k_all_reduce_8x5120, (&mut device, &x_h))
            .await
            .unwrap();
    }
    let mut t_ar = Vec::new();
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_all_reduce_8x5120, (&mut device, &x_h))
            .await
            .unwrap();
        t_ar.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let ar_us = median_us(t_ar);
    eprintln!(
        "BENCH [8-chip AllReduce<8> 8x5120 BF16]: {ar_us:.1} us/call -> 40L={:.2} ms",
        ar_us * 40.0 / 1000.0
    );

    let mut p_xs = Vec::with_capacity(8);
    let mut p_ws = Vec::with_capacity(8);
    for _ in 0..8 {
        p_xs.push(upload_repl_bf16::<m![Eight, Hidden]>(&mut device, &x_vec).await);
        p_ws.push(upload_repl_bf16::<m![Eight, Intermediate]>(&mut device, &w_vec).await);
    }
    let p_xs: [HbmTensor<bf16, Chips, m![Eight, Hidden]>; 8] = p_xs.try_into().ok().unwrap();
    let p_ws: [HbmTensor<bf16, Chips, m![Eight, Intermediate]>; 8] = p_ws.try_into().ok().unwrap();
    for _ in 0..3 {
        let _ = launch(
            k_sched_prefill_routed_64,
            (&mut device, &routed, &p_xs, &p_ws),
        )
        .await
        .unwrap();
    }
    let mut t_pf = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_prefill_routed_64,
            (&mut device, &routed, &p_xs, &p_ws),
        )
        .await
        .unwrap();
        t_pf.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let pf64_us = median_us(t_pf);
    eprintln!(
        "BENCH [Prefill 1x Routed MXFP4, 64 rows (8x weight reuse)]: {pf64_us:.1} us ({:.2} us/8-row, {:.1} TFLOPS eff)",
        pf64_us / 8.0,
        (64.0 * 3.0 * 2.0 * 5120.0 * 2304.0) / (pf64_us * 1e6)
    );

    let shared: SharedExpert<Dram, Chips> = Expert {
        w1: Linear::new(
            upload_mxfp8::<Hidden, Intermediate>(&mut device, 21).await,
            (),
        ),
        w2: Linear::new(
            upload_mxfp8::<Intermediate, Hidden>(&mut device, 22).await,
            (),
        ),
        w3: Linear::new(
            upload_mxfp8::<Hidden, Intermediate>(&mut device, 23).await,
            (),
        ),
    };
    let mut seq_s = Vec::with_capacity(8 * Hidden::SIZE);
    for r in 0..8usize {
        let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
        let y = launch(k_seq_shared_1, (&mut device, &shared, &*xr))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        seq_s.extend_from_slice(&y[..Hidden::SIZE]);
    }
    let sched_shared = Scheduled::of(&shared);
    let sch_s = launch(k_sched_shared, (&mut device, sched_shared, &x_h))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "shared_mxfp8_8rows",
        &sch_s[..8 * Hidden::SIZE],
        &seq_s,
        0.05,
    );
    let mut t_seq_s = Vec::new();
    for _ in 0..10 {
        let t0 = Instant::now();
        for r in 0..8usize {
            let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
            let _ = launch(k_seq_shared_1, (&mut device, &shared, &*xr))
                .await
                .unwrap();
        }
        t_seq_s.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mut t_sch_s = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_shared, (&mut device, sched_shared, &x_h))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_shared, (&mut device, sched_shared, &x_h))
            .await
            .unwrap();
        t_sch_s.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let seq_s_us = median_us(t_seq_s);
    let sch_s_us = median_us(t_sch_s);
    let shared_floor_us = 35.46 / 1.536;
    eprintln!(
        "BENCH [Shared MXFP8, 8 rows]: seq={seq_s_us:.1} us vs sched={sch_s_us:.1} us ({:.2}x speedup) | HW Floor={shared_floor_us:.2} us ({:.1}% SOL)",
        seq_s_us / sch_s_us,
        100.0 * shared_floor_us / sch_s_us
    );

    let attn: LayerAttn<(), (), Dram, Chips> = Csa2Attention {
        attn_sink: HostTensor::<f32, m![{ Chips }, Heads, 1 # 8]>::from_vec(vec![0.0; 8 * 64 * 8])
            .to_hbm::<Chips, m![Heads, 1 # 8]>(&mut device.pdma)
            .await
            .unwrap(),
        wq_a: Linear::new(upload_mxfp8::<Hidden, QueryRank>(&mut device, 31).await, ()),
        q_norm: Norm8::<QueryRank>::new(Parameter::new(
            upload_repl_bf16::<m![QueryRank]>(&mut device, &make_bf16(QueryRank::SIZE, 32)).await,
        )),
        wq_b: Linear::new(
            upload_mxfp8::<QueryRank, QueryWidth>(&mut device, 33).await,
            (),
        ),
        wkv: Linear::new(upload_mxfp8::<Hidden, Head>(&mut device, 34).await, ()),
        kv_norm: Norm8::<Head>::new(Parameter::new(
            upload_repl_bf16::<m![Head]>(&mut device, &make_bf16(Head::SIZE, 35)).await,
        )),
        wo_a: Linear::new(
            upload_mxfp8::<GroupInput, OutputWidth>(&mut device, 36).await,
            (),
        ),
        wo_b: Linear::new(
            upload_mxfp8::<OutputWidth, Hidden>(&mut device, 37).await,
            (),
        ),
        compressor: (),
        indexer: (),
    };
    let (mut sqr_v, mut sq_v, mut skv_v) = (Vec::new(), Vec::new(), Vec::new());
    for r in 0..8usize {
        let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
        let (qr, q, kv) = launch(k_seq_qkv_1, (&mut device, &attn, &*xr))
            .await
            .unwrap();
        sqr_v.extend_from_slice(
            &qr.to_host::<m![{ Chips }, QueryRank]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()[..QueryRank::SIZE],
        );
        sq_v.extend_from_slice(
            &q.to_host::<m![{ Chips }, QueryWidth]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()[..QueryWidth::SIZE],
        );
        skv_v.extend_from_slice(
            &kv.to_host::<m![{ Chips }, Head]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()[..Head::SIZE],
        );
    }
    let (fqr, fq, fkv) = launch(k_sched_qkv, (&mut device, &attn, &x_h))
        .await
        .unwrap();
    let fqr_v = fqr
        .to_host::<m![{ Chips }, Eight, QueryRank]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let fq_v = fq
        .to_host::<m![{ Chips }, Eight, QueryWidth]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let fkv_v = fkv
        .to_host::<m![{ Chips }, Eight, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity("qkv_qr", &fqr_v[..8 * QueryRank::SIZE], &sqr_v, 0.05);
    check_parity("qkv_q", &fq_v[..8 * QueryWidth::SIZE], &sq_v, 0.05);
    check_parity("qkv_kv", &fkv_v[..8 * Head::SIZE], &skv_v, 0.05);

    let mut t_seq_qkv = Vec::new();
    for _ in 0..8 {
        let t0 = Instant::now();
        for r in 0..8usize {
            let xr = view::alias_tile::<m![Eight], 1, m![Hidden], m![Hidden], _, _, _>(&x_h, r);
            let _ = launch(k_seq_qkv_1, (&mut device, &attn, &*xr))
                .await
                .unwrap();
        }
        t_seq_qkv.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mut t_sch_qkv = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_qkv, (&mut device, &attn, &x_h))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_qkv, (&mut device, &attn, &x_h))
            .await
            .unwrap();
        t_sch_qkv.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let seq_qkv_us = median_us(t_seq_qkv);
    let sch_qkv_us = median_us(t_sch_qkv);

    let wo_a_codes = make_mxfp8_codes(OutputRank::SIZE * GroupInput::SIZE, 41);
    let wo_a_scales = make_ue8m0_bf16_scales(
        (OutputRank::SIZE / 32) * (GroupInput::SIZE / 32),
        41 ^ 0xAA55,
    );
    let wo_a_w = upload_mxfp8::<GroupInput, OutputRank>(&mut device, 41).await;
    let x_grp_vec = make_bf16(8 * GroupInput::SIZE, 42);
    let x_grp = upload_repl_bf16::<m![Eight, GroupInput]>(&mut device, &x_grp_vec).await;
    let mut fp64_wa = vec![bf16::from_f32(0.0); 8 * OutputRank::SIZE];
    for r in 0..8usize {
        for o in 0..OutputRank::SIZE {
            let mut acc = 0.0f64;
            for k in 0..GroupInput::SIZE {
                let sc = wo_a_scales[(o / 32) * (GroupInput::SIZE / 32) + (k / 32)].to_f32();
                let w = wo_a_codes[o * GroupInput::SIZE + k].to_f32() * sc;
                acc += f64::from(x_grp_vec[r * GroupInput::SIZE + k].to_f32()) * f64::from(w);
            }
            fp64_wa[r * OutputRank::SIZE + o] = bf16::from_f32(acc as f32);
        }
    }
    let mut seq_wa = Vec::new();
    for r in 0..8usize {
        let xr =
            view::alias_tile::<m![Eight], 1, m![GroupInput], m![GroupInput], _, _, _>(&x_grp, r);
        seq_wa.extend_from_slice(
            &launch(k_seq_wo_a_1, (&mut device, &*xr, &wo_a_w))
                .await
                .unwrap()
                .to_host::<m![{ Chips }, OutputRank]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()[..OutputRank::SIZE],
        );
    }
    let sch_wa = launch(k_sched_wo_a, (&mut device, &x_grp, &wo_a_w))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, OutputRank]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity("wo_a_seq_vs_FP64", &seq_wa, &fp64_wa, 0.05);
    check_parity(
        "wo_a_sched_vs_FP64",
        &sch_wa[..8 * OutputRank::SIZE],
        &fp64_wa,
        0.05,
    );
    check_parity("wo_a_group", &sch_wa[..8 * OutputRank::SIZE], &seq_wa, 0.05);

    let x_ow = upload_repl_bf16::<m![Eight, OutputWidth]>(
        &mut device,
        &make_bf16(8 * OutputWidth::SIZE, 43),
    )
    .await;
    let mut seq_wb = Vec::new();
    for r in 0..8usize {
        let xr =
            view::alias_tile::<m![Eight], 1, m![OutputWidth], m![OutputWidth], _, _, _>(&x_ow, r);
        seq_wb.extend_from_slice(
            &launch(k_seq_wo_b_1, (&mut device, &*xr, &attn.wo_b.weight))
                .await
                .unwrap()
                .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()[..Hidden::SIZE],
        );
    }
    let sch_wb = launch(k_sched_wo_b, (&mut device, &x_ow, &attn.wo_b.weight))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity("wo_b", &sch_wb[..8 * Hidden::SIZE], &seq_wb, 0.05);

    let mut t_wa = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_wo_a, (&mut device, &x_grp, &wo_a_w))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_wo_a, (&mut device, &x_grp, &wo_a_w))
            .await
            .unwrap();
        t_wa.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let mut t_wb = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_wo_b, (&mut device, &x_ow, &attn.wo_b.weight))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_wo_b, (&mut device, &x_ow, &attn.wo_b.weight))
            .await
            .unwrap();
        t_wb.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let sch_wa_us = median_us(t_wa);
    let sch_wb_us = median_us(t_wb);

    let mut grp_xs = Vec::with_capacity(8);
    let mut grp_ws = Vec::with_capacity(8);
    let mut joined_ref = vec![bf16::from_f32(0.0); 8 * OutputWidth::SIZE];
    for g in 0..8usize {
        let gx = upload_repl_bf16::<m![Eight, GroupInput]>(
            &mut device,
            &make_bf16(8 * GroupInput::SIZE, 500 + g as u64),
        )
        .await;
        let gw = upload_mxfp8::<GroupInput, OutputRank>(&mut device, 600 + g as u64).await;
        let yg = launch(k_sched_wo_a, (&mut device, &gx, &gw))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, Eight, OutputRank]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        for r in 0..8 {
            joined_ref[r * OutputWidth::SIZE + g * OutputRank::SIZE
                ..r * OutputWidth::SIZE + (g + 1) * OutputRank::SIZE]
                .copy_from_slice(&yg[r * OutputRank::SIZE..(r + 1) * OutputRank::SIZE]);
        }
        grp_xs.push(gx);
        grp_ws.push(gw);
    }
    let joined_ref_h = upload_repl_bf16::<m![Eight, OutputWidth]>(&mut device, &joined_ref).await;
    let ref_fused = launch(
        k_sched_wo_b,
        (&mut device, &joined_ref_h, &attn.wo_b.weight),
    )
    .await
    .unwrap()
    .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
    .await
    .unwrap()
    .into_vec();
    let grp_xs: [HbmTensor<bf16, Chips, m![Eight, GroupInput]>; 8] =
        grp_xs.try_into().ok().unwrap();
    let grp_ws: [Mxfp8Weight<GroupInput, OutputRank, Dram, Chips>; 8] =
        grp_ws.try_into().ok().unwrap();
    let got_fused = launch(
        k_sched_wo_fused,
        (&mut device, &grp_xs, &grp_ws, &attn.wo_b.weight),
    )
    .await
    .unwrap()
    .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
    .await
    .unwrap()
    .into_vec();
    check_parity(
        "wo_fused_8x_wo_a_plus_wo_b",
        &got_fused[..8 * Hidden::SIZE],
        &ref_fused[..8 * Hidden::SIZE],
        0.01,
    );
    let mut t_wo_fused = Vec::new();
    for _ in 0..5 {
        let _ = launch(
            k_sched_wo_fused,
            (&mut device, &grp_xs, &grp_ws, &attn.wo_b.weight),
        )
        .await
        .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_wo_fused,
            (&mut device, &grp_xs, &grp_ws, &attn.wo_b.weight),
        )
        .await
        .unwrap();
        t_wo_fused.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let sch_wo_fused_us = median_us(t_wo_fused);

    // Solver-optimized Cluster-local E2 Routed (4E parity + 48E 24-pair sweep) + Dense MXFP8 + 1-launch layer
    let mut e2_pairs4 = Vec::with_capacity(2);
    let mut e2_xs4 = Vec::with_capacity(2);
    let mut e2_ws4 = Vec::with_capacity(2);
    for pair in 0..2usize {
        let e0 = pair * 2;
        let e1 = e0 + 1;
        let (c13_one, c2_one, s_one) = pack_e2_pair_vecs(100 + e0 as u64 * 3, 100 + e1 as u64 * 3);
        e2_pairs4.push(upload_e2_pair_from_vecs(&mut device, &c13_one, &c2_one, &s_one).await);
        let mut x_pair = pack_k_contig_bf16(
            &make_bf16(8 * Hidden::SIZE, 200 + e0 as u64),
            8,
            Hidden::SIZE,
            160,
        );
        x_pair.extend(pack_k_contig_bf16(
            &make_bf16(8 * Hidden::SIZE, 200 + e1 as u64),
            8,
            Hidden::SIZE,
            160,
        ));
        e2_xs4.push(
            upload_repl_bf16::<m![Pair2, Hidden / 160, Eight, Hidden % 160]>(&mut device, &x_pair)
                .await,
        );
        let mut w_pair = pack_k_contig_bf16(
            &make_bf16(8 * Intermediate::SIZE, 300 + e0 as u64),
            8,
            Intermediate::SIZE,
            288,
        );
        w_pair.extend(pack_k_contig_bf16(
            &make_bf16(8 * Intermediate::SIZE, 300 + e1 as u64),
            8,
            Intermediate::SIZE,
            288,
        ));
        e2_ws4.push(
            upload_repl_bf16::<m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>(
                &mut device,
                &w_pair,
            )
            .await,
        );
    }
    let e2_pairs4: [PackedE2RoutedPair<Chips>; 2] = e2_pairs4.try_into().ok().unwrap();
    let e2_xs4: [HbmTensor<bf16, Chips, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; 2] =
        e2_xs4.try_into().ok().unwrap();
    let e2_ws4: [HbmTensor<bf16, Chips, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>;
        2] = e2_ws4.try_into().ok().unwrap();
    let got_e2_raw = launch(
        k_sched_e2_sweep4,
        (&mut device, &e2_pairs4, &e2_xs4, &e2_ws4),
    )
    .await
    .unwrap()
    .to_host::<m![{ Chips }, Pair2, Eight, Hidden]>(&mut device.pdma)
    .await
    .unwrap()
    .into_vec();
    let got_e2_sum: Vec<bf16> = (0..8 * Hidden::SIZE)
        .map(|i| bf16::from_f32(got_e2_raw[i].to_f32() + got_e2_raw[8 * Hidden::SIZE + i].to_f32()))
        .collect();
    check_parity(
        "routed_e2_sweep4_vs_strided",
        &got_e2_sum,
        &got_sw4[..8 * Hidden::SIZE],
        0.01,
    );

    let (e2_c13_proto, e2_c2_proto, e2_s_proto) = pack_e2_pair_vecs(701, 704);
    let mut e2_pairs24 = Vec::with_capacity(24);
    let mut e2_xs24 = Vec::with_capacity(24);
    let mut e2_ws24 = Vec::with_capacity(24);
    let mut x_pair_proto = pack_k_contig_bf16(&x_vec, 8, Hidden::SIZE, 160);
    x_pair_proto.extend(pack_k_contig_bf16(&x_vec, 8, Hidden::SIZE, 160));
    let mut w_pair_proto = pack_k_contig_bf16(&w_vec, 8, Intermediate::SIZE, 288);
    w_pair_proto.extend(pack_k_contig_bf16(&w_vec, 8, Intermediate::SIZE, 288));
    for _ in 0..24usize {
        e2_pairs24.push(
            upload_e2_pair_from_vecs(&mut device, &e2_c13_proto, &e2_c2_proto, &e2_s_proto).await,
        );
        e2_xs24.push(
            upload_repl_bf16::<m![Pair2, Hidden / 160, Eight, Hidden % 160]>(
                &mut device,
                &x_pair_proto,
            )
            .await,
        );
        e2_ws24.push(
            upload_repl_bf16::<m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>(
                &mut device,
                &w_pair_proto,
            )
            .await,
        );
    }
    let e2_pairs24: [PackedE2RoutedPair<Chips>; 24] = e2_pairs24.try_into().ok().unwrap();
    let e2_xs24: [HbmTensor<bf16, Chips, m![Pair2, Hidden / 160, Eight, Hidden % 160]>; 24] =
        e2_xs24.try_into().ok().unwrap();
    let e2_ws24: [HbmTensor<bf16, Chips, m![Pair2, Intermediate / 288, Eight, Intermediate % 288]>;
        24] = e2_ws24.try_into().ok().unwrap();
    for _ in 0..3 {
        let _ = launch(
            k_sched_e2_sweep48,
            (&mut device, &e2_pairs24, &e2_xs24, &e2_ws24),
        )
        .await
        .unwrap();
    }
    let mut t_e2_48 = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_e2_sweep48,
            (&mut device, &e2_pairs24, &e2_xs24, &e2_ws24),
        )
        .await
        .unwrap();
        t_e2_48.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let e2_48_us = median_us(t_e2_48);
    let e2_48_40l_ms = e2_48_us * 40.0 / 1000.0;
    // True 1.265 TB/s RNGD HBM3 ceiling (5.2 GHz * 256 B * 0.95 refresh) with 1B f8e5m2 UE8M0 scales:
    // 48E MXFP4 = 902.43 MB/L -> 713.4 us/L (28.54 ms / 40L); Dense MXFP8 = 166.1 MB/L -> 5.25 ms / 40L.
    let floor_48_hbm_peak_ms = 28.54;
    eprintln!(
        "BENCH [48x Routed MXFP4 E2-F8-SPLIT 24 pairs, 1 launch/L]: {e2_48_us:.1} us ({:.2} us/exp) -> 40L={e2_48_40l_ms:.2} ms | 1.265TB/s Floor={floor_48_hbm_peak_ms:.2} ms ({:.1}% SOL)",
        e2_48_us / 48.0,
        100.0 * floor_48_hbm_peak_ms / e2_48_40l_ms
    );

    // E4-F8 (12 quads x 4 experts parallel, 2 PEs / 128 slices per expert, 1B f8e5m2 UE8M0 scales)
    let (e4_q0_c13, e4_q0_c2, e4_q0_s) = pack_e4_quad_vecs([100, 103, 106, 109]);
    let e4_q0 = upload_e4_quad_from_vecs(&mut device, &e4_q0_c13, &e4_q0_c2, &e4_q0_s).await;
    let e4_q1 = upload_e4_quad_from_vecs(&mut device, &e4_q0_c13, &e4_q0_c2, &e4_q0_s).await;
    let e4_quads2 = [e4_q0, e4_q1];
    let mut x_q0 = Vec::with_capacity(4 * 8 * Hidden::SIZE);
    let mut w_q0 = Vec::with_capacity(4 * 8 * Intermediate::SIZE);
    for e in 0..4usize {
        let xe = make_bf16(8 * Hidden::SIZE, 200 + e as u64);
        let we = make_bf16(8 * Intermediate::SIZE, 300 + e as u64);
        x_q0.extend(pack_k_contig_bf16(&xe, 8, Hidden::SIZE, 160));
        w_q0.extend(pack_k_contig_bf16(&we, 8, Intermediate::SIZE, 288));
    }
    let w_zero = vec![bf16::from_f32(0.0); 4 * 8 * Intermediate::SIZE];
    let e4_xs2 = [
        upload_repl_bf16::<m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>(
            &mut device,
            &x_q0,
        )
        .await,
        upload_repl_bf16::<m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>(
            &mut device,
            &x_q0,
        )
        .await,
    ];
    let e4_ws2 = [
        upload_repl_bf16::<m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>(
            &mut device,
            &w_q0,
        )
        .await,
        upload_repl_bf16::<m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>(
            &mut device,
            &w_zero,
        )
        .await,
    ];
    let (e4_h0, e4_h1) = launch(
        k_sched_e4_sweep8,
        (&mut device, &e4_quads2, &e4_xs2, &e4_ws2),
    )
    .await
    .unwrap();
    let e4_h0_v = e4_h0
        .to_host::<m![{ Chips }, Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>(
            &mut device.pdma,
        )
        .await
        .unwrap()
        .into_vec();
    let e4_h1_v = e4_h1
        .to_host::<m![{ Chips }, Pair2, Local2, Eight, Hidden / 320, Hidden % 160]>(
            &mut device.pdma,
        )
        .await
        .unwrap()
        .into_vec();
    let mut e4_sum = vec![bf16::from_f32(0.0); 8 * Hidden::SIZE];
    for r in 0..8usize {
        for h in 0..(Hidden::SIZE / 320) {
            for j in 0..160usize {
                let mut acc0 = 0.0_f32;
                let mut acc1 = 0.0_f32;
                for e in 0..4usize {
                    let idx = ((e * 8 + r) * (Hidden::SIZE / 320) + h) * 160 + j;
                    acc0 += e4_h0_v[idx].to_f32();
                    acc1 += e4_h1_v[idx].to_f32();
                }
                e4_sum[r * Hidden::SIZE + h * 320 + j] = bf16::from_f32(acc0);
                e4_sum[r * Hidden::SIZE + h * 320 + 160 + j] = bf16::from_f32(acc1);
            }
        }
    }
    check_parity(
        "routed_e4_sweep8_vs_strided",
        &e4_sum,
        &got_sw4[..8 * Hidden::SIZE],
        0.01,
    );

    let (e4_c13_p, e4_c2_p, e4_s_p) = pack_e4_quad_vecs([701, 704, 707, 710]);
    let mut e4_quads12 = Vec::with_capacity(12);
    let mut e4_xs12 = Vec::with_capacity(12);
    let mut e4_ws12 = Vec::with_capacity(12);
    let mut x_q_proto = Vec::with_capacity(4 * 8 * Hidden::SIZE);
    let mut w_q_proto = Vec::with_capacity(4 * 8 * Intermediate::SIZE);
    for _ in 0..4 {
        x_q_proto.extend(pack_k_contig_bf16(&x_vec, 8, Hidden::SIZE, 160));
        w_q_proto.extend(pack_k_contig_bf16(&w_vec, 8, Intermediate::SIZE, 288));
    }
    for _ in 0..12usize {
        e4_quads12.push(upload_e4_quad_from_vecs(&mut device, &e4_c13_p, &e4_c2_p, &e4_s_p).await);
        e4_xs12.push(
            upload_repl_bf16::<m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160]>(
                &mut device,
                &x_q_proto,
            )
            .await,
        );
        e4_ws12.push(
            upload_repl_bf16::<m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288]>(
                &mut device,
                &w_q_proto,
            )
            .await,
        );
    }
    let e4_quads12: [PackedE4RoutedQuad<Chips>; 12] = e4_quads12.try_into().ok().unwrap();
    let e4_xs12: [HbmTensor<
        bf16,
        Chips,
        m![Pair2, Local2, Hidden / 320, Half2, Eight, Hidden % 160],
    >; 12] = e4_xs12.try_into().ok().unwrap();
    let e4_ws12: [HbmTensor<
        bf16,
        Chips,
        m![Pair2, Local2, Intermediate / 288, Eight, Intermediate % 288],
    >; 12] = e4_ws12.try_into().ok().unwrap();
    for _ in 0..3 {
        let _ = launch(
            k_sched_e4_sweep48,
            (&mut device, &e4_quads12, &e4_xs12, &e4_ws12),
        )
        .await
        .unwrap();
    }
    let mut t_e4_48 = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_e4_sweep48,
            (&mut device, &e4_quads12, &e4_xs12, &e4_ws12),
        )
        .await
        .unwrap();
        t_e4_48.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let e4_48_us = median_us(t_e4_48);
    let e4_48_40l_ms = e4_48_us * 40.0 / 1000.0;
    eprintln!(
        "BENCH [48x Routed MXFP4 E4-F8-QUAD 12 quads, 1 launch/L]: {e4_48_us:.1} us ({:.2} us/exp) -> 40L={e4_48_40l_ms:.2} ms | 1.265TB/s Floor={floor_48_hbm_peak_ms:.2} ms ({:.1}% SOL)",
        e4_48_us / 48.0,
        100.0 * floor_48_hbm_peak_ms / e4_48_40l_ms
    );

    // Solver-optimized 512/512 Shared (`Cluster 0 = w1`, `Cluster 1 = w3`), QKV, and 1-burst 8x wo_a + wo_b
    type OShUpCl = m![Pair2];
    type OShUpSl = m![Intermediate / 288, Hidden / 160];
    type OShDnCl = m![Hidden / 160 / 16];
    type OShDnSl = m![Hidden / 160 % 16, Intermediate / 288];
    type PQaCl = m![QueryRank / 160 / 4];
    type PQaSl = m![QueryRank / 160 % 4, Hidden / 160];
    type PQbCl = m![QueryWidth / 512 / 32];
    type PQbSl = m![QueryWidth / 512 % 32, QueryRank / 160];
    type PKvCl = m![Head / 64 / 4];
    type PKvSl = m![Head / 64 % 4, Hidden / 160];
    type OWoACl = m![Groups8 / 4];
    type OWoASl = m![Groups8 % 4, OutputRank / 256, GroupInput / 256];
    type OWoBCl = m![OutputWidth / 4096];
    type OWoBSl = m![Hidden / 1280, OutputWidth % 4096 / 64];

    // Pack Shared GateUp (`Cluster 0 = w1 [seed 21]`, `Cluster 1 = w3 [seed 23]`)
    let gu_sr = ScaleRows::<m![Intermediate % 288], m![Hidden % 160]>::SIZE;
    let mut gu_c = Vec::new();
    let mut gu_s = Vec::new();
    for seed in [21u64, 23u64] {
        let rc = make_mxfp8_codes(Intermediate::SIZE * Hidden::SIZE, seed);
        let rs = make_ue8m0_bf16_scales(
            (Intermediate::SIZE / 32) * (Hidden::SIZE / 32),
            seed ^ 0xAA55,
        );
        gu_c.extend(pack_tile_2d(
            &rc,
            Intermediate::SIZE,
            Hidden::SIZE,
            1,
            8,
            32,
            288,
            160,
            288,
            f8e4m3::from_f32(0.0),
        ));
        gu_s.extend(pack_tile_2d(
            &rs,
            Intermediate::SIZE / 32,
            Hidden::SIZE / 32,
            1,
            8,
            32,
            9,
            5,
            gu_sr,
            bf16::from_f32(0.0),
        ));
    }
    let mut gu_c_rep = Vec::with_capacity(8 * gu_c.len());
    let mut gu_s_rep = Vec::with_capacity(8 * gu_s.len());
    for _ in 0..8 {
        gu_c_rep.extend_from_slice(&gu_c);
        gu_s_rep.extend_from_slice(&gu_s);
    }
    let p_shared = PackedSharedExpert {
        gate_up: PackedMxfp8 {
            codes: HostTensor::<f8e4m3, m![{ Chips }, { OShUpCl }, { OShUpSl }, Intermediate % 288, Hidden % 160]>::from_vec(gu_c_rep)
                .to_hbm::<Chips, m![{ OShUpCl }, { OShUpSl }, Intermediate % 288, Hidden % 160]>(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<bf16, m![{ Chips }, { OShUpCl }, { OShUpSl }, { Symbol<ScaleRows<m![Intermediate % 288], m![Hidden % 160]>> }, (Hidden % 160) / 32]>::from_vec(gu_s_rep)
                .to_hbm::<Chips, m![{ OShUpCl }, { OShUpSl }, { Symbol<ScaleRows<m![Intermediate % 288], m![Hidden % 160]>> }, (Hidden % 160) / 32]>(&mut device.pdma)
                .await
                .unwrap(),
        },
        w2: upload_packed_mxfp8::<OShDnCl, OShDnSl, m![Hidden % 160], m![Intermediate % 288]>(
            &mut device,
            Hidden::SIZE,
            Intermediate::SIZE,
            2,
            16,
            8,
            22,
        )
        .await,
    };
    let got_ps = launch(k_sched_packed_shared, (&mut device, &p_shared, &x_h))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "packed_shared_vs_strided",
        &got_ps[..8 * Hidden::SIZE],
        &sch_s[..8 * Hidden::SIZE],
        0.01,
    );
    let mut t_ps = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_packed_shared, (&mut device, &p_shared, &x_h))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_packed_shared, (&mut device, &p_shared, &x_h))
            .await
            .unwrap();
        t_ps.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let packed_s_us = median_us(t_ps);

    let p_qkv = PackedQkv {
        wq_a: upload_packed_mxfp8::<PQaCl, PQaSl, m![QueryRank % 160], m![Hidden % 160]>(
            &mut device,
            QueryRank::SIZE,
            Hidden::SIZE,
            2,
            4,
            32,
            31,
        )
        .await,
        wq_b: upload_packed_mxfp8::<PQbCl, PQbSl, m![QueryWidth % 512], m![QueryRank % 160]>(
            &mut device,
            QueryWidth::SIZE,
            QueryRank::SIZE,
            2,
            32,
            8,
            33,
        )
        .await,
        wkv: upload_packed_mxfp8::<PKvCl, PKvSl, m![Head % 64], m![Hidden % 160]>(
            &mut device,
            Head::SIZE,
            Hidden::SIZE,
            2,
            4,
            32,
            34,
        )
        .await,
    };
    let (p_qr_h, p_q_h, p_kv_h) = launch(
        k_sched_packed_qkv,
        (
            &mut device,
            &p_qkv,
            &attn.q_norm.weight.tensor,
            &attn.kv_norm.weight.tensor,
            &x_h,
        ),
    )
    .await
    .unwrap();
    let p_qr = p_qr_h
        .to_host::<m![{ Chips }, Eight, QueryRank]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let p_q = p_q_h
        .to_host::<m![{ Chips }, Eight, QueryWidth]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let p_kv = p_kv_h
        .to_host::<m![{ Chips }, Eight, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "packed_qkv_qr_vs_strided",
        &p_qr[..8 * QueryRank::SIZE],
        &fqr_v[..8 * QueryRank::SIZE],
        0.01,
    );
    check_parity(
        "packed_qkv_q_vs_strided",
        &p_q[..8 * QueryWidth::SIZE],
        &fq_v[..8 * QueryWidth::SIZE],
        0.01,
    );
    check_parity(
        "packed_qkv_kv_vs_strided",
        &p_kv[..8 * Head::SIZE],
        &fkv_v[..8 * Head::SIZE],
        0.01,
    );
    let mut t_pqkv = Vec::new();
    for _ in 0..5 {
        let _ = launch(
            k_sched_packed_qkv,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
            ),
        )
        .await
        .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(
            k_sched_packed_qkv,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
            ),
        )
        .await
        .unwrap();
        t_pqkv.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let packed_qkv_us = median_us(t_pqkv);

    // Pack all 8 wo_a groups into ONE 33.55 MB burst + wo_b into cl=OW/4096, sl=[4, 64]
    let woa_sr = ScaleRows::<m![OutputRank % 256], m![GroupInput % 256]>::SIZE;
    let mut woa_c = Vec::new();
    let mut woa_s = Vec::new();
    let mut wo_in_k = Vec::new();
    for g in 0..8usize {
        let gx = make_bf16(8 * GroupInput::SIZE, 500 + g as u64);
        wo_in_k.extend(pack_k_contig_bf16(&gx, 8, GroupInput::SIZE, 256));
        let rc = make_mxfp8_codes(OutputRank::SIZE * GroupInput::SIZE, 600 + g as u64);
        let rs = make_ue8m0_bf16_scales(
            (OutputRank::SIZE / 32) * (GroupInput::SIZE / 32),
            (600 + g as u64) ^ 0xAA55,
        );
        woa_c.extend(pack_tile_2d(
            &rc,
            OutputRank::SIZE,
            GroupInput::SIZE,
            1,
            4,
            16,
            256,
            256,
            256,
            f8e4m3::from_f32(0.0),
        ));
        woa_s.extend(pack_tile_2d(
            &rs,
            OutputRank::SIZE / 32,
            GroupInput::SIZE / 32,
            1,
            4,
            16,
            8,
            8,
            woa_sr,
            bf16::from_f32(0.0),
        ));
    }
    let mut woa_c_rep = Vec::with_capacity(8 * woa_c.len());
    let mut woa_s_rep = Vec::with_capacity(8 * woa_s.len());
    for _ in 0..8 {
        woa_c_rep.extend_from_slice(&woa_c);
        woa_s_rep.extend_from_slice(&woa_s);
    }
    // Pack wo_b: cl = OW/4096 (2), sl = [H/1280 (4), OW%4096/64 (64)], el = [H%1280 (1280), OW%64 (64)]
    let wob_sr = ScaleRows::<m![Hidden % 1280], m![OutputWidth % 64]>::SIZE;
    let wob_rc = make_mxfp8_codes(Hidden::SIZE * OutputWidth::SIZE, 37);
    let wob_rs =
        make_ue8m0_bf16_scales((Hidden::SIZE / 32) * (OutputWidth::SIZE / 32), 37 ^ 0xAA55);
    let mut wob_c = Vec::with_capacity(Hidden::SIZE * OutputWidth::SIZE);
    let mut wob_s = Vec::with_capacity(2 * 4 * 64 * wob_sr * 2);
    for c in 0..2usize {
        for os in 0..4usize {
            for ks in 0..64usize {
                let r0 = os * 1280;
                let k0 = c * 4096 + ks * 64;
                for r in 0..1280usize {
                    let base = (r0 + r) * OutputWidth::SIZE + k0;
                    wob_c.extend_from_slice(&wob_rc[base..base + 64]);
                }
                for rb in 0..wob_sr {
                    if rb < 40 {
                        let base = (os * 40 + rb) * (OutputWidth::SIZE / 32) + (c * 128 + ks * 2);
                        wob_s.extend_from_slice(&wob_rs[base..base + 2]);
                    } else {
                        wob_s.push(bf16::from_f32(0.0));
                        wob_s.push(bf16::from_f32(0.0));
                    }
                }
            }
        }
    }
    let mut wob_c_rep = Vec::with_capacity(8 * wob_c.len());
    let mut wob_s_rep = Vec::with_capacity(8 * wob_s.len());
    for _ in 0..8 {
        wob_c_rep.extend_from_slice(&wob_c);
        wob_s_rep.extend_from_slice(&wob_s);
    }
    let wo_in_h = upload_repl_bf16::<m![Groups8, GroupInput / 256, Eight, GroupInput % 256]>(
        &mut device,
        &wo_in_k,
    )
    .await;
    let p_out = PackedOutput {
        wo_a: PackedMxfp8 {
            codes: HostTensor::<f8e4m3, m![{ Chips }, { OWoACl }, { OWoASl }, OutputRank % 256, GroupInput % 256]>::from_vec(woa_c_rep)
                .to_hbm::<Chips, m![{ OWoACl }, { OWoASl }, OutputRank % 256, GroupInput % 256]>(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<bf16, m![{ Chips }, { OWoACl }, { OWoASl }, { Symbol<ScaleRows<m![OutputRank % 256], m![GroupInput % 256]>> }, (GroupInput % 256) / 32]>::from_vec(woa_s_rep)
                .to_hbm::<Chips, m![{ OWoACl }, { OWoASl }, { Symbol<ScaleRows<m![OutputRank % 256], m![GroupInput % 256]>> }, (GroupInput % 256) / 32]>(&mut device.pdma)
                .await
                .unwrap(),
        },
        wo_b: PackedMxfp8 {
            codes: HostTensor::<f8e4m3, m![{ Chips }, { OWoBCl }, { OWoBSl }, Hidden % 1280, OutputWidth % 64]>::from_vec(wob_c_rep)
                .to_hbm::<Chips, m![{ OWoBCl }, { OWoBSl }, Hidden % 1280, OutputWidth % 64]>(&mut device.pdma)
                .await
                .unwrap(),
            scales: HostTensor::<bf16, m![{ Chips }, { OWoBCl }, { OWoBSl }, { Symbol<ScaleRows<m![Hidden % 1280], m![OutputWidth % 64]>> }, (OutputWidth % 64) / 32]>::from_vec(wob_s_rep)
                .to_hbm::<Chips, m![{ OWoBCl }, { OWoBSl }, { Symbol<ScaleRows<m![Hidden % 1280], m![OutputWidth % 64]>> }, (OutputWidth % 64) / 32]>(&mut device.pdma)
                .await
                .unwrap(),
        },
    };
    let got_pwo = launch(k_sched_packed_wo_fused, (&mut device, &wo_in_h, &p_out))
        .await
        .unwrap()
        .to_host::<m![{ Chips }, Eight, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    check_parity(
        "packed_wo_fused_vs_strided",
        &got_pwo[..8 * Hidden::SIZE],
        &got_fused[..8 * Hidden::SIZE],
        0.01,
    );
    let mut t_pwo = Vec::new();
    for _ in 0..5 {
        let _ = launch(k_sched_packed_wo_fused, (&mut device, &wo_in_h, &p_out))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_packed_wo_fused, (&mut device, &wo_in_h, &p_out))
            .await
            .unwrap();
        t_pwo.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let packed_wo_us = median_us(t_pwo);

    // 1-launch full layer (QKV + wo_fused + Shared + 48E E2 Routed) -> eliminates per-op host launch tax!
    for _ in 0..3 {
        let _ = launch(
            k_v41_layer_b512,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
                &wo_in_h,
                &p_out,
                &p_shared,
                &e2_pairs24,
                &e2_xs24,
                &e2_ws24,
            ),
        )
        .await
        .unwrap();
    }
    let mut t_layer = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_v41_layer_b512,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
                &wo_in_h,
                &p_out,
                &p_shared,
                &e2_pairs24,
                &e2_xs24,
                &e2_ws24,
            ),
        )
        .await
        .unwrap();
        t_layer.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let layer_us = median_us(t_layer);
    let layer_40l_ms = layer_us * 40.0 / 1000.0;
    let floor_total_hbm_peak_ms = 33.79;

    // 1-launch full layer with E4-F8 (12 quads x 4 experts parallel)!
    for _ in 0..3 {
        let _ = launch(
            k_v41_layer_e4_b512,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
                &wo_in_h,
                &p_out,
                &p_shared,
                &e4_quads12,
                &e4_xs12,
                &e4_ws12,
            ),
        )
        .await
        .unwrap();
    }
    let mut t_layer_e4 = Vec::new();
    for _ in 0..20 {
        let t0 = Instant::now();
        let _ = launch(
            k_v41_layer_e4_b512,
            (
                &mut device,
                &p_qkv,
                &attn.q_norm.weight.tensor,
                &attn.kv_norm.weight.tensor,
                &x_h,
                &wo_in_h,
                &p_out,
                &p_shared,
                &e4_quads12,
                &e4_xs12,
                &e4_ws12,
            ),
        )
        .await
        .unwrap();
        t_layer_e4.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let layer_e4_us = median_us(t_layer_e4);
    let layer_e4_40l_ms = layer_e4_us * 40.0 / 1000.0;

    let dense_40l_ms = (sch_qkv_us + sch_wo_fused_us + sch_s_us) * 40.0 / 1000.0;
    let packed_dense_40l_ms = (packed_qkv_us + packed_wo_us + packed_s_us) * 40.0 / 1000.0;
    let dense_floor_hbm_peak_ms = 5.25;
    eprintln!(
        "BENCH [QKV]: seq={seq_qkv_us:.1} us vs strided={sch_qkv_us:.1} us vs SOLVER={packed_qkv_us:.1} us ({:.2}x)",
        seq_qkv_us / packed_qkv_us
    );
    eprintln!(
        "BENCH [wo_fused(8x+b)]: unfused={:.1} us vs strided={sch_wo_fused_us:.1} us vs SOLVER(1-burst)={packed_wo_us:.1} us | Shared: strided={sch_s_us:.1} us vs SOLVER(GateUp 512sl)={packed_s_us:.1} us",
        8.0 * sch_wa_us + sch_wb_us
    );
    eprintln!(
        "BENCH [40L Dense MXFP8 (QKV+wo+Shared, 3 launches)]: strided={dense_40l_ms:.2} ms -> SOLVER={packed_dense_40l_ms:.2} ms | 1.265TB/s Floor={dense_floor_hbm_peak_ms:.2} ms ({:.1}% SOL)",
        100.0 * dense_floor_hbm_peak_ms / packed_dense_40l_ms
    );
    eprintln!(
        "SUMMARY [40L B=512 1-LAUNCH FULL LAYER E2-F8 (QKV+wo+Shared+48E)]: {layer_us:.1} us/L -> {layer_40l_ms:.2} ms vs {floor_total_hbm_peak_ms:.2} ms 1.265TB/s Floor ({:.1}% SOL)",
        100.0 * floor_total_hbm_peak_ms / layer_40l_ms
    );
    eprintln!(
        "SUMMARY [40L B=512 1-LAUNCH FULL LAYER E4-F8 (QKV+wo+Shared+48E)]: {layer_e4_us:.1} us/L -> {layer_e4_40l_ms:.2} ms vs {floor_total_hbm_peak_ms:.2} ms 1.265TB/s Floor ({:.1}% SOL)",
        100.0 * floor_total_hbm_peak_ms / layer_e4_40l_ms
    );
}
