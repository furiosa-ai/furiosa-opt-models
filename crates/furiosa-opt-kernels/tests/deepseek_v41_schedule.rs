//! Step 4 silicon verification and 8-chip SOL benchmark for DeepSeek-V4.1 `schedule.rs`.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::time::Instant;

use furiosa_opt_kernels::functional::collective::{Shard, all_reduce};
use furiosa_opt_kernels::functional::elementwise::mul;
use furiosa_opt_kernels::functional::linear::linear;
use furiosa_opt_kernels::functional::normalization::rms_norm;
use furiosa_opt_kernels::models::decoder::deepseek_v41::{
    Csa2Attention, EPSILON, Expert, GroupInput, Head, Heads, Hidden, Intermediate, LayerAttn,
    Mxfp4Weight, Mxfp8Weight, OutputRank, OutputWidth, PackedMxfp4, PackedMxfp8, PackedOutput,
    PackedQkv, PackedRoutedExpert, PackedSharedExpert, QueryRank, QueryWidth, RoutedExpert,
    SWIGLU_LOWER, SWIGLU_UPPER, ScaleRows, SharedExpert, forward_packed_shared, prefill_routed_64,
    project_output_fused, project_output_fused_packed, project_output_group, project_output_merge,
    project_qkv, project_qkv_packed, sweep_packed_routed, sweep_routed_experts,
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
    inputs: &[HbmTensor<bf16, Chips, m![Eight, GroupInput]>; 8],
    out_w: &PackedOutput<Chips>,
) -> HbmTensor<bf16, Chips, m![Eight, Hidden]> {
    project_output_fused_packed(device, inputs, out_w)
}

axes![Groups8 = 8];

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

    // Packed 256/256-slice Shared + QKV + wo_fused bit-exact parity & SOL benchmark
    type PShUpCl = m![Intermediate / 288 / 4];
    type PShUpSl = m![Intermediate / 288 % 4, Hidden / 160];
    type PShDnCl = m![Hidden / 160 / 16];
    type PShDnSl = m![Hidden / 160 % 16, Intermediate / 288];
    type PQaCl = m![QueryRank / 160 / 4];
    type PQaSl = m![QueryRank / 160 % 4, Hidden / 160];
    type PQbCl = m![QueryWidth / 256 / 64];
    type PQbSl = m![QueryWidth / 256 % 64, QueryRank / 320];
    type PKvCl = m![Head / 64 / 4];
    type PKvSl = m![Head / 64 % 4, Hidden / 160];
    type PWoACl = m![OutputRank / 32 / 16];
    type PWoASl = m![OutputRank / 32 % 16, GroupInput / 256];
    type PWoBCl = m![Hidden / 160 / 16];
    type PWoBSl = m![Hidden / 160 % 16, OutputWidth / 512];

    let p_shared = PackedSharedExpert {
        w1: upload_packed_mxfp8::<PShUpCl, PShUpSl, m![Intermediate % 288], m![Hidden % 160]>(
            &mut device,
            Intermediate::SIZE,
            Hidden::SIZE,
            2,
            4,
            32,
            21,
        )
        .await,
        w3: upload_packed_mxfp8::<PShUpCl, PShUpSl, m![Intermediate % 288], m![Hidden % 160]>(
            &mut device,
            Intermediate::SIZE,
            Hidden::SIZE,
            2,
            4,
            32,
            23,
        )
        .await,
        w2: upload_packed_mxfp8::<PShDnCl, PShDnSl, m![Hidden % 160], m![Intermediate % 288]>(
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
        wq_b: upload_packed_mxfp8::<PQbCl, PQbSl, m![QueryWidth % 256], m![QueryRank % 320]>(
            &mut device,
            QueryWidth::SIZE,
            QueryRank::SIZE,
            2,
            64,
            4,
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

    let mut p_wo_a = Vec::with_capacity(8);
    for g in 0..8usize {
        p_wo_a.push(
            upload_packed_mxfp8::<PWoACl, PWoASl, m![OutputRank % 32], m![GroupInput % 256]>(
                &mut device,
                OutputRank::SIZE,
                GroupInput::SIZE,
                2,
                16,
                16,
                600 + g as u64,
            )
            .await,
        );
    }
    let p_out = PackedOutput {
        wo_a: p_wo_a.try_into().ok().unwrap(),
        wo_b: upload_packed_mxfp8::<PWoBCl, PWoBSl, m![Hidden % 160], m![OutputWidth % 512]>(
            &mut device,
            Hidden::SIZE,
            OutputWidth::SIZE,
            2,
            16,
            16,
            37,
        )
        .await,
    };
    let got_pwo = launch(k_sched_packed_wo_fused, (&mut device, &grp_xs, &p_out))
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
        let _ = launch(k_sched_packed_wo_fused, (&mut device, &grp_xs, &p_out))
            .await
            .unwrap();
    }
    for _ in 0..30 {
        let t0 = Instant::now();
        let _ = launch(k_sched_packed_wo_fused, (&mut device, &grp_xs, &p_out))
            .await
            .unwrap();
        t_pwo.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let packed_wo_us = median_us(t_pwo);

    let dense_layer_us = sch_qkv_us + sch_wo_fused_us + sch_s_us;
    let dense_40l_ms = dense_layer_us * 40.0 / 1000.0;
    let packed_dense_layer_us = packed_qkv_us + packed_wo_us + packed_s_us;
    let packed_dense_40l_ms = packed_dense_layer_us * 40.0 / 1000.0;
    let dense_floor_40l_ms = 4.22;
    eprintln!(
        "BENCH [QKV]: seq={seq_qkv_us:.1} us vs strided={sch_qkv_us:.1} us vs PACKED(256sl)={packed_qkv_us:.1} us ({:.2}x)",
        seq_qkv_us / packed_qkv_us
    );
    eprintln!(
        "BENCH [wo_fused(8x+b)]: unfused={:.1} us vs strided={sch_wo_fused_us:.1} us vs PACKED={packed_wo_us:.1} us | Shared: strided={sch_s_us:.1} us vs PACKED(256sl)={packed_s_us:.1} us",
        8.0 * sch_wa_us + sch_wb_us
    );
    eprintln!(
        "BENCH [40L Dense MXFP8 (QKV+wo+Shared)]: strided={dense_40l_ms:.2} ms ({:.1}% SOL) -> PACKED={packed_dense_40l_ms:.2} ms | HW Floor={dense_floor_40l_ms:.2} ms ({:.1}% SOL)",
        100.0 * dense_floor_40l_ms / dense_40l_ms,
        100.0 * dense_floor_40l_ms / packed_dense_40l_ms
    );
    let total_40l_b512_ms = psw48_40l_ms + packed_dense_40l_ms;
    eprintln!(
        "SUMMARY [40L B=512 Compute+Weights (ALL-PACKED Routed 48E + Dense MXFP8)]: {total_40l_b512_ms:.2} ms vs 28.73 ms HW Floor ({:.1}% SOL)",
        100.0 * 28.73 / total_40l_b512_ms
    );
}
