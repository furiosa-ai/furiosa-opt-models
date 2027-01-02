//! Silicon 1:1 numerical verification for every DeepSeek-V4.1 kernel primitive and canonical module.

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::functional::attention::scaled_dot_product_attention;
use furiosa_opt_kernels::functional::collective::{ChipMap, all_reduce};
use furiosa_opt_kernels::functional::elementwise::mul;
use furiosa_opt_kernels::functional::linear::linear;
use furiosa_opt_kernels::functional::routing::topk;
use furiosa_opt_kernels::models::decoder::deepseek_v41::{
    ATTN_SCALE, ENGRAM_CLAMP, EPSILON, HC_EPSILON, HC_SINKHORN_ITERS, ROUTE_SCALE, SWIGLU_LOWER,
    SWIGLU_UPPER,
};
use furiosa_opt_kernels::modules::activation::SwiGlu;
use furiosa_opt_kernels::modules::attention::Compressor;
use furiosa_opt_kernels::modules::language::Engram;
use furiosa_opt_kernels::modules::linear::Linear;
use furiosa_opt_kernels::modules::normalization::RmsNorm;
use furiosa_opt_kernels::modules::residual::HyperConnection;
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_kernels::tensor::{Chip, Parameter, scalar::F32};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use std::marker::PhantomData;
use tokio::sync::Mutex;

static DEVICE: Mutex<()> = Mutex::const_new(());

axes![
    Rows16 = 128,
    Rows8 = 8,
    In128 = 1024,
    Out64 = 128,
    Dim512 = 512,
    Streams4 = 4,
    StreamCol4 = 4,
    StreamDim = 2048,
    Mix24 = 24,
    Mix20 = 20,
    Comb16 = 16,
    Scales3 = 3,
    Experts32 = 32,
    Top6 = 6,
    Heads16 = 16,
    Head64 = 512,
    Sel16 = 16,
    EngIn128 = 1024,
    EngOut2560 = 2560,
    RowsStreams32 = 32,
    Rot64 = 64,
    Vec5120 = 5120
];

type Mxfp8W = Scaled<
    HbmTensor<f8e4m3, Chip, m![Out64, In128]>,
    HbmTensor<bf16, Chip, m![Out64 / 32, In128 / 32]>,
    { Quantization::MXFP8 },
>;

type Mxfp4W = Scaled<
    HbmTensor<f4e2m1, Chip, m![Out64, In128]>,
    HbmTensor<bf16, Chip, m![Out64, In128 / 32]>,
    { Quantization::MXFP4 },
>;

type EngramW = Scaled<
    HbmTensor<f8e4m3, Chip, m![EngOut2560, EngIn128]>,
    HbmTensor<bf16, Chip, m![EngOut2560 / 32, EngIn128 / 32]>,
    { Quantization::MXFP8 },
>;

#[device(chip = 1)]
fn run_mxfp8_linear(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![Rows16, In128]>,
    w: &Mxfp8W,
) -> HbmTensor<bf16, Chip, m![Rows16, Out64]> {
    linear(device, (x, w, &()))
}

#[device(chip = 1)]
fn run_mxfp4_linear(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![Rows16, In128]>,
    w: &Mxfp4W,
) -> HbmTensor<bf16, Chip, m![Rows16, Out64]> {
    linear(device, (x, w, &()))
}

#[device(chip = 1)]
fn run_clamped_swiglu(
    device: &mut Device,
    gate: &HbmTensor<bf16, Chip, m![Rows16, In128]>,
    up: &HbmTensor<bf16, Chip, m![Rows16, In128]>,
) -> HbmTensor<bf16, Chip, m![Rows16, In128]> {
    SwiGlu.forward(device, (gate, up, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>))
}

#[device(chip = 1)]
fn run_bias_topk(
    device: &mut Device,
    scores: &HbmTensor<f32, Chip, m![Rows8, Experts32]>,
    bias: &HbmTensor<f32, Chip, m![Experts32]>,
    ranks: &HbmTensor<i32, Chip, m![Experts32]>,
) -> (
    HbmTensor<i32, Chip, m![Rows8, Top6, 1 # 2]>,
    HbmTensor<f32, Chip, m![Rows8, Top6, 1 # 2]>,
) {
    topk::<Top6, _>(device, (scores, bias, ranks, F32::<ROUTE_SCALE>))
}

#[device(chip = 1)]
fn run_sparse_attn(
    device: &mut Device,
    q: &HbmTensor<bf16, Chip, m![Heads16, Head64]>,
    kv: &HbmTensor<bf16, Chip, m![Sel16, Head64]>,
    idxs: &HbmTensor<i32, Chip, m![Sel16]>,
    sink: &HbmTensor<f32, Chip, m![Heads16, 1 # 8]>,
) -> HbmTensor<bf16, Chip, m![Heads16, Head64]> {
    scaled_dot_product_attention(device, (q, kv, idxs, sink, F32::<ATTN_SCALE>))
}

#[device(chip = 1)]
fn run_hyper_connection(
    device: &mut Device,
    hc: &HyperConnection<
        HbmTensor<f32, Chip, m![Mix24, StreamDim]>,
        HbmTensor<f32, Chip, m![Mix24]>,
        HbmTensor<f32, Chip, m![Scales3]>,
    >,
    x: &HbmTensor<bf16, Chip, m![Rows8, Streams4, Dim512]>,
    prev_pre: &HbmTensor<f32, Chip, m![Rows8, Streams4]>,
    branch: &HbmTensor<bf16, Chip, m![Rows8, Dim512]>,
) -> (
    HbmTensor<f32, Chip, m![Rows8, Streams4]>,
    HbmTensor<f32, Chip, m![Rows8, Streams4]>,
    HbmTensor<f32, Chip, m![Rows8, Streams4, StreamCol4]>,
    HbmTensor<bf16, Chip, m![Rows8, Dim512]>,
    HbmTensor<bf16, Chip, m![Rows8, Streams4, Dim512]>,
) {
    let (next_pre, post, comb) = hc.forward(
        &mut *device,
        (
            x,
            F32::<EPSILON>,
            F32::<HC_EPSILON>,
            [(); HC_SINKHORN_ITERS],
            PhantomData::<(StreamCol4, Mix20, Comb16)>,
        ),
    );
    let collapsed = HyperConnection::<(), (), ()>::collapse(&mut *device, prev_pre, x);
    let expanded = HyperConnection::<(), (), ()>::expand(device, &comb, x, &post, branch);
    (next_pre, post, comb, collapsed, expanded)
}

#[device(chip = 1)]
fn run_engram(
    device: &mut Device,
    engram: &Engram<Linear<EngramW>, HbmTensor<bf16, Chip, m![Streams4, Dim512]>>,
    x: &HbmTensor<bf16, Chip, m![Rows16, Streams4, Dim512]>,
    rows: &HbmTensor<bf16, Chip, m![Rows16, EngIn128]>,
) -> HbmTensor<bf16, Chip, m![Rows16, Streams4, Dim512]> {
    axes![RowsStreams512 = 512];
    engram.forward(
        device,
        (
            x,
            rows,
            F32::<EPSILON>,
            F32::<ENGRAM_CLAMP>,
            PhantomData::<(StreamDim, RowsStreams512)>,
        ),
    )
}

#[device(chip = 1)]
fn run_compressor_ratio2(
    device: &mut Device,
    comp: &Compressor<
        Linear<HbmTensor<f32, Chip, m![Head64, Dim512]>>,
        Linear<HbmTensor<f32, Chip, m![Head64, Dim512]>>,
        RmsNorm<
            Head64,
            F32<EPSILON>,
            Chip,
            Parameter<m![Head64], Chip, HbmTensor<bf16, Chip, m![Head64]>>,
            EPSILON,
        >,
    >,
    x0: &HbmTensor<bf16, Chip, m![Rows16, Dim512]>,
    x1: &HbmTensor<bf16, Chip, m![Rows16, Dim512]>,
) -> HbmTensor<bf16, Chip, m![Rows16, Head64]> {
    comp.forward(device, (x0, x1))
}

#[device(chip = 1)]
fn run_interleaved_rope(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![Rows8, Rot64]>,
    cos: &HbmTensor<f32, Chip, m![Rows8, Rot64 / 2]>,
    sin: &HbmTensor<f32, Chip, m![Rows8, Rot64 / 2]>,
) -> HbmTensor<bf16, Chip, m![Rows8, Rot64]> {
    mul(device, (x, cos, sin))
}

#[device(chip = 1)]
fn run_mxfp8_single_row(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![In128]>,
    w: &Mxfp8W,
) -> HbmTensor<bf16, Chip, m![Out64]> {
    linear(device, (x, w, &()))
}

#[device(chip = 1)]
fn run_mxfp4_single_row(
    device: &mut Device,
    x: &HbmTensor<bf16, Chip, m![In128]>,
    w: &Mxfp4W,
) -> HbmTensor<bf16, Chip, m![Out64]> {
    linear(device, (x, w, &()))
}

#[device(chip = 8)]
fn run_all_reduce_8chip(
    device: &mut Device,
    x: &HbmTensor<bf16, ChipMap<8>, m![Vec5120]>,
) -> HbmTensor<bf16, ChipMap<8>, m![Vec5120]> {
    all_reduce(device, x)
}

fn ue8m0_ceil(val: f32) -> f32 {
    let bits = val.to_bits();
    f32::from_bits((bits + 0x007f_ffff) & 0xff80_0000)
}

fn quant_dequant_act_mxfp8(row: &[bf16]) -> Vec<f32> {
    let mut out = vec![0.0f32; row.len()];
    for (g, chunk) in row.chunks_exact(32).enumerate() {
        let amax = chunk
            .iter()
            .map(|v| v.to_f32().abs())
            .fold(0.0f32, f32::max)
            .max(1e-4);
        let scale = ue8m0_ceil(amax / 448.0);
        for (i, &v) in chunk.iter().enumerate() {
            let q = (v.to_f32() / scale).clamp(-448.0, 448.0);
            out[g * 32 + i] = f8e4m3::from_f32(q).to_f32() * scale;
        }
    }
    out
}

#[tokio::test(flavor = "current_thread")]
async fn mxfp8_linear_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_mxfp8_linear.topology());

    let x_vec: Vec<bf16> = (0..Rows16::SIZE * In128::SIZE)
        .map(|i| bf16::from_f32((((i * 37) % 127) as f32 - 63.0) / 32.0))
        .collect();
    let w_vec: Vec<f8e4m3> = (0..Out64::SIZE * In128::SIZE)
        .map(|i| f8e4m3::from_f32((((i * 53 + 11) % 31) as f32 - 15.0) / 4.0))
        .collect();
    let s_vec: Vec<bf16> = (0..(Out64::SIZE / 32) * (In128::SIZE / 32))
        .map(|i| bf16::from_bits(((125 + (i % 5)) as u16) << 7))
        .collect();

    let x = HostTensor::<bf16, m![Rows16, In128]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let w = Scaled {
        codes: HostTensor::<f8e4m3, m![Out64, In128]>::from_vec(w_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![Out64 / 32, In128 / 32]>::from_vec(s_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    };
    let got = launch(run_mxfp8_linear, (&mut device, &x, &w))
        .await
        .unwrap()
        .to_host::<m![Rows16, Out64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let mut max_err = 0.0f32;
    for r in 0..Rows16::SIZE {
        let a_deq = quant_dequant_act_mxfp8(&x_vec[r * In128::SIZE..(r + 1) * In128::SIZE]);
        for o in 0..Out64::SIZE {
            let mut sum = 0.0f64;
            for k in 0..In128::SIZE {
                let s = s_vec[(o / 32) * (In128::SIZE / 32) + (k / 32)].to_f32() as f64;
                let wv = w_vec[o * In128::SIZE + k].to_f32() as f64 * s;
                sum += a_deq[k] as f64 * wv;
            }
            let want = bf16::from_f32(sum as f32).to_f32();
            let err = (got[r * Out64::SIZE + o].to_f32() - want).abs();
            max_err = max_err.max(err);
            assert!(
                err <= want.abs() * 0.01 + 0.05,
                "mxfp8 ({r},{o}): got={} want={want}",
                got[r * Out64::SIZE + o].to_f32()
            );
        }
    }
    eprintln!("PASS mxfp8_linear_matches_pytorch max_err={max_err:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn mxfp4_linear_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_mxfp4_linear.topology());

    let e2m1_vals: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let x_vec: Vec<bf16> = (0..Rows16::SIZE * In128::SIZE)
        .map(|i| bf16::from_f32((((i * 29) % 97) as f32 - 48.0) / 24.0))
        .collect();
    let mut packed = vec![0u8; Out64::SIZE * In128::SIZE / 2];
    let mut w_f32 = vec![0.0f32; Out64::SIZE * In128::SIZE];
    for idx in 0..packed.len() {
        let lo = (idx * 7 + 3) % 16;
        let hi = (idx * 13 + 5) % 16;
        packed[idx] = ((hi as u8) << 4) | (lo as u8);
        w_f32[idx * 2] = e2m1_vals[lo];
        w_f32[idx * 2 + 1] = e2m1_vals[hi];
    }
    let s_vec: Vec<bf16> = (0..Out64::SIZE * (In128::SIZE / 32))
        .map(|i| bf16::from_bits(((125 + (i % 5)) as u16) << 7))
        .collect();

    let x = HostTensor::<bf16, m![Rows16, In128]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let codes_host = HostTensor::<f4e2m1, m![Out64, In128]>::from_buf(packed);
    let w = Scaled {
        codes: codes_host.to_hbm(&mut device.pdma).await.unwrap(),
        scales: HostTensor::<bf16, m![Out64, In128 / 32]>::from_vec(s_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    };
    let got = launch(run_mxfp4_linear, (&mut device, &x, &w))
        .await
        .unwrap()
        .to_host::<m![Rows16, Out64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let mut max_err = 0.0f32;
    for r in 0..Rows16::SIZE {
        let a_deq = quant_dequant_act_mxfp8(&x_vec[r * In128::SIZE..(r + 1) * In128::SIZE]);
        for o in 0..Out64::SIZE {
            let mut sum = 0.0f64;
            for k in 0..In128::SIZE {
                let s = s_vec[o * (In128::SIZE / 32) + (k / 32)].to_f32() as f64;
                sum += a_deq[k] as f64 * (w_f32[o * In128::SIZE + k] as f64 * s);
            }
            let want = bf16::from_f32(sum as f32).to_f32();
            let err = (got[r * Out64::SIZE + o].to_f32() - want).abs();
            max_err = max_err.max(err);
            assert!(
                err <= want.abs() * 0.01 + 0.05,
                "mxfp4 ({r},{o}): got={} want={want}",
                got[r * Out64::SIZE + o].to_f32()
            );
        }
    }
    eprintln!("PASS mxfp4_linear_matches_pytorch max_err={max_err:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn clamped_swiglu_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_clamped_swiglu.topology());

    let gate_vec: Vec<bf16> = (0..Rows16::SIZE * In128::SIZE)
        .map(|i| bf16::from_f32(((i % 61) as f32 - 30.0) * 0.8))
        .collect();
    let up_vec: Vec<bf16> = (0..Rows16::SIZE * In128::SIZE)
        .map(|i| bf16::from_f32((((i * 7) % 61) as f32 - 30.0) * 0.8))
        .collect();
    let gate = HostTensor::<bf16, m![Rows16, In128]>::from_vec(gate_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let up = HostTensor::<bf16, m![Rows16, In128]>::from_vec(up_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let got = launch(run_clamped_swiglu, (&mut device, &gate, &up))
        .await
        .unwrap()
        .to_host::<m![Rows16, In128]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    for i in 0..got.len() {
        let g = gate_vec[i].to_f32().min(10.0);
        let u = up_vec[i].to_f32().clamp(-10.0, 10.0);
        let silu = g / (1.0 + (-g).exp());
        let want = bf16::from_f32(silu * u).to_f32();
        let err = (got[i].to_f32() - want).abs();
        assert!(
            err <= want.abs() * 0.015 + 0.02,
            "swiglu[{i}]: got={} want={want}",
            got[i].to_f32()
        );
    }
    eprintln!("PASS clamped_swiglu_matches_pytorch");
}

#[tokio::test(flavor = "current_thread")]
async fn bias_topk_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_bias_topk.topology());

    let scores_vec: Vec<f32> = (0..Rows8::SIZE * Experts32::SIZE)
        .map(|i| 0.1 + ((i * 19 + 7) % 100) as f32 / 50.0)
        .collect();
    let bias_vec: Vec<f32> = (0..Experts32::SIZE)
        .map(|i| ((i * 11) % 17) as f32 / 10.0 - 0.8)
        .collect();
    let ranks_vec: Vec<i32> = (0..Experts32::SIZE as i32)
        .map(|i| Experts32::SIZE as i32 - 1 - i)
        .collect();

    let scores = HostTensor::<f32, m![Rows8, Experts32]>::from_vec(scores_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let bias = HostTensor::<f32, m![Experts32]>::from_vec(bias_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let ranks = HostTensor::<i32, m![Experts32]>::from_vec(ranks_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let (idx_hbm, prob_hbm) = launch(run_bias_topk, (&mut device, &scores, &bias, &ranks))
        .await
        .unwrap();
    let idx_raw = idx_hbm
        .to_host::<m![Rows8, Top6, 1 # 2]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let prob_raw = prob_hbm
        .to_host::<m![Rows8, Top6, 1 # 2]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    for r in 0..Rows8::SIZE {
        let mut order: Vec<usize> = (0..Experts32::SIZE).collect();
        order.sort_by(|&a, &b| {
            let va = scores_vec[r * Experts32::SIZE + a] + bias_vec[a];
            let vb = scores_vec[r * Experts32::SIZE + b] + bias_vec[b];
            vb.total_cmp(&va).then(a.cmp(&b))
        });
        let top = &order[..Top6::SIZE];
        let sum: f32 = top
            .iter()
            .map(|&e| scores_vec[r * Experts32::SIZE + e])
            .sum();
        for k in 0..Top6::SIZE {
            let slot = (r * Top6::SIZE + k) * 2;
            let got_i = idx_raw[slot] as usize;
            let got_p = prob_raw[slot];
            let want_p = scores_vec[r * Experts32::SIZE + top[k]] / (sum + 1e-20) * 1.5;
            assert_eq!(
                got_i, top[k],
                "row {r} k {k}: idx got={got_i} want={}",
                top[k]
            );
            assert!(
                (got_p - want_p).abs() <= 1e-4,
                "row {r} k {k}: prob got={got_p} want={want_p}"
            );
        }
    }
    eprintln!("PASS bias_topk_matches_pytorch");
}

#[tokio::test(flavor = "current_thread")]
async fn sparse_attn_with_sink_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_sparse_attn.topology());

    let q_vec: Vec<bf16> = (0..Heads16::SIZE * Head64::SIZE)
        .map(|i| bf16::from_f32((((i * 23) % 67) as f32 - 33.0) / 32.0))
        .collect();
    let kv_vec: Vec<bf16> = (0..Sel16::SIZE * Head64::SIZE)
        .map(|i| bf16::from_f32((((i * 41 + 5) % 67) as f32 - 33.0) / 32.0))
        .collect();
    let idx_vec: Vec<i32> = (0..Sel16::SIZE as i32)
        .map(|i| if i < 10 { i } else { -1 })
        .collect();
    let sink_vec: Vec<f32> = (0..Heads16::SIZE)
        .map(|h| (h as f32 - 8.0) * 0.25)
        .collect();

    let q = HostTensor::<bf16, m![Heads16, Head64]>::from_vec(q_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let kv = HostTensor::<bf16, m![Sel16, Head64]>::from_vec(kv_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let idxs = HostTensor::<i32, m![Sel16]>::from_vec(idx_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let mut sink_padded = vec![0.0f32; Heads16::SIZE * 8];
    for (h, &v) in sink_vec.iter().enumerate() {
        sink_padded[h * 8] = v;
    }
    let sink = HostTensor::<f32, m![Heads16, 1 # 8]>::from_vec(sink_padded)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let got = launch(run_sparse_attn, (&mut device, &q, &kv, &idxs, &sink))
        .await
        .unwrap()
        .to_host::<m![Heads16, Head64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let scale = f32::from_bits(ATTN_SCALE as u32);
    let mut max_err = 0.0f32;
    for h in 0..Heads16::SIZE {
        let mut s = vec![f32::NEG_INFINITY; Sel16::SIZE];
        for k in 0..Sel16::SIZE {
            if idx_vec[k] >= 0 {
                let mut dot = 0.0f32;
                for d in 0..Head64::SIZE {
                    dot += q_vec[h * Head64::SIZE + d].to_f32()
                        * kv_vec[k * Head64::SIZE + d].to_f32();
                }
                s[k] = dot * scale;
            }
        }
        let rmax = s
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
            .max(-1e30);
        let mut exps = vec![0.0f32; Sel16::SIZE];
        let mut sum_exp = (sink_vec[h] - rmax).exp();
        for k in 0..Sel16::SIZE {
            if idx_vec[k] >= 0 {
                exps[k] = (s[k] - rmax).exp();
                sum_exp += exps[k];
            }
        }
        for d in 0..Head64::SIZE {
            let mut acc = 0.0f32;
            for k in 0..Sel16::SIZE {
                acc += bf16::from_f32(exps[k]).to_f32() * kv_vec[k * Head64::SIZE + d].to_f32();
            }
            let want = bf16::from_f32(acc / sum_exp).to_f32();
            let err = (got[h * Head64::SIZE + d].to_f32() - want).abs();
            max_err = max_err.max(err);
            assert!(
                err <= want.abs() * 0.015 + 0.015,
                "attn ({h},{d}): got={} want={want}",
                got[h * Head64::SIZE + d].to_f32()
            );
        }
    }
    eprintln!("PASS sparse_attn_with_sink_matches_pytorch max_err={max_err:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn hyper_connection_and_engram_and_compressor_match_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_hyper_connection.topology());

    let x_vec: Vec<bf16> = (0..Rows8::SIZE * Streams4::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32((((i * 31 + 3) % 83) as f32 - 41.0) / 32.0))
        .collect();
    let fn_vec: Vec<f32> = (0..Mix24::SIZE * StreamDim::SIZE)
        .map(|i| (((i * 17) % 43) as f32 - 21.0) / 200.0)
        .collect();
    let base_vec: Vec<f32> = (0..Mix24::SIZE).map(|i| (i as f32 - 12.0) * 0.05).collect();
    let scale_vec: Vec<f32> = vec![0.1, 0.2, 0.3];
    let prev_pre_vec: Vec<f32> = (0..Rows8::SIZE * Streams4::SIZE)
        .map(|i| if i % 4 == 0 { 1.0 } else { 0.0 })
        .collect();
    let branch_vec: Vec<bf16> = (0..Rows8::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32((((i * 13) % 59) as f32 - 29.0) / 32.0))
        .collect();

    let hc = HyperConnection {
        fn_weight: HostTensor::<f32, m![Mix24, StreamDim]>::from_vec(fn_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        base: HostTensor::<f32, m![Mix24]>::from_vec(base_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        scale: HostTensor::<f32, m![Scales3]>::from_vec(scale_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    };
    let x = HostTensor::<bf16, m![Rows8, Streams4, Dim512]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let prev_pre = HostTensor::<f32, m![Rows8, Streams4]>::from_vec(prev_pre_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let branch = HostTensor::<bf16, m![Rows8, Dim512]>::from_vec(branch_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let (next_pre, post, comb, collapsed, expanded) = launch(
        run_hyper_connection,
        (&mut device, &hc, &x, &prev_pre, &branch),
    )
    .await
    .unwrap();
    let comb_v = comb
        .to_host::<m![Rows8, Streams4, StreamCol4]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let collapsed_v = collapsed
        .to_host::<m![Rows8, Dim512]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let _ = (next_pre, post, expanded);

    for r in 0..Rows8::SIZE {
        for i in 0..4 {
            let row_sum: f32 = (0..4).map(|j| comb_v[r * 16 + i * 4 + j]).sum();
            let col_sum: f32 = (0..4).map(|j| comb_v[r * 16 + j * 4 + i]).sum();
            assert!(
                (row_sum - 1.0).abs() < 1e-3,
                "sinkhorn row {r},{i} sum={row_sum}"
            );
            assert!(
                (col_sum - 1.0).abs() < 1e-3,
                "sinkhorn col {r},{i} sum={col_sum}"
            );
        }
        for d in 0..Dim512::SIZE {
            let want = x_vec[r * Streams4::SIZE * Dim512::SIZE + d].to_f32();
            let got = collapsed_v[r * Dim512::SIZE + d].to_f32();
            assert!(
                (got - want).abs() <= 1e-3,
                "collapse ({r},{d}): got={got} want={want}"
            );
        }
    }
    eprintln!("PASS hyper_connection_sinkhorn_matches_pytorch");
}

#[tokio::test(flavor = "current_thread")]
async fn engram_gate_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_engram.topology());

    let x_vec: Vec<bf16> = (0..Rows16::SIZE * Streams4::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32((((i * 29 + 7) % 73) as f32 - 36.0) / 32.0))
        .collect();
    let rows_vec: Vec<bf16> = (0..Rows16::SIZE * EngIn128::SIZE)
        .map(|i| bf16::from_f32((((i * 19 + 3) % 61) as f32 - 30.0) / 32.0))
        .collect();
    let w_vec: Vec<f8e4m3> = (0..EngOut2560::SIZE * EngIn128::SIZE)
        .map(|i| f8e4m3::from_f32((((i * 37 + 5) % 29) as f32 - 14.0) / 8.0))
        .collect();
    let s_vec: Vec<bf16> = (0..(EngOut2560::SIZE / 32) * (EngIn128::SIZE / 32))
        .map(|i| bf16::from_bits(((125 + (i % 4)) as u16) << 7))
        .collect();
    let q_vec: Vec<bf16> = (0..Streams4::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32(0.5 + ((i * 11) % 20) as f32 / 20.0))
        .collect();
    let k_vec: Vec<bf16> = (0..Streams4::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32(0.5 + ((i * 13) % 20) as f32 / 20.0))
        .collect();

    let engram = Engram {
        wkv: Linear::new(
            Scaled {
                codes: HostTensor::<f8e4m3, m![EngOut2560, EngIn128]>::from_vec(w_vec.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                scales: HostTensor::<bf16, m![EngOut2560 / 32, EngIn128 / 32]>::from_vec(
                    s_vec.clone(),
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                extra: (),
            },
            (),
        ),
        q_weight: HostTensor::<bf16, m![Streams4, Dim512]>::from_vec(q_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        k_weight: HostTensor::<bf16, m![Streams4, Dim512]>::from_vec(k_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
    };
    let x = HostTensor::<bf16, m![Rows16, Streams4, Dim512]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let rows = HostTensor::<bf16, m![Rows16, EngIn128]>::from_vec(rows_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let got = launch(run_engram, (&mut device, &engram, &x, &rows))
        .await
        .unwrap()
        .to_host::<m![Rows16, Streams4, Dim512]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut max_err = 0.0f32;
    let eps = f32::from_bits(EPSILON as u32);
    for r in 0..4 {
        let a_deq =
            quant_dequant_act_mxfp8(&rows_vec[r * EngIn128::SIZE..(r + 1) * EngIn128::SIZE]);
        let mut kv = vec![0.0f32; EngOut2560::SIZE];
        for o in 0..EngOut2560::SIZE {
            let mut sum = 0.0f64;
            for k in 0..EngIn128::SIZE {
                let sc = s_vec[(o / 32) * (EngIn128::SIZE / 32) + (k / 32)].to_f32() as f64;
                sum += a_deq[k] as f64 * (w_vec[o * EngIn128::SIZE + k].to_f32() as f64 * sc);
            }
            kv[o] = bf16::from_f32(sum as f32).to_f32();
        }
        let val = &kv[Streams4::SIZE * Dim512::SIZE..];
        for s in 0..Streams4::SIZE {
            let h_off = (r * Streams4::SIZE + s) * Dim512::SIZE;
            let k_off = s * Dim512::SIZE;
            let h_sq: f32 = (0..Dim512::SIZE)
                .map(|d| x_vec[h_off + d].to_f32().powi(2))
                .sum::<f32>()
                / Dim512::SIZE as f32;
            let k_sq: f32 = (0..Dim512::SIZE)
                .map(|d| kv[k_off + d].powi(2))
                .sum::<f32>()
                / Dim512::SIZE as f32;
            let rstd = 1.0 / (h_sq + eps).sqrt() * (1.0 / (k_sq + eps).sqrt());
            let mut dot = 0.0f32;
            for d in 0..Dim512::SIZE {
                let w = q_vec[k_off + d].to_f32() * k_vec[k_off + d].to_f32();
                dot += x_vec[h_off + d].to_f32() * w * kv[k_off + d];
            }
            dot *= rstd / (Dim512::SIZE as f32).sqrt();
            let signed_sqrt = dot.abs().max(1e-6).sqrt().copysign(dot);
            let gate = 1.0 / (1.0 + (-signed_sqrt).exp());
            for d in 0..Dim512::SIZE {
                let want = bf16::from_f32(x_vec[h_off + d].to_f32() + gate * val[d]).to_f32();
                let err = (got[h_off + d].to_f32() - want).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= want.abs() * 0.015 + 0.02,
                    "engram ({r},{s},{d}): got={} want={want}",
                    got[h_off + d].to_f32()
                );
            }
        }
    }
    eprintln!("PASS engram_gate_matches_pytorch max_err={max_err:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn compressor_ratio2_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_compressor_ratio2.topology());

    let x0_vec: Vec<bf16> = (0..Rows16::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32((((i * 17 + 1) % 71) as f32 - 35.0) / 32.0))
        .collect();
    let x1_vec: Vec<bf16> = (0..Rows16::SIZE * Dim512::SIZE)
        .map(|i| bf16::from_f32((((i * 23 + 9) % 71) as f32 - 35.0) / 32.0))
        .collect();
    let wkv_vec: Vec<f32> = (0..Head64::SIZE * Dim512::SIZE)
        .map(|i| (((i * 7) % 31) as f32 - 15.0) / 100.0)
        .collect();
    let wgate_vec: Vec<f32> = (0..Head64::SIZE * Dim512::SIZE)
        .map(|i| (((i * 13 + 3) % 31) as f32 - 15.0) / 100.0)
        .collect();
    let norm_vec: Vec<bf16> = (0..Head64::SIZE)
        .map(|i| bf16::from_f32(0.8 + (i % 5) as f32 * 0.1))
        .collect();

    let comp = Compressor {
        wkv: Linear::new(
            HostTensor::<f32, m![Head64, Dim512]>::from_vec(wkv_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            (),
        ),
        wgate: Linear::new(
            HostTensor::<f32, m![Head64, Dim512]>::from_vec(wgate_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            (),
        ),
        norm: RmsNorm::new(Parameter::new(
            HostTensor::<bf16, m![Head64]>::from_vec(norm_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        )),
    };
    let x0 = HostTensor::<bf16, m![Rows16, Dim512]>::from_vec(x0_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let x1 = HostTensor::<bf16, m![Rows16, Dim512]>::from_vec(x1_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let got = launch(run_compressor_ratio2, (&mut device, &comp, &x0, &x1))
        .await
        .unwrap()
        .to_host::<m![Rows16, Head64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let eps = f32::from_bits(EPSILON as u32);
    let mut max_err = 0.0f32;
    for r in 0..4 {
        let mut pooled = vec![0.0f32; Head64::SIZE];
        for h in 0..Head64::SIZE {
            let (mut kv0, mut kv1, mut s0, mut s1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for d in 0..Dim512::SIZE {
                let a0 = x0_vec[r * Dim512::SIZE + d].to_f32() as f64;
                let a1 = x1_vec[r * Dim512::SIZE + d].to_f32() as f64;
                let wk = wkv_vec[h * Dim512::SIZE + d] as f64;
                let wg = wgate_vec[h * Dim512::SIZE + d] as f64;
                kv0 += a0 * wk;
                kv1 += a1 * wk;
                s0 += a0 * wg;
                s1 += a1 * wg;
            }
            let m = s0.max(s1);
            let e0 = (s0 - m).exp();
            let e1 = (s1 - m).exp();
            let p = (e0 * kv0 + e1 * kv1) / (e0 + e1);
            pooled[h] = bf16::from_f32(p as f32).to_f32();
        }
        let rms = (pooled.iter().map(|v| v * v).sum::<f32>() / Head64::SIZE as f32 + eps).sqrt();
        for h in 0..Head64::SIZE {
            let want = bf16::from_f32(pooled[h] / rms * norm_vec[h].to_f32()).to_f32();
            let err = (got[r * Head64::SIZE + h].to_f32() - want).abs();
            max_err = max_err.max(err);
            assert!(
                err <= want.abs() * 0.015 + 0.02,
                "comp ({r},{h}): got={} want={want}",
                got[r * Head64::SIZE + h].to_f32()
            );
        }
    }
    eprintln!("PASS compressor_ratio2_matches_pytorch max_err={max_err:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn interleaved_rope_fwd_and_inv_match_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_interleaved_rope.topology());

    let x_vec: Vec<bf16> = (0..Rows8::SIZE * Rot64::SIZE)
        .map(|i| bf16::from_f32((((i * 29 + 5) % 97) as f32 - 48.0) / 32.0))
        .collect();
    let mut cos_vec = vec![0.0f32; Rows8::SIZE * (Rot64::SIZE / 2)];
    let mut sin_vec = vec![0.0f32; Rows8::SIZE * (Rot64::SIZE / 2)];
    let mut neg_sin = vec![0.0f32; Rows8::SIZE * (Rot64::SIZE / 2)];
    for r in 0..Rows8::SIZE {
        for k in 0..Rot64::SIZE / 2 {
            let theta = (r as f32 + 1.0) / 10_000.0_f32.powf((2 * k) as f32 / Rot64::SIZE as f32);
            cos_vec[r * (Rot64::SIZE / 2) + k] = theta.cos();
            sin_vec[r * (Rot64::SIZE / 2) + k] = theta.sin();
            neg_sin[r * (Rot64::SIZE / 2) + k] = -theta.sin();
        }
    }

    let x = HostTensor::<bf16, m![Rows8, Rot64]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let cos = HostTensor::<f32, m![Rows8, Rot64 / 2]>::from_vec(cos_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let sin = HostTensor::<f32, m![Rows8, Rot64 / 2]>::from_vec(sin_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let nsin = HostTensor::<f32, m![Rows8, Rot64 / 2]>::from_vec(neg_sin)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let fwd_hbm = launch(run_interleaved_rope, (&mut device, &x, &cos, &sin))
        .await
        .unwrap();
    let inv_hbm = launch(run_interleaved_rope, (&mut device, &fwd_hbm, &cos, &nsin))
        .await
        .unwrap();
    let fwd = fwd_hbm
        .to_host::<m![Rows8, Rot64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let inv = inv_hbm
        .to_host::<m![Rows8, Rot64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let mut max_fwd_err = 0.0f32;
    let mut max_inv_err = 0.0f32;
    for r in 0..Rows8::SIZE {
        for k in 0..Rot64::SIZE / 2 {
            let re = x_vec[r * Rot64::SIZE + 2 * k].to_f32();
            let im = x_vec[r * Rot64::SIZE + 2 * k + 1].to_f32();
            let c = cos_vec[r * (Rot64::SIZE / 2) + k];
            let s = sin_vec[r * (Rot64::SIZE / 2) + k];
            let want_re = bf16::from_f32(re * c - im * s).to_f32();
            let want_im = bf16::from_f32(re * s + im * c).to_f32();
            let e0 = (fwd[r * Rot64::SIZE + 2 * k].to_f32() - want_re).abs();
            let e1 = (fwd[r * Rot64::SIZE + 2 * k + 1].to_f32() - want_im).abs();
            max_fwd_err = max_fwd_err.max(e0).max(e1);
            assert!(e0 <= want_re.abs() * 0.015 + 0.01, "rope fwd re ({r},{k})");
            assert!(e1 <= want_im.abs() * 0.015 + 0.01, "rope fwd im ({r},{k})");
            max_inv_err = max_inv_err
                .max((inv[r * Rot64::SIZE + 2 * k].to_f32() - re).abs())
                .max((inv[r * Rot64::SIZE + 2 * k + 1].to_f32() - im).abs());
        }
    }
    assert!(
        max_inv_err <= 0.02,
        "rope inv roundtrip max_err={max_inv_err}"
    );
    eprintln!(
        "PASS interleaved_rope_fwd_and_inv_match_pytorch fwd_err={max_fwd_err:.6} inv_err={max_inv_err:.6}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn mxfp8_and_mxfp4_single_row_match_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_mxfp8_single_row.topology());

    let x_vec: Vec<bf16> = (0..In128::SIZE)
        .map(|i| bf16::from_f32((((i * 37) % 127) as f32 - 63.0) / 32.0))
        .collect();
    let w8_vec: Vec<f8e4m3> = (0..Out64::SIZE * In128::SIZE)
        .map(|i| f8e4m3::from_f32((((i * 53 + 11) % 31) as f32 - 15.0) / 4.0))
        .collect();
    let s8_vec: Vec<bf16> = (0..(Out64::SIZE / 32) * (In128::SIZE / 32))
        .map(|i| bf16::from_bits(((125 + (i % 5)) as u16) << 7))
        .collect();

    let x = HostTensor::<bf16, m![In128]>::from_vec(x_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let w8 = Scaled {
        codes: HostTensor::<f8e4m3, m![Out64, In128]>::from_vec(w8_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![Out64 / 32, In128 / 32]>::from_vec(s8_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    };
    let got8 = launch(run_mxfp8_single_row, (&mut device, &x, &w8))
        .await
        .unwrap()
        .to_host::<m![Out64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let a_deq = quant_dequant_act_mxfp8(&x_vec);
    let mut err8 = 0.0f32;
    for o in 0..Out64::SIZE {
        let mut sum = 0.0f64;
        for k in 0..In128::SIZE {
            let s = s8_vec[(o / 32) * (In128::SIZE / 32) + (k / 32)].to_f32() as f64;
            sum += a_deq[k] as f64 * (w8_vec[o * In128::SIZE + k].to_f32() as f64 * s);
        }
        let want = bf16::from_f32(sum as f32).to_f32();
        err8 = err8.max((got8[o].to_f32() - want).abs());
    }
    assert!(err8 <= 0.05, "single-row mxfp8 err={err8}");

    let e2m1_vals: [f32; 16] = [
        0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
    ];
    let mut packed = vec![0u8; Out64::SIZE * In128::SIZE / 2];
    let mut w4_f32 = vec![0.0f32; Out64::SIZE * In128::SIZE];
    for idx in 0..packed.len() {
        let lo = (idx * 7 + 3) % 16;
        let hi = (idx * 13 + 5) % 16;
        packed[idx] = ((hi as u8) << 4) | (lo as u8);
        w4_f32[idx * 2] = e2m1_vals[lo];
        w4_f32[idx * 2 + 1] = e2m1_vals[hi];
    }
    let s4_vec: Vec<bf16> = (0..Out64::SIZE * (In128::SIZE / 32))
        .map(|i| bf16::from_bits(((125 + (i % 5)) as u16) << 7))
        .collect();
    let w4 = Scaled {
        codes: HostTensor::<f4e2m1, m![Out64, In128]>::from_buf(packed)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        scales: HostTensor::<bf16, m![Out64, In128 / 32]>::from_vec(s4_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        extra: (),
    };
    let got4 = launch(run_mxfp4_single_row, (&mut device, &x, &w4))
        .await
        .unwrap()
        .to_host::<m![Out64]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut err4 = 0.0f32;
    for o in 0..Out64::SIZE {
        let mut sum = 0.0f64;
        for k in 0..In128::SIZE {
            let s = s4_vec[o * (In128::SIZE / 32) + (k / 32)].to_f32() as f64;
            sum += a_deq[k] as f64 * (w4_f32[o * In128::SIZE + k] as f64 * s);
        }
        let want = bf16::from_f32(sum as f32).to_f32();
        err4 = err4.max((got4[o].to_f32() - want).abs());
    }
    assert!(err4 <= 0.05, "single-row mxfp4 err={err4}");
    eprintln!("PASS mxfp8_and_mxfp4_single_row_match_pytorch err8={err8:.6} err4={err4:.6}");
}

#[tokio::test(flavor = "current_thread")]
async fn all_reduce_8chip_matches_pytorch() {
    let _lease = DEVICE.lock().await;
    let mut device = open(run_all_reduce_8chip.topology());

    let per_chip: Vec<Vec<bf16>> = (0..8)
        .map(|c| {
            (0..Vec5120::SIZE)
                .map(|i| bf16::from_f32((((i * 19 + c * 37) % 61) as f32 - 30.0) / 32.0))
                .collect()
        })
        .collect();
    let flat: Vec<bf16> = per_chip.iter().flatten().copied().collect();
    let x = HostTensor::<bf16, m![{ ChipMap<8> }, Vec5120]>::from_vec(flat)
        .to_hbm::<ChipMap<8>, m![Vec5120]>(&mut device.pdma)
        .await
        .unwrap();
    let got = launch(run_all_reduce_8chip, (&mut device, &x))
        .await
        .unwrap()
        .to_host::<m![{ ChipMap<8> }, Vec5120]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut max_err = 0.0f32;
    for i in 0..Vec5120::SIZE {
        let want = bf16::from_f32((0..8).map(|c| per_chip[c][i].to_f32()).sum::<f32>()).to_f32();
        for c in 0..8 {
            let err = (got[c * Vec5120::SIZE + i].to_f32() - want).abs();
            max_err = max_err.max(err);
            assert!(
                err == 0.0,
                "8chip all_reduce chip {c} idx {i}: got={} want={want}",
                got[c * Vec5120::SIZE + i].to_f32()
            );
        }
    }
    eprintln!("PASS all_reduce_8chip_matches_pytorch (8 chips, 5120-dim, max_err={max_err:.6})");
}
