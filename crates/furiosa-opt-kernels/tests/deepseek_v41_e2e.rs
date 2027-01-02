//! Full 40-layer 8-chip (`DP8 + EP8`) sequential DeepSeek-V4.1-Flash-1214 verification against
//! the official PyTorch 1:1 Ground-Truth Oracle on real RNGD silicon (`short`, `mid`, `long4k`).

#![feature(register_tool, proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use furiosa_opt_kernels::Module;
use furiosa_opt_kernels::functional::activation::{sigmoid, softplus};
use furiosa_opt_kernels::functional::attention::scaled_dot_product_attention;
use furiosa_opt_kernels::functional::collective::{ChipMap, all_reduce};
use furiosa_opt_kernels::functional::elementwise::{addcmul, cast, mul, sqrt};
use furiosa_opt_kernels::functional::linear::linear;
use furiosa_opt_kernels::functional::normalization::rms_norm;
use furiosa_opt_kernels::functional::quantization::quantize;
use furiosa_opt_kernels::functional::routing::topk;
use furiosa_opt_kernels::functional::shape::reshape;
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
use furiosa_opt_kernels::tensor::layout::Single;
use furiosa_opt_kernels::tensor::quantization::{Quantization, Scaled};
use furiosa_opt_kernels::tensor::{Parameter, hbm, scalar::F32, view};
use furiosa_opt_kernels::tests::open;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use memmap2::Mmap;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokio::sync::Mutex;

static DEVICE: Mutex<()> = Mutex::const_new(());

type Chips = ChipMap<8>;

axes![
    Hidden = 5120,
    Inter = 2304,
    QRank = 1280,
    QWidth = 32_768,
    Heads = 64,
    Head = 512,
    Rot = 64,
    ORank = 1024,
    OWidth = 8192,
    GrpIn = 4096,
    IdxHeads = 32,
    IdxHead = 128,
    IdxQWidth = 4096,
    Experts = 384,
    Local48 = 48,
    Top6 = 6,
    Streams = 4,
    StreamCol = 4,
    StreamHidden = 20_480,
    Mix24 = 24,
    Mix20 = 20,
    Comb16 = 16,
    Scales3 = 3,
    EngIn = 6144,
    EngOut = 25_600,
    Sel640 = 640,
    Tile128 = 128,
    RowsStreams512 = 512,
    RowsStreams4 = 4,
    VocabShard = 16_256
];

type Mxfp8W<In, Out> = Scaled<
    HbmTensor<f8e4m3, Chips, m![Out, In]>,
    HbmTensor<bf16, Chips, m![Out / 32, In / 32]>,
    { Quantization::MXFP8 },
>;

type Mxfp4Table<In, Out> = Scaled<
    HbmTensor<f4e2m1, Chips, m![Local48, Out, In]>,
    HbmTensor<bf16, Chips, m![Local48, Out, In / 32]>,
    { Quantization::MXFP4 },
>;

type Hc8 = HyperConnection<
    HbmTensor<f32, Chips, m![Mix24, StreamHidden]>,
    HbmTensor<f32, Chips, m![Mix24]>,
    HbmTensor<f32, Chips, m![Scales3]>,
>;

type Engram8 = Engram<Linear<Mxfp8W<EngIn, EngOut>>, HbmTensor<bf16, Chips, m![Streams, Hidden]>>;

type Norm8<W> = RmsNorm<
    W,
    F32<EPSILON>,
    Chips,
    Parameter<m![W], Chips, HbmTensor<bf16, Chips, m![W]>>,
    EPSILON,
>;

type CompR2 = Compressor<
    Linear<HbmTensor<f32, Chips, m![Head, Hidden]>>,
    Linear<HbmTensor<f32, Chips, m![Head, Hidden]>>,
    Norm8<Head>,
>;

#[device(chip = 8)]
fn k_engram_128(
    device: &mut Device,
    engram: &Engram8,
    x: &HbmTensor<bf16, Chips, m![Tile128, Streams, Hidden]>,
    rows: &HbmTensor<bf16, Chips, m![Tile128, EngIn]>,
) -> HbmTensor<bf16, Chips, m![Tile128, Streams, Hidden]> {
    engram.forward(
        device,
        (
            x,
            rows,
            F32::<EPSILON>,
            F32::<ENGRAM_CLAMP>,
            PhantomData::<(StreamHidden, RowsStreams512)>,
        ),
    )
}

#[device(chip = 8)]
fn k_engram_1(
    device: &mut Device,
    engram: &Engram8,
    x: &HbmTensor<bf16, Chips, m![Single, Streams, Hidden]>,
    rows: &HbmTensor<bf16, Chips, m![Single, EngIn]>,
) -> HbmTensor<bf16, Chips, m![Single, Streams, Hidden]> {
    let rows_1d = view::alias::<m![EngIn], _, _, _>(rows);
    let kv_1d = linear(&mut *device, (&*rows_1d, &engram.wkv.weight, &()));
    let kv = view::alias::<m![Single, EngOut], _, _, _>(&kv_1d);
    let (key_flat, value): (
        HbmTensor<bf16, Chips, m![Single, StreamHidden]>,
        HbmTensor<bf16, Chips, m![Single, Hidden]>,
    ) = reshape(&mut *device, (&*kv, PhantomData::<Hidden>));
    let h_rows: HbmTensor<bf16, Chips, m![RowsStreams4, Hidden]> = reshape(&mut *device, x);
    let h_f32: HbmTensor<f32, Chips, m![RowsStreams4, Hidden]> = cast(&mut *device, &h_rows);
    let h_norm_rows = rms_norm(&mut *device, (&h_f32, (), F32::<EPSILON>));
    let h_norm: HbmTensor<f32, Chips, m![Single, Streams, Hidden]> =
        reshape(&mut *device, h_norm_rows);

    let k_rows: HbmTensor<bf16, Chips, m![RowsStreams4, Hidden]> = reshape(&mut *device, key_flat);
    let k_f32: HbmTensor<f32, Chips, m![RowsStreams4, Hidden]> = cast(&mut *device, &k_rows);
    let k_norm_rows = rms_norm(&mut *device, (&k_f32, (), F32::<EPSILON>));
    let k_norm: HbmTensor<f32, Chips, m![Single, Streams, Hidden]> =
        reshape(&mut *device, k_norm_rows);

    let q_f32: HbmTensor<f32, Chips, m![Streams, Hidden]> = cast(&mut *device, &engram.q_weight);
    let kw_f32: HbmTensor<f32, Chips, m![Streams, Hidden]> = cast(&mut *device, &engram.k_weight);
    let qk_w = mul(&mut *device, (&q_f32, &kw_f32));
    let dot = linear(&mut *device, (&h_norm, &k_norm, &qk_w));
    let gate = sigmoid(&mut *device, (&dot, F32::<ENGRAM_CLAMP>));
    addcmul(device, (x, &gate, &value))
}

#[device(chip = 8)]
fn k_hc_pre_128(
    device: &mut Device,
    hc: &Hc8,
    norm_w: &HbmTensor<bf16, Chips, m![Hidden]>,
    x: &HbmTensor<bf16, Chips, m![Tile128, Streams, Hidden]>,
    prev_pre: &HbmTensor<f32, Chips, m![Tile128, Streams]>,
) -> (
    HbmTensor<f32, Chips, m![Tile128, Streams]>,
    HbmTensor<f32, Chips, m![Tile128, Streams]>,
    HbmTensor<f32, Chips, m![Tile128, Streams, StreamCol]>,
    HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
) {
    let (next_pre, post, comb) = hc.forward(
        &mut *device,
        (
            x,
            F32::<EPSILON>,
            F32::<HC_EPSILON>,
            [(); HC_SINKHORN_ITERS],
            PhantomData::<(StreamCol, Mix20, Comb16)>,
        ),
    );
    let collapsed = HyperConnection::<(), (), ()>::collapse(&mut *device, prev_pre, x);
    let normed = rms_norm(device, (&collapsed, norm_w, F32::<EPSILON>));
    (next_pre, post, comb, normed)
}

#[device(chip = 8)]
fn k_hc_expand_128(
    device: &mut Device,
    comb: &HbmTensor<f32, Chips, m![Tile128, Streams, StreamCol]>,
    residual: &HbmTensor<bf16, Chips, m![Tile128, Streams, Hidden]>,
    post: &HbmTensor<f32, Chips, m![Tile128, Streams]>,
    branch: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Tile128, Streams, Hidden]> {
    HyperConnection::<(), (), ()>::expand(device, comb, residual, post, branch)
}

#[device(chip = 8)]
fn k_hc_expand_1(
    device: &mut Device,
    comb: &HbmTensor<f32, Chips, m![Single, Streams, StreamCol]>,
    residual: &HbmTensor<bf16, Chips, m![Single, Streams, Hidden]>,
    post: &HbmTensor<f32, Chips, m![Single, Streams]>,
    branch: &HbmTensor<bf16, Chips, m![Hidden]>,
) -> HbmTensor<bf16, Chips, m![Single, Streams, Hidden]> {
    let b2d = view::alias::<m![Single, Hidden], _, _, _>(branch);
    HyperConnection::<(), (), ()>::expand(device, comb, residual, post, &*b2d)
}

#[device(chip = 8)]
fn k_qkv_128(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    wq_a: &Mxfp8W<Hidden, QRank>,
    q_norm: &HbmTensor<bf16, Chips, m![QRank]>,
    wq_b: &Mxfp8W<QRank, QWidth>,
    wkv: &Mxfp8W<Hidden, Head>,
    kv_norm: &HbmTensor<bf16, Chips, m![Head]>,
) -> (
    HbmTensor<bf16, Chips, m![Tile128, QRank]>,
    HbmTensor<bf16, Chips, m![Tile128, QWidth]>,
    HbmTensor<bf16, Chips, m![Tile128, Head]>,
) {
    let qa = linear(&mut *device, (x, wq_a, &()));
    let qr = rms_norm(&mut *device, (&qa, q_norm, F32::<EPSILON>));
    let q = linear(&mut *device, (&qr, wq_b, &()));
    let kv_raw = linear(&mut *device, (x, wkv, &()));
    let kv = rms_norm(device, (&kv_raw, kv_norm, F32::<EPSILON>));
    (qr, q, kv)
}

#[device(chip = 8)]
fn k_qkv_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
    wq_a: &Mxfp8W<Hidden, QRank>,
    q_norm: &HbmTensor<bf16, Chips, m![QRank]>,
    wq_b: &Mxfp8W<QRank, QWidth>,
    wkv: &Mxfp8W<Hidden, Head>,
    kv_norm: &HbmTensor<bf16, Chips, m![Head]>,
) -> (
    HbmTensor<bf16, Chips, m![QRank]>,
    HbmTensor<bf16, Chips, m![QWidth]>,
    HbmTensor<bf16, Chips, m![Head]>,
) {
    let qa = linear(&mut *device, (x, wq_a, &()));
    let qr = rms_norm(&mut *device, (&qa, q_norm, F32::<EPSILON>));
    let q = linear(&mut *device, (&qr, wq_b, &()));
    let kv_raw = linear(&mut *device, (x, wkv, &()));
    let kv = rms_norm(device, (&kv_raw, kv_norm, F32::<EPSILON>));
    (qr, q, kv)
}

#[device(chip = 8)]
fn k_rope_64(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Heads, Rot]>,
    cos: &HbmTensor<f32, Chips, m![Heads, Rot / 2]>,
    sin: &HbmTensor<f32, Chips, m![Heads, Rot / 2]>,
) -> HbmTensor<bf16, Chips, m![Heads, Rot]> {
    mul(device, (x, cos, sin))
}

#[device(chip = 8)]
fn k_quant_fp8_512_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Single, Head]>,
) -> HbmTensor<bf16, Chips, m![Single, Head]> {
    quantize(device, (x, [(); 32]))
}

#[device(chip = 8)]
fn k_quant_fp4_16_512_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Single, Head]>,
) -> HbmTensor<bf16, Chips, m![Single, Head]> {
    quantize(device, (x, [(); 16]))
}

#[device(chip = 8)]
fn k_sparse_attn_640(
    device: &mut Device,
    q: &HbmTensor<bf16, Chips, m![Heads, Head]>,
    kv: &HbmTensor<bf16, Chips, m![Sel640, Head]>,
    idxs: &HbmTensor<i32, Chips, m![Sel640]>,
    sink: &HbmTensor<f32, Chips, m![Heads, 1 # 8]>,
) -> HbmTensor<bf16, Chips, m![Heads, Head]> {
    scaled_dot_product_attention(device, (q, kv, idxs, sink, F32::<ATTN_SCALE>))
}

#[device(chip = 8)]
fn k_wo_group_1(
    device: &mut Device,
    o_grp: &HbmTensor<bf16, Chips, m![GrpIn]>,
    wo_a_grp: &Mxfp8W<GrpIn, ORank>,
) -> HbmTensor<bf16, Chips, m![ORank]> {
    linear(device, (o_grp, wo_a_grp, &()))
}

#[device(chip = 8)]
fn k_wo_b_1(
    device: &mut Device,
    o: &HbmTensor<bf16, Chips, m![OWidth]>,
    wo_b: &Mxfp8W<OWidth, Hidden>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    linear(device, (o, wo_b, &()))
}

#[device(chip = 8)]
fn k_wo_group_128(
    device: &mut Device,
    o_grp: &HbmTensor<bf16, Chips, m![Tile128, GrpIn]>,
    wo_a_grp: &Mxfp8W<GrpIn, ORank>,
) -> HbmTensor<bf16, Chips, m![Tile128, ORank]> {
    linear(device, (o_grp, wo_a_grp, &()))
}

#[device(chip = 8)]
fn k_wo_b_128(
    device: &mut Device,
    o: &HbmTensor<bf16, Chips, m![Tile128, OWidth]>,
    wo_b: &Mxfp8W<OWidth, Hidden>,
) -> HbmTensor<bf16, Chips, m![Tile128, Hidden]> {
    linear(device, (o, wo_b, &()))
}

#[device(chip = 8)]
fn k_comp_r2_128(
    device: &mut Device,
    comp: &CompR2,
    x0: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    x1: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
) -> HbmTensor<bf16, Chips, m![Tile128, Head]> {
    comp.forward(device, (x0, x1))
}

#[device(chip = 8)]
fn k_comp_r1_128(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    wkv: &HbmTensor<bf16, Chips, m![Head, Hidden]>,
    norm: &HbmTensor<bf16, Chips, m![Head]>,
) -> HbmTensor<bf16, Chips, m![Tile128, Head]> {
    let mut kv: HbmTensor<bf16, Chips, m![Tile128, Head]> = hbm();
    linear(&mut *device, (x, wkv, &(), &mut kv));
    rms_norm(device, (&kv, norm, F32::<EPSILON>))
}

#[device(chip = 8)]
fn k_comp_r1_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
    wkv: &HbmTensor<bf16, Chips, m![Head, Hidden]>,
    norm: &HbmTensor<bf16, Chips, m![Head]>,
) -> HbmTensor<bf16, Chips, m![Head]> {
    let kv = linear(&mut *device, (x, wkv, &()));
    rms_norm(device, (&kv, norm, F32::<EPSILON>))
}

#[device(chip = 8)]
fn k_idx_q_128(
    device: &mut Device,
    qr: &HbmTensor<bf16, Chips, m![Tile128, QRank]>,
    wq_b: &Mxfp8W<QRank, IdxQWidth>,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    w_proj: &HbmTensor<f32, Chips, m![IdxHeads, Hidden]>,
) -> (
    HbmTensor<bf16, Chips, m![Tile128, IdxQWidth]>,
    HbmTensor<f32, Chips, m![Tile128, IdxHeads]>,
) {
    let q = linear(&mut *device, (qr, wq_b, &()));
    let x_f32: HbmTensor<f32, Chips, m![Tile128, Hidden]> = cast(&mut *device, x);
    let w = linear(device, (&x_f32, w_proj, &()));
    (q, w)
}

#[device(chip = 8)]
fn k_idx_q_1(
    device: &mut Device,
    qr: &HbmTensor<bf16, Chips, m![QRank]>,
    wq_b: &Mxfp8W<QRank, IdxQWidth>,
    x: &HbmTensor<bf16, Chips, m![Single, Hidden]>,
    w_proj: &HbmTensor<f32, Chips, m![IdxHeads, Hidden]>,
) -> (
    HbmTensor<bf16, Chips, m![IdxQWidth]>,
    HbmTensor<f32, Chips, m![Single, IdxHeads]>,
) {
    let q = linear(&mut *device, (qr, wq_b, &()));
    let x_f32: HbmTensor<f32, Chips, m![Single, Hidden]> = cast(&mut *device, x);
    let w = linear(device, (&x_f32, w_proj, &()));
    (q, w)
}

#[device(chip = 8)]
fn k_router_128(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    w: &HbmTensor<f32, Chips, m![Experts, Hidden]>,
    bias: &HbmTensor<f32, Chips, m![Experts]>,
    ranks: &HbmTensor<i32, Chips, m![Experts]>,
) -> (
    HbmTensor<i32, Chips, m![Tile128, Top6, 1 # 2]>,
    HbmTensor<f32, Chips, m![Tile128, Top6, 1 # 2]>,
) {
    let x_f32: HbmTensor<f32, Chips, m![Tile128, Hidden]> = cast(&mut *device, x);
    let logits = linear(&mut *device, (&x_f32, w, &()));
    let sp = softplus(&mut *device, &logits);
    let scores = sqrt(&mut *device, &sp);
    topk::<Top6, _>(device, (&scores, bias, ranks, F32::<ROUTE_SCALE>))
}

#[device(chip = 8)]
fn k_router_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Single, Hidden]>,
    w: &HbmTensor<f32, Chips, m![Experts, Hidden]>,
    bias: &HbmTensor<f32, Chips, m![Experts]>,
    ranks: &HbmTensor<i32, Chips, m![Experts]>,
) -> (
    HbmTensor<i32, Chips, m![Single, Top6, 1 # 2]>,
    HbmTensor<f32, Chips, m![Single, Top6, 1 # 2]>,
) {
    let x_f32: HbmTensor<f32, Chips, m![Single, Hidden]> = cast(&mut *device, x);
    let logits = linear(&mut *device, (&x_f32, w, &()));
    let sp = softplus(&mut *device, &logits);
    let scores = sqrt(&mut *device, &sp);
    topk::<Top6, _>(device, (&scores, bias, ranks, F32::<ROUTE_SCALE>))
}

#[device(chip = 8)]
fn k_shared_128(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    w1: &Mxfp8W<Hidden, Inter>,
    w3: &Mxfp8W<Hidden, Inter>,
    w2: &Mxfp8W<Inter, Hidden>,
) -> HbmTensor<bf16, Chips, m![Tile128, Hidden]> {
    let g = linear(&mut *device, (x, w1, &()));
    let u = linear(&mut *device, (x, w3, &()));
    let mid = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    linear(device, (&mid, w2, &()))
}

#[device(chip = 8)]
fn k_shared_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
    w1: &Mxfp8W<Hidden, Inter>,
    w3: &Mxfp8W<Hidden, Inter>,
    w2: &Mxfp8W<Inter, Hidden>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    let g = linear(&mut *device, (x, w1, &()));
    let u = linear(&mut *device, (x, w3, &()));
    let mid = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    linear(device, (&mid, w2, &()))
}

#[device(chip = 8)]
fn k_expert_mxfp4_128(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Tile128, Hidden]>,
    scale_mid: &HbmTensor<bf16, Chips, m![Tile128, Inter]>,
    w1_c: &HbmTensor<f4e2m1, Chips, m![Inter, Hidden]>,
    w1_s: &HbmTensor<bf16, Chips, m![Inter, Hidden / 32]>,
    w3_c: &HbmTensor<f4e2m1, Chips, m![Inter, Hidden]>,
    w3_s: &HbmTensor<bf16, Chips, m![Inter, Hidden / 32]>,
    w2_c: &HbmTensor<f4e2m1, Chips, m![Hidden, Inter]>,
    w2_s: &HbmTensor<bf16, Chips, m![Hidden, Inter / 32]>,
) -> HbmTensor<bf16, Chips, m![Tile128, Hidden]> {
    let sw1 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w1_c,
        scales: w1_s,
        extra: (),
    };
    let sw3 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w3_c,
        scales: w3_s,
        extra: (),
    };
    let sw2 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w2_c,
        scales: w2_s,
        extra: (),
    };
    let g = linear(&mut *device, (x, &sw1, &()));
    let u = linear(&mut *device, (x, &sw3, &()));
    let mid = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    let weighted = mul(&mut *device, (&mid, scale_mid));
    linear(device, (&weighted, &sw2, &()))
}

#[device(chip = 8)]
fn k_expert_mxfp4_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Hidden]>,
    scale_mid: &HbmTensor<bf16, Chips, m![Inter]>,
    w1_c: &HbmTensor<f4e2m1, Chips, m![Inter, Hidden]>,
    w1_s: &HbmTensor<bf16, Chips, m![Inter, Hidden / 32]>,
    w3_c: &HbmTensor<f4e2m1, Chips, m![Inter, Hidden]>,
    w3_s: &HbmTensor<bf16, Chips, m![Inter, Hidden / 32]>,
    w2_c: &HbmTensor<f4e2m1, Chips, m![Hidden, Inter]>,
    w2_s: &HbmTensor<bf16, Chips, m![Hidden, Inter / 32]>,
) -> HbmTensor<bf16, Chips, m![Hidden]> {
    let sw1 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w1_c,
        scales: w1_s,
        extra: (),
    };
    let sw3 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w3_c,
        scales: w3_s,
        extra: (),
    };
    let sw2 = Scaled::<_, _, { Quantization::MXFP4 }> {
        codes: w2_c,
        scales: w2_s,
        extra: (),
    };
    let g = linear(&mut *device, (x, &sw1, &()));
    let u = linear(&mut *device, (x, &sw3, &()));
    let mid = SwiGlu.forward(
        &mut *device,
        (&g, &u, F32::<SWIGLU_LOWER>, F32::<SWIGLU_UPPER>),
    );
    let weighted = mul(&mut *device, (&mid, scale_mid));
    let partial = linear(&mut *device, (&weighted, &sw2, &()));
    all_reduce(device, &partial)
}

#[device(chip = 8)]
fn k_final_head_1(
    device: &mut Device,
    x: &HbmTensor<bf16, Chips, m![Single, Streams, Hidden]>,
    pre_mix: &HbmTensor<f32, Chips, m![Single, Streams]>,
    norm_w: &HbmTensor<bf16, Chips, m![Hidden]>,
    head_w: &HbmTensor<bf16, Chips, m![VocabShard, Hidden]>,
) -> HbmTensor<f32, Chips, m![VocabShard]> {
    let collapsed = HyperConnection::<(), (), ()>::collapse(&mut *device, pre_mix, x);
    let flat = view::alias::<m![Hidden], _, _, _>(&collapsed);
    let normed = rms_norm(&mut *device, (&*flat, norm_w, F32::<EPSILON>));
    linear(device, (normed.view(), head_w, &()))
}

struct TensorLoc {
    shard: usize,
    start: usize,
    end: usize,
    dtype: String,
}

struct SafetensorsDir {
    mmaps: Vec<Mmap>,
    data_offsets: Vec<usize>,
    index: HashMap<String, TensorLoc>,
}

impl SafetensorsDir {
    fn open(dir: &Path) -> Self {
        let idx_val: Value = serde_json::from_str(
            &std::fs::read_to_string(dir.join("model.safetensors.index.json"))
                .expect("read model.safetensors.index.json"),
        )
        .expect("parse index json");
        let wmap = idx_val["weight_map"].as_object().expect("weight_map");
        let mut shard_names: Vec<String> = wmap
            .values()
            .map(|v| v.as_str().unwrap().to_string())
            .collect();
        shard_names.sort();
        shard_names.dedup();
        let mut mmaps = Vec::with_capacity(shard_names.len());
        let mut data_offsets = Vec::with_capacity(shard_names.len());
        let mut index = HashMap::new();
        for (sid, sname) in shard_names.iter().enumerate() {
            let file = File::open(dir.join(sname)).expect("open shard");
            let mmap = unsafe { Mmap::map(&file).expect("mmap shard") };
            let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let hdr: Value = serde_json::from_slice(&mmap[8..8 + hlen]).expect("header json");
            let base = 8 + hlen;
            for (k, v) in hdr.as_object().unwrap() {
                if k == "__metadata__" {
                    continue;
                }
                let offs = v["data_offsets"].as_array().unwrap();
                let start = offs[0].as_u64().unwrap() as usize;
                let end = offs[1].as_u64().unwrap() as usize;
                let dtype = v["dtype"].as_str().unwrap().to_string();
                index.insert(
                    k.clone(),
                    TensorLoc {
                        shard: sid,
                        start,
                        end,
                        dtype,
                    },
                );
            }
            mmaps.push(mmap);
            data_offsets.push(base);
        }
        Self {
            mmaps,
            data_offsets,
            index,
        }
    }

    fn bytes(&self, name: &str) -> &[u8] {
        let loc = self
            .index
            .get(name)
            .unwrap_or_else(|| panic!("missing tensor {name}"));
        let base = self.data_offsets[loc.shard];
        &self.mmaps[loc.shard][base + loc.start..base + loc.end]
    }

    fn bf16_vec(&self, name: &str) -> Vec<bf16> {
        let raw = self.bytes(name);
        raw.chunks_exact(2)
            .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
            .collect()
    }

    fn f32_vec(&self, name: &str) -> Vec<f32> {
        let loc = &self.index[name];
        let raw = self.bytes(name);
        match loc.dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect(),
            other => panic!("unexpected dtype {other} for {name}"),
        }
    }

    fn ue8m0_to_bf16_bytes(raw: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(raw.len() * 2);
        for &b in raw {
            out.extend_from_slice(&(u16::from(b) << 7).to_le_bytes());
        }
        out
    }
}

async fn upload_repl_bf16<E: M>(device: &mut Device, vals: &[bf16]) -> HbmTensor<bf16, Chips, E> {
    let mut rep = Vec::with_capacity(vals.len() * 8);
    for _ in 0..8 {
        rep.extend_from_slice(vals);
    }
    HostTensor::<bf16, m![{ Chips }, { E }]>::from_vec(rep)
        .to_hbm::<Chips, E>(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_repl_f32<E: M>(device: &mut Device, vals: &[f32]) -> HbmTensor<f32, Chips, E> {
    let mut rep = Vec::with_capacity(vals.len() * 8);
    for _ in 0..8 {
        rep.extend_from_slice(vals);
    }
    HostTensor::<f32, m![{ Chips }, { E }]>::from_vec(rep)
        .to_hbm::<Chips, E>(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_repl_mxfp8<In: AxisName, Out: AxisName>(
    device: &mut Device,
    store: &SafetensorsDir,
    prefix: &str,
) -> Mxfp8W<In, Out> {
    let w_raw = store.bytes(&format!("{prefix}.weight"));
    let s_raw = SafetensorsDir::ue8m0_to_bf16_bytes(store.bytes(&format!("{prefix}.scale")));
    let mut w_rep = Vec::with_capacity(w_raw.len() * 8);
    let mut s_rep = Vec::with_capacity(s_raw.len() * 8);
    for _ in 0..8 {
        w_rep.extend_from_slice(w_raw);
        s_rep.extend_from_slice(&s_raw);
    }
    let codes = HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_buf(w_rep)
        .to_hbm::<Chips, m![Out, In]>(&mut device.pdma)
        .await
        .unwrap();
    let scales = HostTensor::<bf16, m![{ Chips }, Out / 32, In / 32]>::from_buf(s_rep)
        .to_hbm::<Chips, m![Out / 32, In / 32]>(&mut device.pdma)
        .await
        .unwrap();
    Scaled {
        codes,
        scales,
        extra: (),
    }
}

async fn upload_ep8_mxfp4_table<In: AxisName, Out: AxisName>(
    device: &mut Device,
    store: &SafetensorsDir,
    layer: usize,
    proj: &str,
) -> Mxfp4Table<In, Out> {
    let per_e_w = Out::SIZE * In::SIZE / 2;
    let per_e_s = Out::SIZE * (In::SIZE / 32) * 2;
    let mut w_buf = Vec::with_capacity(384 * per_e_w);
    let mut s_buf = Vec::with_capacity(384 * per_e_s);
    for eid in 0..384 {
        let p = format!("layers.{layer}.ffn.experts.{eid}.{proj}");
        w_buf.extend_from_slice(store.bytes(&format!("{p}.weight")));
        s_buf.extend_from_slice(&SafetensorsDir::ue8m0_to_bf16_bytes(
            store.bytes(&format!("{p}.scale")),
        ));
    }
    let codes = HostTensor::<f4e2m1, m![{ Chips }, Local48, Out, In]>::from_buf(w_buf)
        .to_hbm::<Chips, m![Local48, Out, In]>(&mut device.pdma)
        .await
        .unwrap();
    let scales = HostTensor::<bf16, m![{ Chips }, Local48, Out, In / 32]>::from_buf(s_buf)
        .to_hbm::<Chips, m![Local48, Out, In / 32]>(&mut device.pdma)
        .await
        .unwrap();
    Scaled {
        codes,
        scales,
        extra: (),
    }
}

const ENGRAM_PRIMES: [[[i64; 8]; 3]; 2] = [
    [
        [
            16_000_057, 16_000_079, 16_000_081, 16_000_097, 16_000_121, 16_000_129, 16_000_133,
            16_000_183,
        ],
        [
            16_000_189, 16_000_207, 16_000_211, 16_000_253, 16_000_277, 16_000_289, 16_000_307,
            16_000_321,
        ],
        [
            16_000_339, 16_000_381, 16_000_393, 16_000_399, 16_000_403, 16_000_409, 16_000_447,
            16_000_463,
        ],
    ],
    [
        [
            16_000_477, 16_000_487, 16_000_499, 16_000_507, 16_000_511, 16_000_573, 16_000_609,
            16_000_627,
        ],
        [
            16_000_667, 16_000_669, 16_000_693, 16_000_697, 16_000_711, 16_000_729, 16_000_759,
            16_000_769,
        ],
        [
            16_000_781, 16_000_799, 16_000_813, 16_000_819, 16_000_841, 16_000_877, 16_000_879,
            16_000_889,
        ],
    ],
];

const ENGRAM_MULTS: [[i64; 4]; 2] = [
    [
        76_632_096_046_245,
        4_839_876_093_313,
        35_959_672_319_349,
        73_987_337_458_391,
    ],
    [
        67_716_810_739_261,
        51_510_806_800_915,
        30_921_347_202_721,
        82_619_226_485_591,
    ],
];

fn engram_hashes_for_pos(
    layer_idx: usize,
    full_ids: &[i32],
    vocab_map: &[i32],
    pos: usize,
) -> [i64; 24] {
    let mut win = [0i64; 4];
    for shift in 0..4 {
        win[shift] = if pos >= shift {
            vocab_map[full_ids[pos - shift] as usize] as i64
        } else {
            2
        };
    }
    let mut offsets = [0i64; 24];
    let mut acc = 0i64;
    for c in 0..24 {
        offsets[c] = acc;
        acc += ENGRAM_PRIMES[layer_idx][c / 8][c % 8];
    }
    let mut rolling = win[0].wrapping_mul(ENGRAM_MULTS[layer_idx][0]);
    let mut out = [0i64; 24];
    for ng in 1..4 {
        rolling ^= win[ng].wrapping_mul(ENGRAM_MULTS[layer_idx][ng]);
        for h in 0..8 {
            let p = ENGRAM_PRIMES[layer_idx][ng - 1][h];
            out[(ng - 1) * 8 + h] = rolling.rem_euclid(p) + offsets[(ng - 1) * 8 + h];
        }
    }
    out
}

fn gather_engram_row_bf16(store: &SafetensorsDir, layer: usize, hashes: &[i64; 24]) -> Vec<bf16> {
    let w = store.bytes(&format!("layers.{layer}.engram.embed.weight"));
    let s = store.bytes(&format!("layers.{layer}.engram.embed.scale"));
    let mut out = vec![bf16::from_f32(0.0); 24 * 256];
    for (ci, &row) in hashes.iter().enumerate() {
        let r = row as usize;
        let wr = &w[r * 256..(r + 1) * 256];
        let sr = &s[r * 8..(r + 1) * 8];
        for g in 0..8 {
            let sc = f32::from_bits(u32::from(sr[g]) << 23);
            for k in 0..32 {
                let v = f8e4m3::from_le_bytes(&[wr[g * 32 + k]]).to_f32() * sc;
                out[ci * 256 + g * 32 + k] = bf16::from_f32(v);
            }
        }
    }
    out
}

fn precompute_rope(max_len: usize, base: f32, yarn: bool) -> (Vec<[f32; 32]>, Vec<[f32; 32]>) {
    let dim = 64usize;
    let mut freqs = [0.0f32; 32];
    for i in 0..32 {
        freqs[i] = 1.0 / base.powf((2 * i) as f32 / dim as f32);
    }
    if yarn {
        let orig = 65_536.0f32;
        let factor = 16.0f32;
        let corr = |rot: f32| {
            dim as f32 * (orig / (rot * 2.0 * std::f32::consts::PI)).ln() / (2.0 * base.ln())
        };
        let low = corr(32.0).floor().max(0.0);
        let high = corr(1.0).ceil().min((dim - 1) as f32);
        for i in 0..32 {
            let ramp = ((i as f32 - low) / (high - low).max(1e-3)).clamp(0.0, 1.0);
            let smooth = 1.0 - ramp;
            freqs[i] = freqs[i] / factor * (1.0 - smooth) + freqs[i] * smooth;
        }
    }
    let mut cos_tbl = vec![[0.0f32; 32]; max_len];
    let mut sin_tbl = vec![[0.0f32; 32]; max_len];
    for pos in 0..max_len {
        for i in 0..32 {
            let ang = (pos as f32) * freqs[i];
            cos_tbl[pos][i] = ang.cos();
            sin_tbl[pos][i] = ang.sin();
        }
    }
    (cos_tbl, sin_tbl)
}

fn apply_rope_host_interleaved(vec: &mut [bf16], cos: &[f32; 32], sin: &[f32; 32], inverse: bool) {
    let off = vec.len() - 64;
    let sign = if inverse { -1.0f32 } else { 1.0f32 };
    for k in 0..32 {
        let re = vec[off + 2 * k].to_f32();
        let im = vec[off + 2 * k + 1].to_f32();
        let c = cos[k];
        let s = sin[k] * sign;
        vec[off + 2 * k] = bf16::from_f32(re * c - im * s);
        vec[off + 2 * k + 1] = bf16::from_f32(re * s + im * c);
    }
}

fn fp4_quant_dequant_1x32_host(vec: &mut [bf16]) {
    let e2m1 = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for chunk in vec.chunks_exact_mut(32) {
        let amax = chunk
            .iter()
            .map(|v| v.to_f32().abs())
            .fold(0.0f32, f32::max)
            .max(6.0 * f32::MIN_POSITIVE);
        let raw = amax / 6.0;
        let sc = f32::from_bits((raw.to_bits() + 0x007f_ffff) & 0xff80_0000);
        for v in chunk.iter_mut() {
            let x = (v.to_f32() / sc).clamp(-6.0, 6.0);
            let a = x.abs();
            let q: f32 = if a < 0.25 {
                0.0
            } else if a <= 0.75 {
                0.5
            } else if a < 1.25 {
                1.0
            } else if a <= 1.75 {
                1.5
            } else if a < 2.5 {
                2.0
            } else if a <= 3.5 {
                3.0
            } else if a < 5.0 {
                4.0
            } else {
                6.0
            };
            let _ = e2m1;
            *v = bf16::from_f32(q.copysign(x) * sc);
        }
    }
}

struct LayerWeights {
    engram: Option<Engram8>,
    hc_attn: Hc8,
    attn_norm: HbmTensor<bf16, Chips, m![Hidden]>,
    attn_sink: HbmTensor<f32, Chips, m![Heads, 1 # 8]>,
    wq_a: Mxfp8W<Hidden, QRank>,
    q_norm: HbmTensor<bf16, Chips, m![QRank]>,
    wq_b: Mxfp8W<QRank, QWidth>,
    wkv: Mxfp8W<Hidden, Head>,
    kv_norm: HbmTensor<bf16, Chips, m![Head]>,
    wo_a_groups: Vec<Mxfp8W<GrpIn, ORank>>,
    wo_b: Mxfp8W<OWidth, Hidden>,
    comp_r2: Option<(CompR2, Vec<f32>, Vec<f32>, Vec<bf16>)>,
    comp_r1: Option<(
        HbmTensor<bf16, Chips, m![Head, Hidden]>,
        HbmTensor<bf16, Chips, m![Head]>,
    )>,
    idx_wq_b: Option<Mxfp8W<QRank, IdxQWidth>>,
    idx_w_proj: Option<HbmTensor<f32, Chips, m![IdxHeads, Hidden]>>,
    idx_wk: Option<(Vec<f32>, Vec<f32>)>,
    hc_ffn: Hc8,
    ffn_norm: HbmTensor<bf16, Chips, m![Hidden]>,
    gate_w: HbmTensor<f32, Chips, m![Experts, Hidden]>,
    gate_bias: HbmTensor<f32, Chips, m![Experts]>,
    shared_w1: Mxfp8W<Hidden, Inter>,
    shared_w3: Mxfp8W<Hidden, Inter>,
    shared_w2: Mxfp8W<Inter, Hidden>,
    routed_w1: Mxfp4Table<Hidden, Inter>,
    routed_w3: Mxfp4Table<Hidden, Inter>,
    routed_w2: Mxfp4Table<Inter, Hidden>,
}

fn select_candidate_blocks_host(
    scores: &[f32],
    compress_len: usize,
    topk_blocks: usize,
    block_size: usize,
) -> Vec<bool> {
    let width = scores.len();
    let num_blocks = width.div_ceil(block_size);
    let mut bscores = vec![f32::NEG_INFINITY; num_blocks];
    for b in 0..num_blocks {
        let end = ((b + 1) * block_size).min(width);
        let mut mx = f32::NEG_INFINITY;
        for i in b * block_size..end {
            mx = mx.max(scores[i]);
        }
        bscores[b] = mx;
    }
    if compress_len > 0 {
        let last = (compress_len - 1) / block_size;
        if last < num_blocks {
            bscores[last] = f32::INFINITY;
        }
    }
    let mut order: Vec<usize> = (0..num_blocks).collect();
    order.sort_by(|&a, &b| bscores[b].total_cmp(&bscores[a]).then(a.cmp(&b)));
    let mut keep = vec![false; width];
    for &b in order.iter().take(topk_blocks.min(num_blocks)) {
        if bscores[b] > f32::NEG_INFINITY {
            let end = ((b + 1) * block_size).min(width);
            for i in b * block_size..end {
                keep[i] = true;
            }
        }
    }
    keep
}

#[tokio::test(flavor = "current_thread")]
async fn deepseek_v41_40l_8chip_matches_pytorch_oracle() {
    let ckpt_dir = PathBuf::from(
        std::env::var("V41_CKPT").unwrap_or_else(|_| "/mnt/disk1/deepseek-v41-flash-1214".into()),
    );
    let dump_dir = PathBuf::from(
        std::env::var("V41_ORACLE_DUMP")
            .unwrap_or_else(|_| "/mnt/disk1/deepseek-v41-oracle/dump".into()),
    );
    let cases_env = std::env::var("V41_CASES").unwrap_or_else(|_| "short,mid,long4k".into());

    let t_open = Instant::now();
    let _lease = DEVICE.lock().await;
    let mut device = open(k_final_head_1.topology());
    let store = SafetensorsDir::open(&ckpt_dir);
    eprintln!(
        "Opened 8 RNGD chips + 48 mmap shards in {:.2}s",
        t_open.elapsed().as_secs_f32()
    );

    let vocab_raw = std::fs::read(dump_dir.join("engram_vocab_lookup.i32")).expect("vocab lookup");
    let vocab_map: Vec<i32> = vocab_raw
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let manifest: Value = serde_json::from_str(
        &std::fs::read_to_string(dump_dir.join("manifest.json")).expect("manifest.json"),
    )
    .expect("parse manifest");

    for cname in ["short", "mid", "long4k"] {
        let pids: Vec<i32> = manifest["cases"][cname]["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let ref_h = manifest["cases"][cname]["prefill_engram_hashes_last"]
            .as_array()
            .unwrap();
        for li in 0..2 {
            let got = engram_hashes_for_pos(li, &pids, &vocab_map, pids.len() - 1);
            let want: Vec<i64> = ref_h[li]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect();
            assert_eq!(
                got.as_slice(),
                want.as_slice(),
                "Engram hash mismatch on {cname} L{li}"
            );
        }
    }
    eprintln!("PASS Engram hash 1:1 bit-exact check (short/mid/long4k, 144/144 int64 hashes)");

    let t_load = Instant::now();
    let ranks_vec: Vec<i32> = (0..Experts::SIZE as i32)
        .map(|i| Experts::SIZE as i32 - 1 - i)
        .collect();
    let mut ranks_rep = Vec::with_capacity(Experts::SIZE * 8);
    for _ in 0..8 {
        ranks_rep.extend_from_slice(&ranks_vec);
    }
    let ranks_hbm = HostTensor::<i32, m![{ Chips }, Experts]>::from_vec(ranks_rep)
        .to_hbm::<Chips, m![Experts]>(&mut device.pdma)
        .await
        .unwrap();

    let mut layers = Vec::with_capacity(40);
    for lid in 0..40usize {
        let lp = format!("layers.{lid}");
        let engram = if lid == 1 || lid == 14 {
            Some(Engram {
                wkv: Linear::new(
                    upload_repl_mxfp8::<EngIn, EngOut>(
                        &mut device,
                        &store,
                        &format!("{lp}.engram.wkv"),
                    )
                    .await,
                    (),
                ),
                q_weight: upload_repl_bf16::<m![Streams, Hidden]>(
                    &mut device,
                    &store.bf16_vec(&format!("{lp}.engram.q_weight")),
                )
                .await,
                k_weight: upload_repl_bf16::<m![Streams, Hidden]>(
                    &mut device,
                    &store.bf16_vec(&format!("{lp}.engram.k_weight")),
                )
                .await,
            })
        } else {
            None
        };

        let hc_attn = HyperConnection {
            fn_weight: upload_repl_f32::<m![Mix24, StreamHidden]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_attn_fn")),
            )
            .await,
            base: upload_repl_f32::<m![Mix24]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_attn_base")),
            )
            .await,
            scale: upload_repl_f32::<m![Scales3]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_attn_scale")),
            )
            .await,
        };
        let hc_ffn = HyperConnection {
            fn_weight: upload_repl_f32::<m![Mix24, StreamHidden]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_ffn_fn")),
            )
            .await,
            base: upload_repl_f32::<m![Mix24]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_ffn_base")),
            )
            .await,
            scale: upload_repl_f32::<m![Scales3]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.hc_ffn_scale")),
            )
            .await,
        };

        let sink_raw = store.f32_vec(&format!("{lp}.attn.attn_sink"));
        let mut sink_pad = vec![0.0f32; Heads::SIZE * 8];
        for (h, &v) in sink_raw.iter().enumerate() {
            sink_pad[h * 8] = v;
        }
        let attn_sink = upload_repl_f32::<m![Heads, 1 # 8]>(&mut device, &sink_pad).await;

        let woa_w = store.bytes(&format!("{lp}.attn.wo_a.weight"));
        let woa_s =
            SafetensorsDir::ue8m0_to_bf16_bytes(store.bytes(&format!("{lp}.attn.wo_a.scale")));
        let grp_w_bytes = ORank::SIZE * GrpIn::SIZE;
        let grp_s_bytes = (ORank::SIZE / 32) * (GrpIn::SIZE / 32) * 2;
        let mut wo_a_groups = Vec::with_capacity(8);
        for g in 0..8 {
            let gw = &woa_w[g * grp_w_bytes..(g + 1) * grp_w_bytes];
            let gs = &woa_s[g * grp_s_bytes..(g + 1) * grp_s_bytes];
            let mut wr = Vec::with_capacity(gw.len() * 8);
            let mut sr = Vec::with_capacity(gs.len() * 8);
            for _ in 0..8 {
                wr.extend_from_slice(gw);
                sr.extend_from_slice(gs);
            }
            let codes = HostTensor::<f8e4m3, m![{ Chips }, ORank, GrpIn]>::from_buf(wr)
                .to_hbm::<Chips, m![ORank, GrpIn]>(&mut device.pdma)
                .await
                .unwrap();
            let scales = HostTensor::<bf16, m![{ Chips }, ORank / 32, GrpIn / 32]>::from_buf(sr)
                .to_hbm::<Chips, m![ORank / 32, GrpIn / 32]>(&mut device.pdma)
                .await
                .unwrap();
            wo_a_groups.push(Scaled {
                codes,
                scales,
                extra: (),
            });
        }

        let comp_r2 = if matches!(lid, 2 | 8 | 14) {
            let wkv_f = store.f32_vec(&format!("{lp}.attn.compressor.wkv.weight"));
            let wgate_f = store.f32_vec(&format!("{lp}.attn.compressor.wgate.weight"));
            let nw = store.bf16_vec(&format!("{lp}.attn.compressor.norm.weight"));
            let comp = Compressor {
                wkv: Linear::new(
                    upload_repl_f32::<m![Head, Hidden]>(&mut device, &wkv_f).await,
                    (),
                ),
                wgate: Linear::new(
                    upload_repl_f32::<m![Head, Hidden]>(&mut device, &wgate_f).await,
                    (),
                ),
                norm: RmsNorm::new(Parameter::new(
                    upload_repl_bf16::<m![Head]>(&mut device, &nw).await,
                )),
            };
            Some((comp, wkv_f, wgate_f, nw))
        } else {
            None
        };

        let comp_r1 = if lid == 20 {
            Some((
                upload_repl_bf16::<m![Head, Hidden]>(
                    &mut device,
                    &store.bf16_vec(&format!("{lp}.attn.compressor.wkv.weight")),
                )
                .await,
                upload_repl_bf16::<m![Head]>(
                    &mut device,
                    &store.bf16_vec(&format!("{lp}.attn.compressor.norm.weight")),
                )
                .await,
            ))
        } else {
            None
        };

        let is_idx = matches!(lid, 2 | 8 | 14 | 20 | 24 | 28 | 32 | 36);
        let idx_wq_b = if is_idx {
            Some(
                upload_repl_mxfp8::<QRank, IdxQWidth>(
                    &mut device,
                    &store,
                    &format!("{lp}.attn.indexer.wq_b"),
                )
                .await,
            )
        } else {
            None
        };
        let idx_w_proj = if is_idx {
            Some(
                upload_repl_f32::<m![IdxHeads, Hidden]>(
                    &mut device,
                    &store.f32_vec(&format!("{lp}.attn.indexer.weights_proj.weight")),
                )
                .await,
            )
        } else {
            None
        };
        let idx_wk = if matches!(lid, 2 | 8 | 14 | 20) {
            Some((
                store.f32_vec(&format!("{lp}.attn.indexer.wk.weight")),
                store.f32_vec(&format!("{lp}.attn.indexer.k_norm.weight")),
            ))
        } else {
            None
        };

        layers.push(LayerWeights {
            engram,
            hc_attn,
            attn_norm: upload_repl_bf16::<m![Hidden]>(
                &mut device,
                &store.bf16_vec(&format!("{lp}.attn_norm.weight")),
            )
            .await,
            attn_sink,
            wq_a: upload_repl_mxfp8::<Hidden, QRank>(
                &mut device,
                &store,
                &format!("{lp}.attn.wq_a"),
            )
            .await,
            q_norm: upload_repl_bf16::<m![QRank]>(
                &mut device,
                &store.bf16_vec(&format!("{lp}.attn.q_norm.weight")),
            )
            .await,
            wq_b: upload_repl_mxfp8::<QRank, QWidth>(
                &mut device,
                &store,
                &format!("{lp}.attn.wq_b"),
            )
            .await,
            wkv: upload_repl_mxfp8::<Hidden, Head>(&mut device, &store, &format!("{lp}.attn.wkv"))
                .await,
            kv_norm: upload_repl_bf16::<m![Head]>(
                &mut device,
                &store.bf16_vec(&format!("{lp}.attn.kv_norm.weight")),
            )
            .await,
            wo_a_groups,
            wo_b: upload_repl_mxfp8::<OWidth, Hidden>(
                &mut device,
                &store,
                &format!("{lp}.attn.wo_b"),
            )
            .await,
            comp_r2,
            comp_r1,
            idx_wq_b,
            idx_w_proj,
            idx_wk,
            hc_ffn,
            ffn_norm: upload_repl_bf16::<m![Hidden]>(
                &mut device,
                &store.bf16_vec(&format!("{lp}.ffn_norm.weight")),
            )
            .await,
            gate_w: upload_repl_f32::<m![Experts, Hidden]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.ffn.gate.weight")),
            )
            .await,
            gate_bias: upload_repl_f32::<m![Experts]>(
                &mut device,
                &store.f32_vec(&format!("{lp}.ffn.gate.bias")),
            )
            .await,
            shared_w1: upload_repl_mxfp8::<Hidden, Inter>(
                &mut device,
                &store,
                &format!("{lp}.ffn.shared_experts.w1"),
            )
            .await,
            shared_w3: upload_repl_mxfp8::<Hidden, Inter>(
                &mut device,
                &store,
                &format!("{lp}.ffn.shared_experts.w3"),
            )
            .await,
            shared_w2: upload_repl_mxfp8::<Inter, Hidden>(
                &mut device,
                &store,
                &format!("{lp}.ffn.shared_experts.w2"),
            )
            .await,
            routed_w1: upload_ep8_mxfp4_table::<Hidden, Inter>(&mut device, &store, lid, "w1")
                .await,
            routed_w3: upload_ep8_mxfp4_table::<Hidden, Inter>(&mut device, &store, lid, "w3")
                .await,
            routed_w2: upload_ep8_mxfp4_table::<Inter, Hidden>(&mut device, &store, lid, "w2")
                .await,
        });
        if (lid + 1) % 10 == 0 {
            eprintln!(
                "Loaded {}/40 layers onto 8 RNGD chips ({:.1}s)",
                lid + 1,
                t_load.elapsed().as_secs_f32()
            );
        }
    }
    let final_norm =
        upload_repl_bf16::<m![Hidden]>(&mut device, &store.bf16_vec("norm.weight")).await;
    let head_raw = store.bf16_vec("head.weight");
    let real_shard = 16_160usize;
    let mut head_padded = vec![bf16::from_f32(0.0); 8 * VocabShard::SIZE * Hidden::SIZE];
    for c in 0..8 {
        let src0 = c * real_shard * Hidden::SIZE;
        let dst0 = c * VocabShard::SIZE * Hidden::SIZE;
        head_padded[dst0..dst0 + real_shard * Hidden::SIZE]
            .copy_from_slice(&head_raw[src0..src0 + real_shard * Hidden::SIZE]);
    }
    let head_w = HostTensor::<bf16, m![{ Chips }, VocabShard, Hidden]>::from_vec(head_padded)
        .to_hbm::<Chips, m![VocabShard, Hidden]>(&mut device.pdma)
        .await
        .unwrap();
    let embed_raw = store.bytes("embed.weight");
    eprintln!(
        "ALL 40 LAYERS + HEAD RESIDENT ON 8 RNGD CHIPS in {:.1}s!",
        t_load.elapsed().as_secs_f32()
    );

    let (cos_swa, sin_swa) = precompute_rope(4300, 10_000.0, false);
    let (cos_comp, sin_comp) = precompute_rope(4300, 160_000.0, true);
    let eps = f32::from_bits(EPSILON as u32);
    let probe_set = [0usize, 1, 2, 8, 14, 20, 24, 39];

    for cname in cases_env.split(',') {
        let cname = cname.trim();
        let cobj = &manifest["cases"][cname];
        let prompt_ids: Vec<i32> = cobj["prompt_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let want_dec: Vec<i32> = cobj["decode_tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let mut full_ids = prompt_ids.clone();
        let max_seq = prompt_ids.len() + 8;

        let mut win_kv: Vec<Vec<[bf16; 512]>> = vec![vec![[bf16::from_f32(0.0); 512]; 128]; 40];
        let mut comp_kv: HashMap<usize, Vec<[bf16; 512]>> = HashMap::new();
        let mut idx_k: HashMap<usize, Vec<[bf16; 128]>> = HashMap::new();
        let mut comp_kv_state: HashMap<usize, [Vec<f32>; 2]> = HashMap::new();
        let mut comp_sc_state: HashMap<usize, [Vec<f32>; 2]> = HashMap::new();
        for &src in &[2usize, 8, 14, 20] {
            let ratio = if src < 20 { 2 } else { 1 };
            comp_kv.insert(src, vec![[bf16::from_f32(0.0); 512]; max_seq / ratio + 2]);
            idx_k.insert(src, vec![[bf16::from_f32(0.0); 128]; max_seq / ratio + 2]);
            if ratio == 2 {
                comp_kv_state.insert(src, [vec![0.0f32; 512], vec![0.0f32; 512]]);
                comp_sc_state.insert(
                    src,
                    [vec![f32::NEG_INFINITY; 512], vec![f32::NEG_INFINITY; 512]],
                );
            }
        }

        let t_case = Instant::now();
        let mut got_dec = Vec::new();
        let total_steps = want_dec.len();
        for step in 0..total_steps {
            let (start_pos, seqlen) = if step == 0 {
                (0usize, prompt_ids.len())
            } else {
                (full_ids.len() - 1, 1usize)
            };

            let mut h_host = vec![bf16::from_f32(0.0); seqlen * 4 * Hidden::SIZE];
            let mut pre_host = vec![0.0f32; seqlen * 4];
            for t in 0..seqlen {
                let tid = full_ids[start_pos + t] as usize;
                let row_bytes = &embed_raw[tid * Hidden::SIZE * 2..(tid + 1) * Hidden::SIZE * 2];
                for s in 0..4 {
                    for d in 0..Hidden::SIZE {
                        let b = u16::from_le_bytes([row_bytes[d * 2], row_bytes[d * 2 + 1]]);
                        h_host[(t * 4 + s) * Hidden::SIZE + d] = bf16::from_bits(b);
                    }
                }
                pre_host[t * 4] = 1.0;
            }

            let mut shared_kv_src: usize = 2;
            let mut shared_topk: Vec<Vec<i32>> = Vec::new();
            let mut shared_cands: Vec<Vec<bool>> = Vec::new();
            let mut layer_probes: HashMap<usize, Vec<f32>> = HashMap::new();

            for lid in 0..40usize {
                let lw = &layers[lid];
                let ratio = if lid < 2 {
                    0
                } else if lid < 20 {
                    2
                } else {
                    1
                };
                let (cos_t, sin_t) = if ratio == 0 {
                    (&cos_swa, &sin_swa)
                } else {
                    (&cos_comp, &sin_comp)
                };

                if let Some(eng) = &lw.engram {
                    let eli = if lid == 1 { 0 } else { 1 };
                    let mut eng_rows = vec![bf16::from_f32(0.0); seqlen * EngIn::SIZE];
                    for t in 0..seqlen {
                        let hs = engram_hashes_for_pos(eli, &full_ids, &vocab_map, start_pos + t);
                        let row = gather_engram_row_bf16(&store, lid, &hs);
                        eng_rows[t * EngIn::SIZE..(t + 1) * EngIn::SIZE].copy_from_slice(&row);
                    }
                    if seqlen == 1 {
                        let x_hbm =
                            upload_repl_bf16::<m![Single, Streams, Hidden]>(&mut device, &h_host)
                                .await;
                        let r_hbm =
                            upload_repl_bf16::<m![Single, EngIn]>(&mut device, &eng_rows).await;
                        let out = launch(k_engram_1, (&mut device, eng, &x_hbm, &r_hbm))
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, Single, Streams, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        h_host.copy_from_slice(&out[..4 * Hidden::SIZE]);
                    } else {
                        for t0 in (0..seqlen).step_by(128) {
                            let take = (seqlen - t0).min(128);
                            let mut xb = vec![bf16::from_f32(0.0); 128 * 4 * Hidden::SIZE];
                            let mut rb = vec![bf16::from_f32(0.0); 128 * EngIn::SIZE];
                            xb[..take * 4 * Hidden::SIZE].copy_from_slice(
                                &h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE],
                            );
                            rb[..take * EngIn::SIZE].copy_from_slice(
                                &eng_rows[t0 * EngIn::SIZE..(t0 + take) * EngIn::SIZE],
                            );
                            let x_hbm =
                                upload_repl_bf16::<m![Tile128, Streams, Hidden]>(&mut device, &xb)
                                    .await;
                            let r_hbm =
                                upload_repl_bf16::<m![Tile128, EngIn]>(&mut device, &rb).await;
                            let out = launch(k_engram_128, (&mut device, eng, &x_hbm, &r_hbm))
                                .await
                                .unwrap()
                                .to_host::<m![{ Chips }, Tile128, Streams, Hidden]>(
                                    &mut device.pdma,
                                )
                                .await
                                .unwrap()
                                .into_vec();
                            h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE]
                                .copy_from_slice(&out[..take * 4 * Hidden::SIZE]);
                        }
                    }
                }

                let mut attn_pre = vec![0.0f32; seqlen * 4];
                let mut attn_post = vec![0.0f32; seqlen * 4];
                let mut attn_comb = vec![0.0f32; seqlen * 16];
                let mut x_attn = vec![bf16::from_f32(0.0); seqlen * Hidden::SIZE];
                for t0 in (0..seqlen).step_by(128) {
                    let take = (seqlen - t0).min(128);
                    let mut xb = vec![bf16::from_f32(0.0); 128 * 4 * Hidden::SIZE];
                    let mut pb = vec![0.0f32; 128 * 4];
                    xb[..take * 4 * Hidden::SIZE].copy_from_slice(
                        &h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE],
                    );
                    pb[..take * 4].copy_from_slice(&pre_host[t0 * 4..(t0 + take) * 4]);
                    let x_hbm =
                        upload_repl_bf16::<m![Tile128, Streams, Hidden]>(&mut device, &xb).await;
                    let p_hbm = upload_repl_f32::<m![Tile128, Streams]>(&mut device, &pb).await;
                    let (np, po, cb, xn) = launch(
                        k_hc_pre_128,
                        (&mut device, &lw.hc_attn, &lw.attn_norm, &x_hbm, &p_hbm),
                    )
                    .await
                    .unwrap();
                    attn_pre[t0 * 4..(t0 + take) * 4].copy_from_slice(
                        &np.to_host::<m![{ Chips }, Tile128, Streams]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 4],
                    );
                    attn_post[t0 * 4..(t0 + take) * 4].copy_from_slice(
                        &po.to_host::<m![{ Chips }, Tile128, Streams]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 4],
                    );
                    attn_comb[t0 * 16..(t0 + take) * 16].copy_from_slice(
                        &cb.to_host::<m![{ Chips }, Tile128, Streams, StreamCol]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 16],
                    );
                    x_attn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE].copy_from_slice(
                        &xn.to_host::<m![{ Chips }, Tile128, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * Hidden::SIZE],
                    );
                }

                let mut qr_host = vec![bf16::from_f32(0.0); seqlen * QRank::SIZE];
                let mut q_host = vec![bf16::from_f32(0.0); seqlen * QWidth::SIZE];
                let mut kv_host = vec![bf16::from_f32(0.0); seqlen * Head::SIZE];
                if seqlen == 1 {
                    let x_hbm = upload_repl_bf16::<m![Hidden]>(&mut device, &x_attn).await;
                    let (qr, q, kv) = launch(
                        k_qkv_1,
                        (
                            &mut device,
                            &x_hbm,
                            &lw.wq_a,
                            &lw.q_norm,
                            &lw.wq_b,
                            &lw.wkv,
                            &lw.kv_norm,
                        ),
                    )
                    .await
                    .unwrap();
                    qr_host.copy_from_slice(
                        &qr.to_host::<m![{ Chips }, QRank]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..QRank::SIZE],
                    );
                    q_host.copy_from_slice(
                        &q.to_host::<m![{ Chips }, QWidth]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..QWidth::SIZE],
                    );
                    kv_host.copy_from_slice(
                        &kv.to_host::<m![{ Chips }, Head]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..Head::SIZE],
                    );
                } else {
                    for t0 in (0..seqlen).step_by(128) {
                        let take = (seqlen - t0).min(128);
                        let mut xb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                        xb[..take * Hidden::SIZE].copy_from_slice(
                            &x_attn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE],
                        );
                        let x_hbm = upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &xb).await;
                        let (qr, q, kv) = launch(
                            k_qkv_128,
                            (
                                &mut device,
                                &x_hbm,
                                &lw.wq_a,
                                &lw.q_norm,
                                &lw.wq_b,
                                &lw.wkv,
                                &lw.kv_norm,
                            ),
                        )
                        .await
                        .unwrap();
                        qr_host[t0 * QRank::SIZE..(t0 + take) * QRank::SIZE].copy_from_slice(
                            &qr.to_host::<m![{ Chips }, Tile128, QRank]>(&mut device.pdma)
                                .await
                                .unwrap()
                                .into_vec()[..take * QRank::SIZE],
                        );
                        q_host[t0 * QWidth::SIZE..(t0 + take) * QWidth::SIZE].copy_from_slice(
                            &q.to_host::<m![{ Chips }, Tile128, QWidth]>(&mut device.pdma)
                                .await
                                .unwrap()
                                .into_vec()[..take * QWidth::SIZE],
                        );
                        kv_host[t0 * Head::SIZE..(t0 + take) * Head::SIZE].copy_from_slice(
                            &kv.to_host::<m![{ Chips }, Tile128, Head]>(&mut device.pdma)
                                .await
                                .unwrap()
                                .into_vec()[..take * Head::SIZE],
                        );
                    }
                }

                for t in 0..seqlen {
                    let pos = start_pos + t;
                    let mut rot_q = vec![bf16::from_f32(0.0); Heads::SIZE * Rot::SIZE];
                    for h in 0..Heads::SIZE {
                        let base = t * QWidth::SIZE + h * Head::SIZE + (Head::SIZE - Rot::SIZE);
                        rot_q[h * Rot::SIZE..(h + 1) * Rot::SIZE]
                            .copy_from_slice(&q_host[base..base + Rot::SIZE]);
                    }
                    let mut c64 = vec![0.0f32; Heads::SIZE * 32];
                    let mut s64 = vec![0.0f32; Heads::SIZE * 32];
                    for h in 0..Heads::SIZE {
                        c64[h * 32..(h + 1) * 32].copy_from_slice(&cos_t[pos]);
                        s64[h * 32..(h + 1) * 32].copy_from_slice(&sin_t[pos]);
                    }
                    let rq_h = upload_repl_bf16::<m![Heads, Rot]>(&mut device, &rot_q).await;
                    let c_h = upload_repl_f32::<m![Heads, Rot / 2]>(&mut device, &c64).await;
                    let s_h = upload_repl_f32::<m![Heads, Rot / 2]>(&mut device, &s64).await;
                    let rotated = launch(k_rope_64, (&mut device, &rq_h, &c_h, &s_h))
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Heads, Rot]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    for h in 0..Heads::SIZE {
                        let base = t * QWidth::SIZE + h * Head::SIZE + (Head::SIZE - Rot::SIZE);
                        q_host[base..base + Rot::SIZE]
                            .copy_from_slice(&rotated[h * Rot::SIZE..(h + 1) * Rot::SIZE]);
                    }

                    let kv_row = &mut kv_host[t * Head::SIZE..(t + 1) * Head::SIZE];
                    apply_rope_host_interleaved(kv_row, &cos_t[pos], &sin_t[pos], false);
                    let kv_h = upload_repl_bf16::<m![Single, Head]>(&mut device, kv_row).await;
                    let kv_q = launch(k_quant_fp8_512_1, (&mut device, &kv_h))
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Single, Head]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    kv_row.copy_from_slice(&kv_q[..Head::SIZE]);
                }

                let win_len = if start_pos == 0 {
                    if seqlen <= 128 {
                        for t in 0..seqlen {
                            win_kv[lid][t].copy_from_slice(&kv_host[t * 512..(t + 1) * 512]);
                        }
                    } else {
                        let cutoff = seqlen % 128;
                        let tail_start = seqlen - 128;
                        for i in 0..(128 - cutoff) {
                            win_kv[lid][cutoff + i].copy_from_slice(
                                &kv_host[(tail_start + i) * 512..(tail_start + i + 1) * 512],
                            );
                        }
                        for i in 0..cutoff {
                            win_kv[lid][i].copy_from_slice(
                                &kv_host[(tail_start + (128 - cutoff) + i) * 512
                                    ..(tail_start + (128 - cutoff) + i + 1) * 512],
                            );
                        }
                    }
                    seqlen
                } else {
                    win_kv[lid][start_pos % 128].copy_from_slice(&kv_host[..512]);
                    128
                };

                let mut comp_len = 0usize;
                if ratio > 0 {
                    comp_len = (start_pos + seqlen) / ratio;
                    let mut new_latent: Option<Vec<bf16>> = None;
                    if let Some((comp, wkv_f, wgate_f, nw)) = &lw.comp_r2 {
                        shared_kv_src = lid;
                        if start_pos == 0 {
                            let pairs = seqlen / 2;
                            if seqlen % 2 == 1 {
                                let last =
                                    &x_attn[(seqlen - 1) * Hidden::SIZE..seqlen * Hidden::SIZE];
                                let kv_s = &mut comp_kv_state.get_mut(&lid).unwrap()[0];
                                let sc_s = &mut comp_sc_state.get_mut(&lid).unwrap()[0];
                                for h in 0..512 {
                                    let (mut ak, mut as_) = (0.0f32, 0.0f32);
                                    for d in 0..Hidden::SIZE {
                                        let xv = last[d].to_f32();
                                        ak += xv * wkv_f[h * Hidden::SIZE + d];
                                        as_ += xv * wgate_f[h * Hidden::SIZE + d];
                                    }
                                    kv_s[h] = ak;
                                    sc_s[h] = as_;
                                }
                            }
                            if pairs > 0 {
                                let mut lat = vec![bf16::from_f32(0.0); pairs * 512];
                                for p0 in (0..pairs).step_by(128) {
                                    let take = (pairs - p0).min(128);
                                    let mut x0b = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                                    let mut x1b = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                                    for i in 0..take {
                                        let p = p0 + i;
                                        x0b[i * Hidden::SIZE..(i + 1) * Hidden::SIZE]
                                            .copy_from_slice(
                                                &x_attn[(2 * p) * Hidden::SIZE
                                                    ..(2 * p + 1) * Hidden::SIZE],
                                            );
                                        x1b[i * Hidden::SIZE..(i + 1) * Hidden::SIZE]
                                            .copy_from_slice(
                                                &x_attn[(2 * p + 1) * Hidden::SIZE
                                                    ..(2 * p + 2) * Hidden::SIZE],
                                            );
                                    }
                                    let h0 =
                                        upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &x0b)
                                            .await;
                                    let h1 =
                                        upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &x1b)
                                            .await;
                                    let out = launch(k_comp_r2_128, (&mut device, comp, &h0, &h1))
                                        .await
                                        .unwrap()
                                        .to_host::<m![{ Chips }, Tile128, Head]>(&mut device.pdma)
                                        .await
                                        .unwrap()
                                        .into_vec();
                                    lat[p0 * 512..(p0 + take) * 512]
                                        .copy_from_slice(&out[..take * 512]);
                                }
                                new_latent = Some(lat);
                            }
                        } else {
                            let slot = start_pos % 2;
                            let kv_s = &mut comp_kv_state.get_mut(&lid).unwrap()[slot];
                            let sc_s = &mut comp_sc_state.get_mut(&lid).unwrap()[slot];
                            for h in 0..512 {
                                let (mut ak, mut as_) = (0.0f32, 0.0f32);
                                for d in 0..Hidden::SIZE {
                                    let xv = x_attn[d].to_f32();
                                    ak += xv * wkv_f[h * Hidden::SIZE + d];
                                    as_ += xv * wgate_f[h * Hidden::SIZE + d];
                                }
                                kv_s[h] = ak;
                                sc_s[h] = as_;
                            }
                            if (start_pos + 1) % 2 == 0 {
                                let ks = &comp_kv_state[&lid];
                                let ss = &comp_sc_state[&lid];
                                let mut pooled = vec![0.0f32; 512];
                                for h in 0..512 {
                                    let m = ss[0][h].max(ss[1][h]);
                                    let e0 = (ss[0][h] - m).exp();
                                    let e1 = (ss[1][h] - m).exp();
                                    let v = (e0 * ks[0][h] + e1 * ks[1][h]) / (e0 + e1);
                                    pooled[h] = bf16::from_f32(v).to_f32();
                                }
                                let rms = (pooled.iter().map(|v| v * v).sum::<f32>() / 512.0 + eps)
                                    .sqrt();
                                let lat: Vec<bf16> = (0..512)
                                    .map(|h| bf16::from_f32(pooled[h] / rms * nw[h].to_f32()))
                                    .collect();
                                new_latent = Some(lat);
                            }
                        }
                    } else if let Some((wkv_r1, nw_r1)) = &lw.comp_r1 {
                        shared_kv_src = lid;
                        if seqlen == 1 {
                            let x_h = upload_repl_bf16::<m![Hidden]>(&mut device, &x_attn).await;
                            let out = launch(k_comp_r1_1, (&mut device, &x_h, wkv_r1, nw_r1))
                                .await
                                .unwrap()
                                .to_host::<m![{ Chips }, Head]>(&mut device.pdma)
                                .await
                                .unwrap()
                                .into_vec();
                            new_latent = Some(out[..512].to_vec());
                        } else {
                            let mut lat = vec![bf16::from_f32(0.0); seqlen * 512];
                            for t0 in (0..seqlen).step_by(128) {
                                let take = (seqlen - t0).min(128);
                                let mut xb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                                xb[..take * Hidden::SIZE].copy_from_slice(
                                    &x_attn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE],
                                );
                                let x_h =
                                    upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &xb).await;
                                let out = launch(k_comp_r1_128, (&mut device, &x_h, wkv_r1, nw_r1))
                                    .await
                                    .unwrap()
                                    .to_host::<m![{ Chips }, Tile128, Head]>(&mut device.pdma)
                                    .await
                                    .unwrap()
                                    .into_vec();
                                lat[t0 * 512..(t0 + take) * 512]
                                    .copy_from_slice(&out[..take * 512]);
                            }
                            new_latent = Some(lat);
                        }
                    }

                    if let (Some(iq_w), Some(iw_proj)) = (&lw.idx_wq_b, &lw.idx_w_proj) {
                        if let (Some((wk_f, kn_f)), Some(lat)) = (&lw.idx_wk, &new_latent) {
                            let n_new = lat.len() / 512;
                            let ik_cache = idx_k.get_mut(&shared_kv_src).unwrap();
                            for j in 0..n_new {
                                let mut k_raw = [0.0f32; 128];
                                for o in 0..128 {
                                    let mut acc = 0.0f32;
                                    for d in 0..512 {
                                        acc += lat[j * 512 + d].to_f32() * wk_f[o * 512 + d];
                                    }
                                    k_raw[o] = bf16::from_f32(acc).to_f32();
                                }
                                let rms =
                                    (k_raw.iter().map(|v| v * v).sum::<f32>() / 128.0 + eps).sqrt();
                                let mut k_bf16 = [bf16::from_f32(0.0); 128];
                                for o in 0..128 {
                                    k_bf16[o] = bf16::from_f32(k_raw[o] / rms * kn_f[o]);
                                }
                                let fpos = if start_pos == 0 {
                                    j * ratio
                                } else {
                                    start_pos + 1 - ratio
                                };
                                apply_rope_host_interleaved(
                                    &mut k_bf16,
                                    &cos_t[fpos],
                                    &sin_t[fpos],
                                    false,
                                );
                                fp4_quant_dequant_1x32_host(&mut k_bf16);
                                ik_cache[start_pos / ratio + j] = k_bf16;
                            }
                        }

                        if comp_len == 0 {
                            shared_topk = vec![Vec::new(); seqlen];
                        } else {
                            let mut iq_host = vec![bf16::from_f32(0.0); seqlen * IdxQWidth::SIZE];
                            let mut iw_host = vec![0.0f32; seqlen * IdxHeads::SIZE];
                            if seqlen == 1 {
                                let qr_h =
                                    upload_repl_bf16::<m![QRank]>(&mut device, &qr_host).await;
                                let x_h =
                                    upload_repl_bf16::<m![Single, Hidden]>(&mut device, &x_attn)
                                        .await;
                                let (iq, iw) =
                                    launch(k_idx_q_1, (&mut device, &qr_h, iq_w, &x_h, iw_proj))
                                        .await
                                        .unwrap();
                                iq_host.copy_from_slice(
                                    &iq.to_host::<m![{ Chips }, IdxQWidth]>(&mut device.pdma)
                                        .await
                                        .unwrap()
                                        .into_vec()[..IdxQWidth::SIZE],
                                );
                                iw_host.copy_from_slice(
                                    &iw.to_host::<m![{ Chips }, Single, IdxHeads]>(
                                        &mut device.pdma,
                                    )
                                    .await
                                    .unwrap()
                                    .into_vec()[..IdxHeads::SIZE],
                                );
                            } else {
                                for t0 in (0..seqlen).step_by(128) {
                                    let take = (seqlen - t0).min(128);
                                    let mut qrb = vec![bf16::from_f32(0.0); 128 * QRank::SIZE];
                                    let mut xb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                                    qrb[..take * QRank::SIZE].copy_from_slice(
                                        &qr_host[t0 * QRank::SIZE..(t0 + take) * QRank::SIZE],
                                    );
                                    xb[..take * Hidden::SIZE].copy_from_slice(
                                        &x_attn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE],
                                    );
                                    let qr_h =
                                        upload_repl_bf16::<m![Tile128, QRank]>(&mut device, &qrb)
                                            .await;
                                    let x_h =
                                        upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &xb)
                                            .await;
                                    let (iq, iw) = launch(
                                        k_idx_q_128,
                                        (&mut device, &qr_h, iq_w, &x_h, iw_proj),
                                    )
                                    .await
                                    .unwrap();
                                    iq_host[t0 * IdxQWidth::SIZE..(t0 + take) * IdxQWidth::SIZE]
                                        .copy_from_slice(
                                            &iq.to_host::<m![{ Chips }, Tile128, IdxQWidth]>(
                                                &mut device.pdma,
                                            )
                                            .await
                                            .unwrap()
                                            .into_vec()[..take * IdxQWidth::SIZE],
                                        );
                                    iw_host[t0 * IdxHeads::SIZE..(t0 + take) * IdxHeads::SIZE]
                                        .copy_from_slice(
                                            &iw.to_host::<m![{ Chips }, Tile128, IdxHeads]>(
                                                &mut device.pdma,
                                            )
                                            .await
                                            .unwrap()
                                            .into_vec()[..take * IdxHeads::SIZE],
                                        );
                                }
                            }
                            let w_scale = (128.0f32).powf(-0.5) * (32.0f32).powf(-0.5);
                            let ik_slice = &idx_k[&shared_kv_src][..comp_len];
                            let mut next_topk = Vec::with_capacity(seqlen);
                            let mut next_cands = if lid == 20 {
                                Vec::with_capacity(seqlen)
                            } else {
                                Vec::new()
                            };
                            for t in 0..seqlen {
                                let pos = start_pos + t;
                                for h in 0..32 {
                                    let sl =
                                        &mut iq_host[t * 4096 + h * 128..t * 4096 + (h + 1) * 128];
                                    apply_rope_host_interleaved(
                                        sl,
                                        &cos_t[pos],
                                        &sin_t[pos],
                                        false,
                                    );
                                    fp4_quant_dequant_1x32_host(sl);
                                }
                                let clen_t = if start_pos == 0 {
                                    (t + 1) / ratio
                                } else {
                                    comp_len
                                };
                                let mut sc = vec![f32::NEG_INFINITY; comp_len];
                                for cpos in 0..clen_t {
                                    if lid > 20 && !shared_cands[t][cpos] {
                                        continue;
                                    }
                                    let kv_c = &ik_slice[cpos];
                                    let mut total = 0.0f32;
                                    for h in 0..32 {
                                        let qh =
                                            &iq_host[t * 4096 + h * 128..t * 4096 + (h + 1) * 128];
                                        let mut dot = 0.0f32;
                                        for d in 0..128 {
                                            dot += qh[d].to_f32() * kv_c[d].to_f32();
                                        }
                                        if dot > 0.0 {
                                            total += dot * (iw_host[t * 32 + h] * w_scale);
                                        }
                                    }
                                    sc[cpos] = total;
                                }
                                if lid == 20 {
                                    next_cands
                                        .push(select_candidate_blocks_host(&sc, clen_t, 2048, 8));
                                }
                                let k_take = 512usize.min(comp_len);
                                let mut order: Vec<usize> = (0..comp_len).collect();
                                order.sort_by(|&a, &b| sc[b].total_cmp(&sc[a]).then(a.cmp(&b)));
                                let mut picked: Vec<usize> = order[..k_take].to_vec();
                                picked.sort_unstable();
                                let row_idxs: Vec<i32> = picked
                                    .into_iter()
                                    .map(|p| if p < clen_t { (p + win_len) as i32 } else { -1 })
                                    .collect();
                                next_topk.push(row_idxs);
                            }
                            if lid == 20 {
                                shared_cands = next_cands;
                            }
                            shared_topk = next_topk;
                        }
                    }

                    if let Some(mut lat) = new_latent {
                        let n_new = lat.len() / 512;
                        let ck_cache = comp_kv.get_mut(&shared_kv_src).unwrap();
                        for j in 0..n_new {
                            let fpos = if start_pos == 0 {
                                j * ratio
                            } else {
                                start_pos + 1 - ratio
                            };
                            let sl = &mut lat[j * 512..(j + 1) * 512];
                            apply_rope_host_interleaved(sl, &cos_t[fpos], &sin_t[fpos], false);
                            let lh = upload_repl_bf16::<m![Single, Head]>(&mut device, sl).await;
                            let lq = launch(k_quant_fp4_16_512_1, (&mut device, &lh))
                                .await
                                .unwrap()
                                .to_host::<m![{ Chips }, Single, Head]>(&mut device.pdma)
                                .await
                                .unwrap()
                                .into_vec();
                            ck_cache[start_pos / ratio + j].copy_from_slice(&lq[..512]);
                        }
                    }
                }

                let mut o_all = vec![bf16::from_f32(0.0); seqlen * QWidth::SIZE];
                for t in 0..seqlen {
                    let pos = start_pos + t;
                    let mut sel_kv = vec![bf16::from_f32(0.0); Sel640::SIZE * 512];
                    let mut sel_idx = vec![-1i32; Sel640::SIZE];
                    let mut slot = 0usize;
                    if start_pos == 0 {
                        let w_start = (t + 1).saturating_sub(128);
                        for k in w_start..=t {
                            sel_kv[slot * 512..(slot + 1) * 512]
                                .copy_from_slice(&kv_host[k * 512..(k + 1) * 512]);
                            sel_idx[slot] = slot as i32;
                            slot += 1;
                        }
                    } else {
                        let oldest = (start_pos % 128) + 1;
                        for off in 0..128 {
                            let ring_i = (oldest + off) % 128;
                            if ring_i <= start_pos {
                                sel_kv[slot * 512..(slot + 1) * 512]
                                    .copy_from_slice(&win_kv[lid][ring_i]);
                                sel_idx[slot] = slot as i32;
                                slot += 1;
                            }
                        }
                    }
                    if ratio > 0 && comp_len > 0 {
                        let ck_slice = &comp_kv[&shared_kv_src];
                        for &raw_i in &shared_topk[t] {
                            if raw_i >= 0 {
                                let cpos = (raw_i as usize) - win_len;
                                sel_kv[slot * 512..(slot + 1) * 512]
                                    .copy_from_slice(&ck_slice[cpos]);
                                sel_idx[slot] = slot as i32;
                                slot += 1;
                            }
                        }
                    }
                    let q_h = upload_repl_bf16::<m![Heads, Head]>(
                        &mut device,
                        &q_host[t * QWidth::SIZE..(t + 1) * QWidth::SIZE],
                    )
                    .await;
                    let kv_h = upload_repl_bf16::<m![Sel640, Head]>(&mut device, &sel_kv).await;
                    let mut idx_rep = Vec::with_capacity(Sel640::SIZE * 8);
                    for _ in 0..8 {
                        idx_rep.extend_from_slice(&sel_idx);
                    }
                    let idx_h = HostTensor::<i32, m![{ Chips }, Sel640]>::from_vec(idx_rep)
                        .to_hbm::<Chips, m![Sel640]>(&mut device.pdma)
                        .await
                        .unwrap();
                    let o_row = launch(
                        k_sparse_attn_640,
                        (&mut device, &q_h, &kv_h, &idx_h, &lw.attn_sink),
                    )
                    .await
                    .unwrap()
                    .to_host::<m![{ Chips }, Heads, Head]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                    let dst = &mut o_all[t * QWidth::SIZE..(t + 1) * QWidth::SIZE];
                    dst.copy_from_slice(&o_row[..QWidth::SIZE]);
                    for h in 0..Heads::SIZE {
                        apply_rope_host_interleaved(
                            &mut dst[h * 512..(h + 1) * 512],
                            &cos_t[pos],
                            &sin_t[pos],
                            true,
                        );
                    }
                }

                let mut attn_out = vec![bf16::from_f32(0.0); seqlen * Hidden::SIZE];
                if seqlen == 1 {
                    let mut o_joined = vec![bf16::from_f32(0.0); OWidth::SIZE];
                    for g in 0..8 {
                        let og_h = upload_repl_bf16::<m![GrpIn]>(
                            &mut device,
                            &o_all[g * GrpIn::SIZE..(g + 1) * GrpIn::SIZE],
                        )
                        .await;
                        let out_g = launch(k_wo_group_1, (&mut device, &og_h, &lw.wo_a_groups[g]))
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, ORank]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        o_joined[g * ORank::SIZE..(g + 1) * ORank::SIZE]
                            .copy_from_slice(&out_g[..ORank::SIZE]);
                    }
                    let oj_h = upload_repl_bf16::<m![OWidth]>(&mut device, &o_joined).await;
                    let ao = launch(k_wo_b_1, (&mut device, &oj_h, &lw.wo_b))
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    attn_out.copy_from_slice(&ao[..Hidden::SIZE]);
                } else {
                    for t0 in (0..seqlen).step_by(128) {
                        let take = (seqlen - t0).min(128);
                        let mut o_joined = vec![bf16::from_f32(0.0); 128 * OWidth::SIZE];
                        for g in 0..8 {
                            let mut ogb = vec![bf16::from_f32(0.0); 128 * GrpIn::SIZE];
                            for i in 0..take {
                                let src = (t0 + i) * QWidth::SIZE + g * GrpIn::SIZE;
                                ogb[i * GrpIn::SIZE..(i + 1) * GrpIn::SIZE]
                                    .copy_from_slice(&o_all[src..src + GrpIn::SIZE]);
                            }
                            let og_h =
                                upload_repl_bf16::<m![Tile128, GrpIn]>(&mut device, &ogb).await;
                            let out_g =
                                launch(k_wo_group_128, (&mut device, &og_h, &lw.wo_a_groups[g]))
                                    .await
                                    .unwrap()
                                    .to_host::<m![{ Chips }, Tile128, ORank]>(&mut device.pdma)
                                    .await
                                    .unwrap()
                                    .into_vec();
                            for i in 0..take {
                                o_joined[i * OWidth::SIZE + g * ORank::SIZE
                                    ..i * OWidth::SIZE + (g + 1) * ORank::SIZE]
                                    .copy_from_slice(
                                        &out_g[i * ORank::SIZE..(i + 1) * ORank::SIZE],
                                    );
                            }
                        }
                        let oj_h =
                            upload_repl_bf16::<m![Tile128, OWidth]>(&mut device, &o_joined).await;
                        let ao = launch(k_wo_b_128, (&mut device, &oj_h, &lw.wo_b))
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, Tile128, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        attn_out[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE]
                            .copy_from_slice(&ao[..take * Hidden::SIZE]);
                    }
                }

                if seqlen == 1 {
                    let cb_h =
                        upload_repl_f32::<m![Single, Streams, StreamCol]>(&mut device, &attn_comb)
                            .await;
                    let r_h =
                        upload_repl_bf16::<m![Single, Streams, Hidden]>(&mut device, &h_host).await;
                    let po_h =
                        upload_repl_f32::<m![Single, Streams]>(&mut device, &attn_post).await;
                    let br_h = upload_repl_bf16::<m![Hidden]>(&mut device, &attn_out).await;
                    let out = launch(k_hc_expand_1, (&mut device, &cb_h, &r_h, &po_h, &br_h))
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Single, Streams, Hidden]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    h_host.copy_from_slice(&out[..4 * Hidden::SIZE]);
                } else {
                    for t0 in (0..seqlen).step_by(128) {
                        let take = (seqlen - t0).min(128);
                        let mut cbb = vec![0.0f32; 128 * 16];
                        let mut rb = vec![bf16::from_f32(0.0); 128 * 4 * Hidden::SIZE];
                        let mut pob = vec![0.0f32; 128 * 4];
                        let mut brb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                        cbb[..take * 16].copy_from_slice(&attn_comb[t0 * 16..(t0 + take) * 16]);
                        rb[..take * 4 * Hidden::SIZE].copy_from_slice(
                            &h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE],
                        );
                        pob[..take * 4].copy_from_slice(&attn_post[t0 * 4..(t0 + take) * 4]);
                        brb[..take * Hidden::SIZE].copy_from_slice(
                            &attn_out[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE],
                        );
                        let cb_h =
                            upload_repl_f32::<m![Tile128, Streams, StreamCol]>(&mut device, &cbb)
                                .await;
                        let r_h =
                            upload_repl_bf16::<m![Tile128, Streams, Hidden]>(&mut device, &rb)
                                .await;
                        let po_h = upload_repl_f32::<m![Tile128, Streams]>(&mut device, &pob).await;
                        let br_h = upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &brb).await;
                        let out = launch(k_hc_expand_128, (&mut device, &cb_h, &r_h, &po_h, &br_h))
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, Tile128, Streams, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE]
                            .copy_from_slice(&out[..take * 4 * Hidden::SIZE]);
                    }
                }

                let mut ffn_pre = vec![0.0f32; seqlen * 4];
                let mut ffn_post = vec![0.0f32; seqlen * 4];
                let mut ffn_comb = vec![0.0f32; seqlen * 16];
                let mut x_ffn = vec![bf16::from_f32(0.0); seqlen * Hidden::SIZE];
                for t0 in (0..seqlen).step_by(128) {
                    let take = (seqlen - t0).min(128);
                    let mut xb = vec![bf16::from_f32(0.0); 128 * 4 * Hidden::SIZE];
                    let mut pb = vec![0.0f32; 128 * 4];
                    xb[..take * 4 * Hidden::SIZE].copy_from_slice(
                        &h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE],
                    );
                    pb[..take * 4].copy_from_slice(&attn_pre[t0 * 4..(t0 + take) * 4]);
                    let x_h =
                        upload_repl_bf16::<m![Tile128, Streams, Hidden]>(&mut device, &xb).await;
                    let p_h = upload_repl_f32::<m![Tile128, Streams]>(&mut device, &pb).await;
                    let (np, po, cb, xn) = launch(
                        k_hc_pre_128,
                        (&mut device, &lw.hc_ffn, &lw.ffn_norm, &x_h, &p_h),
                    )
                    .await
                    .unwrap();
                    ffn_pre[t0 * 4..(t0 + take) * 4].copy_from_slice(
                        &np.to_host::<m![{ Chips }, Tile128, Streams]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 4],
                    );
                    ffn_post[t0 * 4..(t0 + take) * 4].copy_from_slice(
                        &po.to_host::<m![{ Chips }, Tile128, Streams]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 4],
                    );
                    ffn_comb[t0 * 16..(t0 + take) * 16].copy_from_slice(
                        &cb.to_host::<m![{ Chips }, Tile128, Streams, StreamCol]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * 16],
                    );
                    x_ffn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE].copy_from_slice(
                        &xn.to_host::<m![{ Chips }, Tile128, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec()[..take * Hidden::SIZE],
                    );
                }

                let mut top_idx = vec![0usize; seqlen * 6];
                let mut top_w = vec![0.0f32; seqlen * 6];
                let mut y_moe_f32 = vec![0.0f32; seqlen * Hidden::SIZE];
                if seqlen == 1 {
                    let x2d = upload_repl_bf16::<m![Single, Hidden]>(&mut device, &x_ffn).await;
                    let (idx_h, pr_h) = launch(
                        k_router_1,
                        (&mut device, &x2d, &lw.gate_w, &lw.gate_bias, &ranks_hbm),
                    )
                    .await
                    .unwrap();
                    let iv = idx_h
                        .to_host::<m![{ Chips }, Single, Top6, 1 # 2]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    let pv = pr_h
                        .to_host::<m![{ Chips }, Single, Top6, 1 # 2]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    for k in 0..6 {
                        top_idx[k] = iv[k * 2] as usize;
                        top_w[k] = pv[k * 2];
                    }
                    let x1d = upload_repl_bf16::<m![Hidden]>(&mut device, &x_ffn).await;
                    let sh = launch(
                        k_shared_1,
                        (
                            &mut device,
                            &x1d,
                            &lw.shared_w1,
                            &lw.shared_w3,
                            &lw.shared_w2,
                        ),
                    )
                    .await
                    .unwrap()
                    .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                    for d in 0..Hidden::SIZE {
                        y_moe_f32[d] += sh[d].to_f32();
                    }
                    let mut by_local: HashMap<usize, Vec<(usize, f32)>> = HashMap::new();
                    for k in 0..6 {
                        by_local
                            .entry(top_idx[k] % 48)
                            .or_default()
                            .push((top_idx[k] / 48, top_w[k]));
                    }
                    for (local_e, owners) in by_local {
                        let mut sc_chips = vec![bf16::from_f32(0.0); 8 * Inter::SIZE];
                        for (chip, wv) in owners {
                            let b = bf16::from_f32(wv);
                            sc_chips[chip * Inter::SIZE..(chip + 1) * Inter::SIZE].fill(b);
                        }
                        let sc_h = HostTensor::<bf16, m![{ Chips }, Inter]>::from_vec(sc_chips)
                            .to_hbm::<Chips, m![Inter]>(&mut device.pdma)
                            .await
                            .unwrap();
                        let w1_c = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Inter, Hidden],
                            m![Inter, Hidden],
                            _,
                            _,
                            _,
                        >(&lw.routed_w1.codes, local_e);
                        let w1_s = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Inter, Hidden / 32],
                            m![Inter, Hidden / 32],
                            _,
                            _,
                            _,
                        >(&lw.routed_w1.scales, local_e);
                        let w3_c = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Inter, Hidden],
                            m![Inter, Hidden],
                            _,
                            _,
                            _,
                        >(&lw.routed_w3.codes, local_e);
                        let w3_s = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Inter, Hidden / 32],
                            m![Inter, Hidden / 32],
                            _,
                            _,
                            _,
                        >(&lw.routed_w3.scales, local_e);
                        let w2_c = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Hidden, Inter],
                            m![Hidden, Inter],
                            _,
                            _,
                            _,
                        >(&lw.routed_w2.codes, local_e);
                        let w2_s = view::alias_tile::<
                            m![Local48],
                            1,
                            m![Hidden, Inter / 32],
                            m![Hidden, Inter / 32],
                            _,
                            _,
                            _,
                        >(&lw.routed_w2.scales, local_e);
                        let part = launch(
                            k_expert_mxfp4_1,
                            (
                                &mut device,
                                &x1d,
                                &sc_h,
                                &*w1_c,
                                &*w1_s,
                                &*w3_c,
                                &*w3_s,
                                &*w2_c,
                                &*w2_s,
                            ),
                        )
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Hidden]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                        for d in 0..Hidden::SIZE {
                            y_moe_f32[d] += part[d].to_f32();
                        }
                    }
                } else {
                    for t0 in (0..seqlen).step_by(128) {
                        let take = (seqlen - t0).min(128);
                        let mut xb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                        xb[..take * Hidden::SIZE]
                            .copy_from_slice(&x_ffn[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE]);
                        let x_h = upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &xb).await;
                        let (idx_h, pr_h) = launch(
                            k_router_128,
                            (&mut device, &x_h, &lw.gate_w, &lw.gate_bias, &ranks_hbm),
                        )
                        .await
                        .unwrap();
                        let iv = idx_h
                            .to_host::<m![{ Chips }, Tile128, Top6, 1 # 2]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        let pv = pr_h
                            .to_host::<m![{ Chips }, Tile128, Top6, 1 # 2]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        for i in 0..take {
                            for k in 0..6 {
                                top_idx[(t0 + i) * 6 + k] = iv[(i * 6 + k) * 2] as usize;
                                top_w[(t0 + i) * 6 + k] = pv[(i * 6 + k) * 2];
                            }
                        }
                        let sh = launch(
                            k_shared_128,
                            (
                                &mut device,
                                &x_h,
                                &lw.shared_w1,
                                &lw.shared_w3,
                                &lw.shared_w2,
                            ),
                        )
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Tile128, Hidden]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                        for i in 0..take {
                            for d in 0..Hidden::SIZE {
                                y_moe_f32[(t0 + i) * Hidden::SIZE + d] +=
                                    sh[i * Hidden::SIZE + d].to_f32();
                            }
                        }
                    }
                    let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); 384];
                    for t in 0..seqlen {
                        for k in 0..6 {
                            buckets[top_idx[t * 6 + k]].push((t, top_w[t * 6 + k]));
                        }
                    }
                    for local_e in 0..48usize {
                        let max_cnt = (0..8)
                            .map(|c| buckets[c * 48 + local_e].len())
                            .max()
                            .unwrap();
                        if max_cnt == 0 {
                            continue;
                        }
                        for b0 in (0..max_cnt).step_by(128) {
                            let mut xb_chips = vec![bf16::from_f32(0.0); 8 * 128 * Hidden::SIZE];
                            let mut sc_chips = vec![bf16::from_f32(0.0); 8 * 128 * Inter::SIZE];
                            for c in 0..8 {
                                let list = &buckets[c * 48 + local_e];
                                if b0 >= list.len() {
                                    continue;
                                }
                                let end = (b0 + 128).min(list.len());
                                for (i, &(tok_i, wv)) in list[b0..end].iter().enumerate() {
                                    let dst_x = (c * 128 + i) * Hidden::SIZE;
                                    xb_chips[dst_x..dst_x + Hidden::SIZE].copy_from_slice(
                                        &x_ffn[tok_i * Hidden::SIZE..(tok_i + 1) * Hidden::SIZE],
                                    );
                                    let dst_s = (c * 128 + i) * Inter::SIZE;
                                    sc_chips[dst_s..dst_s + Inter::SIZE].fill(bf16::from_f32(wv));
                                }
                            }
                            let x_h = HostTensor::<bf16, m![{ Chips }, Tile128, Hidden]>::from_vec(
                                xb_chips,
                            )
                            .to_hbm::<Chips, m![Tile128, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap();
                            let s_h = HostTensor::<bf16, m![{ Chips }, Tile128, Inter]>::from_vec(
                                sc_chips,
                            )
                            .to_hbm::<Chips, m![Tile128, Inter]>(&mut device.pdma)
                            .await
                            .unwrap();
                            let w1_c = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Inter, Hidden],
                                m![Inter, Hidden],
                                _,
                                _,
                                _,
                            >(&lw.routed_w1.codes, local_e);
                            let w1_s = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Inter, Hidden / 32],
                                m![Inter, Hidden / 32],
                                _,
                                _,
                                _,
                            >(&lw.routed_w1.scales, local_e);
                            let w3_c = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Inter, Hidden],
                                m![Inter, Hidden],
                                _,
                                _,
                                _,
                            >(&lw.routed_w3.codes, local_e);
                            let w3_s = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Inter, Hidden / 32],
                                m![Inter, Hidden / 32],
                                _,
                                _,
                                _,
                            >(&lw.routed_w3.scales, local_e);
                            let w2_c = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Hidden, Inter],
                                m![Hidden, Inter],
                                _,
                                _,
                                _,
                            >(&lw.routed_w2.codes, local_e);
                            let w2_s = view::alias_tile::<
                                m![Local48],
                                1,
                                m![Hidden, Inter / 32],
                                m![Hidden, Inter / 32],
                                _,
                                _,
                                _,
                            >(&lw.routed_w2.scales, local_e);
                            let out = launch(
                                k_expert_mxfp4_128,
                                (
                                    &mut device,
                                    &x_h,
                                    &s_h,
                                    &*w1_c,
                                    &*w1_s,
                                    &*w3_c,
                                    &*w3_s,
                                    &*w2_c,
                                    &*w2_s,
                                ),
                            )
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, Tile128, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                            for c in 0..8 {
                                let list = &buckets[c * 48 + local_e];
                                if b0 >= list.len() {
                                    continue;
                                }
                                let end = (b0 + 128).min(list.len());
                                for (i, &(tok_i, _)) in list[b0..end].iter().enumerate() {
                                    let src = (c * 128 + i) * Hidden::SIZE;
                                    let dst = tok_i * Hidden::SIZE;
                                    for d in 0..Hidden::SIZE {
                                        y_moe_f32[dst + d] += out[src + d].to_f32();
                                    }
                                }
                            }
                        }
                    }
                }

                let ffn_out: Vec<bf16> = y_moe_f32.iter().map(|&v| bf16::from_f32(v)).collect();

                if seqlen == 1 {
                    let cb_h =
                        upload_repl_f32::<m![Single, Streams, StreamCol]>(&mut device, &ffn_comb)
                            .await;
                    let r_h =
                        upload_repl_bf16::<m![Single, Streams, Hidden]>(&mut device, &h_host).await;
                    let po_h = upload_repl_f32::<m![Single, Streams]>(&mut device, &ffn_post).await;
                    let br_h = upload_repl_bf16::<m![Hidden]>(&mut device, &ffn_out).await;
                    let out = launch(k_hc_expand_1, (&mut device, &cb_h, &r_h, &po_h, &br_h))
                        .await
                        .unwrap()
                        .to_host::<m![{ Chips }, Single, Streams, Hidden]>(&mut device.pdma)
                        .await
                        .unwrap()
                        .into_vec();
                    h_host.copy_from_slice(&out[..4 * Hidden::SIZE]);
                } else {
                    for t0 in (0..seqlen).step_by(128) {
                        let take = (seqlen - t0).min(128);
                        let mut cbb = vec![0.0f32; 128 * 16];
                        let mut rb = vec![bf16::from_f32(0.0); 128 * 4 * Hidden::SIZE];
                        let mut pob = vec![0.0f32; 128 * 4];
                        let mut brb = vec![bf16::from_f32(0.0); 128 * Hidden::SIZE];
                        cbb[..take * 16].copy_from_slice(&ffn_comb[t0 * 16..(t0 + take) * 16]);
                        rb[..take * 4 * Hidden::SIZE].copy_from_slice(
                            &h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE],
                        );
                        pob[..take * 4].copy_from_slice(&ffn_post[t0 * 4..(t0 + take) * 4]);
                        brb[..take * Hidden::SIZE].copy_from_slice(
                            &ffn_out[t0 * Hidden::SIZE..(t0 + take) * Hidden::SIZE],
                        );
                        let cb_h =
                            upload_repl_f32::<m![Tile128, Streams, StreamCol]>(&mut device, &cbb)
                                .await;
                        let r_h =
                            upload_repl_bf16::<m![Tile128, Streams, Hidden]>(&mut device, &rb)
                                .await;
                        let po_h = upload_repl_f32::<m![Tile128, Streams]>(&mut device, &pob).await;
                        let br_h = upload_repl_bf16::<m![Tile128, Hidden]>(&mut device, &brb).await;
                        let out = launch(k_hc_expand_128, (&mut device, &cb_h, &r_h, &po_h, &br_h))
                            .await
                            .unwrap()
                            .to_host::<m![{ Chips }, Tile128, Streams, Hidden]>(&mut device.pdma)
                            .await
                            .unwrap()
                            .into_vec();
                        h_host[t0 * 4 * Hidden::SIZE..(t0 + take) * 4 * Hidden::SIZE]
                            .copy_from_slice(&out[..take * 4 * Hidden::SIZE]);
                    }
                }
                pre_host = ffn_pre;

                if probe_set.contains(&lid) {
                    let last_off = (seqlen - 1) * 4 * Hidden::SIZE;
                    let pv: Vec<f32> = h_host[last_off..last_off + 4 * Hidden::SIZE]
                        .iter()
                        .map(|v| v.to_f32())
                        .collect();
                    layer_probes.insert(lid, pv);
                }
            }

            let last_h = &h_host[(seqlen - 1) * 4 * Hidden::SIZE..seqlen * 4 * Hidden::SIZE];
            let last_p = &pre_host[(seqlen - 1) * 4..seqlen * 4];
            let lh_h = upload_repl_bf16::<m![Single, Streams, Hidden]>(&mut device, last_h).await;
            let lp_h = upload_repl_f32::<m![Single, Streams]>(&mut device, last_p).await;
            let logits_pad = launch(
                k_final_head_1,
                (&mut device, &lh_h, &lp_h, &final_norm, &head_w),
            )
            .await
            .unwrap()
            .to_host::<m![{ Chips }, VocabShard]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
            let mut logits = Vec::with_capacity(8 * real_shard);
            for c in 0..8 {
                let off = c * VocabShard::SIZE;
                logits.extend_from_slice(&logits_pad[off..off + real_shard]);
            }
            let (best_tok, best_val) = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .map(|(i, &v)| (i as i32, v))
                .unwrap();
            got_dec.push(best_tok);

            if step == 0 {
                let ref_bytes =
                    std::fs::read(dump_dir.join(cobj["prefill_logits_file"].as_str().unwrap()))
                        .unwrap();
                let ref_logits: Vec<f32> = ref_bytes
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let (mut dot, mut na, mut nb, mut max_diff) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
                for (&a, &b) in logits.iter().zip(&ref_logits) {
                    dot += f64::from(a) * f64::from(b);
                    na += f64::from(a) * f64::from(a);
                    nb += f64::from(b) * f64::from(b);
                    max_diff = max_diff.max((a - b).abs());
                }
                let cos_sim = dot / (na.sqrt() * nb.sqrt());
                eprintln!(
                    "[{cname} PREFILL] top1={best_tok} (want {}) logit={best_val:.4} cos_sim={cos_sim:.6} max_logit_diff={max_diff:.4}",
                    want_dec[0]
                );
                for &lid in &probe_set {
                    let pfile = cobj["prefill_probes"][&lid.to_string()]["file"]
                        .as_str()
                        .unwrap();
                    let pb = std::fs::read(dump_dir.join(pfile)).unwrap();
                    let pref: Vec<f32> = pb
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect();
                    let pgot = &layer_probes[&lid];
                    let (mut d, mut n1, mut n2, mut mx) = (0.0f64, 0.0f64, 0.0f64, 0.0f32);
                    for (&a, &b) in pgot.iter().zip(&pref) {
                        d += f64::from(a) * f64::from(b);
                        n1 += f64::from(a) * f64::from(a);
                        n2 += f64::from(b) * f64::from(b);
                        mx = mx.max((a - b).abs());
                    }
                    eprintln!(
                        "    probe L{lid:02}: cos={:.6} max_abs={mx:.5}",
                        d / (n1.sqrt() * n2.sqrt())
                    );
                }
            }
            if step + 1 < total_steps {
                full_ids.push(best_tok);
            }
        }
        eprintln!(
            "=== [{cname}] elapsed={:.2}s got_dec={got_dec:?} want_dec={want_dec:?} ===",
            t_case.elapsed().as_secs_f32()
        );
        assert_eq!(got_dec, want_dec, "decode tokens mismatch on {cname}");
    }
    eprintln!("ALL_40L_8CHIP_PYTORCH_ORACLE_1TO1_PASSED!");
}
