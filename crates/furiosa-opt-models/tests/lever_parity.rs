#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::Module;
use furiosa_opt_models::Op;
use furiosa_opt_models::ops::attention::geometry;
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::convolution::causal::{CausalConv1d, ConvState};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::grouped_moe::{
    StackedFp8, StackedSwiGlu, pack_down_fp8, pack_down_scales, pack_gate_up_fp8,
    pack_gate_up_scales,
};
use furiosa_opt_models::ops::linear::{GroupedFp8, Linear};
use furiosa_opt_models::ops::pointwise::SwiGlu;
use furiosa_opt_models::ops::routing::softmax::route_softmax_topk;
use furiosa_opt_models::ops::routing::{Routes, SoftmaxTopKRouter, UNIT_SCALE};
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::live::Small;
use furiosa_opt_models::tensor::memory;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;

axes![
    ConvTaps = 4,
    ConvCh = 6144,
    ConvRows64 = 64,
    ConvRows256 = 256,
    SharedRows = 256,
    SharedKv = 1,
    SharedGroups = 8,
    SharedHead = 256,
    SharedQueries = 2048,
    SharedWindows = 4,
    PoolBlocks = 96,
    MoeRowsSmall = 64,
    MoeRowsFull = 256,
    MoeHidden = 2048,
    MoeInter = 256,
    MoeExperts = 256,
    MoeTopK = 8,
    MoeWave = 8
];

const SHARED_SCALE: usize = geometry::scale(SharedHead::SIZE);

#[device(chip = 1)]
fn conv_block_r64(
    device: &mut Device,
    conv: &CausalConv1d<ConvTaps, ConvCh, Chip>,
    state: &mut ConvState<ConvTaps, ConvCh, Chip>,
    input: &HbmTensor<bf16, Chip, m![ConvRows64, ConvCh]>,
) -> HbmTensor<bf16, Chip, m![ConvRows64, ConvCh]> {
    Module::forward(conv, device, (), state, input)
}

#[device(chip = 1)]
fn conv_block_r256(
    device: &mut Device,
    conv: &CausalConv1d<ConvTaps, ConvCh, Chip>,
    state: &mut ConvState<ConvTaps, ConvCh, Chip>,
    input: &HbmTensor<bf16, Chip, m![ConvRows256, ConvCh]>,
) -> HbmTensor<bf16, Chip, m![ConvRows256, ConvCh]> {
    Module::forward(conv, device, (), state, input)
}

#[device(chip = 1)]
fn attend_shared_prefix(
    device: &mut Device,
    query: &HbmTensor<bf16, Chip, m![SharedRows, SharedQueries]>,
    blocks: &Blocks<SharedKv, SharedHead, bf16, Chip>,
    pages: &Pages<SharedRows, SharedWindows, Chip>,
) -> HbmTensor<bf16, Chip, m![SharedRows, SharedQueries]> {
    Module::forward(
        &Windowed::<SharedKv, SharedGroups, SharedHead, SHARED_SCALE>::default(),
        device,
        (),
        &mut (),
        (query, blocks, pages),
    )
}

/// Block causal conv1d matches exact reference across rows 0..64 and carries 3-row ring state.
#[tokio::test(flavor = "current_thread")]
async fn causal_conv1d_block_parity() {
    let mut device = Device::new(conv_block_r64.topology()).unwrap();
    let w_vals: Vec<f32> = (0..ConvTaps::SIZE * ConvCh::SIZE)
        .map(|i| {
            let tap = i / ConvCh::SIZE;
            let c = i % ConvCh::SIZE;
            (tap as f32 + 1.0) * 0.25 + (c % 4) as f32 * 0.0625
        })
        .collect();
    let weight = HostTensor::<bf16, m![ConvTaps, ConvCh]>::from_vec(
        w_vals.iter().map(|&v| bf16::from_f32(v)),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let conv = CausalConv1d::<ConvTaps, ConvCh, Chip>::new(weight);
    let mut state = HostTensor::<bf16, m![ConvTaps, ConvCh]>::from_vec(vec![
        bf16::from_f32(0.0);
        ConvTaps::SIZE
            * ConvCh::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();

    let mut hist = vec![vec![0.0f32; ConvCh::SIZE]; 3];
    for step in 0..2 {
        let x_vals: Vec<f32> = (0..ConvRows64::SIZE * ConvCh::SIZE)
            .map(|i| {
                let r = i / ConvCh::SIZE;
                let c = i % ConvCh::SIZE;
                bf16::from_f32(((step * 64 + r + 1) as f32) * 0.0625 + (c % 8) as f32 * 0.03125)
                    .to_f32()
            })
            .collect();
        let input = HostTensor::<bf16, m![ConvRows64, ConvCh]>::from_vec(
            x_vals.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(conv_block_r64, (&mut device, &conv, &mut state, &input))
            .await
            .unwrap()
            .to_host::<m![ConvRows64, ConvCh]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let mut max_err = 0.0f32;
        for r in 0..ConvRows64::SIZE {
            let cur: Vec<f32> = (0..ConvCh::SIZE)
                .map(|c| x_vals[r * ConvCh::SIZE + c])
                .collect();
            for c in 0..ConvCh::SIZE {
                let w0 = bf16::from_f32(w_vals[c]).to_f32();
                let w1 = bf16::from_f32(w_vals[ConvCh::SIZE + c]).to_f32();
                let w2 = bf16::from_f32(w_vals[2 * ConvCh::SIZE + c]).to_f32();
                let w3 = bf16::from_f32(w_vals[3 * ConvCh::SIZE + c]).to_f32();
                let expected = bf16::from_f32(
                    hist[0][c] * w0 + hist[1][c] * w1 + hist[2][c] * w2 + cur[c] * w3,
                )
                .to_f32();
                let got = out[r * ConvCh::SIZE + c].to_f32();
                assert!(got.is_finite(), "step={step} r={r} c={c} non-finite {got}");
                let err = (got - expected).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err <= 1e-2,
                    "step={step} r={r} c={c} got={got} expected={expected}"
                );
            }
            hist[0] = hist[1].clone();
            hist[1] = hist[2].clone();
            hist[2] = cur;
        }
        println!("CONV1D_PARITY rows=64 step={step} max_err={max_err:.6}");
    }

    let mut state256 = HostTensor::<bf16, m![ConvTaps, ConvCh]>::from_vec(vec![
        bf16::from_f32(0.0);
        ConvTaps::SIZE
            * ConvCh::SIZE
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let mut hist256 = vec![vec![0.0f32; ConvCh::SIZE]; 3];
    for step in 0..2 {
        let x_vals: Vec<f32> = (0..ConvRows256::SIZE * ConvCh::SIZE)
            .map(|i| {
                let r = i / ConvCh::SIZE;
                let c = i % ConvCh::SIZE;
                bf16::from_f32(
                    (((step * 256 + r) % 31 + 1) as f32) * 0.0625 + (c % 8) as f32 * 0.03125,
                )
                .to_f32()
            })
            .collect();
        let input = HostTensor::<bf16, m![ConvRows256, ConvCh]>::from_vec(
            x_vals.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(conv_block_r256, (&mut device, &conv, &mut state256, &input))
            .await
            .unwrap()
            .to_host::<m![ConvRows256, ConvCh]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let mut max_err = 0.0f32;
        for r in 0..ConvRows256::SIZE {
            let cur: Vec<f32> = (0..ConvCh::SIZE)
                .map(|c| x_vals[r * ConvCh::SIZE + c])
                .collect();
            for c in 0..ConvCh::SIZE {
                let w0 = bf16::from_f32(w_vals[c]).to_f32();
                let w1 = bf16::from_f32(w_vals[ConvCh::SIZE + c]).to_f32();
                let w2 = bf16::from_f32(w_vals[2 * ConvCh::SIZE + c]).to_f32();
                let w3 = bf16::from_f32(w_vals[3 * ConvCh::SIZE + c]).to_f32();
                let expected = bf16::from_f32(
                    hist256[0][c] * w0 + hist256[1][c] * w1 + hist256[2][c] * w2 + cur[c] * w3,
                )
                .to_f32();
                let got = out[r * ConvCh::SIZE + c].to_f32();
                assert!(
                    got.is_finite(),
                    "r256 step={step} r={r} c={c} non-finite {got}"
                );
                let err = (got - expected).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err <= 1e-2,
                    "r256 step={step} r={r} c={c} got={got} expected={expected}"
                );
            }
            hist256[0] = hist256[1].clone();
            hist256[1] = hist256[2].clone();
            hist256[2] = cur;
        }
        println!("CONV1D_PARITY rows=256 step={step} max_err={max_err:.6}");
    }
}

/// Multi-window shared-KV 2-phase TRF matches FP32 reference across shared prefix and causal windows.
#[tokio::test(flavor = "current_thread")]
async fn shared_prefix_gqa_parity() {
    let mut device = Device::new(attend_shared_prefix.topology()).unwrap();
    let rows = SharedRows::SIZE;
    let win_n = SharedWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let head = SharedHead::SIZE;
    let groups = SharedGroups::SIZE;
    let windows = 3usize;
    let total_tokens = windows * Cache::SIZE;
    let stride = Blocks::<SharedKv, SharedHead, bf16, Chip>::BLOCK_STRIDE;

    let mut pool = vec![bf16::from_f32(0.0); total_tokens * 2 * head];
    for tok in 0..total_tokens {
        let win = tok / Cache::SIZE;
        for d in 0..head {
            let k = ((tok * 5 + d * 3 + win * 7) % 19) as f32 / 32.0 - 0.25;
            let v = (((tok * 3 + d * 7 + win * 11) % 23) as f32 - 11.0) / 16.0;
            pool[(tok * 2) * head + d] = bf16::from_f32(k);
            pool[(tok * 2 + 1) * head + d] = bf16::from_f32(v);
        }
    }
    let cache_buf =
        HostTensor::<bf16, m![PoolBlocks, Block, KeyValue, SharedKv, SharedHead]>::from_vec(
            pool.clone(),
        )
        .to_hbm::<Chip, m![PoolBlocks, Block, KeyValue, SharedKv, SharedHead]>(&mut device.pdma)
        .await
        .unwrap()
        .into_buffer();
    let blocks = Blocks::<SharedKv, SharedHead, bf16, Chip> {
        tokens: memory::blocks(cache_buf, stride as usize).unwrap().into(),
    };

    let mut table_vec = vec![0i32; rows * win_n * blk_n];
    for r in 0..rows {
        for w in 0..windows {
            for blk in 0..blk_n {
                table_vec[(r * win_n + w) * blk_n + blk] = ((w * blk_n + blk) as i32) * stride;
            }
        }
    }
    let table = HostTensor::<i32, m![SharedRows, SharedWindows, BlockIndex]>::from_vec(table_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let mut len_vec = vec![0i32; win_n * rows];
    let mut bias_vec = vec![f32::NEG_INFINITY; rows * win_n * Cache::SIZE];
    for w in 0..windows {
        for r in 0..rows {
            let valid = if w < 2 {
                Cache::SIZE
            } else if r == 0 {
                0
            } else {
                r + 1
            };
            len_vec[w * rows + r] = valid.div_ceil(Block::SIZE) as i32;
            let base = (r * win_n + w) * Cache::SIZE;
            for t in 0..valid {
                bias_vec[base + t] = 0.0;
            }
        }
    }
    let lengths: BlockCounts<SharedRows, SharedWindows, Chip> =
        HostTensor::<i32, m![SharedWindows, SharedRows]>::from_vec(len_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let bias = HostTensor::<f32, m![SharedRows, SharedWindows, Cache]>::from_vec(bias_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let rest = HostTensor::<i32, m![1]>::from_vec(vec![(windows - 1) as i32])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    let pages = Pages {
        table,
        lengths,
        bias,
        rest,
    };

    let mut q_vec = vec![bf16::from_f32(0.0); rows * groups * head];
    for r in 0..rows {
        for g in 0..groups {
            for d in 0..head {
                let q = (((r + g * 3 + d * 5) % 17) as f32 - 8.0) / 32.0;
                q_vec[(r * groups + g) * head + d] = bf16::from_f32(q);
            }
        }
    }
    let query = HostTensor::<bf16, m![SharedRows, SharedQueries]>::from_vec(q_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let got = launch(attend_shared_prefix, (&mut device, &query, &blocks, &pages))
        .await
        .unwrap()
        .to_host::<m![SharedRows, SharedQueries]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let scale = f32::from_bits(SHARED_SCALE as u32);
    let mut max_err = 0.0f32;
    for &r in &[0usize, 1, 63, 127, 128, 255] {
        let valid_total = if r == 0 {
            2 * Cache::SIZE
        } else {
            2 * Cache::SIZE + r + 1
        };
        for g in [0usize, 3, 7] {
            let mut scores = Vec::with_capacity(valid_total);
            let mut top = f32::NEG_INFINITY;
            for tok in 0..valid_total {
                let mut dot = 0.0f32;
                for d in 0..head {
                    dot += q_vec[(r * groups + g) * head + d].to_f32()
                        * pool[(tok * 2) * head + d].to_f32();
                }
                let s = dot * scale;
                top = top.max(s);
                scores.push(s);
            }
            let exps: Vec<f32> = scores.iter().map(|&s| (s - top).exp()).collect();
            let denom: f32 = exps.iter().sum();
            for d in 0..head {
                let want: f32 = exps
                    .iter()
                    .enumerate()
                    .map(|(tok, &w)| w * pool[(tok * 2 + 1) * head + d].to_f32())
                    .sum::<f32>()
                    / denom;
                let actual = got[(r * groups + g) * head + d].to_f32();
                assert!(actual.is_finite(), "r={r} g={g} d={d} non-finite {actual}");
                let err = (actual - want).abs();
                if err > max_err {
                    max_err = err;
                }
                assert!(
                    err <= 1.0 / 32.0,
                    "r={r} g={g} d={d} got={actual} want={want}"
                );
            }
        }
    }
    println!("SHARED_PREFIX_GQA_PARITY max_err={max_err:.6}");
}

type MoeSmall =
    StackedSwiGlu<MoeRowsSmall, MoeHidden, MoeInter, MoeExperts, MoeTopK, MoeWave, Chip>;
type MoeFull = StackedSwiGlu<MoeRowsFull, MoeHidden, MoeInter, MoeExperts, MoeTopK, MoeWave, Chip>;

#[device(chip = 1)]
fn moe_small_live(
    device: &mut Device,
    moe: &MoeSmall,
    x: &HbmTensor<bf16, Chip, m![MoeRowsSmall, MoeHidden]>,
    routes: &Routes<MoeRowsSmall, MoeTopK, Chip>,
    residual: &HbmTensor<bf16, Chip, m![MoeRowsSmall, MoeHidden]>,
    live_rows: &Value<Chip>,
) -> HbmTensor<bf16, Chip, m![MoeRowsSmall, MoeHidden]> {
    Op::forward(moe, device, (x, routes, residual, live_rows))
}

#[device(chip = 1)]
fn moe_full_live(
    device: &mut Device,
    moe: &MoeFull,
    x: &HbmTensor<bf16, Chip, m![MoeRowsFull, MoeHidden]>,
    routes: &Routes<MoeRowsFull, MoeTopK, Chip>,
    residual: &HbmTensor<bf16, Chip, m![MoeRowsFull, MoeHidden]>,
    live_rows: &Value<Chip>,
) -> HbmTensor<bf16, Chip, m![MoeRowsFull, MoeHidden]> {
    Op::forward(moe, device, (x, routes, residual, live_rows))
}

fn ref_moe_row(
    r: usize,
    live: usize,
    x: &[bf16],
    res: &[bf16],
    indices: &[i32],
    weights: &[f32],
    gu_codes: &[f8e4m3],
    gu_scales: &[f32],
    down_codes: &[f8e4m3],
    down_scales: &[f32],
) -> Vec<f32> {
    let h = MoeHidden::SIZE;
    let inter = MoeInter::SIZE;
    let k_n = MoeTopK::SIZE;
    if r >= live {
        return (0..h).map(|j| res[r * h + j].to_f32()).collect();
    }
    let mut acc = vec![0.0f32; h];
    let x_row: Vec<f32> = (0..h).map(|j| x[r * h + j].to_f32()).collect();
    let max_abs = x_row.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    let x_scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
    let x_q: Vec<f32> = x_row
        .iter()
        .map(|&v| f8e4m3::from_f32(v / x_scale).to_f32())
        .collect();
    for k in 0..k_n {
        let e = indices[(r * k_n + k) * 2] as usize;
        let rw = weights[(r * k_n + k) * 2];
        let gu_base = e * 2 * inter * h;
        let gs_base = e * 2 * inter;
        let mut mid = vec![0.0f32; inter];
        for i in 0..inter {
            let mut g_dot = 0.0f32;
            let mut u_dot = 0.0f32;
            for j in 0..h {
                g_dot += x_q[j] * gu_codes[gu_base + i * h + j].to_f32();
                u_dot += x_q[j] * gu_codes[gu_base + (inter + i) * h + j].to_f32();
            }
            let g = bf16::from_f32(g_dot * x_scale * gu_scales[gs_base + i]).to_f32();
            let u = bf16::from_f32(u_dot * x_scale * gu_scales[gs_base + inter + i]).to_f32();
            let silu = g / (1.0 + (-g).exp());
            mid[i] = bf16::from_f32(silu * u).to_f32();
        }
        let d_base = e * h * inter;
        let ds_base = e * h;
        for j in 0..h {
            let mut dot = 0.0f32;
            for i in 0..inter {
                dot += mid[i] * down_codes[d_base + j * inter + i].to_f32();
            }
            let y = bf16::from_f32(dot * down_scales[ds_base + j]).to_f32();
            acc[j] += y * rw;
        }
    }
    for j in 0..h {
        acc[j] = bf16::from_f32(acc[j] + res[r * h + j].to_f32()).to_f32();
    }
    acc
}

/// StackedSwiGlu matches FP8 SwiGLU reference across live-row small, Wave-0 + overflow, and uniform paths.
#[tokio::test(flavor = "current_thread")]
async fn stacked_moe_lever_parity() {
    let mut device = Device::new(moe_small_live.topology()).unwrap();
    let e_n = MoeExperts::SIZE;
    let h = MoeHidden::SIZE;
    let inter = MoeInter::SIZE;
    let k_n = MoeTopK::SIZE;

    let mut gu_src = vec![f8e4m3::from_f32(0.0); e_n * 2 * inter * h];
    let mut gu_sc = vec![0.0f32; e_n * 2 * inter];
    let mut dn_src = vec![f8e4m3::from_f32(0.0); e_n * h * inter];
    let mut dn_sc = vec![0.0f32; e_n * h];
    for e in 0..e_n {
        let sign = if e % 2 == 0 { 1.0f32 } else { -1.0f32 };
        let scale = 0.02 + (e % 7) as f32 * 0.005;
        for term in 0..2 {
            for i in 0..inter {
                gu_sc[(e * 2 + term) * inter + i] = scale * if term == 0 { 1.0 } else { 0.75 };
                let base = ((e * 2 + term) * inter + i) * h;
                for j in 0..h {
                    let v = (((e * 3 + i * 5 + j * 7 + term * 11) % 13) as f32 - 6.0) * 0.25 * sign;
                    gu_src[base + j] = f8e4m3::from_f32(v);
                }
            }
        }
        for j in 0..h {
            dn_sc[e * h + j] = 0.015 + ((e + j) % 5) as f32 * 0.002;
            let base = (e * h + j) * inter;
            for i in 0..inter {
                let v = (((e * 5 + j * 3 + i * 11) % 11) as f32 - 5.0) * 0.25 * sign;
                dn_src[base + i] = f8e4m3::from_f32(v);
            }
        }
    }

    let gu_host = pack_gate_up_fp8::<MoeExperts, MoeHidden, MoeInter, Chip>(&gu_src);
    let gs_host = pack_gate_up_scales::<MoeExperts, MoeInter, Chip>(&gu_sc);
    let dn_host = pack_down_fp8::<MoeExperts, MoeHidden, MoeInter, Chip>(&dn_src);
    let ds_host = pack_down_scales::<MoeExperts, MoeHidden, MoeInter, Chip>(&dn_sc);
    let local_ids_vec: Vec<i32> = (0..e_n).flat_map(|e| [e as i32, 0]).collect();

    let ranks_small = HostTensor::<i32, m![MoeRowsSmall, 1 # 2]>::from_vec(
        (0..MoeRowsSmall::SIZE).flat_map(|r| [((MoeRowsSmall::SIZE - 1 - r) as i32) << 8, 0]),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let weights_small = StackedFp8::new(
        gu_host.to_hbm(&mut device.pdma).await.unwrap(),
        gs_host.to_hbm(&mut device.pdma).await.unwrap(),
        dn_host.to_hbm(&mut device.pdma).await.unwrap(),
        ds_host.to_hbm(&mut device.pdma).await.unwrap(),
    );
    let moe_small = MoeSmall::new(
        weights_small,
        HostTensor::<i32, m![MoeExperts, 1 # 2]>::from_vec(local_ids_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        ranks_small,
    );

    let x_small_vec: Vec<bf16> = (0..MoeRowsSmall::SIZE * h)
        .map(|i| bf16::from_f32((((i % 19) as f32) - 9.0) * 0.0625))
        .collect();
    let res_small_vec: Vec<bf16> = (0..MoeRowsSmall::SIZE * h)
        .map(|i| bf16::from_f32((((i % 13) as f32) - 6.0) * 0.03125))
        .collect();
    let x_small = HostTensor::<bf16, m![MoeRowsSmall, MoeHidden]>::from_vec(x_small_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let res_small =
        HostTensor::<bf16, m![MoeRowsSmall, MoeHidden]>::from_vec(res_small_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    for &(case, live, mode) in &[
        ("small_live1", 1usize, 0u8),
        ("small_live8_pairs", 8usize, 0u8),
        ("small_live32_super_skew", 32usize, 1u8),
        ("small_live32_collapse_wg1", 32usize, 2u8),
        ("small_live64_collapse_wg2", 64usize, 2u8),
    ] {
        let mut idx_vec = vec![0i32; MoeRowsSmall::SIZE * k_n * 2];
        let mut w_vec = vec![0.0f32; MoeRowsSmall::SIZE * k_n * 2];
        for r in 0..MoeRowsSmall::SIZE {
            for k in 0..k_n {
                let e = if mode == 1 && r < 14 && k == 0 {
                    3
                } else if mode == 2 {
                    (k * 17 + 5) % e_n
                } else {
                    (r * k_n + k * 17 + 5) % e_n
                };
                idx_vec[(r * k_n + k) * 2] = e as i32;
                w_vec[(r * k_n + k) * 2] = 0.125;
            }
        }
        let routes = Routes::<MoeRowsSmall, MoeTopK, Chip> {
            indices: HostTensor::<i32, m![MoeRowsSmall, MoeTopK, 1 # 2]>::from_vec(idx_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            weights: HostTensor::<f32, m![MoeRowsSmall, MoeTopK, 1 # 2]>::from_vec(w_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };
        let live_val: Value<Chip> = HostTensor::<i32, m![1]>::from_vec(vec![live as i32])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into();
        let got = launch(
            moe_small_live,
            (
                &mut device,
                &moe_small,
                &x_small,
                &routes,
                &res_small,
                &live_val,
            ),
        )
        .await
        .unwrap()
        .to_host::<m![MoeRowsSmall, MoeHidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

        let mut max_err = 0.0f32;
        let mut max_inactive_err = 0.0f32;
        for r in 0..MoeRowsSmall::SIZE {
            for j in 0..h {
                assert!(
                    got[r * h + j].to_f32().is_finite(),
                    "{case}: r={r} j={j} non-finite"
                );
            }
            if r < live && (r < 4 || r == live - 1 || r == 13) {
                let want = ref_moe_row(
                    r,
                    live,
                    &x_small_vec,
                    &res_small_vec,
                    &idx_vec,
                    &w_vec,
                    &gu_src,
                    &gu_sc,
                    &dn_src,
                    &dn_sc,
                );
                for j in 0..h {
                    let err = (got[r * h + j].to_f32() - want[j]).abs();
                    max_err = max_err.max(err);
                    assert!(
                        err <= 0.15,
                        "{case}: r={r} j={j} got={} want={}",
                        got[r * h + j].to_f32(),
                        want[j]
                    );
                }
            } else if r >= live {
                for j in 0..h {
                    let err = (got[r * h + j].to_f32() - res_small_vec[r * h + j].to_f32()).abs();
                    max_inactive_err = max_inactive_err.max(err);
                    assert_eq!(
                        err,
                        0.0,
                        "{case}: inactive r={r} j={j} got={} res={}",
                        got[r * h + j].to_f32(),
                        res_small_vec[r * h + j].to_f32()
                    );
                }
            }
        }
        println!("MOE_PARITY case={case} max_err={max_err:.6} inactive_err={max_inactive_err:.6}");
    }

    let ranks_full = HostTensor::<i32, m![MoeRowsFull, 1 # 2]>::from_vec(
        (0..MoeRowsFull::SIZE).flat_map(|r| [((MoeRowsFull::SIZE - 1 - r) as i32) << 8, 0]),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let weights_full = StackedFp8::new(
        gu_host.to_hbm(&mut device.pdma).await.unwrap(),
        gs_host.to_hbm(&mut device.pdma).await.unwrap(),
        dn_host.to_hbm(&mut device.pdma).await.unwrap(),
        ds_host.to_hbm(&mut device.pdma).await.unwrap(),
    );
    let moe_full = MoeFull::new(
        weights_full,
        HostTensor::<i32, m![MoeExperts, 1 # 2]>::from_vec(local_ids_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        ranks_full,
    );

    let x_full_vec: Vec<bf16> = (0..MoeRowsFull::SIZE * h)
        .map(|i| bf16::from_f32((((i % 19) as f32) - 9.0) * 0.0625))
        .collect();
    let res_full_vec: Vec<bf16> = (0..MoeRowsFull::SIZE * h)
        .map(|i| bf16::from_f32((((i % 13) as f32) - 6.0) * 0.03125))
        .collect();
    let x_full = HostTensor::<bf16, m![MoeRowsFull, MoeHidden]>::from_vec(x_full_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let res_full = HostTensor::<bf16, m![MoeRowsFull, MoeHidden]>::from_vec(res_full_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    for &(case, mode) in &[
        ("full_balanced_w1", 0u8),
        ("full_skewed_w3_wave0_overflow", 1u8),
        ("full_uniform_w32", 2u8),
    ] {
        let mut idx_vec = vec![0i32; MoeRowsFull::SIZE * k_n * 2];
        let mut w_vec = vec![0.0f32; MoeRowsFull::SIZE * k_n * 2];
        for r in 0..MoeRowsFull::SIZE {
            for k in 0..k_n {
                let e = match mode {
                    0 => (r + k * 32) % e_n,
                    1 => {
                        if r < 20 && k == 0 {
                            7
                        } else if r < 14 && k == 1 {
                            19
                        } else {
                            (r + k * 32) % e_n
                        }
                    }
                    _ => k,
                };
                idx_vec[(r * k_n + k) * 2] = e as i32;
                w_vec[(r * k_n + k) * 2] = 0.125;
            }
        }
        let routes = Routes::<MoeRowsFull, MoeTopK, Chip> {
            indices: HostTensor::<i32, m![MoeRowsFull, MoeTopK, 1 # 2]>::from_vec(idx_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            weights: HostTensor::<f32, m![MoeRowsFull, MoeTopK, 1 # 2]>::from_vec(w_vec.clone())
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
        };
        let live_val: Value<Chip> =
            HostTensor::<i32, m![1]>::from_vec(vec![MoeRowsFull::SIZE as i32])
                .to_hbm(&mut device.pdma)
                .await
                .unwrap()
                .into();
        let got = launch(
            moe_full_live,
            (
                &mut device,
                &moe_full,
                &x_full,
                &routes,
                &res_full,
                &live_val,
            ),
        )
        .await
        .unwrap()
        .to_host::<m![MoeRowsFull, MoeHidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

        let mut max_err = 0.0f32;
        for r in 0..MoeRowsFull::SIZE {
            for j in 0..h {
                assert!(
                    got[r * h + j].to_f32().is_finite(),
                    "{case}: r={r} j={j} non-finite"
                );
            }
        }
        for &r in &[0usize, 1, 7, 13, 19, 64, 128, 255] {
            let want = ref_moe_row(
                r,
                MoeRowsFull::SIZE,
                &x_full_vec,
                &res_full_vec,
                &idx_vec,
                &w_vec,
                &gu_src,
                &gu_sc,
                &dn_src,
                &dn_sc,
            );
            for j in 0..h {
                let err = (got[r * h + j].to_f32() - want[j]).abs();
                max_err = max_err.max(err);
                assert!(
                    err <= 0.15,
                    "{case}: r={r} j={j} got={} want={}",
                    got[r * h + j].to_f32(),
                    want[j]
                );
            }
        }
        println!("MOE_PARITY case={case} max_err={max_err:.6}");
    }
}

#[device(chip = 1)]
fn route_softmax_r64(
    device: &mut Device,
    router: &SoftmaxTopKRouter<MoeExperts, MoeTopK, MoeHidden, Chip, true, UNIT_SCALE, ()>,
    logits: &HbmTensor<bf16, Chip, m![MoeRowsSmall, MoeExperts]>,
) -> (
    HbmTensor<i32, Chip, m![MoeRowsSmall, MoeTopK, 1 # 2]>,
    HbmTensor<f32, Chip, m![MoeRowsSmall, MoeTopK, 1 # 2]>,
) {
    let routes = Op::forward(router, device, logits);
    (routes.indices, routes.weights)
}

/// Packed-key rolled SoftmaxTopKRouter matches exact tie-breaking and normalized weights on bf16 logits.
#[tokio::test(flavor = "current_thread")]
async fn softmax_router_r64_parity() {
    let mut device = Device::new(route_softmax_r64.topology()).unwrap();
    let rows = MoeRowsSmall::SIZE;
    let experts = MoeExperts::SIZE;
    let top_k = MoeTopK::SIZE;

    let ranks_vec: Vec<i32> = (0..experts).map(|e| (experts - 1 - e) as i32).collect();
    let ranks = HostTensor::<i32, m![MoeExperts]>::from_vec(ranks_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let router =
        SoftmaxTopKRouter::<MoeExperts, MoeTopK, MoeHidden, Chip, true, UNIT_SCALE, ()>::new(
            (),
            ranks,
        );

    let mut logits_bf16 = vec![bf16::from_f32(0.0); rows * experts];
    for r in 0..rows {
        for e in 0..experts {
            let v = if r == 0 {
                match e % 16 {
                    0 => 2.0,
                    1 => -0.0,
                    2 => 0.0,
                    3 => -1.5,
                    _ => -4.0 - (e % 7) as f32 * 0.25,
                }
            } else if r == 1 {
                -0.5 - ((e * 3 + 1) % 11) as f32 * 0.25
            } else {
                (((r * 13 + e * 7) % 37) as f32 - 18.0) * 0.125
            };
            logits_bf16[r * experts + e] = bf16::from_f32(v);
        }
    }
    let logits_hbm =
        HostTensor::<bf16, m![MoeRowsSmall, MoeExperts]>::from_vec(logits_bf16.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let (got_idx_hbm, got_wt_hbm) = launch(route_softmax_r64, (&mut device, &router, &logits_hbm))
        .await
        .unwrap();
    let got_ids = got_idx_hbm
        .to_host::<m![MoeRowsSmall, MoeTopK, 1 # 2]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let got_wts = got_wt_hbm
        .to_host::<m![MoeRowsSmall, MoeTopK, 1 # 2]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let mut max_w_err = 0.0f32;
    for r in 0..rows {
        let row_f32: Vec<f32> = (0..experts)
            .map(|e| logits_bf16[r * experts + e].to_f32())
            .collect();
        let (want_ids, want_wts) = route_softmax_topk(&row_f32, top_k, true, 1.0);
        for k in 0..top_k {
            let gi = got_ids[(r * top_k + k) * 2];
            let gw = got_wts[(r * top_k + k) * 2];
            assert_eq!(
                gi, want_ids[k],
                "row={r} k={k}: got id {gi}, want {}",
                want_ids[k]
            );
            let err = (gw - want_wts[k]).abs();
            max_w_err = max_w_err.max(err);
            assert!(
                err <= 1e-4,
                "row={r} k={k}: got weight {gw}, want {}",
                want_wts[k]
            );
        }
    }
    println!("ROUTER_PARITY rows={rows} max_w_err={max_w_err:.6}");
}

#[device(chip = 1)]
fn small_swiglu_down_r64(
    device: &mut Device,
    down: &Linear<MoeInter, MoeHidden, Chip, GroupedFp8<MoeInter, MoeHidden, Chip>>,
    gate_up: &HbmTensor<bf16, Chip, m![MoeRowsSmall, { Symbol<GateUp<MoeInter>> }]>,
) -> HbmTensor<bf16, Chip, m![MoeRowsSmall, MoeHidden]> {
    let mut gu_copy: HbmTensor<bf16, Chip, m![MoeRowsSmall, { Symbol<GateUp<MoeInter>> }]> =
        HbmTensor::new();
    gate_up
        .view()
        .to_hbm_view(&mut device.tdma, gu_copy.view_mut());
    let mid = Op::forward(&SwiGlu, device, &Small(gu_copy));
    Op::forward(down, device, &mid).0
}

/// Small<64> SwiGlu (256-B bursts) + FP8 down (InterTranspose store) matches CPU reference across all 64 rows.
#[tokio::test(flavor = "current_thread")]
async fn small_swiglu_down_r64_parity() {
    let mut device = Device::new(small_swiglu_down_r64.topology()).unwrap();
    let rows = MoeRowsSmall::SIZE;
    let inter = MoeInter::SIZE;
    let hidden = MoeHidden::SIZE;
    let mut gu = vec![bf16::from_f32(0.0); rows * 2 * inter];
    for r in 0..rows {
        for c in 0..inter {
            let g = (((r * 7 + c * 3) % 17) as f32 - 8.0) * 0.125;
            let u = (((r * 5 + c * 11) % 13) as f32 - 6.0) * 0.125;
            gu[r * 2 * inter + c] = bf16::from_f32(g);
            gu[r * 2 * inter + inter + c] = bf16::from_f32(u);
        }
    }
    let mut w_raw = vec![f8e4m3::from_f32(0.0); hidden * inter];
    for o in 0..hidden {
        for k in 0..inter {
            let v = if ((o + k) % 3) == 0 {
                0.25
            } else if ((o + k) % 3) == 1 {
                -0.125
            } else {
                0.0625
            };
            w_raw[o * inter + k] = f8e4m3::from_f32(v);
        }
    }
    let scales_vec: Vec<f32> = (0..hidden)
        .map(|o| (1.0 + (o % 5) as f32 * 0.25) / 64.0)
        .collect();
    let codes =
        grouped::pack_packets::<MoeInter, MoeHidden, Chip, grouped::DefaultTile>(HostTensor::<
            f8e4m3,
            m![{ Chip }, MoeHidden, MoeInter],
        >::from_vec(
            w_raw.clone()
        ))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = HostTensor::<f32, m![{ Chip }, MoeHidden]>::from_vec(scales_vec.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let down: Linear<MoeInter, MoeHidden, Chip, GroupedFp8<MoeInter, MoeHidden, Chip>> =
        Linear::new(Weight::new(fp8::Rows::new(codes, scales)));
    let gu_hbm =
        HostTensor::<bf16, m![MoeRowsSmall, { Symbol<GateUp<MoeInter>> }]>::from_vec(gu.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let got = launch(small_swiglu_down_r64, (&mut device, &down, &gu_hbm))
        .await
        .unwrap()
        .to_host::<m![MoeRowsSmall, MoeHidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();

    let mut max_err = 0.0f32;
    for r in 0..rows {
        let mut mid = vec![0.0f32; inter];
        for c in 0..inter {
            let g = gu[r * 2 * inter + c].to_f32();
            let u = gu[r * 2 * inter + inter + c].to_f32();
            let s = bf16::from_f32(g / (1.0 + (-g).exp())).to_f32();
            mid[c] = bf16::from_f32(s * u).to_f32();
        }
        for o in 0..hidden {
            let mut acc = 0.0f32;
            for k in 0..inter {
                acc += mid[k] * w_raw[o * inter + k].to_f32();
            }
            let want = bf16::from_f32(acc * scales_vec[o]).to_f32();
            let g = got[r * hidden + o].to_f32();
            assert!(g.is_finite(), "r={r} o={o} non-finite {g}");
            let err = (g - want).abs();
            max_err = max_err.max(err);
            assert!(err <= 0.08, "r={r} o={o} got={g} want={want} err={err}");
        }
    }
    println!("SMALL_SWIGLU_DOWN_PARITY rows={rows} max_err={max_err:.6}");
}
