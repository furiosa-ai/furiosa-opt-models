#![feature(register_tool)]
#![register_tool(furiosa_opt)]

use furiosa_opt_models::Module;
use furiosa_opt_models::ops::attention::geometry;
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::convolution::causal::{CausalConv1d, ConvState};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::memory;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_std::prelude::*;

axes![
    ConvTaps = 4,
    ConvCh = 6144,
    ConvRows64 = 64,
    SharedRows = 256,
    SharedKv = 1,
    SharedGroups = 8,
    SharedHead = 256,
    SharedQueries = 2048,
    SharedWindows = 4,
    PoolBlocks = 96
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
        println!("CONV1D_PARITY step={step} max_err={max_err:.6}");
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
