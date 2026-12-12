//! Single-layer Whisper-Medium BF16 cross-decoder block (`Rows<256>`, `H=1024, I=4096`, `LayerNorm`
//! + self-attn + cross-attn + `Gelu`) 1-chip RNGD silicon ABBA (`Before` vs `Ours @generated`).

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};

use common::{
    NpuSpan, NpuSubscriber, Scenario, ScenarioKind, env_usize, fill_bf16, matrix, median,
    upload_kv_pool, upload_scenario,
};
use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::models::encoder_decoder::whisper;
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::normalization::LayerNorm;
use furiosa_opt_models::ops::pointwise::activation::Gelu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, KvRows, Rows, SelfAttention,
};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries, SpreadActivation,
};
use furiosa_opt_models::schedule::encoder_decoder::{CrossAttention, CrossDecoderLayerState};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

type Hidden = EncoderHidden;
type Inter = EncoderIntermediate;
type KvW = EncoderKvWidth;
type Queries = EncoderQueries;

fn ln_params(seed: u64) -> (Vec<bf16>, Vec<bf16>) {
    let w = fill_bf16(Hidden::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect();
    let b = fill_bf16(Hidden::SIZE, seed ^ 0x55, 0.05);
    (w, b)
}

async fn upload_ln(device: &mut Device, seed: u64) -> EncoderLayerNorm {
    let (wv, bv) = ln_params(seed);
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(wv)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("ln w");
    let b = HostTensor::<bf16, m![Hidden]>::from_vec(bv)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("ln b");
    let eps = HostTensor::<f32, m![1]>::from_vec(vec![1e-5_f32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("ln eps");
    LayerNorm::new(w, b, eps)
}

fn erf_approx(x: f64) -> f64 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let a = x.abs();
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0
        - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t
            + 0.254829592)
            * t
            * (-a * a).exp();
    sign * y
}

fn ln_ref(x: &[f64], seed: u64) -> Vec<f64> {
    let (w, b) = ln_params(seed);
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (var + 1e-5).sqrt();
    x.iter()
        .zip(w.iter().zip(&b))
        .map(|(&v, (&g, &bi))| {
            let y = (v - mean) * inv * f64::from(g.to_f32()) + f64::from(bi.to_f32());
            f64::from(bf16::from_f32(y as f32).to_f32())
        })
        .collect()
}

fn matvec_par(x: &[f64], w: &[bf16], out: usize, inp: usize) -> Vec<f64> {
    let mut y = vec![0.0f64; out];
    let threads = 16usize.min(out);
    let chunk = out.div_ceil(threads);
    std::thread::scope(|s| {
        for (ti, yc) in y.chunks_mut(chunk).enumerate() {
            let start = ti * chunk;
            s.spawn(move || {
                for (di, slot) in yc.iter_mut().enumerate() {
                    let row = &w[(start + di) * inp..(start + di + 1) * inp];
                    let mut acc = 0.0f64;
                    for j in 0..inp {
                        acc += x[j] * f64::from(row[j].to_f32());
                    }
                    *slot = f64::from(bf16::from_f32(acc as f32).to_f32());
                }
            });
        }
    });
    y
}

fn attend_ref(q: &[f64], kv_seed: u64, table_row0: &[i32], bias_row0: &[f32]) -> Vec<f64> {
    let (kh, hd) = (KvHeads::SIZE, Head::SIZE);
    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let elems = stride / size_of::<bf16>();
    let scale = 1.0 / (hd as f64).sqrt();
    let ctx = Cache::SIZE;
    let mut k_seq = vec![0.0f64; ctx * kh * hd];
    let mut v_seq = vec![0.0f64; ctx * kh * hd];
    for bi in 0..BlockIndex::SIZE {
        let b = (table_row0[bi] as usize) / stride;
        let vals = fill_bf16(elems, kv_seed + b as u64, 0.125);
        for t in 0..KvBlock::SIZE {
            let tok = bi * KvBlock::SIZE + t;
            for head in 0..kh {
                for d in 0..hd {
                    k_seq[(tok * kh + head) * hd + d] =
                        f64::from(vals[((t * 2) * kh + head) * hd + d].to_f32());
                    v_seq[(tok * kh + head) * hd + d] =
                        f64::from(vals[((t * 2 + 1) * kh + head) * hd + d].to_f32());
                }
            }
        }
    }
    let mut out = vec![0.0f64; Queries::SIZE];
    for head in 0..kh {
        let mut scores = vec![0.0f64; ctx];
        let mut smax = f64::NEG_INFINITY;
        for tok in 0..ctx {
            let bv = f64::from(bias_row0[tok]);
            if bv.is_infinite() {
                scores[tok] = f64::NEG_INFINITY;
                continue;
            }
            let mut dot = 0.0f64;
            for d in 0..hd {
                dot += q[head * hd + d] * k_seq[(tok * kh + head) * hd + d];
            }
            let s = dot * scale + bv;
            scores[tok] = s;
            if s > smax {
                smax = s;
            }
        }
        let mut sum = 0.0f64;
        for s in &mut scores {
            *s = (*s - smax).exp();
            sum += *s;
        }
        for d in 0..hd {
            let mut acc = 0.0f64;
            for tok in 0..ctx {
                acc += (scores[tok] / sum) * v_seq[(tok * kh + head) * hd + d];
            }
            out[head * hd + d] = f64::from(bf16::from_f32(acc as f32).to_f32());
        }
    }
    out
}

fn add_ref(a: &[f64], b: &[f64]) -> Vec<f64> {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| f64::from(bf16::from_f32((x + y) as f32).to_f32()))
        .collect()
}

fn cpu_whisper_row0(x_row: &[bf16], table_row0: &[i32], bias_row0: &[f32]) -> Vec<f64> {
    let (h, q_w, i_w) = (Hidden::SIZE, Queries::SIZE, Inter::SIZE);
    let x0: Vec<f64> = x_row.iter().map(|v| f64::from(v.to_f32())).collect();
    let n1 = ln_ref(&x0, 0x111);
    let sq = matvec_par(&n1, &fill_bf16(q_w * h, 0x211, 0.02), q_w, h);
    let sa = attend_ref(&sq, 0x610, table_row0, bias_row0);
    let so = matvec_par(&sa, &fill_bf16(h * q_w, 0x214, 0.02), h, q_w);
    let r1 = add_ref(&x0, &so);

    let n2 = ln_ref(&r1, 0x222);
    let cq = matvec_par(&n2, &fill_bf16(q_w * h, 0x231, 0.02), q_w, h);
    let ca = attend_ref(&cq, 0x710, table_row0, bias_row0);
    let co = matvec_par(&ca, &fill_bf16(h * q_w, 0x234, 0.02), h, q_w);
    let r2 = add_ref(&r1, &co);

    let n3 = ln_ref(&r2, 0x311);
    let up = matvec_par(&n3, &fill_bf16(i_w * h, 0x411, 0.02), i_w, h);
    let inv_s2 = 1.0 / 2.0f64.sqrt();
    let act: Vec<f64> = up
        .iter()
        .map(|&v| {
            f64::from(bf16::from_f32((0.5 * v * (1.0 + erf_approx(v * inv_s2))) as f32).to_f32())
        })
        .collect();
    let dn = matvec_par(&act, &fill_bf16(h * i_w, 0x412, 0.02), h, i_w);
    add_ref(&r2, &dn)
}

#[device(chip = 1)]
fn run_whisper_block(
    device: &mut Device,
    block: &whisper::Block,
    input: &BlockRows<Hidden>,
    self_kv: &Blocks<KvHeads, Head>,
    cross_kv: &Blocks<KvHeads, Head>,
    table: &HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    live: &Value,
    k_out: &mut KvRows<KvW>,
    v_out: &mut KvRows<KvW>,
    ck_out: &mut KvRows<KvW>,
    cv_out: &mut KvRows<KvW>,
) -> BlockRows<Hidden> {
    let mut state = CrossDecoderLayerState {
        self_state: BlockState {
            paged: gqa::Paged {
                blocks: self_kv,
                table,
                lengths,
            },
            bias,
            rest,
            k_out,
            v_out,
        },
        cross_state: BlockState {
            paged: gqa::Paged {
                blocks: cross_kv,
                table,
                lengths,
            },
            bias,
            rest,
            k_out: ck_out,
            v_out: cv_out,
        },
    };
    block.forward_scheduled(device, &mut state, input, live)
}

#[tokio::test(flavor = "current_thread")]
async fn whisper_medium_generated_abba() {
    let warmup = env_usize("ABBA_WARMUP", 3);
    let iters = env_usize("ABBA_ITERS", 10);
    let input_vec = fill_bf16(Rows::SIZE * Hidden::SIZE, 0x511, 0.5);

    let sc1 = Scenario {
        name: "M1_ctx512",
        kind: ScenarioKind::Decode { batch: 1, ctx: 512 },
    };
    let (tbl1, _len1, bias1) = sc1.build_host();
    let cpu_row0 = cpu_whisper_row0(
        &input_vec[..Hidden::SIZE],
        &tbl1[..ContextWindows::SIZE * BlockIndex::SIZE],
        &bias1[..ContextWindows::SIZE * Cache::SIZE],
    );

    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let block = whisper::Block {
        stage_in: Default::default(),
        norm1: upload_ln(&mut device, 0x111).await,
        self_attn: SelfAttention::<Hidden, Queries, KvW, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvW, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvW, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        attn_add: Add,
        self_add: Add,
        norm2: upload_ln(&mut device, 0x222).await,
        cross_attn: CrossAttention {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x231).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x234).await,
        },
        cross_add: Add,
        norm3: upload_ln(&mut device, 0x311).await,
        mlp: EncoderMlp {
            up_proj: matrix::<Inter, Hidden>(&mut device, 0x411).await,
            act: SpreadActivation(Gelu),
            down_proj: matrix::<Hidden, Inter>(&mut device, 0x412).await,
        },
        mlp_add: Add,
        stage_out: Default::default(),
    };
    let input = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(input_vec)
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("input");
    let self_kv = upload_kv_pool(&mut device, 0x610).await;
    let cross_kv = upload_kv_pool(&mut device, 0x710).await;
    let mut k_out = HostTensor::<bf16, m![Rows, KvW]>::zero()
        .to_hbm::<Chip, m![Rows, KvW]>(&mut device.pdma)
        .await
        .expect("k");
    let mut v_out = HostTensor::<bf16, m![Rows, KvW]>::zero()
        .to_hbm::<Chip, m![Rows, KvW]>(&mut device.pdma)
        .await
        .expect("v");
    let mut ck_out = HostTensor::<bf16, m![Rows, KvW]>::zero()
        .to_hbm::<Chip, m![Rows, KvW]>(&mut device.pdma)
        .await
        .expect("ck");
    let mut cv_out = HostTensor::<bf16, m![Rows, KvW]>::zero()
        .to_hbm::<Chip, m![Rows, KvW]>(&mut device.pdma)
        .await
        .expect("cv");

    let scenarios = [
        Scenario {
            name: "M1_ctx512",
            kind: ScenarioKind::Decode { batch: 1, ctx: 512 },
        },
        Scenario {
            name: "M32_ctx512",
            kind: ScenarioKind::Decode {
                batch: 32,
                ctx: 512,
            },
        },
        Scenario {
            name: "M64_ctx512",
            kind: ScenarioKind::Decode {
                batch: 64,
                ctx: 512,
            },
        },
        Scenario {
            name: "M128_ctx512",
            kind: ScenarioKind::Decode {
                batch: 128,
                ctx: 512,
            },
        },
    ];
    let live_before = HostTensor::<i32, m![1]>::from_vec(vec![Rows::SIZE as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("live_before");

    for sc in scenarios {
        let m = sc.live_rows();
        let (table, lengths, bias, rest, live_ours) = upload_scenario(&mut device, sc, None).await;
        let mut run_arm = async |lv: &Value| -> (Vec<f64>, Vec<bf16>) {
            let mut ts = Vec::with_capacity(iters);
            let mut last = None;
            for step in 0..warmup + iters {
                spans.lock().expect("lock").clear();
                let out = launch(
                    run_whisper_block,
                    (
                        &mut device,
                        &block,
                        &input,
                        &self_kv,
                        &cross_kv,
                        &table,
                        &lengths,
                        &bias,
                        &rest,
                        lv,
                        &mut k_out,
                        &mut v_out,
                        &mut ck_out,
                        &mut cv_out,
                    ),
                )
                .await
                .expect("whisper launch");
                if step >= warmup {
                    let cyc = spans
                        .lock()
                        .expect("lock")
                        .iter()
                        .filter(|s| s.name == "Task")
                        .map(|s| s.end.saturating_sub(s.begin))
                        .max()
                        .unwrap_or(0);
                    ts.push(cyc as f64 / 2e6);
                }
                last = Some(out);
            }
            (
                ts,
                last.expect("out")
                    .to_host::<m![Rows, Hidden]>(&mut device.pdma)
                    .await
                    .expect("host")
                    .into_vec(),
            )
        };

        let (tb1, out_b) = run_arm(&live_before).await;
        let (to1, out_o) = run_arm(&live_ours).await;
        let (to2, _) = run_arm(&live_ours).await;
        let (tb2, _) = run_arm(&live_before).await;
        let (mut ba, mut oa) = (tb1, to1);
        ba.extend(tb2);
        oa.extend(to2);
        let (mb, mo) = (median(&ba), median(&oa));
        assert!(
            mo < mb,
            "Whisper {}: Ours {mo:.4} >= Before {mb:.4}",
            sc.name
        );

        let ln = m * Hidden::SIZE;
        assert!(out_o[..ln].iter().all(|v| v.to_f32().is_finite()));
        let ulp = out_o[..ln]
            .iter()
            .zip(&out_b[..ln])
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap_or(0);
        assert_eq!(ulp, 0, "Whisper {} max_ulp={ulp}", sc.name);

        let cl2 = if m == 1 {
            let num: f64 = out_o[..Hidden::SIZE]
                .iter()
                .zip(&cpu_row0)
                .map(|(a, &r)| (f64::from(a.to_f32()) - r).powi(2))
                .sum();
            let den: f64 = cpu_row0.iter().map(|r| r * r).sum();
            let rel = (num / den.max(1e-12)).sqrt();
            assert!(rel < 5e-3, "Whisper CPU parity rel_l2={rel:.4e}");
            rel
        } else {
            0.0
        };
        eprintln!(
            "ABBA_ROW family=whisper_cross scenario={} m={} before_ms={mb:.4} ours_ms={mo:.4} speedup={:.2}x max_ulp={ulp} cpu_rel_l2={cl2:.4e} nan=0",
            sc.name,
            m,
            mb / mo
        );
    }
}
