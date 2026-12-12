//! Single-layer Mixtral/OLMoE sparse MoE decoder block (`Rows<256>`, `H=4096, I=512, E=64, K=8`)
//! 1-chip RNGD silicon ABBA (`Before` fixed envelope vs `Ours` bucket-free `@generated`).

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{
    NpuSpan, NpuSubscriber, Scenario, ScenarioKind, env_usize, fill_bf16, matrix, median,
    upload_kv_pool, upload_scenario,
};
use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::Linear;
use furiosa_opt_models::ops::linear::grouped_moe::{
    StackedFp8, StackedSwiGlu, pack_down_fp8, pack_down_scales, pack_gate_up_fp8,
    pack_gate_up_scales,
};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::routing::SoftmaxTopKRouter;
use furiosa_opt_models::ops::swiglu;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, Groups, Hidden, KvRows, KvWidth, Queries,
    Rows, SelfAttention,
};
use furiosa_opt_models::schedule::decoder::moe::{
    GateProj, MixtralBlock, MoeExperts, MoeTopK, MoeWave, RouterPad,
};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

const EPS: usize = 1e-5_f32.to_bits() as usize;
type Inter = swiglu::Intermediate<512>;

fn norm_weights(seed: u64) -> Vec<bf16> {
    fill_bf16(Hidden::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect()
}

async fn upload_norm(device: &mut Device, seed: u64) -> RmsNorm<Hidden, EPS, Chip> {
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(norm_weights(seed))
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload norm");
    RmsNorm::new(Weight::new(w))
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

fn rms_ref(x: &[f64], w: &[bf16], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter()
        .zip(w)
        .map(|(&v, &g)| {
            f64::from(bf16::from_f32((v * inv * f64::from(g.to_f32())) as f32).to_f32())
        })
        .collect()
}

#[device(chip = 1)]
fn run_mixtral_block(
    device: &mut Device,
    block: &MixtralBlock,
    input: &BlockRows<Hidden>,
    kv_blocks: &Blocks<KvHeads, Head>,
    table: &HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    live: &Value,
    k_out: &mut KvRows<KvWidth>,
    v_out: &mut KvRows<KvWidth>,
) -> BlockRows<Hidden> {
    let mut state = BlockState {
        paged: gqa::Paged {
            blocks: kv_blocks,
            table,
            lengths,
        },
        bias,
        rest,
        k_out,
        v_out,
    };
    block.forward_scheduled(device, &mut state, input, live)
}

fn build_moe_src() -> (Vec<f8e4m3>, Vec<f32>, Vec<f8e4m3>, Vec<f32>) {
    let (e_n, h, inter) = (MoeExperts::SIZE, Hidden::SIZE, Inter::SIZE);
    let mut gu_src = vec![f8e4m3::from_f32(0.0); e_n * 2 * inter * h];
    let mut gu_sc = vec![0.0f32; e_n * 2 * inter];
    let mut dn_src = vec![f8e4m3::from_f32(0.0); e_n * h * inter];
    let mut dn_sc = vec![0.0f32; e_n * h];
    std::thread::scope(|s| {
        let gu_chunks = gu_src.chunks_mut(2 * inter * h);
        let gs_chunks = gu_sc.chunks_mut(2 * inter);
        let dn_chunks = dn_src.chunks_mut(h * inter);
        let ds_chunks = dn_sc.chunks_mut(h);
        for (e, (((guc, gsc), dnc), dsc)) in gu_chunks
            .zip(gs_chunks)
            .zip(dn_chunks)
            .zip(ds_chunks)
            .enumerate()
        {
            s.spawn(move || {
                let sign = if e % 2 == 0 { 1.0f32 } else { -1.0f32 };
                let scale = 0.01 + (e % 7) as f32 * 0.002;
                for term in 0..2 {
                    for i in 0..inter {
                        gsc[term * inter + i] = scale * if term == 0 { 1.0 } else { 0.75 };
                        let base = (term * inter + i) * h;
                        for j in 0..h {
                            let v = (((e * 3 + i * 5 + j * 7 + term * 11) % 13) as f32 - 6.0)
                                * 0.125
                                * sign;
                            guc[base + j] = f8e4m3::from_f32(v);
                        }
                    }
                }
                for j in 0..h {
                    dsc[j] = 0.008 + ((e + j) % 5) as f32 * 0.001;
                    let base = j * inter;
                    for i in 0..inter {
                        let v = (((e * 5 + j * 3 + i * 11) % 11) as f32 - 5.0) * 0.125 * sign;
                        dnc[base + i] = f8e4m3::from_f32(v);
                    }
                }
            });
        }
    });
    (gu_src, gu_sc, dn_src, dn_sc)
}

fn cpu_ref_row0(
    x_row: &[bf16],
    kv_seed: u64,
    table_row0: &[i32],
    bias_row0: &[f32],
    gu_src: &[f8e4m3],
    gu_sc: &[f32],
    dn_src: &[f8e4m3],
    dn_sc: &[f32],
) -> Vec<f64> {
    let (h, q_w, kv_w, inter) = (Hidden::SIZE, Queries::SIZE, KvWidth::SIZE, Inter::SIZE);
    let (e_n, k_n, kh, g_sz, hd) = (
        MoeExperts::SIZE,
        MoeTopK::SIZE,
        KvHeads::SIZE,
        Groups::SIZE,
        Head::SIZE,
    );
    let x0: Vec<f64> = x_row.iter().map(|v| f64::from(v.to_f32())).collect();
    let n1 = rms_ref(&x0, &norm_weights(0x111), 1e-5);
    let wq = fill_bf16(q_w * h, 0x211, 0.02);
    let wo = fill_bf16(h * q_w, 0x214, 0.02);
    let wg = fill_bf16(e_n * h, 0x311, 0.02);
    let q = matvec_par(&n1, &wq, q_w, h);

    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let elems_per_blk = stride / size_of::<bf16>();
    let scale = 1.0 / (hd as f64).sqrt();
    let mut attn_out = vec![0.0f64; q_w];
    let wins = 2usize;
    let blk_toks = KvBlock::SIZE;
    let blks_per_win = BlockIndex::SIZE;
    let mut k_seq = vec![0.0f64; wins * Cache::SIZE * kh * hd];
    let mut v_seq = vec![0.0f64; wins * Cache::SIZE * kh * hd];
    for w in 0..wins {
        for bi in 0..blks_per_win {
            let b = (table_row0[w * blks_per_win + bi] as usize) / stride;
            let vals = fill_bf16(elems_per_blk, kv_seed + b as u64, 0.125);
            for t in 0..blk_toks {
                let tok = w * Cache::SIZE + bi * blk_toks + t;
                for head in 0..kh {
                    for d in 0..hd {
                        let k_idx = ((t * 2) * kh + head) * hd + d;
                        let v_idx = ((t * 2 + 1) * kh + head) * hd + d;
                        k_seq[(tok * kh + head) * hd + d] = f64::from(vals[k_idx].to_f32());
                        v_seq[(tok * kh + head) * hd + d] = f64::from(vals[v_idx].to_f32());
                    }
                }
            }
        }
    }
    let ctx_len = wins * Cache::SIZE;
    for head in 0..kh {
        for grp in 0..g_sz {
            let qh = head * g_sz + grp;
            let mut scores = vec![0.0f64; ctx_len];
            let mut smax = f64::NEG_INFINITY;
            for tok in 0..ctx_len {
                let b_val = f64::from(bias_row0[tok]);
                if b_val.is_infinite() {
                    scores[tok] = f64::NEG_INFINITY;
                    continue;
                }
                let mut dot = 0.0f64;
                for d in 0..hd {
                    dot += q[qh * hd + d] * k_seq[(tok * kh + head) * hd + d];
                }
                let s = dot * scale + b_val;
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
                for tok in 0..ctx_len {
                    acc += (scores[tok] / sum) * v_seq[(tok * kh + head) * hd + d];
                }
                attn_out[qh * hd + d] = f64::from(bf16::from_f32(acc as f32).to_f32());
            }
        }
    }
    let _ = kv_w;
    let o = matvec_par(&attn_out, &wo, h, q_w);
    let res1: Vec<f64> = x0
        .iter()
        .zip(&o)
        .map(|(&a, &b)| f64::from(bf16::from_f32((a + b) as f32).to_f32()))
        .collect();
    let n2 = rms_ref(&res1, &norm_weights(0x222), 1e-5);
    let logits = matvec_par(&n2, &wg, e_n, h);
    let lmax = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut probs: Vec<(usize, f64)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, (v - lmax).exp()))
        .collect();
    let psum: f64 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= psum;
    }
    probs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    probs.truncate(k_n);
    let wsum: f64 = probs.iter().map(|(_, p)| *p).sum();
    for (_, p) in &mut probs {
        *p /= wsum;
    }
    let max_abs = n2.iter().fold(0.0f64, |m, &v| m.max(v.abs()));
    let x_scale = if max_abs > 0.0 { max_abs / 448.0 } else { 1.0 };
    let x_q: Vec<f64> = n2
        .iter()
        .map(|&v| f64::from(f8e4m3::from_f32((v / x_scale) as f32).to_f32()))
        .collect();
    let mut moe_acc = vec![0.0f64; h];
    for &(e, rw) in &probs {
        let gu_base = e * 2 * inter * h;
        let gs_base = e * 2 * inter;
        let mut mid = vec![0.0f64; inter];
        for i in 0..inter {
            let (mut gd, mut ud) = (0.0f64, 0.0f64);
            for j in 0..h {
                gd += x_q[j] * f64::from(gu_src[gu_base + i * h + j].to_f32());
                ud += x_q[j] * f64::from(gu_src[gu_base + (inter + i) * h + j].to_f32());
            }
            let g = f64::from(
                bf16::from_f32((gd * x_scale * f64::from(gu_sc[gs_base + i])) as f32).to_f32(),
            );
            let u = f64::from(
                bf16::from_f32((ud * x_scale * f64::from(gu_sc[gs_base + inter + i])) as f32)
                    .to_f32(),
            );
            let silu = g / (1.0 + (-g).exp());
            mid[i] = f64::from(bf16::from_f32((silu * u) as f32).to_f32());
        }
        let d_base = e * h * inter;
        let ds_base = e * h;
        for j in 0..h {
            let mut dot = 0.0f64;
            for i in 0..inter {
                dot += mid[i] * f64::from(dn_src[d_base + j * inter + i].to_f32());
            }
            let y =
                f64::from(bf16::from_f32((dot * f64::from(dn_sc[ds_base + j])) as f32).to_f32());
            moe_acc[j] += y * rw;
        }
    }
    res1.iter()
        .zip(&moe_acc)
        .map(|(&r, &m)| f64::from(bf16::from_f32((r + m) as f32).to_f32()))
        .collect()
}

#[tokio::test(flavor = "current_thread")]
async fn mixtral_moe_generated_abba() {
    let warmup = env_usize("ABBA_WARMUP", 3);
    let iters = env_usize("ABBA_ITERS", 10);
    let (gu_src, gu_sc, dn_src, dn_sc) = build_moe_src();
    let input_vec = fill_bf16(Rows::SIZE * Hidden::SIZE, 0x511, 0.5);

    let sc1 = Scenario {
        name: "B1_1k",
        kind: ScenarioKind::Decode {
            batch: 1,
            ctx: 1024,
        },
    };
    let (tbl1, _len1, bias1) = sc1.build_host();
    let cpu_row0 = cpu_ref_row0(
        &input_vec[..Hidden::SIZE],
        0x610,
        &tbl1[..ContextWindows::SIZE * BlockIndex::SIZE],
        &bias1[..ContextWindows::SIZE * Cache::SIZE],
        &gu_src,
        &gu_sc,
        &dn_src,
        &dn_sc,
    );

    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let gu_host = pack_gate_up_fp8::<MoeExperts, Hidden, Inter, Chip>(&gu_src);
    let gs_host = pack_gate_up_scales::<MoeExperts, Inter, Chip>(&gu_sc);
    let dn_host = pack_down_fp8::<MoeExperts, Hidden, Inter, Chip>(&dn_src);
    let ds_host = pack_down_scales::<MoeExperts, Hidden, Inter, Chip>(&dn_sc);
    let weights = StackedFp8::new(
        gu_host.to_hbm(&mut device.pdma).await.expect("gu"),
        gs_host.to_hbm(&mut device.pdma).await.expect("gs"),
        dn_host.to_hbm(&mut device.pdma).await.expect("dn"),
        ds_host.to_hbm(&mut device.pdma).await.expect("ds"),
    );
    let local_ids = HostTensor::<i32, m![MoeExperts, 1 # 2]>::from_vec(
        (0..MoeExperts::SIZE).flat_map(|e| [e as i32, 0]),
    )
    .to_hbm::<Chip, m![MoeExperts, 1 # 2]>(&mut device.pdma)
    .await
    .expect("local_ids");
    let row_ranks = HostTensor::<i32, m![Rows, 1 # 2]>::from_vec(
        (0..Rows::SIZE).flat_map(|r| [((Rows::SIZE - 1 - r) as i32) << 8, 0]),
    )
    .to_hbm::<Chip, m![Rows, 1 # 2]>(&mut device.pdma)
    .await
    .expect("row_ranks");
    let router_ranks = HostTensor::<i32, m![MoeExperts]>::from_vec(
        (0..MoeExperts::SIZE).map(|e| (MoeExperts::SIZE - 1 - e) as i32),
    )
    .to_hbm::<Chip, m![MoeExperts]>(&mut device.pdma)
    .await
    .expect("router_ranks");

    let mut gate_pad = vec![bf16::from_f32(0.0); RouterPad::SIZE * Hidden::SIZE];
    gate_pad[..MoeExperts::SIZE * Hidden::SIZE].copy_from_slice(&fill_bf16(
        MoeExperts::SIZE * Hidden::SIZE,
        0x311,
        0.02,
    ));
    let gate_w = HostTensor::<bf16, m![RouterPad, Hidden]>::from_vec(gate_pad)
        .to_hbm::<Chip, m![RouterPad, Hidden]>(&mut device.pdma)
        .await
        .expect("gate_w");
    let block = MixtralBlock {
        stage_in: Default::default(),
        input_layernorm: upload_norm(&mut device, 0x111).await,
        self_attn: SelfAttention::<Hidden, Queries, KvWidth, Groups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvWidth, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvWidth, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        attn_add: Add,
        post_attention_layernorm: upload_norm(&mut device, 0x222).await,
        moe_stage_out: Default::default(),
        router: SoftmaxTopKRouter::new(
            GateProj::new(Linear::new(Weight::new(gate_w))),
            router_ranks,
        ),
        moe: StackedSwiGlu::<Rows, Hidden, Inter, MoeExperts, MoeTopK, MoeWave, Chip>::new(
            weights, local_ids, row_ranks,
        ),
        moe_stage_in: Default::default(),
        mlp_add: Add,
        stage_out: Default::default(),
    };
    let input = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(input_vec)
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("input");
    let kv_blocks = upload_kv_pool(&mut device, 0x610).await;
    let mut k_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("k");
    let mut v_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("v");

    let scenarios = [
        Scenario {
            name: "B1_1k",
            kind: ScenarioKind::Decode {
                batch: 1,
                ctx: 1024,
            },
        },
        Scenario {
            name: "B32_1k",
            kind: ScenarioKind::Decode {
                batch: 32,
                ctx: 1024,
            },
        },
        Scenario {
            name: "B64_1k",
            kind: ScenarioKind::Decode {
                batch: 64,
                ctx: 1024,
            },
        },
        Scenario {
            name: "B128_1k",
            kind: ScenarioKind::Decode {
                batch: 128,
                ctx: 1024,
            },
        },
    ];

    for sc in scenarios {
        let m = sc.live_rows();
        let (table, lengths, bias, rest, live_ours) = upload_scenario(&mut device, sc, None).await;
        let live_before = HostTensor::<i32, m![1]>::from_vec(vec![Rows::SIZE as i32])
            .to_hbm::<Chip, m![1]>(&mut device.pdma)
            .await
            .expect("live_before");

        let mut run_arm = async |live_ref: &Value| -> (Vec<f64>, Vec<bf16>) {
            let mut times = Vec::with_capacity(iters);
            let mut last = None;
            for step in 0..warmup + iters {
                spans.lock().expect("lock").clear();
                let _t0 = Instant::now();
                let out = launch(
                    run_mixtral_block,
                    (
                        &mut device,
                        &block,
                        &input,
                        &kv_blocks,
                        &table,
                        &lengths,
                        &bias,
                        &rest,
                        live_ref,
                        &mut k_out,
                        &mut v_out,
                    ),
                )
                .await
                .expect("launch");
                if step >= warmup {
                    let cyc = spans
                        .lock()
                        .expect("lock")
                        .iter()
                        .filter(|s| s.name == "Task")
                        .map(|s| s.end.saturating_sub(s.begin))
                        .max()
                        .unwrap_or(0);
                    times.push(cyc as f64 / 2e6);
                }
                last = Some(out);
            }
            let out_h = last
                .expect("out")
                .to_host::<m![Rows, Hidden]>(&mut device.pdma)
                .await
                .expect("host")
                .into_vec();
            (times, out_h)
        };

        let (t_b1, out_b) = run_arm(&live_before).await;
        let (t_o1, out_o) = run_arm(&live_ours).await;
        let (t_o2, _) = run_arm(&live_ours).await;
        let (t_b2, _) = run_arm(&live_before).await;

        let mut b_all = t_b1;
        b_all.extend(t_b2);
        let mut o_all = t_o1;
        o_all.extend(t_o2);
        let med_b = median(&b_all);
        let med_o = median(&o_all);
        assert!(
            med_o < med_b,
            "Mixtral {name}: Ours {med_o:.4} >= Before {med_b:.4}",
            name = sc.name
        );

        let live_n = m * Hidden::SIZE;
        assert!(
            out_o[..live_n].iter().all(|v| v.to_f32().is_finite()),
            "NaN/Inf in Ours"
        );
        let max_ulp = out_o[..live_n]
            .iter()
            .zip(&out_b[..live_n])
            .map(|(a, b)| a.to_bits().abs_diff(b.to_bits()))
            .max()
            .unwrap_or(0);
        let bo_num: f64 = out_o[..live_n]
            .iter()
            .zip(&out_b[..live_n])
            .map(|(a, b)| (f64::from(a.to_f32()) - f64::from(b.to_f32())).powi(2))
            .sum();
        let bo_den: f64 = out_o[..live_n]
            .iter()
            .map(|a| f64::from(a.to_f32()).powi(2))
            .sum();
        let bo_rel = (bo_num / bo_den.max(1e-12)).sqrt();

        let cpu_l2 = if m == 1 {
            let num: f64 = out_o[..Hidden::SIZE]
                .iter()
                .zip(&cpu_row0)
                .map(|(a, &r)| (f64::from(a.to_f32()) - r).powi(2))
                .sum();
            let b_num: f64 = out_b[..Hidden::SIZE]
                .iter()
                .zip(&cpu_row0)
                .map(|(a, &r)| (f64::from(a.to_f32()) - r).powi(2))
                .sum();
            let den: f64 = cpu_row0.iter().map(|r| r * r).sum();
            let rel = (num / den.max(1e-12)).sqrt();
            let b_rel = (b_num / den.max(1e-12)).sqrt();
            eprintln!(
                "MIXTRAL_PARITY_DIAG m=1 ours_vs_cpu={rel:.4e} before_vs_cpu={b_rel:.4e} ours_vs_before={bo_rel:.4e} max_ulp={max_ulp}"
            );
            assert!(
                rel < 5e-3,
                "Mixtral B1_1k CPU parity failed: rel_l2={rel:.6e}"
            );
            rel
        } else {
            assert!(
                bo_rel < 5e-3,
                "Mixtral {} Ours vs Before diverged: rel_l2={bo_rel:.4e}",
                sc.name
            );
            0.0
        };
        eprintln!(
            "ABBA_ROW family=mixtral_moe scenario={} m={} before_ms={:.4} ours_ms={:.4} speedup={:.2}x max_ulp={} bo_rel_l2={:.4e} cpu_rel_l2={:.4e} nan=0",
            sc.name,
            m,
            med_b,
            med_o,
            med_b / med_o,
            max_ulp,
            bo_rel,
            cpu_l2
        );
    }
}
