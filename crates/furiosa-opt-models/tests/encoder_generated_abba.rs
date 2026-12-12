//! Single-layer Vision/CLIP/VL pre-norm BF16 encoder block (`Rows<256>`) 1-chip RNGD ABBA runner.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{
    NpuSpan, NpuSubscriber, POOL_BLOCKS, Scenario, ScenarioKind, env_usize, fill_bf16, matrix,
    median, upload_kv_pool, upload_scenario,
};
use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::models::encoder::clip;
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::normalization::LayerNorm;
use furiosa_opt_models::ops::pointwise::activation::QuickGelu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, ContextWindows, KvRows, Rows, SelfAttention,
};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries, EncoderState, SpreadActivation,
};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type Queries = EncoderQueries;

const SCENARIOS: &[Scenario] = &[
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

struct HostWeights {
    ln1_w: Vec<f64>,
    ln1_b: Vec<f64>,
    ln2_w: Vec<f64>,
    ln2_b: Vec<f64>,
    wq: Vec<f64>,
    wo: Vec<f64>,
    wup: Vec<f64>,
    wdown: Vec<f64>,
    kv_pool: Vec<Vec<bf16>>,
}

fn to_f64(vals: &[bf16]) -> Vec<f64> {
    vals.iter().map(|v| f64::from(v.to_f32())).collect()
}

fn ln_vecs(seed: u64) -> (Vec<bf16>, Vec<bf16>) {
    let w = fill_bf16(Hidden::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect();
    (w, fill_bf16(Hidden::SIZE, seed ^ 0x55, 0.05))
}

async fn layer_norm(device: &mut Device, seed: u64) -> EncoderLayerNorm {
    let (weight, bias) = ln_vecs(seed);
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(weight)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload ln weight");
    let b = HostTensor::<bf16, m![Hidden]>::from_vec(bias)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload ln bias");
    let eps = HostTensor::<f32, m![1]>::from_vec(vec![1e-5_f32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload ln eps");
    LayerNorm::new(w, b, eps)
}

fn cpu_layer_norm(x: &[f64], w: &[f64], b: &[f64]) -> Vec<f64> {
    let mean = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (var + 1e-5).sqrt();
    (0..x.len())
        .map(|i| (x[i] - mean) * inv * w[i] + b[i])
        .collect()
}

fn cpu_matvec(w: &[f64], x: &[f64], out_dim: usize) -> Vec<f64> {
    let in_dim = x.len();
    (0..out_dim)
        .map(|o| {
            let row = &w[o * in_dim..(o + 1) * in_dim];
            row.iter().zip(x).map(|(a, b)| a * b).sum()
        })
        .collect()
}

fn cpu_ref_rows(
    weights: &HostWeights,
    input: &[bf16],
    scenario: Scenario,
    live: usize,
) -> Vec<f64> {
    let (table, _, bias) = scenario.build_host();
    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let h = Hidden::SIZE;
    let heads = KvHeads::SIZE;
    let hd = Head::SIZE;
    let scale = 1.0 / (hd as f64).sqrt();
    let wins = ContextWindows::SIZE;
    let bidx = BlockIndex::SIZE;
    let cache = Cache::SIZE;
    let mut out = vec![0.0f64; live * h];
    std::thread::scope(|scope| {
        for (r, out_row) in out.chunks_mut(h).enumerate() {
            let x_row = &input[r * h..(r + 1) * h];
            let tbl = &table[r * wins * bidx..(r + 1) * wins * bidx];
            let b_row = &bias[r * wins * cache..(r + 1) * wins * cache];
            scope.spawn(move || {
                let x = to_f64(x_row);
                let n1 = cpu_layer_norm(&x, &weights.ln1_w, &weights.ln1_b);
                let q = cpu_matvec(&weights.wq, &n1, Queries::SIZE);
                let mut attn = vec![0.0f64; Queries::SIZE];
                for head in 0..heads {
                    let qh = &q[head * hd..(head + 1) * hd];
                    let mut scores = Vec::with_capacity(cache);
                    for t in 0..cache {
                        let bval = f64::from(b_row[t]);
                        if !bval.is_finite() {
                            scores.push(f64::NEG_INFINITY);
                            continue;
                        }
                        let blk = (tbl[t / KvBlock::SIZE] as usize) / stride;
                        let off = ((t % KvBlock::SIZE) * 2 * heads + head) * hd;
                        let k = &weights.kv_pool[blk][off..off + hd];
                        let dot: f64 = qh
                            .iter()
                            .zip(k)
                            .map(|(a, kv)| a * f64::from(kv.to_f32()))
                            .sum();
                        scores.push(dot * scale + bval);
                    }
                    let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let mass: f64 = exps.iter().sum();
                    for t in 0..cache {
                        if exps[t] == 0.0 {
                            continue;
                        }
                        let p = exps[t] / mass;
                        let blk = (tbl[t / KvBlock::SIZE] as usize) / stride;
                        let off = (((t % KvBlock::SIZE) * 2 + 1) * heads + head) * hd;
                        let v = &weights.kv_pool[blk][off..off + hd];
                        for d in 0..hd {
                            attn[head * hd + d] += p * f64::from(v[d].to_f32());
                        }
                    }
                }
                let o = cpu_matvec(&weights.wo, &attn, h);
                let r1: Vec<f64> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
                let n2 = cpu_layer_norm(&r1, &weights.ln2_w, &weights.ln2_b);
                let up = cpu_matvec(&weights.wup, &n2, Intermediate::SIZE);
                let act: Vec<f64> = up.iter().map(|&v| v / (1.0 + (-1.702 * v).exp())).collect();
                let dn = cpu_matvec(&weights.wdown, &act, h);
                for i in 0..h {
                    out_row[i] = r1[i] + dn[i];
                }
            });
        }
    });
    out
}

fn rel_l2_and_ulp(a: &[bf16], b: &[bf16]) -> (f64, u32) {
    let (mut err, mut norm, mut max_ulp) = (0.0f64, 0.0f64, 0u32);
    for (x, y) in a.iter().zip(b) {
        assert!(x.to_f32().is_finite() && y.to_f32().is_finite());
        let (xf, yf) = (f64::from(x.to_f32()), f64::from(y.to_f32()));
        err += (xf - yf).powi(2);
        norm += yf.powi(2);
        let ord = |v: bf16| {
            let bits = v.to_bits() as i16;
            if bits < 0 {
                0x8000u16.wrapping_sub(bits as u16)
            } else {
                (bits as u16) | 0x8000
            }
        };
        max_ulp = max_ulp.max(u32::from(ord(*x).abs_diff(ord(*y))));
    }
    ((err / norm.max(1e-30)).sqrt(), max_ulp)
}

#[device(chip = 1)]
fn run_encoder_block(
    device: &mut Device,
    block: &clip::Block,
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
    let mut state = EncoderState {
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

#[tokio::test(flavor = "current_thread")]
async fn encoder_vision_clip_vl_abba_sweep() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let block = clip::Block {
        stage_in: Default::default(),
        norm1: layer_norm(&mut device, 0x111).await,
        self_attn: SelfAttention::<Hidden, Queries, KvWidth, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvWidth, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvWidth, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        attn_add: Add,
        norm2: layer_norm(&mut device, 0x311).await,
        mlp: EncoderMlp {
            up_proj: matrix::<Intermediate, Hidden>(&mut device, 0x411).await,
            act: SpreadActivation(QuickGelu),
            down_proj: matrix::<Hidden, Intermediate>(&mut device, 0x412).await,
        },
        mlp_add: Add,
        stage_out: Default::default(),
    };
    let input_host = fill_bf16(Rows::SIZE * Hidden::SIZE, 0x511, 0.5);
    let input = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(input_host.clone())
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("upload input");
    let kv_blocks = upload_kv_pool(&mut device, 0x610).await;
    let mut k_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc k");
    let mut v_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc v");

    let (ln1_w, ln1_b) = ln_vecs(0x111);
    let (ln2_w, ln2_b) = ln_vecs(0x311);
    let kv_elems = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize / size_of::<bf16>();
    let host_weights = HostWeights {
        ln1_w: to_f64(&ln1_w),
        ln1_b: to_f64(&ln1_b),
        ln2_w: to_f64(&ln2_w),
        ln2_b: to_f64(&ln2_b),
        wq: to_f64(&fill_bf16(Queries::SIZE * Hidden::SIZE, 0x211, 0.02)),
        wo: to_f64(&fill_bf16(Hidden::SIZE * Queries::SIZE, 0x214, 0.02)),
        wup: to_f64(&fill_bf16(Intermediate::SIZE * Hidden::SIZE, 0x411, 0.02)),
        wdown: to_f64(&fill_bf16(Hidden::SIZE * Intermediate::SIZE, 0x412, 0.02)),
        kv_pool: (0..POOL_BLOCKS)
            .map(|b| fill_bf16(kv_elems, 0x610 + b as u64, 0.125))
            .collect(),
    };

    let warmup = env_usize("ABBA_WARMUP", 3);
    let iters = env_usize("ABBA_ITERS", 10);

    for &scenario in SCENARIOS {
        let live_n = scenario.live_rows();
        let (table, lengths, bias, rest, live_ours) =
            upload_scenario(&mut device, scenario, None).await;
        let (_, _, _, _, live_before) =
            upload_scenario(&mut device, scenario, Some(Rows::SIZE)).await;
        let (mut before_ms, mut ours_ms) = (Vec::new(), Vec::new());
        let (mut before_out, mut ours_out) = (Vec::new(), Vec::new());

        for &is_ours in &[false, true, true, false] {
            let live_arg = if is_ours { &live_ours } else { &live_before };
            let mut last = None;
            for step in 0..warmup + iters {
                spans.lock().expect("lock").clear();
                let t0 = Instant::now();
                let out = launch(
                    run_encoder_block,
                    (
                        &mut device,
                        &block,
                        &input,
                        &kv_blocks,
                        &table,
                        &lengths,
                        &bias,
                        &rest,
                        live_arg,
                        &mut k_out,
                        &mut v_out,
                    ),
                )
                .await
                .expect("launch");
                if step >= warmup {
                    let _ = t0.elapsed();
                    let cyc = spans
                        .lock()
                        .expect("lock")
                        .iter()
                        .filter(|s| s.name == "Task")
                        .map(|s| s.end.saturating_sub(s.begin))
                        .max()
                        .unwrap_or(0);
                    if is_ours {
                        ours_ms.push(cyc as f64 / 2e6);
                    } else {
                        before_ms.push(cyc as f64 / 2e6);
                    }
                }
                last = Some(out);
            }
            let got = last
                .expect("out")
                .to_host::<m![Rows, Hidden]>(&mut device.pdma)
                .await
                .expect("read out")
                .into_vec();
            if is_ours {
                ours_out = got[..live_n * Hidden::SIZE].to_vec();
            } else {
                before_out = got[..live_n * Hidden::SIZE].to_vec();
            }
        }

        let b_med = median(&before_ms);
        let o_med = median(&ours_ms);
        let (ab_rel_l2, ab_ulp) = rel_l2_and_ulp(&ours_out, &before_out);
        let cpu_ref = cpu_ref_rows(&host_weights, &input_host, scenario, live_n);
        let (mut err, mut norm) = (0.0f64, 0.0f64);
        for (g, w) in ours_out.iter().zip(&cpu_ref) {
            let gf = f64::from(g.to_f32());
            err += (gf - w).powi(2);
            norm += w.powi(2);
        }
        let cpu_rel_l2 = (err / norm.max(1e-30)).sqrt();
        eprintln!(
            "ENCODER_ABBA name={} live={} before_ms={:.4} ours_ms={:.4} speedup={:.2}x ab_rel_l2={:.3e} ab_max_ulp={} cpu_rel_l2={:.4e}",
            scenario.name,
            live_n,
            b_med,
            o_med,
            b_med / o_med,
            ab_rel_l2,
            ab_ulp,
            cpu_rel_l2,
        );
        assert!(
            o_med < b_med,
            "{} ours {o_med} >= before {b_med}",
            scenario.name
        );
        assert!(ab_rel_l2 < 1e-3, "{} ab_rel_l2 {ab_rel_l2}", scenario.name);
        assert!(
            cpu_rel_l2 < 5e-3,
            "{} cpu_rel_l2 {cpu_rel_l2}",
            scenario.name
        );
    }
}
