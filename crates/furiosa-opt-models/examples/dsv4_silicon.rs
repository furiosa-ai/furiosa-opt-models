//! Single-process 1-chip RNGD silicon ABBA runner for 100% scheduler-emitted DeepSeek-V4 generic
//! leaves, comparing Arm A (HBM-boundary) vs Arm B (DM-fused) with pure-Rust CPU reference parity.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::deepseek_v4::{
    BLOCK_ROUTED_SCALE, BlockExperts, BlockGroups, BlockHidden, BlockMoeExperts, BlockMoeLeaf,
    BlockMoeRouter, BlockNvfp4Expert, BlockRouterLeaf, BlockRows, BlockTopGroups, BlockTopK,
    MoeExperts, MoeHidden, MoeInter, MoeRows, NpuBlock, NpuBlockInput, SPARSE_ATTN_SCALE,
    SparseAttnCache, SparseAttnHeads, SparseAttnLatent, SparseAttnQuery, SparseAttnRotary,
    SparseAttnWin, SparseAttnWindow, SparseIdxDim, SparseIdxEntries, SparseIdxHeads, SparseIdxKeys,
    SparseIdxQuery, SparseIdxTable, SparseRows, Streams, dsv4_block_dm, dsv4_block_hbm,
    dsv4_chain_dm, dsv4_chain_hbm,
};
use furiosa_opt_models::ops::attention::compressed::OnlinePool;
use furiosa_opt_models::ops::attention::compressed::pool::{GateValue, StateField};
use furiosa_opt_models::ops::attention::sparse::{IndexSelect, SparseLatentAttend};
use furiosa_opt_models::ops::hyper::{Dest, ManifoldMix, StreamCollapse};
use furiosa_opt_models::ops::linear::grouped_moe::ExpertProj;
use furiosa_opt_models::ops::routing::route_group_score;
use furiosa_opt_models::tensor::axis::Eight;
use furiosa_opt_models::tensor::form::BlockScaled;
use furiosa_opt_models::tensor::form::nvfp4::{Late, Scales as Nvfp4Scales, W4A16};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::F32;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

#[derive(Default, Clone)]
struct NpuSpan {
    name: String,
    kind: String,
    pid: u64,
    tid: u64,
    begin: u64,
    end: u64,
    instruction: String,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        match field.name() {
            "name" if self.name.is_empty() => self.name = format!("{value:?}"),
            "kind" if self.kind.is_empty() => self.kind = format!("{value:?}"),
            "instruction" if self.instruction.is_empty() => {
                self.instruction = format!("{value:?}");
            }
            _ => {}
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        match field.name() {
            "name" => self.name = value.to_owned(),
            "kind" => self.kind = value.to_owned(),
            "instruction" => self.instruction = value.to_owned(),
            _ => {}
        }
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "begin_cycle" => self.begin = value,
            "end_cycle" => self.end = value,
            "pid" | "chip" => self.pid = value,
            "tid" | "cluster" => self.tid = value,
            _ => {}
        }
    }
    fn record_i64(&mut self, field: &Field, value: i64) {
        self.record_u64(field, value as u64);
    }
}

struct NpuSubscriber {
    spans: Arc<Mutex<Vec<NpuSpan>>>,
    next_id: AtomicU64,
}

impl tracing::Subscriber for NpuSubscriber {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "span::npu"
    }
    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut span = NpuSpan::default();
            attrs.record(&mut span);
            self.spans.lock().unwrap().push(span);
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }
    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn enter(&self, _: &tracing::span::Id) {}
    fn exit(&self, _: &tracing::span::Id) {}
}

fn task_us_from_spans(spans: &[NpuSpan]) -> Option<f64> {
    spans
        .iter()
        .filter(|s| s.name == "Task" && s.end >= s.begin)
        .map(|s| (s.end - s.begin) as f64 / 2000.0)
        .reduce(f64::max)
}

fn write_trace(path: &Path, spans: &[NpuSpan]) {
    let mut w = BufWriter::new(File::create(path).unwrap());
    writeln!(
        w,
        "name\tkind\tpid\ttid\tbegin_cycle\tend_cycle\tdur_us\tinstruction"
    )
    .unwrap();
    for s in spans {
        let dur = s.end.saturating_sub(s.begin) as f64 / 2000.0;
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}",
            s.name, s.kind, s.pid, s.tid, s.begin, s.end, dur, s.instruction
        )
        .unwrap();
    }
    println!("WROTE_TRACE path={} spans={}", path.display(), spans.len());
}

fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    s[s.len() / 2]
}

async fn upload_bf16<S: M + 'static>(
    device: &mut Device,
    data: Vec<bf16>,
) -> HbmTensor<bf16, Chip, S> {
    HostTensor::<bf16, S>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_f32<S: M + 'static>(
    device: &mut Device,
    data: Vec<f32>,
) -> HbmTensor<f32, Chip, S> {
    HostTensor::<f32, S>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_i32<S: M + 'static>(
    device: &mut Device,
    data: Vec<i32>,
) -> HbmTensor<i32, Chip, S> {
    HostTensor::<i32, S>::from_vec(data)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_paged_bf16<W: AxisName + 'static>(
    device: &mut Device,
    rows: &[Vec<bf16>],
) -> Slice<HbmTensor<bf16, Chip, m![W]>> {
    let mut pages = Vec::with_capacity(rows.len());
    for row in rows {
        pages.push(upload_bf16::<m![W]>(device, row.clone()).await);
    }
    Slice::from(pages)
}

async fn build_nvfp4_proj<In: AxisName + 'static, Out: AxisName + 'static>(
    device: &mut Device,
    seed: usize,
) -> BlockScaled<In, Out, f4e2m1, f8e4m3, Nvfp4Scales<In, Out>, Late<W4A16>> {
    let codes: Vec<f4e2m1> = (0..Out::SIZE * In::SIZE)
        .map(|i| f4e2m1::from_bits(((i * 7 + seed * 3 + 1) % 7) as u8))
        .collect();
    let scales: Vec<f8e4m3> = (0..Out::SIZE * In::SIZE / 16)
        .map(|i| f8e4m3::from_f32([0.125, 0.25, 0.1875, 0.0625][(i + seed) % 4]))
        .collect();
    let weight = HostTensor::<f4e2m1, m![Out, In]>::from_vec(codes)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let weight_scale = HostTensor::<f8e4m3, Nvfp4Scales<In, Out>>::from_vec(scales)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let output_scale =
        upload_f32::<m![1 # 8]>(device, vec![0.0625, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]).await;
    BlockScaled {
        weight,
        weight_scale,
        contract: Late {
            input: W4A16,
            output: output_scale,
        },
        shape: std::marker::PhantomData,
    }
}

fn ref_online_pool(
    state: &[f32],
    item: &[f32],
    rows: usize,
    dim: usize,
    eps: f32,
) -> (Vec<f32>, Vec<bf16>) {
    let mut next_state = vec![0.0f32; rows * 3 * dim];
    let mut entry = vec![bf16::from_f32(0.0); rows * dim];
    for r in 0..rows {
        let sbase = r * 3 * dim;
        let ibase = r * 2 * dim;
        let mut rounded = vec![0.0f32; dim];
        for d in 0..dim {
            let m_old = state[sbase + d];
            let l_old = state[sbase + dim + d];
            let a_old = state[sbase + 2 * dim + d];
            let z = item[ibase + d];
            let v = item[ibase + dim + d];
            let m_new = m_old.max(z);
            let s1 = (m_old - m_new).exp();
            let s2 = (z - m_new).exp();
            let l_new = l_old * s1 + s2;
            let a_new = a_old * s1 + v * s2;
            next_state[sbase + d] = m_new;
            next_state[sbase + dim + d] = l_new;
            next_state[sbase + 2 * dim + d] = a_new;
            rounded[d] = bf16::from_f32(a_new / l_new).to_f32();
        }
        let mean_sq = rounded.iter().map(|&x| x * x).sum::<f32>() / (dim as f32);
        let rms = (mean_sq + eps).sqrt();
        for d in 0..dim {
            entry[r * dim + d] = bf16::from_f32(rounded[d] / rms);
        }
    }
    (next_state, entry)
}

fn ref_collapse(
    streams: &[bf16],
    pre: &[f32],
    rows: usize,
    n_streams: usize,
    pre_stride: usize,
    hidden: usize,
) -> Vec<bf16> {
    let mut out = vec![bf16::from_f32(0.0); rows * hidden];
    for r in 0..rows {
        for d in 0..hidden {
            let mut acc = 0.0f32;
            for s in 0..n_streams {
                acc += streams[(r * n_streams + s) * hidden + d].to_f32() * pre[r * pre_stride + s];
            }
            out[r * hidden + d] = bf16::from_f32(acc);
        }
    }
    out
}

fn ref_manifold_mix(
    streams: &[bf16],
    branch: &[bf16],
    res: &[f32],
    post: &[f32],
    rows: usize,
    n_streams: usize,
    hidden: usize,
) -> Vec<bf16> {
    let mut out = vec![bf16::from_f32(0.0); rows * n_streams * hidden];
    for r in 0..rows {
        for t in 0..n_streams {
            for d in 0..hidden {
                let mut acc = 0.0f32;
                for s in 0..n_streams {
                    acc += streams[(r * n_streams + s) * hidden + d].to_f32()
                        * res[(r * n_streams + s) * n_streams + t];
                }
                acc += branch[r * hidden + d].to_f32() * post[r * n_streams + t];
                out[(r * n_streams + t) * hidden + d] = bf16::from_f32(acc);
            }
        }
    }
    out
}

fn max_abs_diff_bf16(a: &[bf16], b: &[bf16]) -> (f32, usize, usize) {
    assert_eq!(a.len(), b.len());
    let (mut max_d, mut nans, mut infs) = (0.0f32, 0usize, 0usize);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x.to_f32(), y.to_f32());
        if xf.is_nan() || yf.is_nan() {
            nans += 1;
        } else if xf.is_infinite() || yf.is_infinite() {
            infs += 1;
        } else {
            max_d = max_d.max((xf - yf).abs());
        }
    }
    (max_d, nans, infs)
}

fn max_abs_diff_f32(a: &[f32], b: &[f32]) -> (f32, usize, usize) {
    assert_eq!(a.len(), b.len());
    let (mut max_d, mut nans, mut infs) = (0.0f32, 0usize, 0usize);
    for (&xf, &yf) in a.iter().zip(b.iter()) {
        if xf.is_nan() || yf.is_nan() {
            nans += 1;
        } else if xf.is_infinite() || yf.is_infinite() {
            infs += 1;
        } else {
            max_d = max_d.max((xf - yf).abs());
        }
    }
    (max_d, nans, infs)
}

fn unpack_route_i32(raw: &[i32]) -> Vec<i32> {
    raw.chunks_exact(2).map(|c| c[0]).collect()
}

fn unpack_route_f32(raw: &[f32]) -> Vec<f32> {
    raw.chunks_exact(2).map(|c| c[0]).collect()
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _ = tracing::subscriber::set_global_default(NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    });

    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let trace_dir = std::env::var("TRACE_DIR").ok();
    if let Some(ref dir) = trace_dir {
        fs::create_dir_all(dir).unwrap();
    }

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let mut device = Device::new(dsv4_block_hbm.topology()).unwrap();

        let rows = BlockRows::SIZE;
        let hidden = BlockHidden::SIZE;
        let n_streams = Streams::SIZE;
        let n_experts = BlockExperts::SIZE;

        // Deterministic non-trivial inputs shared identically by Arm A and Arm B.
        let mut pool_state_vec = vec![0.0f32; rows * 3 * hidden];
        let mut pool_item_vec = vec![0.0f32; rows * 2 * hidden];
        for r in 0..rows {
            for d in 0..hidden {
                let phase = ((r * 17 + d * 13) % 29) as f32 * 0.05 - 0.7;
                pool_state_vec[r * 3 * hidden + d] = phase;
                pool_state_vec[r * 3 * hidden + hidden + d] = 1.0 + ((r + d) % 5) as f32 * 0.25;
                pool_state_vec[r * 3 * hidden + 2 * hidden + d] = 0.25 * (phase + 1.0);
                pool_item_vec[r * 2 * hidden + d] = phase + 0.15 * (((r * 3 + d) % 7) as f32 - 3.0);
                pool_item_vec[r * 2 * hidden + hidden + d] =
                    0.5 + 0.1 * (((r * 5 + d * 3) % 11) as f32 - 5.0);
            }
        }

        let streams_vec: Vec<bf16> = (0..rows * n_streams * hidden)
            .map(|i| bf16::from_f32(0.125 * (((i * 11 + 3) % 17) as f32 - 8.0)))
            .collect();
        let mut res1_vec = vec![0.0f32; rows * n_streams * n_streams];
        let mut res2_vec = vec![0.0f32; rows * n_streams * n_streams];
        let mut post1_hbm_vec = vec![0.0f32; rows * n_streams];
        let mut post1_pad_vec = vec![0.0f32; rows * Eight::SIZE];
        let mut post2_hbm_vec = vec![0.0f32; rows * n_streams];
        let mut post2_pad_vec = vec![0.0f32; rows * Eight::SIZE];
        let mut pre_w_vec = vec![0.0f32; rows * Eight::SIZE];
        for r in 0..rows {
            for s in 0..n_streams {
                for t in 0..n_streams {
                    let diag = if s == t { 0.55 } else { 0.15 };
                    res1_vec[(r * n_streams + s) * n_streams + t] = diag;
                    res2_vec[(r * n_streams + s) * n_streams + t] = if s == t { 0.40 } else { 0.20 };
                }
                let p1 = 0.20 + 0.05 * ((r + s) % 4) as f32;
                let p2 = 0.15 + 0.05 * ((r + 2 * s) % 4) as f32;
                post1_hbm_vec[r * n_streams + s] = p1;
                post1_pad_vec[r * Eight::SIZE + s] = p1;
                post2_hbm_vec[r * n_streams + s] = p2;
                post2_pad_vec[r * Eight::SIZE + s] = p2;
                pre_w_vec[r * Eight::SIZE + s] = 0.25 + 0.0625 * (s as f32);
            }
        }

        let router_streams_vec: Vec<bf16> = (0..rows * n_streams * n_experts)
            .map(|i| {
                let r = i / (n_streams * n_experts);
                let rem = i % (n_streams * n_experts);
                let s = rem / n_experts;
                let e = rem % n_experts;
                bf16::from_f32(0.05 * (((r * 7 + e * 13 + s * 5) % 23) as f32 - 11.0))
            })
            .collect();
        let block_bias_vec: Vec<f32> = (0..n_experts)
            .map(|e| 0.02 * ((e % 8) as f32 - 3.5))
            .collect();
        let block_ranks_vec: Vec<i32> = (0..n_experts).map(|e| (n_experts - 1 - e) as i32).collect();

        // Sparse indexer + sparse latent attention inputs.
        let s_rows = SparseRows::SIZE;
        let idx_q_vec: Vec<bf16> = (0..s_rows * SparseIdxHeads::SIZE * SparseIdxDim::SIZE)
            .map(|i| bf16::from_f32(0.1 * (((i * 5 + 1) % 9) as f32 - 4.0)))
            .collect();
        let idx_w_vec: Vec<f32> = (0..s_rows * SparseIdxHeads::SIZE)
            .map(|i| 0.25 + 0.05 * (i % 4) as f32)
            .collect();
        let idx_keys_rows: Vec<Vec<bf16>> = (0..SparseIdxEntries::SIZE)
            .map(|e| {
                (0..SparseIdxDim::SIZE)
                    .map(|d| bf16::from_f32(0.125 * (((e * 11 + d * 3) % 13) as f32 - 6.0)))
                    .collect()
            })
            .collect();
        let idx_entries_vec: Vec<i32> = (0..s_rows * SparseIdxEntries::SIZE)
            .map(|i| (i % SparseIdxEntries::SIZE) as i32)
            .collect();
        let idx_pos_vec: Vec<i32> = (0..SparseIdxEntries::SIZE as i32).collect();
        let idx_len_vec: Vec<i32> = vec![SparseIdxEntries::SIZE as i32; s_rows];

        let attn_qlat_vec: Vec<bf16> = (0..s_rows * SparseAttnHeads::SIZE * SparseAttnLatent::SIZE)
            .map(|i| bf16::from_f32(0.0625 * (((i * 7 + 2) % 11) as f32 - 5.0)))
            .collect();
        let attn_qrot_vec: Vec<bf16> = (0..s_rows * SparseAttnHeads::SIZE * SparseAttnRotary::SIZE)
            .map(|i| bf16::from_f32(0.0625 * (((i * 3 + 5) % 11) as f32 - 5.0)))
            .collect();
        let attn_lat_pages: Vec<Vec<bf16>> = (0..SparseIdxEntries::SIZE)
            .map(|e| {
                (0..SparseAttnLatent::SIZE)
                    .map(|d| bf16::from_f32(0.0625 * (((e * 5 + d * 7) % 13) as f32 - 6.0)))
                    .collect()
            })
            .collect();
        let attn_rot_pages: Vec<Vec<bf16>> = (0..SparseIdxEntries::SIZE)
            .map(|e| {
                (0..SparseAttnRotary::SIZE)
                    .map(|d| bf16::from_f32(0.0625 * (((e * 9 + d * 5) % 13) as f32 - 6.0)))
                    .collect()
            })
            .collect();
        let attn_win_idx_vec: Vec<i32> = (0..s_rows * SparseAttnWin::SIZE)
            .map(|i| (i % SparseIdxEntries::SIZE) as i32)
            .collect();
        let attn_win_mask_vec: Vec<f32> = vec![0.0f32; s_rows * SparseAttnWin::SIZE];

        // GroupedMoE (NVFP4 experts) inputs.
        let moe_bias_vec: Vec<f32> = (0..MoeExperts::SIZE)
            .map(|e| if e < 4 { 2.0 - 0.1 * (e as f32) } else { -4.0 })
            .collect();
        let moe_ranks_vec: Vec<i32> = (0..MoeExperts::SIZE)
            .map(|e| (MoeExperts::SIZE - 1 - e) as i32)
            .collect();
        let moe_acts_vec: Vec<bf16> = (0..MoeRows::SIZE * MoeHidden::SIZE)
            .map(|i| bf16::from_f32(0.125 * (((i * 5 + 3) % 9) as f32 - 4.0)))
            .collect();
        let moe_logits_vec: Vec<bf16> = (0..MoeRows::SIZE * MoeExperts::SIZE)
            .map(|i| bf16::from_f32(0.1 * (((i * 7 + 1) % 11) as f32 - 5.0)))
            .collect();

        // Pure-Rust CPU reference math for OnlinePool + ManifoldMix #1 + Collapse #1 + ManifoldMix #2 + Collapse #2 + GroupScoreRouter.
        let (ref_pool_state, ref_pool_entry) = ref_online_pool(
            &pool_state_vec,
            &pool_item_vec,
            rows,
            hidden,
            OnlinePool::<4, BlockHidden, Chip>::epsilon(),
        );
        let ref_streams_mid = ref_manifold_mix(
            &streams_vec,
            &ref_pool_entry,
            &res1_vec,
            &post1_hbm_vec,
            rows,
            n_streams,
            hidden,
        );
        let ref_collapsed = ref_collapse(
            &ref_streams_mid,
            &pre_w_vec,
            rows,
            n_streams,
            Eight::SIZE,
            hidden,
        );
        let ref_streams_out = ref_manifold_mix(
            &ref_streams_mid,
            &ref_collapsed,
            &res2_vec,
            &post2_hbm_vec,
            rows,
            n_streams,
            hidden,
        );
        let ref_router_logits = ref_collapse(
            &router_streams_vec,
            &pre_w_vec,
            rows,
            n_streams,
            Eight::SIZE,
            n_experts,
        );
        let ref_router_logits_f32: Vec<f32> = ref_router_logits.iter().map(|b| b.to_f32()).collect();
        let mut ref_route_ids = Vec::with_capacity(rows * BlockTopK::SIZE);
        let mut ref_route_wts = Vec::with_capacity(rows * BlockTopK::SIZE);
        for r in 0..rows {
            let (ids, wts) = route_group_score(
                &ref_router_logits_f32[r * n_experts..(r + 1) * n_experts],
                &block_bias_vec,
                BlockGroups::SIZE,
                BlockTopGroups::SIZE,
                BlockTopK::SIZE,
                true,
                f32::from_bits(BLOCK_ROUTED_SCALE),
            );
            ref_route_ids.extend_from_slice(&ids);
            ref_route_wts.extend_from_slice(&wts);
        }

        // Upload NpuBlock weights & NpuBlockInput once.
        let mut experts = Vec::with_capacity(4);
        for e in 0..4 {
            let gate = build_nvfp4_proj::<MoeHidden, MoeInter>(&mut device, e * 3).await;
            let up = build_nvfp4_proj::<MoeHidden, MoeInter>(&mut device, e * 3 + 1).await;
            let down = build_nvfp4_proj::<MoeInter, MoeHidden>(&mut device, e * 3 + 2).await;
            experts.push(ExpertProj::new(gate, up, down));
        }
        let experts: [BlockNvfp4Expert; 4] = experts.try_into().ok().unwrap();
        let moe_first = upload_i32::<m![1 # 8]>(&mut device, vec![0; 8]).await;
        let block = NpuBlock {
            pool: OnlinePool::new(),
            collapse: StreamCollapse::new(),
            mix: ManifoldMix::new(),
            router: BlockRouterLeaf::new(
                upload_f32::<m![BlockExperts]>(&mut device, block_bias_vec).await,
                upload_i32::<m![BlockExperts]>(&mut device, block_ranks_vec).await,
            ),
            index: IndexSelect::new(),
            attend: SparseLatentAttend::new(F32::<SPARSE_ATTN_SCALE>),
            moe: BlockMoeLeaf::new(
                BlockMoeRouter::new(
                    upload_f32::<m![MoeExperts]>(&mut device, moe_bias_vec).await,
                    upload_i32::<m![MoeExperts]>(&mut device, moe_ranks_vec).await,
                ),
                BlockMoeExperts::new(experts, moe_first),
                (),
            ),
        };

        let input = NpuBlockInput {
            pool_state: upload_f32::<m![BlockRows, StateField, BlockHidden]>(
                &mut device,
                pool_state_vec,
            )
            .await,
            pool_item: upload_f32::<m![BlockRows, GateValue, BlockHidden]>(
                &mut device,
                pool_item_vec,
            )
            .await,
            streams: upload_bf16::<m![BlockRows, Streams, BlockHidden]>(&mut device, streams_vec)
                .await,
            res1: upload_f32::<m![BlockRows, Streams, { Symbol<Dest<Streams>> }]>(
                &mut device,
                res1_vec,
            )
            .await,
            post1_hbm: upload_f32::<m![BlockRows, { Symbol<Dest<Streams>> }]>(
                &mut device,
                post1_hbm_vec,
            )
            .await,
            post1_pad: upload_f32::<m![BlockRows, Eight]>(&mut device, post1_pad_vec).await,
            pre_w: upload_f32::<m![BlockRows, Eight]>(&mut device, pre_w_vec).await,
            res2: upload_f32::<m![BlockRows, Streams, { Symbol<Dest<Streams>> }]>(
                &mut device,
                res2_vec,
            )
            .await,
            post2_hbm: upload_f32::<m![BlockRows, { Symbol<Dest<Streams>> }]>(
                &mut device,
                post2_hbm_vec,
            )
            .await,
            post2_pad: upload_f32::<m![BlockRows, Eight]>(&mut device, post2_pad_vec).await,
            router_streams: upload_bf16::<m![BlockRows, Streams, BlockExperts]>(
                &mut device,
                router_streams_vec,
            )
            .await,
            idx_query: SparseIdxQuery {
                queries: upload_bf16::<m![SparseRows, SparseIdxHeads, SparseIdxDim]>(
                    &mut device,
                    idx_q_vec,
                )
                .await,
                weights: upload_f32::<m![SparseRows, SparseIdxHeads]>(&mut device, idx_w_vec)
                    .await,
            },
            idx_keys: SparseIdxKeys {
                entries: upload_paged_bf16::<SparseIdxDim>(&mut device, &idx_keys_rows).await,
            },
            idx_table: SparseIdxTable {
                entries: upload_i32::<m![SparseRows, SparseIdxEntries]>(
                    &mut device,
                    idx_entries_vec,
                )
                .await,
                positions: upload_i32::<m![SparseIdxEntries]>(&mut device, idx_pos_vec).await,
                lengths: upload_i32::<m![SparseRows]>(&mut device, idx_len_vec).await,
            },
            attn_query: SparseAttnQuery {
                latent: upload_bf16::<m![SparseRows, SparseAttnHeads, SparseAttnLatent]>(
                    &mut device,
                    attn_qlat_vec,
                )
                .await,
                rotary: upload_bf16::<m![SparseRows, SparseAttnHeads, SparseAttnRotary]>(
                    &mut device,
                    attn_qrot_vec,
                )
                .await,
            },
            attn_cache: SparseAttnCache {
                latent: upload_paged_bf16::<SparseAttnLatent>(&mut device, &attn_lat_pages).await,
                rotary: upload_paged_bf16::<SparseAttnRotary>(&mut device, &attn_rot_pages).await,
            },
            attn_window: SparseAttnWindow {
                indices: upload_i32::<m![SparseRows, SparseAttnWin]>(
                    &mut device,
                    attn_win_idx_vec,
                )
                .await,
                mask: upload_f32::<m![SparseRows, SparseAttnWin]>(
                    &mut device,
                    attn_win_mask_vec,
                )
                .await,
            },
            moe_acts: upload_bf16::<m![MoeRows, MoeHidden]>(&mut device, moe_acts_vec).await,
            moe_logits: upload_bf16::<m![MoeRows, MoeExperts]>(&mut device, moe_logits_vec).await,
            moe_count: upload_i32::<m![1]>(&mut device, vec![MoeRows::SIZE as i32]).await,
        };

        // --- Suite 1: Core DM-fusion chain (4-leg ABBA: A, B, B, A) ---
        let mut chain_a_task = Vec::new();
        let mut chain_b_task = Vec::new();
        let mut chain_a_host = Vec::new();
        let mut chain_b_host = Vec::new();
        let mut chain_a_trace = Vec::new();
        let mut chain_b_trace = Vec::new();
        let mut chain_a_out = None;
        let mut chain_b_out = None;

        for (leg, arm) in ["A", "B", "B", "A"].iter().enumerate() {
            for _ in 0..warmup {
                spans.lock().unwrap().clear();
                if *arm == "A" {
                    let _ = launch(dsv4_chain_hbm, (&mut device, &block, &input))
                        .await
                        .unwrap();
                } else {
                    let _ = launch(dsv4_chain_dm, (&mut device, &block, &input))
                        .await
                        .unwrap();
                }
            }
            let mut leg_task = Vec::with_capacity(iters);
            let mut leg_host = Vec::with_capacity(iters);
            for iter in 0..iters {
                spans.lock().unwrap().clear();
                let t0 = Instant::now();
                let out = if *arm == "A" {
                    launch(dsv4_chain_hbm, (&mut device, &block, &input))
                        .await
                        .unwrap()
                } else {
                    launch(dsv4_chain_dm, (&mut device, &block, &input))
                        .await
                        .unwrap()
                };
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                let t_us = task_us_from_spans(&iter_spans);
                leg_host.push(dt);
                if let Some(v) = t_us {
                    leg_task.push(v);
                }
                if iter + 1 == iters {
                    if *arm == "A" {
                        chain_a_trace = iter_spans;
                        chain_a_out = Some(out);
                    } else {
                        chain_b_trace = iter_spans;
                        chain_b_out = Some(out);
                    }
                }
            }
            let t_med = if leg_task.is_empty() { f64::NAN } else { median(&leg_task) };
            println!(
                "ABBA_LEG suite=chain leg={leg} arm={arm} task_median_us={t_med:.3} host_median_us={:.3} n={}",
                median(&leg_host),
                iters
            );
            if *arm == "A" {
                chain_a_task.extend_from_slice(&leg_task);
                chain_a_host.extend_from_slice(&leg_host);
            } else {
                chain_b_task.extend_from_slice(&leg_task);
                chain_b_host.extend_from_slice(&leg_host);
            }
        }

        // Verify Suite 1 numerical parity against CPU reference AND A vs B.
        let (ca_streams, ca_pool) = chain_a_out.unwrap();
        let (cb_streams, cb_pool) = chain_b_out.unwrap();
        let ca_streams_h = ca_streams
            .to_host::<m![BlockRows, Streams, BlockHidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let cb_streams_h = cb_streams
            .to_host::<m![BlockRows, Streams, BlockHidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let ca_pool_h = ca_pool
            .to_host::<m![BlockRows, StateField, BlockHidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let cb_pool_h = cb_pool
            .to_host::<m![BlockRows, StateField, BlockHidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let (d_sa_ref, nan_sa, inf_sa) = max_abs_diff_bf16(&ca_streams_h, &ref_streams_out);
        let (d_sb_ref, nan_sb, inf_sb) = max_abs_diff_bf16(&cb_streams_h, &ref_streams_out);
        let (d_sab, _, _) = max_abs_diff_bf16(&ca_streams_h, &cb_streams_h);
        let (d_pa_ref, nan_pa, inf_pa) = max_abs_diff_f32(&ca_pool_h, &ref_pool_state);
        let (d_pb_ref, nan_pb, inf_pb) = max_abs_diff_f32(&cb_pool_h, &ref_pool_state);
        let (d_pab, _, _) = max_abs_diff_f32(&ca_pool_h, &cb_pool_h);
        println!(
            "PARITY suite=chain streams_A_vs_ref={d_sa_ref:.6} streams_B_vs_ref={d_sb_ref:.6} streams_A_vs_B={d_sab:.6} pool_A_vs_ref={d_pa_ref:.6} pool_B_vs_ref={d_pb_ref:.6} pool_A_vs_B={d_pab:.6} nans={} infs={}",
            nan_sa + nan_sb + nan_pa + nan_pb,
            inf_sa + inf_sb + inf_pa + inf_pb
        );
        assert_eq!(nan_sa + nan_sb + nan_pa + nan_pb, 0);
        assert_eq!(inf_sa + inf_sb + inf_pa + inf_pb, 0);
        assert!(d_sa_ref < 0.05 && d_sb_ref < 0.05 && d_sab < 0.02);
        assert!(d_pa_ref < 1e-3 && d_pb_ref < 1e-3 && d_pab < 1e-5);

        // --- Suite 2: Full DeepSeek-V4 block (4-leg ABBA: A, B, B, A) ---
        let mut blk_a_task = Vec::new();
        let mut blk_b_task = Vec::new();
        let mut blk_a_host = Vec::new();
        let mut blk_b_host = Vec::new();
        let mut blk_a_trace = Vec::new();
        let mut blk_b_trace = Vec::new();
        let mut blk_a_out = None;
        let mut blk_b_out = None;

        for (leg, arm) in ["A", "B", "B", "A"].iter().enumerate() {
            for _ in 0..warmup {
                spans.lock().unwrap().clear();
                if *arm == "A" {
                    let _ = launch(dsv4_block_hbm, (&mut device, &block, &input))
                        .await
                        .unwrap();
                } else {
                    let _ = launch(dsv4_block_dm, (&mut device, &block, &input))
                        .await
                        .unwrap();
                }
            }
            let mut leg_task = Vec::with_capacity(iters);
            let mut leg_host = Vec::with_capacity(iters);
            for iter in 0..iters {
                spans.lock().unwrap().clear();
                let t0 = Instant::now();
                let out = if *arm == "A" {
                    launch(dsv4_block_hbm, (&mut device, &block, &input))
                        .await
                        .unwrap()
                } else {
                    launch(dsv4_block_dm, (&mut device, &block, &input))
                        .await
                        .unwrap()
                };
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                let t_us = task_us_from_spans(&iter_spans);
                leg_host.push(dt);
                if let Some(v) = t_us {
                    leg_task.push(v);
                }
                if iter + 1 == iters {
                    if *arm == "A" {
                        blk_a_trace = iter_spans;
                        blk_a_out = Some(out);
                    } else {
                        blk_b_trace = iter_spans;
                        blk_b_out = Some(out);
                    }
                }
            }
            let t_med = if leg_task.is_empty() { f64::NAN } else { median(&leg_task) };
            println!(
                "ABBA_LEG suite=block leg={leg} arm={arm} task_median_us={t_med:.3} host_median_us={:.3} n={}",
                median(&leg_host),
                iters
            );
            if *arm == "A" {
                blk_a_task.extend_from_slice(&leg_task);
                blk_a_host.extend_from_slice(&leg_host);
            } else {
                blk_b_task.extend_from_slice(&leg_task);
                blk_b_host.extend_from_slice(&leg_host);
            }
        }

        // Verify Suite 2 numerical parity across all 6 outputs.
        let (ba_s, ba_p, ba_ri, ba_rw, ba_att, ba_moe) = blk_a_out.unwrap();
        let (bb_s, bb_p, bb_ri, bb_rw, bb_att, bb_moe) = blk_b_out.unwrap();

        let ba_s_h = ba_s.to_host::<m![BlockRows, Streams, BlockHidden]>(&mut device.pdma).await.unwrap().into_vec();
        let bb_s_h = bb_s.to_host::<m![BlockRows, Streams, BlockHidden]>(&mut device.pdma).await.unwrap().into_vec();
        let ba_p_h = ba_p.to_host::<m![BlockRows, StateField, BlockHidden]>(&mut device.pdma).await.unwrap().into_vec();
        let bb_p_h = bb_p.to_host::<m![BlockRows, StateField, BlockHidden]>(&mut device.pdma).await.unwrap().into_vec();
        let ba_ri_h = unpack_route_i32(&ba_ri.to_host::<m![BlockRows, BlockTopK, 1 # 2]>(&mut device.pdma).await.unwrap().into_vec());
        let bb_ri_h = unpack_route_i32(&bb_ri.to_host::<m![BlockRows, BlockTopK, 1 # 2]>(&mut device.pdma).await.unwrap().into_vec());
        let ba_rw_h = unpack_route_f32(&ba_rw.to_host::<m![BlockRows, BlockTopK, 1 # 2]>(&mut device.pdma).await.unwrap().into_vec());
        let bb_rw_h = unpack_route_f32(&bb_rw.to_host::<m![BlockRows, BlockTopK, 1 # 2]>(&mut device.pdma).await.unwrap().into_vec());
        let ba_att_h = ba_att.to_host::<m![SparseRows, SparseAttnHeads, SparseAttnLatent]>(&mut device.pdma).await.unwrap().into_vec();
        let bb_att_h = bb_att.to_host::<m![SparseRows, SparseAttnHeads, SparseAttnLatent]>(&mut device.pdma).await.unwrap().into_vec();
        let ba_moe_h = ba_moe.to_host::<m![MoeRows, MoeHidden]>(&mut device.pdma).await.unwrap().into_vec();
        let bb_moe_h = bb_moe.to_host::<m![MoeRows, MoeHidden]>(&mut device.pdma).await.unwrap().into_vec();

        let (ds_a, n1, i1) = max_abs_diff_bf16(&ba_s_h, &ref_streams_out);
        let (ds_b, n2, i2) = max_abs_diff_bf16(&bb_s_h, &ref_streams_out);
        let (dp_a, n3, i3) = max_abs_diff_f32(&ba_p_h, &ref_pool_state);
        let (dp_b, n4, i4) = max_abs_diff_f32(&bb_p_h, &ref_pool_state);
        let (drw_a, n5, i5) = max_abs_diff_f32(&ba_rw_h, &ref_route_wts);
        let (drw_b, n6, i6) = max_abs_diff_f32(&bb_rw_h, &ref_route_wts);
        let (datt_ab, n7, i7) = max_abs_diff_bf16(&ba_att_h, &bb_att_h);
        let (dmoe_ab, n8, i8) = max_abs_diff_bf16(&ba_moe_h, &bb_moe_h);
        let route_id_mismatches_a = ba_ri_h.iter().zip(&ref_route_ids).filter(|(a, b)| a != b).count();
        let route_id_mismatches_b = bb_ri_h.iter().zip(&ref_route_ids).filter(|(a, b)| a != b).count();
        let route_id_mismatches_ab = ba_ri_h.iter().zip(&bb_ri_h).filter(|(a, b)| a != b).count();
        let total_nans = n1 + n2 + n3 + n4 + n5 + n6 + n7 + n8;
        let total_infs = i1 + i2 + i3 + i4 + i5 + i6 + i7 + i8;
        let att_max = ba_att_h.iter().map(|b| b.to_f32().abs()).fold(0.0f32, f32::max);
        let moe_max = ba_moe_h.iter().map(|b| b.to_f32().abs()).fold(0.0f32, f32::max);

        println!(
            "PARITY suite=block streams_A={ds_a:.6} streams_B={ds_b:.6} pool_A={dp_a:.6} pool_B={dp_b:.6} route_ids_err=(A:{route_id_mismatches_a},B:{route_id_mismatches_b},AB:{route_id_mismatches_ab}) route_wts=(A:{drw_a:.6},B:{drw_b:.6}) attn_AB={datt_ab:.6} (max={att_max:.4}) moe_AB={dmoe_ab:.6} (max={moe_max:.4}) nans={total_nans} infs={total_infs}"
        );
        assert_eq!(total_nans, 0, "NaN in silicon output");
        assert_eq!(total_infs, 0, "Inf in silicon output");
        assert!(ds_a < 0.05 && ds_b < 0.05);
        assert!(dp_a < 1e-3 && dp_b < 1e-3);
        assert_eq!(route_id_mismatches_a, 0, "Arm A route IDs diverged from CPU reference");
        assert_eq!(route_id_mismatches_b, 0, "Arm B route IDs diverged from CPU reference");
        assert!(drw_a < 1e-3 && drw_b < 1e-3);
        assert!(datt_ab == 0.0 && att_max > 0.0);
        assert!(dmoe_ab == 0.0 && moe_max > 0.0);

        if let Some(ref dir) = trace_dir {
            let p = Path::new(dir);
            write_trace(&p.join("chain_hbm.tsv"), &chain_a_trace);
            write_trace(&p.join("chain_dm.tsv"), &chain_b_trace);
            write_trace(&p.join("block_hbm.tsv"), &blk_a_trace);
            write_trace(&p.join("block_dm.tsv"), &blk_b_trace);
        }

        let ca_t = if chain_a_task.is_empty() { f64::NAN } else { median(&chain_a_task) };
        let cb_t = if chain_b_task.is_empty() { f64::NAN } else { median(&chain_b_task) };
        let ba_t = if blk_a_task.is_empty() { f64::NAN } else { median(&blk_a_task) };
        let bb_t = if blk_b_task.is_empty() { f64::NAN } else { median(&blk_b_task) };
        println!(
            "ABBA_SUMMARY suite=chain arm_a_task_us={ca_t:.3} arm_b_task_us={cb_t:.3} delta_task_us={:.3} arm_a_host_us={:.3} arm_b_host_us={:.3}",
            cb_t - ca_t,
            median(&chain_a_host),
            median(&chain_b_host)
        );
        println!(
            "ABBA_SUMMARY suite=block arm_a_task_us={ba_t:.3} arm_b_task_us={bb_t:.3} delta_task_us={:.3} arm_a_host_us={:.3} arm_b_host_us={:.3}",
            bb_t - ba_t,
            median(&blk_a_host),
            median(&blk_b_host)
        );
    });
}
