//! Runs the scheduler-emitted 4-chip Flash-Next hybrid layer (`HyperMix + Mixer + GroupedMoe`
//! with 512 top-10 128x128 block-FP8 experts sharded EP4 = 128/chip) on real silicon.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen4_exp::{
    Chips, Experts, Head, Hidden, IndexerHeadDim, IndexerHeads, Intermediate, LayerTile,
    LocalExperts, LocalKeyHeads, LowRank, PackedFp8Linear, Reduce, Scatter, ShardRows, Streams,
    hybrid::{
        DeltaKey, DeltaVal, FlashDispatch, FlashExpert, FlashGatedRead, FlashGatedWrite,
        FlashGdnGates, FlashGdnScan, FlashGdnState, FlashIndexKeys, FlashIndexQuery,
        FlashIndexSelect, FlashIndexTable, FlashPostMix, FlashPreBranch, FlashQsaAttend,
        FlashQsaCache, FlashRouted, FlashRouter, GdnChunks, GdnGroups, GdnPrefillChunks,
        GdnQkvzWidth, GdnValWidth, LocalKvHeads, LocalQWidth, NpuGdnHybridLayer,
        NpuGdnPrefillLayer, NpuHybridLayer, NpuQsaHybridLayer, NpuQsaPrefillLayer, NpuStep48L,
        NpuStep48LPrefill, PrefillExpert, PrefillFp8Linear, PrefillGdnGates, PrefillGdnScan,
        PrefillIndexQuery, PrefillIndexTable, PrefillRouted, PrefillShardRows, PrefillTile,
        SparseBlock, SparsePages, flash_next_gdn_hybrid_layer, flash_next_hybrid_layer,
        flash_next_qsa_hybrid_layer, flash_next_step_48l, flash_next_step_48l_prefill,
    },
};
use furiosa_opt_models::ops::attention::geometry::QueryWidth;
use furiosa_opt_models::ops::attention::sparse::{
    BlockIndexTable, IndexQuery, PagedGqaBlocks, PagedKeyBlocks,
};
use furiosa_opt_models::ops::hyper::{
    Coefficients, Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout,
    Groups, HeadWeights, Joined, ManifoldMix, StreamExpand, WeightPart, WeightedCollapse,
};
use furiosa_opt_models::ops::linear::grouped_moe::{ExpertBatched, GroupedSwiGlu};
use furiosa_opt_models::ops::linear::{GroupedOut, Linear};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{SwiGlu, add::Add};
use furiosa_opt_models::ops::recurrent::gated_delta::GdnGates;
use furiosa_opt_models::ops::routing::{GroupScoreRouter, RouteDispatch};
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::form::grouped;
use furiosa_opt_models::tensor::form::{Weight, fp8};
use furiosa_opt_models::tensor::memory::Dm;
use furiosa_opt_models::tensor::scalar::Value;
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

async fn upload_bf16<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<bf16, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    let host = HostTensor::<bf16, m![{ Chips }, { S }]>::from_vec(vec![bf16::from_f32(value); n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_f32<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<f32, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    let host = HostTensor::<f32, m![{ Chips }, { S }]>::from_vec(vec![value; n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_grouped_fp8<In: AxisName + 'static, Out: AxisName + 'static>(
    device: &mut Device,
    code_val: f32,
    scale_val: f32,
) -> PackedFp8Linear<In, Out> {
    let n_codes = <m![{ Chips }, { m![Out, In] }] as M>::SIZE;
    let host = HostTensor::<f8e4m3, m![{ Chips }, { m![Out, In] }]>::from_vec(vec![
        f8e4m3::from_f32(
            code_val
        );
        n_codes
    ]);
    let packed = grouped::pack_packets::<In, Out, Chips, LayerTile>(host)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = upload_f32::<m![Out]>(device, scale_val).await;
    Linear::new(Weight::new(fp8::Rows::new(packed, scales)))
}

async fn upload_prefill_fp8<In: AxisName + 'static, Out: AxisName + 'static>(
    device: &mut Device,
    code_val: f32,
    scale_val: f32,
) -> PrefillFp8Linear<In, Out> {
    let n_codes = <m![{ Chips }, { m![Out, In] }] as M>::SIZE;
    let host = HostTensor::<f8e4m3, m![{ Chips }, { m![Out, In] }]>::from_vec(vec![
        f8e4m3::from_f32(
            code_val
        );
        n_codes
    ]);
    let packed = grouped::pack_packets::<In, Out, Chips, PrefillTile>(host)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = upload_f32::<m![Out]>(device, scale_val).await;
    Linear::new(Weight::new(fp8::Rows::new(packed, scales)))
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn row_experts(row: usize) -> [usize; 10] {
    let mut chosen = [0usize; 10];
    let mut n = 0usize;
    let mut state = ((row as u64) + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
    for chip in 0..4usize {
        let quota = if (chip + row) % 4 < 2 { 3 } else { 2 };
        let start = n;
        while n - start < quota {
            state = splitmix64(state);
            let le = (state as usize) % LocalExperts::SIZE;
            let global = chip * LocalExperts::SIZE + le;
            if !chosen[start..n].contains(&global) {
                chosen[n] = global;
                n += 1;
            }
        }
    }
    chosen.sort_unstable();
    chosen
}

fn log_honest_routing(mode: &str, live_rows: usize) {
    let mut seen = [[false; LocalExperts::SIZE]; 4];
    for r in 0..live_rows {
        for e in row_experts(r) {
            seen[e / LocalExperts::SIZE][e % LocalExperts::SIZE] = true;
        }
    }
    let counts: [usize; 4] = std::array::from_fn(|c| seen[c].iter().filter(|&&b| b).count());
    let global: usize = counts.iter().sum();
    let max_c = counts.iter().copied().max().unwrap_or(0);
    let mean_c = global as f64 / 4.0;
    println!(
        "HONEST_ROUTING mode={mode} live={live_rows} active_experts_per_chip=[{},{},{},{}] mean={mean_c:.1}/{} max={max_c}/{} global={global}/{}",
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        LocalExperts::SIZE,
        LocalExperts::SIZE,
        Experts::SIZE,
    );
}

fn build_honest_input<Tile: AxisName>() -> Vec<bf16> {
    let per_chip = Tile::SIZE * Hidden::SIZE;
    let mut v = vec![bf16::from_f32(0.25); 4 * per_chip];
    for chip in 0..4 {
        let base_c = chip * per_chip;
        for r in 0..Tile::SIZE {
            let base = base_c + r * Hidden::SIZE + 5 * r;
            v[base] = bf16::from_f32(8.25);
            v[base + 1] = bf16::from_f32(8.25);
            v[base + 2] = bf16::from_f32(-7.75);
            v[base + 3] = bf16::from_f32(-7.75);
        }
    }
    v
}

async fn upload_honest_router_proj<Tile: AxisName + 'static>(
    device: &mut Device,
) -> Linear<
    Hidden,
    Experts,
    Chips,
    fp8::Rows<
        m![Hidden],
        m![Experts],
        HbmTensor<f8e4m3, Chips, grouped::Packets<Hidden, Experts, Tile>>,
        HbmTensor<f32, Chips, m![Experts]>,
        furiosa_opt_models::ops::linear::PackedTile<Tile>,
    >,
> {
    let per_chip = Experts::SIZE * Hidden::SIZE;
    let mut raw = vec![f8e4m3::from_f32(0.0); 4 * per_chip];
    let p1 = f8e4m3::from_f32(1.0);
    let m1 = f8e4m3::from_f32(-1.0);
    for chip in 0..4 {
        let base_c = chip * per_chip;
        for r in 0..Tile::SIZE {
            let col = 5 * r;
            for e in row_experts(r) {
                let off = base_c + e * Hidden::SIZE + col;
                raw[off] = p1;
                raw[off + 1] = p1;
                raw[off + 2] = m1;
                raw[off + 3] = m1;
            }
        }
    }
    let host = HostTensor::<f8e4m3, m![{ Chips }, { m![Experts, Hidden] }]>::from_vec(raw);
    let packed = grouped::pack_packets::<Hidden, Experts, Chips, Tile>(host)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = upload_f32::<m![Experts]>(device, 0.25).await;
    Linear::new(Weight::new(fp8::Rows::new(packed, scales)))
}

async fn upload_prefill_routed(
    device: &mut Device,
    gu_packed: &[f8e4m3],
    down_packed: &[f8e4m3],
    first_vec: &[i32],
) -> PrefillRouted {
    type Gu = GateUp<Intermediate>;
    let first_routed = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(first_vec.to_vec())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let mut expert_vec = Vec::with_capacity(LocalExperts::SIZE);
    for _ in 0..LocalExperts::SIZE {
        let gu_codes = HostTensor::<
            f8e4m3,
            m![{ Chips }, { grouped::Packets<Hidden, Gu, PrefillTile> }],
        >::from_vec(gu_packed.to_vec())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let gu_scales = upload_f32::<m![{ Symbol<Gu> }]>(device, 1.0 / 1024.0).await;
        let gate_up = Linear::new(Weight::new(fp8::Rows::new(gu_codes, gu_scales)));
        let down_codes = HostTensor::<
            f8e4m3,
            m![{ Chips }, { grouped::Packets<Intermediate, Hidden, PrefillTile> }],
        >::from_vec(down_packed.to_vec())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let down_scales = upload_f32::<m![Hidden]>(device, 1.0 / 512.0).await;
        let down = Linear::new(Weight::new(fp8::Rows::new(down_codes, down_scales)));
        expert_vec.push(ExpertBatched::new(gate_up, down));
    }
    let experts: [PrefillExpert; LocalExperts::SIZE] =
        expert_vec.try_into().unwrap_or_else(|_| unreachable!());
    GroupedSwiGlu::new(experts, first_routed)
}

async fn upload_f8<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<f8e4m3, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    let host =
        HostTensor::<f8e4m3, m![{ Chips }, { S }]>::from_vec(vec![f8e4m3::from_f32(value); n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_gated_read(device: &mut Device) -> FlashGatedRead {
    let norm = upload_bf16::<m![Streams, Hidden]>(device, 1.0).await;
    let down = upload_f8::<GatedDownLayout<Streams, LowRank, Hidden>>(device, 0.5).await;
    let up = upload_f8::<GatedUpLayout<Streams, LowRank, Hidden>>(device, 0.5).await;
    GatedResidualRead::new(norm, down, up)
}

async fn upload_gated_write(device: &mut Device) -> FlashGatedWrite {
    let norm = upload_bf16::<m![Streams, Hidden]>(device, 1.0).await;
    let inject = upload_bf16::<m![{ Symbol<Dest<Streams>> }, { Symbol<Joined<Streams, Hidden>> }]>(
        device,
        1.0 / 10240.0,
    )
    .await;
    GatedResidualWrite::new(norm, inject)
}

async fn upload_pre_branch(device: &mut Device) -> FlashPreBranch {
    let w = upload_f32::<m![{ Symbol<Dest<Streams>> }, { Symbol<Joined<Streams, Hidden>> }]>(
        device,
        1.0 / 16384.0,
    )
    .await;
    let scale = upload_f32::<m![{ Symbol<Dest<Streams>> }]>(device, 1.0).await;
    let base = upload_f32::<m![{ Symbol<Dest<Streams>> }]>(device, 0.0).await;
    WeightedCollapse::new(HeadWeights::new(w, scale, base))
}

async fn upload_post_mix(device: &mut Device) -> FlashPostMix {
    let parts = upload_bf16::<
        m![
            { Symbol<Groups<Streams>> },
            { Symbol<Dest<Streams>> },
            WeightPart,
            { Symbol<Joined<Streams, Hidden>> }
        ],
    >(device, 1.0 / 16384.0)
    .await;
    let scale =
        upload_f32::<m![{ Symbol<Groups<Streams>> }, { Symbol<Dest<Streams>> }]>(device, 1.0).await;
    let base =
        upload_f32::<m![{ Symbol<Groups<Streams>> }, { Symbol<Dest<Streams>> }]>(device, 0.0).await;
    ManifoldMix::with_params(Coefficients::new(parts, scale, base))
}

fn task_us_from_spans(spans: &[NpuSpan]) -> Option<f64> {
    let mut max_us: Option<f64> = None;
    for s in spans {
        if s.name == "Task" && s.end >= s.begin {
            let us = (s.end - s.begin) as f64 / 2000.0;
            max_us = Some(max_us.map_or(us, |prev| prev.max(us)));
        }
    }
    max_us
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
    let live_rows: i32 = std::env::var("LIVE_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(128);
    let mode = std::env::var("MODE").unwrap_or_else(|_| "hybrid".to_owned());
    let trace_out = std::env::var("TRACE_OUT").ok();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let mut device = Device::new(flash_next_hybrid_layer.topology()).unwrap();

        if mode == "step48l_prefill" {
            let chunks: usize = std::env::var("CHUNKS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(2);
            let pf_live_rows: i32 = std::env::var("LIVE_ROWS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(PrefillTile::SIZE as i32);
            log_honest_routing(&mode, (pf_live_rows.max(0) as usize).min(PrefillTile::SIZE));

            let bias_vec = vec![0.0_f32; 4 * Experts::SIZE];
            let mut ranks_vec = Vec::with_capacity(4 * Experts::SIZE);
            for _chip in 0..4 {
                for e in 0..Experts::SIZE {
                    ranks_vec.push((Experts::SIZE - 1 - e) as i32);
                }
            }
            let mut first_vec = Vec::with_capacity(4 * 8);
            for chip in 0..4 {
                let base = (chip * LocalExperts::SIZE) as i32;
                for lane in 0..8 {
                    first_vec.push(if lane == 0 { base } else { 0 });
                }
            }
            let mut local_ids_vec = Vec::with_capacity(4 * LocalExperts::SIZE * 2);
            for _chip in 0..4 {
                for e in 0..LocalExperts::SIZE {
                    local_ids_vec.push(e as i32);
                    local_ids_vec.push(0);
                }
            }
            type Gu = GateUp<Intermediate>;
            let gu_packed = grouped::pack_packets::<Hidden, Gu, Chips, PrefillTile>(
                HostTensor::<f8e4m3, m![{ Chips }, { m![Gu, Hidden] }]>::from_vec(vec![
                    f8e4m3::from_f32(0.5);
                    <m![{ Chips }, { m![Gu, Hidden] }] as M>::SIZE
                ]),
            )
            .into_vec();
            let down_packed = grouped::pack_packets::<Intermediate, Hidden, Chips, PrefillTile>(
                HostTensor::<f8e4m3, m![{ Chips }, { m![Hidden, Intermediate] }]>::from_vec(vec![
                    f8e4m3::from_f32(0.5);
                    <m![{ Chips }, { m![Hidden, Intermediate] }] as M>::SIZE
                ]),
            )
            .into_vec();

            let gdn_layer = NpuGdnPrefillLayer {
                expand: StreamExpand::new(),
                attn_pre: upload_gated_read(&mut device).await,
                attn_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                qkvz_proj: upload_prefill_fp8::<Hidden, GdnQkvzWidth>(
                    &mut device,
                    0.5,
                    1.0 / 32768.0,
                )
                .await,
                gdn_scan: PrefillGdnScan::new(),
                o_proj: upload_prefill_fp8::<GdnValWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                attn_reduce: Reduce::default(),
                attn_mix: upload_gated_write(&mut device).await,
                moe_pre: upload_gated_read(&mut device).await,
                moe_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                router_proj: upload_honest_router_proj::<PrefillTile>(&mut device).await,
                router: GroupScoreRouter::new(
                    HostTensor::<f32, m![{ Chips }, Experts]>::from_vec(bias_vec.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    HostTensor::<i32, m![{ Chips }, Experts]>::from_vec(ranks_vec.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
                dispatch: RouteDispatch::new(
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(first_vec.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    HostTensor::<i32, m![{ Chips }, LocalExperts, 1 # 2]>::from_vec(
                        local_ids_vec.clone(),
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                ),
                routed: upload_prefill_routed(&mut device, &gu_packed, &down_packed, &first_vec)
                    .await,
                shared_gate_up: upload_prefill_fp8::<Hidden, Gu>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                shared_swiglu: SwiGlu,
                shared_down: upload_prefill_fp8::<Intermediate, Hidden>(
                    &mut device,
                    0.5,
                    1.0 / 512.0,
                )
                .await,
                moe_combine: Add,
                moe_reduce: Reduce::default(),
                moe_mix: upload_gated_write(&mut device).await,
                collapse: upload_gated_read(&mut device).await,
                scatter: Scatter::default(),
            };
            let qsa_layer = NpuQsaPrefillLayer {
                expand: StreamExpand::new(),
                attn_pre: upload_gated_read(&mut device).await,
                attn_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                q_proj: upload_prefill_fp8::<Hidden, LocalQWidth>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                index_select: FlashIndexSelect::new(),
                sparse_attend: FlashQsaAttend::default(),
                o_proj: upload_prefill_fp8::<LocalQWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                attn_reduce: Reduce::default(),
                attn_mix: upload_gated_write(&mut device).await,
                moe_pre: upload_gated_read(&mut device).await,
                moe_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                router_proj: upload_honest_router_proj::<PrefillTile>(&mut device).await,
                router: GroupScoreRouter::new(
                    HostTensor::<f32, m![{ Chips }, Experts]>::from_vec(bias_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    HostTensor::<i32, m![{ Chips }, Experts]>::from_vec(ranks_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
                dispatch: RouteDispatch::new(
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(first_vec.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    HostTensor::<i32, m![{ Chips }, LocalExperts, 1 # 2]>::from_vec(local_ids_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                ),
                routed: upload_prefill_routed(&mut device, &gu_packed, &down_packed, &first_vec)
                    .await,
                shared_gate_up: upload_prefill_fp8::<Hidden, Gu>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                shared_swiglu: SwiGlu,
                shared_down: upload_prefill_fp8::<Intermediate, Hidden>(
                    &mut device,
                    0.5,
                    1.0 / 512.0,
                )
                .await,
                moe_combine: Add,
                moe_reduce: Reduce::default(),
                moe_mix: upload_gated_write(&mut device).await,
                collapse: upload_gated_read(&mut device).await,
                scatter: Scatter::default(),
            };
            let model = NpuStep48LPrefill {
                gdn: gdn_layer,
                qsa: qsa_layer,
            };
            let in_vec = build_honest_input::<PrefillTile>();
            let input =
                HostTensor::<bf16, m![{ Chips }, { Symbol<PrefillTile> }, Hidden]>::from_vec(in_vec)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let live: Value<Chips> =
                HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![pf_live_rows; 4])
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
            let gates: PrefillGdnGates = GdnGates {
                decay: upload_f32::<m![GdnPrefillChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                    &mut device,
                    0.95,
                )
                .await,
                beta: upload_f32::<m![GdnPrefillChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                    &mut device,
                    0.05,
                )
                .await,
            };
            let mut state: FlashGdnState = upload_f32::<
                m![LocalKeyHeads, GdnGroups, DeltaVal / 8, DeltaKey, DeltaVal % 8],
            >(&mut device, 0.01)
            .await;
            let index_query: PrefillIndexQuery = IndexQuery {
                queries: upload_bf16::<m![{ Symbol<PrefillTile> }, IndexerHeads, IndexerHeadDim]>(
                    &mut device,
                    0.125,
                )
                .await,
                weights: upload_f32::<m![{ Symbol<PrefillTile> }, IndexerHeads]>(&mut device, 0.25)
                    .await,
            };
            let index_keys: FlashIndexKeys = PagedKeyBlocks {
                blocks: upload_bf16::<m![SparsePages, SparseBlock, IndexerHeadDim]>(
                    &mut device,
                    0.125,
                )
                .await,
            };
            let kv_cache: FlashQsaCache = PagedGqaBlocks {
                k: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                    &mut device,
                    0.125,
                )
                .await,
                v: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                    &mut device,
                    0.125,
                )
                .await,
            };
            let mut pages_vec = Vec::with_capacity(4 * PrefillTile::SIZE * SparsePages::SIZE);
            for _chip in 0..4 {
                for _row in 0..PrefillTile::SIZE {
                    for p in 0..SparsePages::SIZE {
                        pages_vec.push(p as i32);
                    }
                }
            }
            let mut pos_vec = Vec::with_capacity(4 * SparsePages::SIZE);
            for _chip in 0..4 {
                for p in 0..SparsePages::SIZE {
                    pos_vec.push(p as i32);
                }
            }
            let index_table: PrefillIndexTable = BlockIndexTable {
                pages: HostTensor::<i32, m![{ Chips }, { Symbol<PrefillTile> }, SparsePages]>::from_vec(
                    pages_vec,
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
                positions: HostTensor::<i32, m![{ Chips }, SparsePages]>::from_vec(pos_vec)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                lengths: HostTensor::<i32, m![{ Chips }, { Symbol<PrefillTile> }]>::from_vec(
                    vec![SparsePages::SIZE as i32; 4 * PrefillTile::SIZE],
                )
                .to_hbm(&mut device.pdma)
                .await
                .unwrap(),
            };
            let mut host_us = Vec::with_capacity(iters);
            let mut task_us = Vec::with_capacity(iters);
            let mut last_spans = Vec::new();
            let mut out = None;
            for _ in 0..warmup {
                spans.lock().unwrap().clear();
                for _ in 0..chunks {
                    out = Some(
                        launch(
                            flash_next_step_48l_prefill,
                            (
                                &mut device,
                                &model,
                                &mut state,
                                &input,
                                &gates,
                                &index_query,
                                &index_keys,
                                &index_table,
                                &kv_cache,
                                &live,
                            ),
                        )
                        .await
                        .unwrap(),
                    );
                }
            }
            for iter in 0..iters {
                let t0 = Instant::now();
                let mut total_task_us = 0.0_f64;
                let mut has_task = false;
                let mut total_spans = 0usize;
                let mut last_y = None;
                for chunk in 0..chunks {
                    spans.lock().unwrap().clear();
                    let y = launch(
                        flash_next_step_48l_prefill,
                        (
                            &mut device,
                            &model,
                            &mut state,
                            &input,
                            &gates,
                            &index_query,
                            &index_keys,
                            &index_table,
                            &kv_cache,
                            &live,
                        ),
                    )
                    .await
                    .unwrap();
                    let chunk_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                    total_spans += chunk_spans.len();
                    if let Some(v) = task_us_from_spans(&chunk_spans) {
                        total_task_us += v;
                        has_task = true;
                    }
                    if iter + 1 == iters && chunk + 1 == chunks {
                        last_spans = chunk_spans;
                    }
                    last_y = Some(y);
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                let t_us = has_task.then_some(total_task_us);
                println!(
                    "ITER mode={mode} idx={iter} live={pf_live_rows} chunks={chunks} host_us={dt:.2} task_2ghz_us={} spans={total_spans}",
                    t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                );
                host_us.push(dt);
                if let Some(v) = t_us {
                    task_us.push(v);
                }
                out = last_y;
            }
            if let Some(path) = trace_out {
                let mut w = BufWriter::new(File::create(&path).unwrap());
                writeln!(w, "pid\ttid\tname\tkind\tbegin_cycle\tend_cycle\tinstruction").unwrap();
                for s in &last_spans {
                    writeln!(
                        w,
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        s.pid, s.tid, s.name, s.kind, s.begin, s.end, s.instruction
                    )
                    .unwrap();
                }
                println!("WROTE_TRACE path={path} spans={}", last_spans.len());
            }
            let host_out = out
                .unwrap()
                .to_host::<m![{ Chips }, PrefillShardRows, Hidden]>(&mut device.pdma)
                .await
                .unwrap();
            let vals = host_out.into_vec();
            let active_elems =
                (pf_live_rows.max(0) as usize).min(PrefillTile::SIZE) * Hidden::SIZE;
            let (mut nan, mut inf, mut min_v, mut max_v, mut sum) =
                (0usize, 0usize, f32::INFINITY, f32::NEG_INFINITY, 0.0_f64);
            for v in &vals[..active_elems] {
                let f = v.to_f32();
                if f.is_nan() {
                    nan += 1;
                } else if f.is_infinite() {
                    inf += 1;
                } else {
                    min_v = min_v.min(f);
                    max_v = max_v.max(f);
                    sum += f64::from(f);
                }
            }
            let mean = sum / (active_elems.saturating_sub(nan + inf).max(1) as f64);
            host_us.sort_by(|a, b| a.total_cmp(b));
            task_us.sort_by(|a, b| a.total_cmp(b));
            let h_med = host_us[host_us.len() / 2];
            let t_med = if task_us.is_empty() {
                f64::NAN
            } else {
                task_us[task_us.len() / 2]
            };
            let t_min = task_us.first().copied().unwrap_or(f64::NAN);
            let t_max = task_us.last().copied().unwrap_or(f64::NAN);
            println!(
                "HYBRID_SILICON_SUMMARY mode={mode} live={pf_live_rows} chunks={chunks} elems={active_elems} nan={nan} inf={inf} min={min_v:.6} max={max_v:.6} mean={mean:.6} task_2ghz_median_us={t_med:.2} (min={t_min:.2}, max={t_max:.2}) host_median_us={h_med:.2}",
            );
            assert_eq!(nan, 0, "NaN in 4-chip {mode} silicon output");
            assert_eq!(inf, 0, "Inf in 4-chip {mode} silicon output");
            return;
        }

        log_honest_routing(&mode, (live_rows.max(0) as usize).min(LayerTile::SIZE));
        let attn_norm_w = upload_bf16::<m![Hidden]>(&mut device, 1.0).await;
        let moe_norm_w = upload_bf16::<m![Hidden]>(&mut device, 1.0).await;
        let router_proj = upload_honest_router_proj::<LayerTile>(&mut device).await;

        let bias_vec = vec![0.0_f32; 4 * Experts::SIZE];
        let mut ranks_vec = Vec::with_capacity(4 * Experts::SIZE);
        for _chip in 0..4 {
            for e in 0..Experts::SIZE {
                ranks_vec.push((Experts::SIZE - 1 - e) as i32);
            }
        }
        let bias = HostTensor::<f32, m![{ Chips }, Experts]>::from_vec(bias_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let ranks = HostTensor::<i32, m![{ Chips }, Experts]>::from_vec(ranks_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let router: FlashRouter = GroupScoreRouter::new(bias, ranks);

        // EP4 shard offsets: chip c owns global experts [c*128 .. (c+1)*128].
        let mut first_vec = Vec::with_capacity(4 * 8);
        for chip in 0..4 {
            let base = (chip * LocalExperts::SIZE) as i32;
            for lane in 0..8 {
                first_vec.push(if lane == 0 { base } else { 0 });
            }
        }
        let first_dispatch = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(first_vec.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let first_routed = HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(first_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let mut local_ids_vec = Vec::with_capacity(4 * LocalExperts::SIZE * 2);
        for _chip in 0..4 {
            for e in 0..LocalExperts::SIZE {
                local_ids_vec.push(e as i32);
                local_ids_vec.push(0);
            }
        }
        let local_ids =
            HostTensor::<i32, m![{ Chips }, LocalExperts, 1 # 2]>::from_vec(local_ids_vec)
                .to_hbm(&mut device.pdma)
                .await
                .unwrap();
        let dispatch: FlashDispatch = RouteDispatch::new(first_dispatch, local_ids);

        type Gu = GateUp<Intermediate>;
        let gu_packed = grouped::pack_packets::<Hidden, Gu, Chips, LayerTile>(
            HostTensor::<f8e4m3, m![{ Chips }, { m![Gu, Hidden] }]>::from_vec(vec![
                f8e4m3::from_f32(0.5);
                <m![{ Chips }, { m![Gu, Hidden] }] as M>::SIZE
            ]),
        )
        .into_vec();
        let down_packed = grouped::pack_packets::<Intermediate, Hidden, Chips, LayerTile>(
            HostTensor::<f8e4m3, m![{ Chips }, { m![Hidden, Intermediate] }]>::from_vec(vec![
                f8e4m3::from_f32(0.5);
                <m![{ Chips }, { m![Hidden, Intermediate] }] as M>::SIZE
            ]),
        )
        .into_vec();
        let mut expert_vec = Vec::with_capacity(LocalExperts::SIZE);
        for _ in 0..LocalExperts::SIZE {
            let gu_codes = HostTensor::<
                f8e4m3,
                m![{ Chips }, { grouped::Packets<Hidden, GateUp<Intermediate>, LayerTile> }],
            >::from_vec(gu_packed.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let gu_scales =
                upload_f32::<m![{ Symbol<GateUp<Intermediate>> }]>(&mut device, 1.0 / 1024.0).await;
            let gate_up = Linear::new(Weight::new(fp8::Rows::new(gu_codes, gu_scales)));
            let down_codes = HostTensor::<
                f8e4m3,
                m![{ Chips }, { grouped::Packets<Intermediate, Hidden, LayerTile> }],
            >::from_vec(down_packed.clone())
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let down_scales = upload_f32::<m![Hidden]>(&mut device, 1.0 / 512.0).await;
            let down = Linear::new(Weight::new(fp8::Rows::new(down_codes, down_scales)));
            expert_vec.push(ExpertBatched::new(gate_up, down));
        }
        let experts: [FlashExpert; LocalExperts::SIZE] =
            expert_vec.try_into().unwrap_or_else(|_| unreachable!());
        let routed: FlashRouted = GroupedSwiGlu::new(experts, first_routed);

        let shared_gate_up =
            upload_grouped_fp8::<Hidden, GateUp<Intermediate>>(&mut device, 0.5, 1.0 / 2048.0)
                .await;
        let shared_down =
            upload_grouped_fp8::<Intermediate, Hidden>(&mut device, 0.5, 1.0 / 512.0).await;

        let in_vec = build_honest_input::<LayerTile>();
        let input = HostTensor::<bf16, m![{ Chips }, { Symbol<LayerTile> }, Hidden]>::from_vec(
            in_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

        let live: Value<Chips> = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![live_rows; 4])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        let last = match mode.as_str() {
            "hybrid" => {
                let attn_pre = upload_pre_branch(&mut device).await;
                let attn_mix = upload_post_mix(&mut device).await;
                let moe_pre = upload_pre_branch(&mut device).await;
                let moe_mix = upload_post_mix(&mut device).await;
                let collapse = upload_pre_branch(&mut device).await;
                type QWidth = QueryWidth<6144>;
                let q_proj =
                    upload_grouped_fp8::<Hidden, QWidth>(&mut device, 0.5, 1.0 / 2048.0).await;
                let o_proj =
                    upload_grouped_fp8::<QWidth, Hidden>(&mut device, 0.5, 1.0 / 4096.0).await;
                let layer = NpuHybridLayer {
                    expand: StreamExpand::new(),
                    attn_pre,
                    attn_norm: RmsNorm::new(Weight::new(attn_norm_w)),
                    q_proj: GroupedOut(q_proj),
                    o_proj,
                    attn_reduce: Reduce::default(),
                    attn_mix,
                    moe_pre,
                    moe_norm: RmsNorm::new(Weight::new(moe_norm_w)),
                    router_proj,
                    router,
                    dispatch,
                    routed,
                    shared_gate_up: Dm(shared_gate_up),
                    shared_swiglu: SwiGlu,
                    shared_down,
                    moe_combine: Add,
                    moe_reduce: Reduce::default(),
                    moe_mix,
                    collapse,
                    scatter: Scatter::default(),
                };
                let mut out = None;
                for _ in 0..warmup {
                    spans.lock().unwrap().clear();
                    out = Some(
                        launch(flash_next_hybrid_layer, (&mut device, &layer, &input, &live))
                            .await
                            .unwrap(),
                    );
                }
                for iter in 0..iters {
                    spans.lock().unwrap().clear();
                    let t0 = Instant::now();
                    let y = launch(flash_next_hybrid_layer, (&mut device, &layer, &input, &live))
                        .await
                        .unwrap();
                    let dt = t0.elapsed().as_secs_f64() * 1e6;
                    let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                    let t_us = task_us_from_spans(&iter_spans);
                    println!(
                        "ITER mode={mode} idx={iter} live={live_rows} host_us={dt:.2} task_2ghz_us={} spans={}",
                        t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                        iter_spans.len()
                    );
                    host_us.push(dt);
                    if let Some(v) = t_us {
                        task_us.push(v);
                    }
                    if iter + 1 == iters {
                        last_spans = iter_spans;
                    }
                    out = Some(y);
                }
                out.unwrap()
            }
            "gdn" => {
                let attn_pre = upload_gated_read(&mut device).await;
                let attn_mix = upload_gated_write(&mut device).await;
                let moe_pre = upload_gated_read(&mut device).await;
                let moe_mix = upload_gated_write(&mut device).await;
                let collapse = upload_gated_read(&mut device).await;
                let qkvz_proj =
                    upload_grouped_fp8::<Hidden, GdnQkvzWidth>(&mut device, 0.5, 1.0 / 32768.0)
                        .await;
                let o_proj =
                    upload_grouped_fp8::<GdnValWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0).await;
                let layer = NpuGdnHybridLayer {
                    expand: StreamExpand::new(),
                    attn_pre,
                    attn_norm: RmsNorm::new(Weight::new(attn_norm_w)),
                    qkvz_proj,
                    gdn_scan: FlashGdnScan::new(),
                    o_proj,
                    attn_reduce: Reduce::default(),
                    attn_mix,
                    moe_pre,
                    moe_norm: RmsNorm::new(Weight::new(moe_norm_w)),
                    router_proj,
                    router,
                    dispatch,
                    routed,
                    shared_gate_up: Dm(shared_gate_up),
                    shared_swiglu: SwiGlu,
                    shared_down,
                    moe_combine: Add,
                    moe_reduce: Reduce::default(),
                    moe_mix,
                    collapse,
                    scatter: Scatter::default(),
                };
                let gates: FlashGdnGates = GdnGates {
                    decay: upload_f32::<m![GdnChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                        &mut device,
                        0.95,
                    )
                    .await,
                    beta: upload_f32::<m![GdnChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                        &mut device,
                        0.05,
                    )
                    .await,
                };
                let mut state: FlashGdnState = upload_f32::<
                    m![LocalKeyHeads, GdnGroups, DeltaVal / 8, DeltaKey, DeltaVal % 8],
                >(&mut device, 0.01)
                .await;
                let mut out = None;
                for _ in 0..warmup {
                    spans.lock().unwrap().clear();
                    out = Some(
                        launch(
                            flash_next_gdn_hybrid_layer,
                            (&mut device, &layer, &input, &gates, &mut state, &live),
                        )
                        .await
                        .unwrap(),
                    );
                }
                for iter in 0..iters {
                    spans.lock().unwrap().clear();
                    let t0 = Instant::now();
                    let y = launch(
                        flash_next_gdn_hybrid_layer,
                        (&mut device, &layer, &input, &gates, &mut state, &live),
                    )
                    .await
                    .unwrap();
                    let dt = t0.elapsed().as_secs_f64() * 1e6;
                    let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                    let t_us = task_us_from_spans(&iter_spans);
                    println!(
                        "ITER mode={mode} idx={iter} live={live_rows} host_us={dt:.2} task_2ghz_us={} spans={}",
                        t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                        iter_spans.len()
                    );
                    host_us.push(dt);
                    if let Some(v) = t_us {
                        task_us.push(v);
                    }
                    if iter + 1 == iters {
                        last_spans = iter_spans;
                    }
                    out = Some(y);
                }
                out.unwrap()
            }
            "qsa" => {
                let attn_pre = upload_gated_read(&mut device).await;
                let attn_mix = upload_gated_write(&mut device).await;
                let moe_pre = upload_gated_read(&mut device).await;
                let moe_mix = upload_gated_write(&mut device).await;
                let collapse = upload_gated_read(&mut device).await;
                let q_proj =
                    upload_grouped_fp8::<Hidden, LocalQWidth>(&mut device, 0.5, 1.0 / 2048.0).await;
                let o_proj =
                    upload_grouped_fp8::<LocalQWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0).await;
                let layer = NpuQsaHybridLayer {
                    expand: StreamExpand::new(),
                    attn_pre,
                    attn_norm: RmsNorm::new(Weight::new(attn_norm_w)),
                    q_proj,
                    index_select: FlashIndexSelect::new(),
                    sparse_attend: FlashQsaAttend::default(),
                    o_proj,
                    attn_reduce: Reduce::default(),
                    attn_mix,
                    moe_pre,
                    moe_norm: RmsNorm::new(Weight::new(moe_norm_w)),
                    router_proj,
                    router,
                    dispatch,
                    routed,
                    shared_gate_up: Dm(shared_gate_up),
                    shared_swiglu: SwiGlu,
                    shared_down,
                    moe_combine: Add,
                    moe_reduce: Reduce::default(),
                    moe_mix,
                    collapse,
                    scatter: Scatter::default(),
                };
                let index_query: FlashIndexQuery = IndexQuery {
                    queries: upload_bf16::<m![{ Symbol<LayerTile> }, IndexerHeads, IndexerHeadDim]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                    weights: upload_f32::<m![{ Symbol<LayerTile> }, IndexerHeads]>(
                        &mut device,
                        0.25,
                    )
                    .await,
                };
                let index_keys: FlashIndexKeys = PagedKeyBlocks {
                    blocks: upload_bf16::<m![SparsePages, SparseBlock, IndexerHeadDim]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                };
                let kv_cache: FlashQsaCache = PagedGqaBlocks {
                    k: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                    v: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                };
                let mut pages_vec = Vec::with_capacity(4 * LayerTile::SIZE * SparsePages::SIZE);
                for _chip in 0..4 {
                    for _row in 0..LayerTile::SIZE {
                        for p in 0..SparsePages::SIZE {
                            pages_vec.push(p as i32);
                        }
                    }
                }
                let mut pos_vec = Vec::with_capacity(4 * SparsePages::SIZE);
                for _chip in 0..4 {
                    for p in 0..SparsePages::SIZE {
                        pos_vec.push(p as i32);
                    }
                }
                let index_table: FlashIndexTable = BlockIndexTable {
                    pages: HostTensor::<
                        i32,
                        m![{ Chips }, { Symbol<LayerTile> }, SparsePages],
                    >::from_vec(pages_vec)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                    positions: HostTensor::<i32, m![{ Chips }, SparsePages]>::from_vec(pos_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    lengths: HostTensor::<i32, m![{ Chips }, { Symbol<LayerTile> }]>::from_vec(
                        vec![SparsePages::SIZE as i32; 4 * LayerTile::SIZE],
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                };
                let mut out = None;
                for _ in 0..warmup {
                    spans.lock().unwrap().clear();
                    out = Some(
                        launch(
                            flash_next_qsa_hybrid_layer,
                            (
                                &mut device,
                                &layer,
                                &input,
                                &index_query,
                                &index_keys,
                                &index_table,
                                &kv_cache,
                                &live,
                            ),
                        )
                        .await
                        .unwrap(),
                    );
                }
                for iter in 0..iters {
                    spans.lock().unwrap().clear();
                    let t0 = Instant::now();
                    let y = launch(
                        flash_next_qsa_hybrid_layer,
                        (
                            &mut device,
                            &layer,
                            &input,
                            &index_query,
                            &index_keys,
                            &index_table,
                            &kv_cache,
                            &live,
                        ),
                    )
                    .await
                    .unwrap();
                    let dt = t0.elapsed().as_secs_f64() * 1e6;
                    let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                    let t_us = task_us_from_spans(&iter_spans);
                    println!(
                        "ITER mode={mode} idx={iter} live={live_rows} host_us={dt:.2} task_2ghz_us={} spans={}",
                        t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                        iter_spans.len()
                    );
                    host_us.push(dt);
                    if let Some(v) = t_us {
                        task_us.push(v);
                    }
                    if iter + 1 == iters {
                        last_spans = iter_spans;
                    }
                    out = Some(y);
                }
                out.unwrap()
            }
            "step48l" => {
                let attn_pre = upload_gated_read(&mut device).await;
                let attn_mix = upload_gated_write(&mut device).await;
                let moe_pre = upload_gated_read(&mut device).await;
                let moe_mix = upload_gated_write(&mut device).await;
                let collapse = upload_gated_read(&mut device).await;
                let qkvz_proj =
                    upload_grouped_fp8::<Hidden, GdnQkvzWidth>(&mut device, 0.5, 1.0 / 32768.0)
                        .await;
                let gdn_o_proj =
                    upload_grouped_fp8::<GdnValWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0).await;
                let gdn_layer = NpuGdnHybridLayer {
                    expand: StreamExpand::new(),
                    attn_pre,
                    attn_norm: RmsNorm::new(Weight::new(attn_norm_w)),
                    qkvz_proj,
                    gdn_scan: FlashGdnScan::new(),
                    o_proj: gdn_o_proj,
                    attn_reduce: Reduce::default(),
                    attn_mix,
                    moe_pre,
                    moe_norm: RmsNorm::new(Weight::new(moe_norm_w)),
                    router_proj,
                    router,
                    dispatch,
                    routed,
                    shared_gate_up: Dm(shared_gate_up),
                    shared_swiglu: SwiGlu,
                    shared_down,
                    moe_combine: Add,
                    moe_reduce: Reduce::default(),
                    moe_mix,
                    collapse,
                    scatter: Scatter::default(),
                };
                let qsa_attn_pre = upload_gated_read(&mut device).await;
                let qsa_attn_norm_w = upload_bf16::<m![Hidden]>(&mut device, 1.0).await;
                let qsa_q_proj =
                    upload_grouped_fp8::<Hidden, LocalQWidth>(&mut device, 0.5, 1.0 / 2048.0).await;
                let qsa_o_proj =
                    upload_grouped_fp8::<LocalQWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0).await;
                let qsa_attn_mix = upload_gated_write(&mut device).await;
                let qsa_moe_pre = upload_gated_read(&mut device).await;
                let qsa_moe_norm_w = upload_bf16::<m![Hidden]>(&mut device, 1.0).await;
                let qsa_router_proj = upload_honest_router_proj::<LayerTile>(&mut device).await;
                let qsa_router_bias =
                    HostTensor::<f32, m![{ Chips }, Experts]>::from_vec(bias_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let qsa_router_ranks =
                    HostTensor::<i32, m![{ Chips }, Experts]>::from_vec(ranks_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let mut qsa_first_vec = Vec::with_capacity(4 * 8);
                for chip in 0..4 {
                    qsa_first_vec.push((chip * LocalExperts::SIZE) as i32);
                    for _ in 1..8 {
                        qsa_first_vec.push(0);
                    }
                }
                let qsa_first_dispatch =
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(qsa_first_vec.clone())
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let qsa_first_routed =
                    HostTensor::<i32, m![{ Chips }, 1 # 8]>::from_vec(qsa_first_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap();
                let mut qsa_local_ids_vec = Vec::with_capacity(4 * LocalExperts::SIZE * 2);
                for _chip in 0..4 {
                    for e in 0..LocalExperts::SIZE {
                        qsa_local_ids_vec.push(e as i32);
                        qsa_local_ids_vec.push(0);
                    }
                }
                let qsa_local_ids =
                    HostTensor::<i32, m![{ Chips }, LocalExperts, 1 # 2]>::from_vec(
                        qsa_local_ids_vec,
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                let mut qsa_expert_vec = Vec::with_capacity(LocalExperts::SIZE);
                for _ in 0..LocalExperts::SIZE {
                    let gu_codes = HostTensor::<
                        f8e4m3,
                        m![{ Chips }, { grouped::Packets<Hidden, GateUp<Intermediate>, LayerTile> }],
                    >::from_vec(gu_packed.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                    let gu_scales = upload_f32::<m![{ Symbol<GateUp<Intermediate>> }]>(
                        &mut device,
                        1.0 / 1024.0,
                    )
                    .await;
                    let gate_up = Linear::new(Weight::new(fp8::Rows::new(gu_codes, gu_scales)));
                    let down_codes = HostTensor::<
                        f8e4m3,
                        m![{ Chips }, { grouped::Packets<Intermediate, Hidden, LayerTile> }],
                    >::from_vec(down_packed.clone())
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap();
                    let down_scales = upload_f32::<m![Hidden]>(&mut device, 1.0 / 512.0).await;
                    let down = Linear::new(Weight::new(fp8::Rows::new(down_codes, down_scales)));
                    qsa_expert_vec.push(ExpertBatched::new(gate_up, down));
                }
                let qsa_experts: [FlashExpert; LocalExperts::SIZE] =
                    qsa_expert_vec.try_into().unwrap_or_else(|_| unreachable!());
                let qsa_shared_gu = upload_grouped_fp8::<Hidden, GateUp<Intermediate>>(
                    &mut device,
                    0.5,
                    1.0 / 2048.0,
                )
                .await;
                let qsa_shared_down =
                    upload_grouped_fp8::<Intermediate, Hidden>(&mut device, 0.5, 1.0 / 512.0).await;
                let qsa_moe_mix = upload_gated_write(&mut device).await;
                let qsa_collapse = upload_gated_read(&mut device).await;
                let qsa_layer = NpuQsaHybridLayer {
                    expand: StreamExpand::new(),
                    attn_pre: qsa_attn_pre,
                    attn_norm: RmsNorm::new(Weight::new(qsa_attn_norm_w)),
                    q_proj: qsa_q_proj,
                    index_select: FlashIndexSelect::new(),
                    sparse_attend: FlashQsaAttend::default(),
                    o_proj: qsa_o_proj,
                    attn_reduce: Reduce::default(),
                    attn_mix: qsa_attn_mix,
                    moe_pre: qsa_moe_pre,
                    moe_norm: RmsNorm::new(Weight::new(qsa_moe_norm_w)),
                    router_proj: qsa_router_proj,
                    router: GroupScoreRouter::new(qsa_router_bias, qsa_router_ranks),
                    dispatch: RouteDispatch::new(qsa_first_dispatch, qsa_local_ids),
                    routed: GroupedSwiGlu::new(qsa_experts, qsa_first_routed),
                    shared_gate_up: Dm(qsa_shared_gu),
                    shared_swiglu: SwiGlu,
                    shared_down: qsa_shared_down,
                    moe_combine: Add,
                    moe_reduce: Reduce::default(),
                    moe_mix: qsa_moe_mix,
                    collapse: qsa_collapse,
                    scatter: Scatter::default(),
                };
                let model = NpuStep48L {
                    gdn: gdn_layer,
                    qsa: qsa_layer,
                };
                let gates: FlashGdnGates = GdnGates {
                    decay: upload_f32::<m![GdnChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                        &mut device,
                        0.95,
                    )
                    .await,
                    beta: upload_f32::<m![GdnChunks, LocalKeyHeads, GdnGroups, 1 # 8]>(
                        &mut device,
                        0.05,
                    )
                    .await,
                };
                let mut state: FlashGdnState = upload_f32::<
                    m![LocalKeyHeads, GdnGroups, DeltaVal / 8, DeltaKey, DeltaVal % 8],
                >(&mut device, 0.01)
                .await;
                let index_query: FlashIndexQuery = IndexQuery {
                    queries: upload_bf16::<m![{ Symbol<LayerTile> }, IndexerHeads, IndexerHeadDim]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                    weights: upload_f32::<m![{ Symbol<LayerTile> }, IndexerHeads]>(
                        &mut device,
                        0.25,
                    )
                    .await,
                };
                let index_keys: FlashIndexKeys = PagedKeyBlocks {
                    blocks: upload_bf16::<m![SparsePages, SparseBlock, IndexerHeadDim]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                };
                let kv_cache: FlashQsaCache = PagedGqaBlocks {
                    k: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                    v: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(
                        &mut device,
                        0.125,
                    )
                    .await,
                };
                let mut pages_vec = Vec::with_capacity(4 * LayerTile::SIZE * SparsePages::SIZE);
                for _chip in 0..4 {
                    for _row in 0..LayerTile::SIZE {
                        for p in 0..SparsePages::SIZE {
                            pages_vec.push(p as i32);
                        }
                    }
                }
                let mut pos_vec = Vec::with_capacity(4 * SparsePages::SIZE);
                for _chip in 0..4 {
                    for p in 0..SparsePages::SIZE {
                        pos_vec.push(p as i32);
                    }
                }
                let index_table: FlashIndexTable = BlockIndexTable {
                    pages: HostTensor::<
                        i32,
                        m![{ Chips }, { Symbol<LayerTile> }, SparsePages],
                    >::from_vec(pages_vec)
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                    positions: HostTensor::<i32, m![{ Chips }, SparsePages]>::from_vec(pos_vec)
                        .to_hbm(&mut device.pdma)
                        .await
                        .unwrap(),
                    lengths: HostTensor::<i32, m![{ Chips }, { Symbol<LayerTile> }]>::from_vec(
                        vec![SparsePages::SIZE as i32; 4 * LayerTile::SIZE],
                    )
                    .to_hbm(&mut device.pdma)
                    .await
                    .unwrap(),
                };
                let chunks: usize = std::env::var("CHUNKS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1);
                let mut out = None;
                for _ in 0..warmup {
                    spans.lock().unwrap().clear();
                    for _ in 0..chunks {
                        out = Some(
                            launch(
                                flash_next_step_48l,
                                (
                                    &mut device,
                                    &model,
                                    &mut state,
                                    &input,
                                    &gates,
                                    &index_query,
                                    &index_keys,
                                    &index_table,
                                    &kv_cache,
                                    &live,
                                ),
                            )
                            .await
                            .unwrap(),
                        );
                    }
                }
                for iter in 0..iters {
                    spans.lock().unwrap().clear();
                    let t0 = Instant::now();
                    let mut total_task_us = 0.0_f64;
                    let mut has_task = false;
                    let mut total_spans = 0usize;
                    let mut last_y = None;
                    for chunk in 0..chunks {
                        spans.lock().unwrap().clear();
                        let y = launch(
                            flash_next_step_48l,
                            (
                                &mut device,
                                &model,
                                &mut state,
                                &input,
                                &gates,
                                &index_query,
                                &index_keys,
                                &index_table,
                                &kv_cache,
                                &live,
                            ),
                        )
                        .await
                        .unwrap();
                        let chunk_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                        total_spans += chunk_spans.len();
                        if let Some(v) = task_us_from_spans(&chunk_spans) {
                            total_task_us += v;
                            has_task = true;
                        }
                        if iter + 1 == iters && chunk + 1 == chunks {
                            last_spans = chunk_spans;
                        }
                        last_y = Some(y);
                    }
                    let dt = t0.elapsed().as_secs_f64() * 1e6;
                    let t_us = has_task.then_some(total_task_us);
                    println!(
                        "ITER mode={mode} idx={iter} live={live_rows} chunks={chunks} host_us={dt:.2} task_2ghz_us={} spans={total_spans}",
                        t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                    );
                    host_us.push(dt);
                    if let Some(v) = t_us {
                        task_us.push(v);
                    }
                    out = last_y;
                }
                out.unwrap()
            }
            other => panic!("unsupported MODE={other}; expected hybrid, gdn, qsa, or step48l"),
        };

        if let Some(path) = trace_out {
            let mut w = BufWriter::new(File::create(&path).unwrap());
            writeln!(w, "pid\ttid\tname\tkind\tbegin_cycle\tend_cycle\tinstruction").unwrap();
            for s in &last_spans {
                writeln!(
                    w,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    s.pid, s.tid, s.name, s.kind, s.begin, s.end, s.instruction
                )
                .unwrap();
            }
            println!("WROTE_TRACE path={path} spans={}", last_spans.len());
        }

        let host_out = last
            .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
            .await
            .unwrap();
        let vals = host_out.into_vec();
        let active_elems = (live_rows.max(0) as usize).min(LayerTile::SIZE) * Hidden::SIZE;
        let (mut nan, mut inf, mut min_v, mut max_v, mut sum) =
            (0usize, 0usize, f32::INFINITY, f32::NEG_INFINITY, 0.0_f64);
        for v in &vals[..active_elems] {
            let f = v.to_f32();
            if f.is_nan() {
                nan += 1;
            } else if f.is_infinite() {
                inf += 1;
            } else {
                min_v = min_v.min(f);
                max_v = max_v.max(f);
                sum += f64::from(f);
            }
        }
        let mean = sum / (active_elems.saturating_sub(nan + inf).max(1) as f64);
        host_us.sort_by(|a, b| a.total_cmp(b));
        task_us.sort_by(|a, b| a.total_cmp(b));
        let h_med = host_us[host_us.len() / 2];
        let t_med = if task_us.is_empty() {
            f64::NAN
        } else {
            task_us[task_us.len() / 2]
        };
        let t_min = task_us.first().copied().unwrap_or(f64::NAN);
        let t_max = task_us.last().copied().unwrap_or(f64::NAN);
        println!(
            "HYBRID_SILICON_SUMMARY mode={mode} live={live_rows} elems={active_elems} nan={nan} inf={inf} min={min_v:.6} max={max_v:.6} mean={mean:.6} task_2ghz_median_us={t_med:.2} (min={t_min:.2}, max={t_max:.2}) host_median_us={h_med:.2}",
        );
        assert_eq!(nan, 0, "NaN in 4-chip {mode} silicon output");
        assert_eq!(inf, 0, "Inf in 4-chip {mode} silicon output");
    });
}
