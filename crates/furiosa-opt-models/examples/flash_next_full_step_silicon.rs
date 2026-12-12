//! Thin 4-chip Flash-Next Full-Step (`FullStep48L` & `FullStep48LPrefill`) silicon runner:
//! `48L + 36x CausalConv1d(4) + Layer-2 HostPleResidual<2> + RowSelectedLmHead + ArgmaxSampler`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen4_exp::{
    Chips, Experts, Head, Hidden, IndexerHeadDim, IndexerHeads, Intermediate, LayerTile,
    LocalExperts, LocalKeyHeads, LowRank, PackedFp8Linear, Reduce, Scatter, Selected, Streams,
    full_step::{
        ConvTaps, FlashGdnConv, FlashGdnConvState, LocalVocabPad, NpuFullStep48L,
        NpuFullStep48LPrefill, NpuGdnFullLayer, NpuGdnFullPrefillLayer, SelectedOffsets,
        SelectedRows, flash_next_full_step_48l, flash_next_full_step_48l_prefill,
    },
    hybrid::{
        DeltaKey, DeltaVal, FlashGatedRead, FlashGatedWrite, FlashGdnGates, FlashGdnScan,
        FlashGdnState, FlashIndexKeys, FlashIndexQuery, FlashIndexSelect, FlashIndexTable,
        FlashQsaAttend, FlashQsaCache, FlashRouter, FlashStreams, FlashWave, GdnChunks, GdnGroups,
        GdnPrefillChunks, GdnQkvzWidth, GdnValWidth, LocalKvHeads, LocalQWidth, NpuGdnHybridLayer,
        NpuGdnPrefillLayer, NpuQsaHybridLayer, NpuQsaPrefillLayer, PrefillFp8Linear,
        PrefillGdnGates, PrefillGdnScan, PrefillIndexQuery, PrefillIndexTable, PrefillStreams,
        PrefillTile, PrefillWave, SparseBlock, SparsePages,
    },
};
use furiosa_opt_models::ops::attention::sparse::{
    BlockIndexTable, IndexQuery, PagedGqaBlocks, PagedKeyBlocks,
};
use furiosa_opt_models::ops::convolution::causal::CausalConv1d;
use furiosa_opt_models::ops::embedding::HostPleResidual;
use furiosa_opt_models::ops::hyper::{
    Dest, GatedDownLayout, GatedResidualRead, GatedResidualWrite, GatedUpLayout, Joined,
    StreamExpand,
};
use furiosa_opt_models::ops::linear::grouped_moe::{
    DownBlockedPackets, DownScaleBlockLayout, GuBlockedPackets, GuScaleBlockLayout, StackedFp8,
    StackedSwiGlu,
};
use furiosa_opt_models::ops::linear::{Linear, RowSelectedLmHead};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{SwiGlu, add::Add};
use furiosa_opt_models::ops::recurrent::gated_delta::GdnGates;
use furiosa_opt_models::ops::reduction::{Argmax, ArgmaxSampler};
use furiosa_opt_models::ops::routing::GroupScoreRouter;
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory::Dm;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

#[derive(Default, Clone)]
struct NpuSpan {
    name: String,
    begin: u64,
    end: u64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
        if field.name() == "name" && self.name.is_empty() {
            self.name = format!("{value:?}");
        }
    }
    fn record_str(&mut self, field: &Field, value: &str) {
        if field.name() == "name" {
            self.name = value.to_owned();
        }
    }
    fn record_u64(&mut self, field: &Field, value: u64) {
        match field.name() {
            "begin_cycle" => self.begin = value,
            "end_cycle" => self.end = value,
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
    let mut best = None;
    for s in spans {
        if s.name == "Task" && s.end > s.begin {
            let us = (s.end - s.begin) as f64 / 2000.0;
            best = Some(best.map_or(us, |prev: f64| prev.max(us)));
        }
    }
    best
}

fn stats(values: &[f64]) -> (f64, f64, f64) {
    let mut s = values.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let med = if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    };
    (s[0], med, *s.last().unwrap())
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

async fn upload_f8<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<f8e4m3, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    let host =
        HostTensor::<f8e4m3, m![{ Chips }, { S }]>::from_vec(vec![f8e4m3::from_f32(value); n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_i32_vec<S: M + 'static>(
    device: &mut Device,
    per_chip: Vec<i32>,
) -> HbmTensor<i32, Chips, S> {
    let mut all = Vec::with_capacity(4 * per_chip.len());
    for _ in 0..4 {
        all.extend_from_slice(&per_chip);
    }
    HostTensor::<i32, m![{ Chips }, { S }]>::from_vec(all)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_live(device: &mut Device, live_rows: usize) -> Value<Chips> {
    HostTensor::<i32, m![{ Chips }, 1 # 2]>::from_vec(vec![live_rows as i32, 0].repeat(4))
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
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

async fn upload_stacked_routed<R: AxisName, W: AxisName>(
    device: &mut Device,
) -> StackedSwiGlu<
    R,
    Hidden,
    Intermediate,
    LocalExperts,
    Selected,
    W,
    Chips,
    furiosa_opt_models::models::decoder::hybrid::qwen4_exp::hybrid::FlashStackedFp8,
> {
    let gu_codes =
        upload_f8::<GuBlockedPackets<LocalExperts, Hidden, Intermediate>>(device, 0.5).await;
    let gu_scales =
        upload_f32::<GuScaleBlockLayout<LocalExperts, Hidden, Intermediate>>(device, 1.0 / 1024.0)
            .await;
    let down_codes =
        upload_f8::<DownBlockedPackets<LocalExperts, Hidden, Intermediate>>(device, 0.5).await;
    let down_scales =
        upload_f32::<DownScaleBlockLayout<LocalExperts, Hidden, Intermediate>>(device, 1.0 / 512.0)
            .await;
    let weights = StackedFp8::new(gu_codes, gu_scales, down_codes, down_scales);
    let mut local_ids_vec = Vec::with_capacity(4 * LocalExperts::SIZE * 2);
    for chip in 0..4 {
        let base = chip * LocalExperts::SIZE;
        for e in 0..LocalExperts::SIZE {
            local_ids_vec.push((base + e) as i32);
            local_ids_vec.push(0);
        }
    }
    let local_ids = HostTensor::<i32, m![{ Chips }, LocalExperts, 1 # 2]>::from_vec(local_ids_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let mut row_ranks_vec = Vec::with_capacity(4 * R::SIZE * 2);
    for _chip in 0..4 {
        for r in 0..R::SIZE {
            row_ranks_vec.push(((R::SIZE - 1 - r) as i32) << 8);
            row_ranks_vec.push(0);
        }
    }
    let row_ranks = HostTensor::<i32, m![{ Chips }, R, 1 # 2]>::from_vec(row_ranks_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    StackedSwiGlu::new(weights, local_ids, row_ranks)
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

async fn upload_router(device: &mut Device) -> FlashRouter {
    let bias = upload_f32::<m![Experts]>(device, 0.0).await;
    let ranks: Vec<i32> = (0..Experts::SIZE)
        .map(|e| (Experts::SIZE - 1 - e) as i32)
        .collect();
    let ranks_hbm = upload_i32_vec::<m![Experts]>(device, ranks).await;
    GroupScoreRouter::new(bias, ranks_hbm)
}

async fn upload_lm_head_and_sampler(
    device: &mut Device,
) -> (
    RowSelectedLmHead<PackedFp8Linear<Hidden, LocalVocabPad>>,
    ArgmaxSampler<LocalVocabPad, Chips>,
) {
    let mut scales = vec![1.0_f32 / 2048.0; LocalVocabPad::SIZE];
    scales[42] = 4.0 / 2048.0;
    let mut all_scales = Vec::with_capacity(4 * LocalVocabPad::SIZE);
    for _ in 0..4 {
        all_scales.extend_from_slice(&scales);
    }
    let scales_hbm = HostTensor::<f32, m![{ Chips }, LocalVocabPad]>::from_vec(all_scales)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let n_codes = <m![{ Chips }, { m![LocalVocabPad, Hidden] }] as M>::SIZE;
    let host = HostTensor::<f8e4m3, m![{ Chips }, { m![LocalVocabPad, Hidden] }]>::from_vec(vec![
        f8e4m3::from_f32(
            0.5
        );
        n_codes
    ]);
    let packed = grouped::pack_packets::<Hidden, LocalVocabPad, Chips, LayerTile>(host)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let lm_head =
        RowSelectedLmHead::new(Linear::new(Weight::new(fp8::Rows::new(packed, scales_hbm))));
    let vocab_ranks: Vec<i32> = (0..LocalVocabPad::SIZE)
        .map(|v| (LocalVocabPad::SIZE - 1 - v) as i32)
        .collect();
    let sampler = ArgmaxSampler {
        argmax: Argmax::new(upload_i32_vec::<m![LocalVocabPad]>(device, vocab_ranks).await),
    };
    (lm_head, sampler)
}

fn main() {
    let mode = std::env::var("FLASH_FULL_MODE").unwrap_or_else(|_| "full48l".to_owned());
    let live_rows: usize = std::env::var("LIVE_ROWS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if mode == "full48l_prefill" { 512 } else { 128 });
    let chunks: usize = std::env::var("PREFILL_CHUNKS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(if mode == "full48l_prefill" { 2 } else { 1 });
    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(10);

    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let subscriber = NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    };
    let _guard = tracing::subscriber::set_default(subscriber);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move {
        let mut device =
            Device::new(flash_next_full_step_48l.topology()).expect("open 4-chip RNGD");
        log_honest_routing(&mode, live_rows);

        let conv_w = upload_bf16::<m![ConvTaps, GdnQkvzWidth]>(&mut device, 0.25).await;
        let conv: FlashGdnConv = CausalConv1d::new(conv_w);
        let conv_state: FlashGdnConvState =
            upload_bf16::<m![ConvTaps, GdnQkvzWidth]>(&mut device, 0.0).await;
        let gdn_state: FlashGdnState = upload_f32::<
            m![LocalKeyHeads, GdnGroups, DeltaVal / 8, DeltaKey, DeltaVal % 8],
        >(&mut device, 0.01)
        .await;
        let mut state = (gdn_state, conv_state);
        let final_norm =
            RmsNorm::new(Weight::new(upload_bf16::<m![Hidden]>(&mut device, 1.0).await));
        let (lm_head, sampler) = upload_lm_head_and_sampler(&mut device).await;

        let row_bytes = (Hidden::SIZE * size_of::<bf16>()) as i32;
        let sel_count = if mode == "full48l_prefill" {
            chunks.min(SelectedRows::SIZE).max(1)
        } else {
            live_rows.min(32).max(1)
        };
        let offsets_vec: Vec<i32> = (0..SelectedRows::SIZE)
            .map(|r| ((r % sel_count) as i32) * row_bytes)
            .collect();
        let select_offsets: SelectedOffsets =
            upload_i32_vec::<m![SelectedRows]>(&mut device, offsets_vec).await;
        let select_live = upload_live(&mut device, sel_count).await;
        let live = upload_live(&mut device, live_rows).await;

        let index_keys: FlashIndexKeys = PagedKeyBlocks {
            blocks: upload_bf16::<m![SparsePages, SparseBlock, IndexerHeadDim]>(&mut device, 0.125)
                .await,
        };
        let kv_cache: FlashQsaCache = PagedGqaBlocks {
            k: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(&mut device, 0.125)
                .await,
            v: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(&mut device, 0.125)
                .await,
        };

        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);

        let tokens_host: Vec<i32> = if mode == "full48l" {
            let gdn_base = NpuGdnHybridLayer {
                expand: StreamExpand::new(),
                attn_pre: upload_gated_read(&mut device).await,
                attn_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                qkvz_proj: upload_grouped_fp8::<Hidden, GdnQkvzWidth>(
                    &mut device,
                    0.5,
                    1.0 / 32768.0,
                )
                .await,
                gdn_scan: FlashGdnScan::new(),
                o_proj: upload_grouped_fp8::<GdnValWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                attn_reduce: Reduce::default(),
                attn_mix: upload_gated_write(&mut device).await,
                moe_pre: upload_gated_read(&mut device).await,
                moe_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                router_proj: upload_honest_router_proj::<LayerTile>(&mut device).await,
                router: upload_router(&mut device).await,
                routed: upload_stacked_routed::<LayerTile, FlashWave>(&mut device).await,
                shared_gate_up: Dm(upload_grouped_fp8::<Hidden, GateUp<Intermediate>>(
                    &mut device,
                    0.5,
                    1.0 / 2048.0,
                )
                .await),
                shared_swiglu: SwiGlu,
                shared_down: upload_grouped_fp8::<Intermediate, Hidden>(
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
            let qsa = NpuQsaHybridLayer {
                expand: StreamExpand::new(),
                attn_pre: upload_gated_read(&mut device).await,
                attn_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                q_proj: upload_grouped_fp8::<Hidden, LocalQWidth>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                index_select: FlashIndexSelect::new(),
                sparse_attend: FlashQsaAttend::default(),
                o_proj: upload_grouped_fp8::<LocalQWidth, Hidden>(&mut device, 0.5, 1.0 / 2048.0)
                    .await,
                attn_reduce: Reduce::default(),
                attn_mix: upload_gated_write(&mut device).await,
                moe_pre: upload_gated_read(&mut device).await,
                moe_norm: RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                )),
                router_proj: upload_honest_router_proj::<LayerTile>(&mut device).await,
                router: upload_router(&mut device).await,
                routed: upload_stacked_routed::<LayerTile, FlashWave>(&mut device).await,
                shared_gate_up: Dm(upload_grouped_fp8::<Hidden, GateUp<Intermediate>>(
                    &mut device,
                    0.5,
                    1.0 / 2048.0,
                )
                .await),
                shared_swiglu: SwiGlu,
                shared_down: upload_grouped_fp8::<Intermediate, Hidden>(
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
            let model = NpuFullStep48L {
                gdn: NpuGdnFullLayer {
                    base: gdn_base,
                    conv,
                },
                qsa,
                ple: HostPleResidual::<2>,
                final_norm,
                lm_head,
                sampler,
            };
            let input = HostTensor::<bf16, m![{ Chips }, { Symbol<LayerTile> }, Hidden]>::from_vec(
                build_honest_input::<LayerTile>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let host_ple: FlashStreams =
                upload_bf16::<m![{ Symbol<LayerTile> }, Streams, Hidden]>(&mut device, 0.015625)
                    .await;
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
            let index_query: FlashIndexQuery = IndexQuery {
                queries: upload_bf16::<
                    m![{ Symbol<LayerTile> }, IndexerHeads, IndexerHeadDim],
                >(&mut device, 0.125)
                .await,
                weights: upload_f32::<m![{ Symbol<LayerTile> }, IndexerHeads]>(&mut device, 0.25)
                    .await,
            };
            let mut tbl_vec = Vec::with_capacity(LayerTile::SIZE * SparsePages::SIZE);
            for _ in 0..LayerTile::SIZE {
                for p in 0..SparsePages::SIZE {
                    tbl_vec.push(p as i32);
                }
            }
            let pos_vec: Vec<i32> = (0..SparsePages::SIZE).map(|p| p as i32).collect();
            let index_table: FlashIndexTable = BlockIndexTable {
                pages: upload_i32_vec::<m![{ Symbol<LayerTile> }, SparsePages]>(
                    &mut device,
                    tbl_vec,
                )
                .await,
                positions: upload_i32_vec::<m![SparsePages]>(&mut device, pos_vec).await,
                lengths: upload_i32_vec::<m![{ Symbol<LayerTile> }]>(
                    &mut device,
                    vec![SparsePages::SIZE as i32; LayerTile::SIZE],
                )
                .await,
            };
            let mut out = None;
            for _ in 0..warmup {
                spans.lock().unwrap().clear();
                out = Some(
                    launch(
                        flash_next_full_step_48l,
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
                            &host_ple,
                            &live,
                            &select_offsets,
                            &select_live,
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
                    flash_next_full_step_48l,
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
                        &host_ple,
                        &live,
                        &select_offsets,
                        &select_live,
                    ),
                )
                .await
                .unwrap();
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                let t_us = task_us_from_spans(&iter_spans);
                println!(
                    "ITER mode={mode} idx={iter} live={live_rows} host_us={dt:.2} task_2ghz_us={}",
                    t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}"))
                );
                host_us.push(dt);
                if let Some(v) = t_us {
                    task_us.push(v);
                }
                out = Some(y);
            }
            out.unwrap()
                .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
        } else {
            let gdn_base = NpuGdnPrefillLayer {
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
                router: upload_router(&mut device).await,
                routed: upload_stacked_routed::<PrefillTile, PrefillWave>(&mut device).await,
                shared_gate_up: upload_prefill_fp8::<Hidden, GateUp<Intermediate>>(
                    &mut device,
                    0.5,
                    1.0 / 2048.0,
                )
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
            let qsa = NpuQsaPrefillLayer {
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
                router: upload_router(&mut device).await,
                routed: upload_stacked_routed::<PrefillTile, PrefillWave>(&mut device).await,
                shared_gate_up: upload_prefill_fp8::<Hidden, GateUp<Intermediate>>(
                    &mut device,
                    0.5,
                    1.0 / 2048.0,
                )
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
            let model = NpuFullStep48LPrefill {
                gdn: NpuGdnFullPrefillLayer {
                    base: gdn_base,
                    conv,
                },
                qsa,
                ple: HostPleResidual::<2>,
                final_norm,
                lm_head,
                sampler,
            };
            let input = HostTensor::<bf16, m![{ Chips }, { Symbol<PrefillTile> }, Hidden]>::from_vec(
                build_honest_input::<PrefillTile>(),
            )
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
            let host_ple: PrefillStreams = upload_bf16::<
                m![{ Symbol<PrefillTile> }, Streams, Hidden],
            >(&mut device, 0.015625)
            .await;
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
            let index_query: PrefillIndexQuery = IndexQuery {
                queries: upload_bf16::<
                    m![{ Symbol<PrefillTile> }, IndexerHeads, IndexerHeadDim],
                >(&mut device, 0.125)
                .await,
                weights: upload_f32::<m![{ Symbol<PrefillTile> }, IndexerHeads]>(
                    &mut device,
                    0.25,
                )
                .await,
            };
            let mut tbl_vec = Vec::with_capacity(PrefillTile::SIZE * SparsePages::SIZE);
            for _ in 0..PrefillTile::SIZE {
                for p in 0..SparsePages::SIZE {
                    tbl_vec.push(p as i32);
                }
            }
            let pos_vec: Vec<i32> = (0..SparsePages::SIZE).map(|p| p as i32).collect();
            let index_table: PrefillIndexTable = BlockIndexTable {
                pages: upload_i32_vec::<m![{ Symbol<PrefillTile> }, SparsePages]>(
                    &mut device,
                    tbl_vec,
                )
                .await,
                positions: upload_i32_vec::<m![SparsePages]>(&mut device, pos_vec).await,
                lengths: upload_i32_vec::<m![{ Symbol<PrefillTile> }]>(
                    &mut device,
                    vec![SparsePages::SIZE as i32; PrefillTile::SIZE],
                )
                .await,
            };
            let mut out = None;
            for _ in 0..warmup {
                spans.lock().unwrap().clear();
                for _ in 0..chunks {
                    out = Some(
                        launch(
                            flash_next_full_step_48l_prefill,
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
                                &host_ple,
                                &live,
                                &select_offsets,
                                &select_live,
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
                let mut sum_task = 0.0;
                let mut have_task = false;
                for _ in 0..chunks {
                    spans.lock().unwrap().clear();
                    let y = launch(
                        flash_next_full_step_48l_prefill,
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
                            &host_ple,
                            &live,
                            &select_offsets,
                            &select_live,
                        ),
                    )
                    .await
                    .unwrap();
                    let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
                    if let Some(v) = task_us_from_spans(&iter_spans) {
                        sum_task += v;
                        have_task = true;
                    }
                    out = Some(y);
                }
                let dt = t0.elapsed().as_secs_f64() * 1e6;
                println!(
                    "ITER mode={mode} idx={iter} live={live_rows} chunks={chunks} host_us={dt:.2} task_2ghz_us={}",
                    if have_task {
                        format!("{sum_task:.2}")
                    } else {
                        "none".to_owned()
                    }
                );
                host_us.push(dt);
                if have_task {
                    task_us.push(sum_task);
                }
            }
            out.unwrap()
                .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
                .await
                .unwrap()
                .into_vec()
        };

        let mut valid_tokens = true;
        for row in 0..sel_count {
            let tok = tokens_host[row * 4];
            if tok < 0 || (tok as usize) >= LocalVocabPad::SIZE {
                valid_tokens = false;
            }
        }
        let first_tok = tokens_host[0];
        let (h_min, h_med, h_max) = stats(&host_us);
        let (t_min, t_med, t_max) = if task_us.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            stats(&task_us)
        };
        println!(
            "SUMMARY mode={mode} live={live_rows} chunks={chunks} sel={sel_count} host_us_min={h_min:.2} host_us_med={h_med:.2} host_us_max={h_max:.2} task_us_min={t_min:.2} task_us_med={t_med:.2} task_us_max={t_max:.2} valid_tokens={valid_tokens} first_tok={first_tok}"
        );
        assert!(valid_tokens, "invalid sampled token id: {first_tok}");
    });
}
