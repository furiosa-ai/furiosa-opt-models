//! Runs the scheduler-emitted 2-chip Qwen4-35B-A3B-FP8 kernels (GDN, block-paged QSA, and rolled
//! 40-layer hybrid steps at R=256 and R=512) on real silicon.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen4_35b::layers::{
    ConvTaps, DeltaChunks, DeltaChunks512, DeltaGroups, DeltaKeyHead, DeltaValHead, FullStep40L,
    FullStep40L512, GdnConv, GdnConvState, GdnFullLayer, GdnFullLayer512, GdnLayer, GdnLayer512,
    GdnLayerGates, GdnLayerGates512, GdnLayerState, LayerRowAxis, LayerRowAxis512, LayerRows512,
    LayerStreams, LayerStreams512, LocalKvHeads, LocalQWidth, LocalQkvzWidth, LocalValWidth,
    LocalVocabPad, MoeWave512, Q4GatedRead, Q4GatedWrite, Q4IndexKeys, Q4IndexQuery,
    Q4IndexQuery512, Q4IndexSelect, Q4IndexTable, Q4IndexTable512, Q4QsaAttend, Q4QsaCache,
    Q4Routed512, QsaLayer, QsaLayer512, SelectedOffsets, SelectedRows, ShardRows512, SparseBlock,
    SparsePages, Step40L, Step40L512, qwen4_35b_full_step_40l, qwen4_35b_full_step_40l_r512,
    qwen4_35b_gdn_layer, qwen4_35b_gdn_layer_r512, qwen4_35b_qsa_layer, qwen4_35b_qsa_layer_r512,
    qwen4_35b_step_40l, qwen4_35b_step_40l_r512,
};
use furiosa_opt_models::models::decoder::hybrid::qwen4_35b::{
    Chips, Experts, Fp8Linear, Head, Hidden, IndexerHeadDim, IndexerHeads, LayerRows,
    LocalIntermediate, LocalKeyHeads, LowRank, MoeWave, Q4Routed, Q4Router, Reduce, RoutedExperts,
    Scatter, Selected, ShardRows, Streams,
};
use furiosa_opt_models::ops::attention::sparse::{
    BlockIndexTable, IndexQuery, PagedGqaBlocks, PagedKeyBlocks,
};
use furiosa_opt_models::ops::convolution::causal::CausalConv1d;
use furiosa_opt_models::ops::embedding::HostPleResidual;
use furiosa_opt_models::ops::hyper::{
    Dest, DownWeightLayout, GatedResidualRead, GatedResidualWrite, Joined, StreamExpand,
};
use furiosa_opt_models::ops::linear::grouped_moe::{
    StackedFp8, StackedSwiGlu, WithResidual, pack_down_fp8, pack_down_scales, pack_gate_up_fp8,
    pack_gate_up_scales,
};
use furiosa_opt_models::ops::linear::{Linear, Quantized, RowSelectedLmHead};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::SwiGlu;
use furiosa_opt_models::ops::recurrent::gated_delta::{ChunkWy, GdnGates};
use furiosa_opt_models::ops::reduction::ArgmaxSampler;
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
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

fn write_trace(path: &str, spans: &[NpuSpan]) {
    let file = File::create(path).expect("create trace TSV");
    let mut w = BufWriter::new(file);
    writeln!(
        w,
        "pid\ttid\tname\tkind\tbegin_cycle\tend_cycle\tdur_us\tinstruction"
    )
    .unwrap();
    for s in spans {
        let dur_us = s.end.saturating_sub(s.begin) as f64 / 2000.0;
        let inst = s.instruction.replace(['\t', '\n'], " ");
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{dur_us:.3}\t{inst}",
            s.pid, s.tid, s.name, s.kind, s.begin, s.end
        )
        .unwrap();
    }
    println!("TRACE_WRITTEN path={path} rows={}", spans.len());
}

fn report_summary(tag: &str, out: &[bf16], mut host_us: Vec<f64>, mut task_us: Vec<f64>) {
    host_us.sort_by(f64::total_cmp);
    task_us.sort_by(f64::total_cmp);
    let mut nan = 0usize;
    let mut inf = 0usize;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    let mut sum = 0.0f64;
    for &x in out {
        let f = x.to_f32();
        if f.is_nan() {
            nan += 1;
        } else if f.is_infinite() {
            inf += 1;
        } else {
            min_v = min_v.min(f);
            max_v = max_v.max(f);
            sum += f as f64;
        }
    }
    let valid = out.len().saturating_sub(nan + inf);
    let mean = if valid > 0 {
        sum / valid as f64
    } else {
        f64::NAN
    };
    let host_med = host_us[host_us.len() / 2];
    let host_min = host_us[0];
    let host_max = *host_us.last().unwrap();
    if task_us.is_empty() {
        println!(
            "SUMMARY tag={tag} host_med_us={host_med:.2} host_min_us={host_min:.2} host_max_us={host_max:.2} task_med_us=none nan={nan} inf={inf} min={min_v:.6} max={max_v:.6} mean={mean:.6} n={}",
            out.len()
        );
    } else {
        let t_med = task_us[task_us.len() / 2];
        let t_min = task_us[0];
        let t_max = *task_us.last().unwrap();
        println!(
            "SUMMARY tag={tag} host_med_us={host_med:.2} task_med_us={t_med:.2} task_min_us={t_min:.2} task_max_us={t_max:.2} nan={nan} inf={inf} min={min_v:.6} max={max_v:.6} mean={mean:.6} n={}",
            out.len()
        );
    }
    assert_eq!(nan, 0, "{tag}: output contains NaN");
    assert_eq!(inf, 0, "{tag}: output contains Inf");
}

async fn upload_bf16<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<bf16, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    HostTensor::<bf16, m![{ Chips }, { S }]>::from_vec(vec![bf16::from_f32(value); n])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_f32<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<f32, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    HostTensor::<f32, m![{ Chips }, { S }]>::from_vec(vec![value; n])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_bf16_vec<S: M + 'static>(
    device: &mut Device,
    per_chip: Vec<bf16>,
) -> HbmTensor<bf16, Chips, S> {
    let mut full = Vec::with_capacity(per_chip.len() * 2);
    full.extend_from_slice(&per_chip);
    full.extend_from_slice(&per_chip);
    HostTensor::<bf16, m![{ Chips }, { S }]>::from_vec(full)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_i32_vec<S: M + 'static>(
    device: &mut Device,
    per_chip: Vec<i32>,
) -> HbmTensor<i32, Chips, S> {
    let mut full = Vec::with_capacity(per_chip.len() * 2);
    full.extend_from_slice(&per_chip);
    full.extend_from_slice(&per_chip);
    HostTensor::<i32, m![{ Chips }, { S }]>::from_vec(full)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_fp8<In: AxisName + 'static, Out: AxisName + 'static>(
    device: &mut Device,
    code_val: f32,
    scale_val: f32,
) -> Fp8Linear<In, Out> {
    let n = <m![{ Chips }, Out, In] as M>::SIZE;
    let raw =
        HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(vec![f8e4m3::from_f32(code_val); n]);
    let codes = grouped::pack_packets::<In, Out, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = upload_f32::<m![Out]>(device, scale_val).await;
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_qkvz_proj(device: &mut Device) -> Fp8Linear<Hidden, LocalQkvzWidth> {
    let n = <m![{ Chips }, LocalQkvzWidth, Hidden] as M>::SIZE;
    let raw = HostTensor::<f8e4m3, m![{ Chips }, LocalQkvzWidth, Hidden]>::from_vec(vec![
        f8e4m3::from_f32(0.5);
        n
    ]);
    let codes = grouped::pack_packets::<Hidden, LocalQkvzWidth, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    // Contractive k/q scale keeps GDN recurrent state finite across 30 GDN layers.
    let per_chip_scales: Vec<f32> = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 2048.0
            }
        })
        .collect();
    let mut full_scales = Vec::with_capacity(per_chip_scales.len() * 2);
    full_scales.extend_from_slice(&per_chip_scales);
    full_scales.extend_from_slice(&per_chip_scales);
    let scales = HostTensor::<f32, m![{ Chips }, LocalQkvzWidth]>::from_vec(full_scales)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_gated_read(device: &mut Device) -> Q4GatedRead {
    let norm = upload_bf16::<m![Streams, Hidden]>(device, 1.0).await;
    let down =
        upload_bf16::<DownWeightLayout<Streams, LowRank, Hidden>>(device, 1.0 / 8192.0).await;
    let up = upload_bf16::<m![Streams, Hidden, LowRank]>(device, 1.0 / 512.0).await;
    GatedResidualRead::new(norm, down, up)
}

async fn upload_gated_write(device: &mut Device) -> Q4GatedWrite {
    let norm = upload_bf16::<m![Streams, Hidden]>(device, 1.0).await;
    let inject = upload_bf16::<m![{ Symbol<Dest<Streams>> }, { Symbol<Joined<Streams, Hidden>> }]>(
        device,
        1.0 / 8192.0,
    )
    .await;
    GatedResidualWrite::new(norm, inject)
}

async fn upload_router_and_moe<R: AxisName, W: AxisName>(
    device: &mut Device,
    balanced: bool,
    down_scale: f32,
) -> (
    Q4Router,
    StackedSwiGlu<R, Hidden, LocalIntermediate, Experts, Selected, W, Chips>,
) {
    let router_w = if balanced {
        let mut rw = vec![bf16::from_f32(0.0); Experts::SIZE * Hidden::SIZE];
        for e in 0..Experts::SIZE {
            for k in 0..8 {
                let block = (e + Experts::SIZE - k) % Experts::SIZE;
                for f in 0..8 {
                    rw[e * Hidden::SIZE + block * 8 + f] = bf16::from_f32(1.0);
                }
            }
        }
        upload_bf16_vec::<m![Experts, Hidden]>(device, rw).await
    } else {
        upload_bf16::<m![Experts, Hidden]>(device, 1.0 / 2048.0).await
    };
    let router_ranks = upload_i32_vec::<m![Experts]>(
        device,
        (0..Experts::SIZE)
            .map(|e| (Experts::SIZE - 1 - e) as i32)
            .collect(),
    )
    .await;
    let mut local_ids_vec = vec![0i32; Experts::SIZE * 2];
    for e in 0..Experts::SIZE {
        local_ids_vec[e * 2] = e as i32;
    }
    let local_ids = upload_i32_vec::<m![Experts, 1 # 2]>(device, local_ids_vec).await;
    let mut row_ranks_vec = vec![0i32; R::SIZE * 2];
    for r in 0..R::SIZE {
        row_ranks_vec[r * 2] = ((R::SIZE - 1 - r) as i32) << 8;
    }
    let row_ranks = upload_i32_vec::<m![R, 1 # 2]>(device, row_ranks_vec).await;
    let gu_code_elems =
        <Chips as M>::SIZE * Experts::SIZE * 2 * LocalIntermediate::SIZE * Hidden::SIZE;
    let gu_scale_elems = <Chips as M>::SIZE * Experts::SIZE * 2 * LocalIntermediate::SIZE;
    let down_code_elems =
        <Chips as M>::SIZE * Experts::SIZE * Hidden::SIZE * LocalIntermediate::SIZE;
    let down_scale_elems = <Chips as M>::SIZE * Experts::SIZE * Hidden::SIZE;
    let moe_gu_codes = pack_gate_up_fp8::<Experts, Hidden, LocalIntermediate, Chips>(&vec![
        f8e4m3::from_f32(1.0);
        gu_code_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let moe_gu_scales = pack_gate_up_scales::<Experts, LocalIntermediate, Chips>(&vec![
        1.0 / 2048.0;
        gu_scale_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let moe_down_codes = pack_down_fp8::<Experts, Hidden, LocalIntermediate, Chips>(&vec![
        f8e4m3::from_f32(1.0);
        down_code_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let moe_down_scales = pack_down_scales::<Experts, Hidden, LocalIntermediate, Chips>(&vec![
        down_scale;
        down_scale_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let weights = StackedFp8::new(moe_gu_codes, moe_gu_scales, moe_down_codes, moe_down_scales);
    (
        Q4Router::new(Linear::new(Weight::new(router_w)), router_ranks),
        StackedSwiGlu::new(weights, local_ids, row_ranks),
    )
}

async fn upload_layer_input<R: AxisName + 'static>(
    device: &mut Device,
    balanced: bool,
) -> HbmTensor<bf16, Chips, m![R, Hidden]> {
    let mut per_chip =
        vec![bf16::from_f32(if balanced { 0.125 } else { 0.5 }); R::SIZE * Hidden::SIZE];
    if balanced {
        for r in 0..R::SIZE {
            let blk = r % Experts::SIZE;
            let base = r * Hidden::SIZE + blk * 8;
            for f in 0..8 {
                per_chip[base + f] = bf16::from_f32(4.0);
            }
        }
    }
    upload_bf16_vec::<m![R, Hidden]>(device, per_chip).await
}

async fn upload_live(device: &mut Device, live_rows: i32) -> Value<Chips> {
    HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![live_rows; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_gdn_state(device: &mut Device) -> GdnLayerState {
    upload_f32::<
        m![
            LocalKeyHeads,
            DeltaGroups,
            DeltaValHead / 8,
            DeltaKeyHead,
            DeltaValHead % 8
        ],
    >(device, 0.01)
    .await
}

async fn upload_gdn_gates<C: AxisName + 'static>(
    device: &mut Device,
) -> GdnGates<C, LocalKeyHeads, DeltaGroups, Chips> {
    GdnGates {
        decay: upload_f32::<m![C, LocalKeyHeads, DeltaGroups, 1 # 8]>(device, 0.95).await,
        beta: upload_f32::<m![C, LocalKeyHeads, DeltaGroups, 1 # 8]>(device, 0.05).await,
    }
}

async fn upload_qsa_inputs<R: AxisName + 'static>(
    device: &mut Device,
) -> (
    IndexQuery<R, IndexerHeads, IndexerHeadDim, Chips>,
    Q4IndexKeys,
    BlockIndexTable<R, SparsePages, Chips>,
    Q4QsaCache,
) {
    let index_query = IndexQuery {
        queries: upload_bf16::<m![R, IndexerHeads, IndexerHeadDim]>(device, 0.125).await,
        weights: upload_f32::<m![R, IndexerHeads]>(device, 0.25).await,
    };
    let index_keys = PagedKeyBlocks {
        blocks: upload_bf16::<m![SparsePages, SparseBlock, IndexerHeadDim]>(device, 0.125).await,
    };
    let kv_cache = PagedGqaBlocks {
        k: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(device, 0.125).await,
        v: upload_bf16::<m![SparsePages, SparseBlock, LocalKvHeads, Head]>(device, 0.125).await,
    };
    let mut pages_per_chip = Vec::with_capacity(R::SIZE * SparsePages::SIZE);
    for _r in 0..R::SIZE {
        for p in 0..SparsePages::SIZE {
            pages_per_chip.push(p as i32);
        }
    }
    let pos_per_chip: Vec<i32> = (0..SparsePages::SIZE).map(|p| p as i32).collect();
    let index_table = BlockIndexTable {
        pages: upload_i32_vec::<m![R, SparsePages]>(device, pages_per_chip).await,
        positions: upload_i32_vec::<m![SparsePages]>(device, pos_per_chip).await,
        lengths: upload_i32_vec::<m![R]>(device, vec![SparsePages::SIZE as i32; R::SIZE]).await,
    };
    (index_query, index_keys, index_table, kv_cache)
}

async fn build_gdn_r256(device: &mut Device, balanced: bool, residual_scale: f32) -> GdnLayer {
    let (router, routed): (Q4Router, Q4Routed) =
        upload_router_and_moe::<LayerRowAxis, MoeWave>(device, balanced, residual_scale).await;
    GdnLayer {
        expand: StreamExpand::new(),
        attn_pre: upload_gated_read(device).await,
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        qkvz_proj: upload_qkvz_proj(device).await,
        recurrence: ChunkWy::new(),
        out_proj: upload_fp8::<LocalValWidth, Hidden>(device, 0.5, residual_scale).await,
        attn_reduce: Reduce::default(),
        attn_mix: upload_gated_write(device).await,
        moe_pre: upload_gated_read(device).await,
        moe_norm: RmsNorm::new(Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await)),
        gate_up: Linear::new(Weight::new(
            upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
                .await,
        )),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 0.5, residual_scale).await,
        moe: WithResidual(RoutedExperts::new(router, routed, ())),
        moe_reduce: Reduce::default(),
        moe_mix: upload_gated_write(device).await,
        collapse: upload_gated_read(device).await,
        scatter: Scatter::default(),
    }
}

async fn build_qsa_r256(device: &mut Device, balanced: bool, residual_scale: f32) -> QsaLayer {
    let (router, routed): (Q4Router, Q4Routed) =
        upload_router_and_moe::<LayerRowAxis, MoeWave>(device, balanced, residual_scale).await;
    QsaLayer {
        expand: StreamExpand::new(),
        attn_pre: upload_gated_read(device).await,
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        q_proj: upload_fp8::<Hidden, LocalQWidth>(device, 0.5, 1.0 / 2048.0).await,
        index_select: Q4IndexSelect::new(),
        sparse_attend: Q4QsaAttend::default(),
        o_proj: upload_fp8::<LocalQWidth, Hidden>(device, 0.5, residual_scale).await,
        attn_reduce: Reduce::default(),
        attn_mix: upload_gated_write(device).await,
        moe_pre: upload_gated_read(device).await,
        moe_norm: RmsNorm::new(Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await)),
        gate_up: Linear::new(Weight::new(
            upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
                .await,
        )),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 0.5, residual_scale).await,
        moe: WithResidual(RoutedExperts::new(router, routed, ())),
        moe_reduce: Reduce::default(),
        moe_mix: upload_gated_write(device).await,
        collapse: upload_gated_read(device).await,
        scatter: Scatter::default(),
    }
}

async fn build_gdn_r512(device: &mut Device, balanced: bool, residual_scale: f32) -> GdnLayer512 {
    let (router, routed): (Q4Router, Q4Routed512) =
        upload_router_and_moe::<LayerRowAxis512, MoeWave512>(device, balanced, residual_scale)
            .await;
    GdnLayer512 {
        expand: StreamExpand::new(),
        attn_pre: upload_gated_read(device).await,
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        qkvz_proj: upload_qkvz_proj(device).await,
        recurrence: ChunkWy::new(),
        out_proj: upload_fp8::<LocalValWidth, Hidden>(device, 0.5, residual_scale).await,
        attn_reduce: Reduce::default(),
        attn_mix: upload_gated_write(device).await,
        moe_pre: upload_gated_read(device).await,
        moe_norm: RmsNorm::new(Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await)),
        gate_up: Linear::new(Weight::new(
            upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
                .await,
        )),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 0.5, residual_scale).await,
        moe: WithResidual(RoutedExperts::new(router, routed, ())),
        moe_reduce: Reduce::default(),
        moe_mix: upload_gated_write(device).await,
        collapse: upload_gated_read(device).await,
        scatter: Scatter::default(),
    }
}

async fn build_qsa_r512(device: &mut Device, balanced: bool, residual_scale: f32) -> QsaLayer512 {
    let (router, routed): (Q4Router, Q4Routed512) =
        upload_router_and_moe::<LayerRowAxis512, MoeWave512>(device, balanced, residual_scale)
            .await;
    QsaLayer512 {
        expand: StreamExpand::new(),
        attn_pre: upload_gated_read(device).await,
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        q_proj: upload_fp8::<Hidden, LocalQWidth>(device, 0.5, 1.0 / 2048.0).await,
        index_select: Q4IndexSelect::new(),
        sparse_attend: Q4QsaAttend::default(),
        o_proj: upload_fp8::<LocalQWidth, Hidden>(device, 0.5, residual_scale).await,
        attn_reduce: Reduce::default(),
        attn_mix: upload_gated_write(device).await,
        moe_pre: upload_gated_read(device).await,
        moe_norm: RmsNorm::new(Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await)),
        gate_up: Linear::new(Weight::new(
            upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
                .await,
        )),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 0.5, residual_scale).await,
        moe: WithResidual(RoutedExperts::new(router, routed, ())),
        moe_reduce: Reduce::default(),
        moe_mix: upload_gated_write(device).await,
        collapse: upload_gated_read(device).await,
        scatter: Scatter::default(),
    }
}

macro_rules! run_timed {
    ($tag:expr, $warmup:expr, $iters:expr, $spans:expr, $trace_out:expr, $call:expr) => {{
        let mut last = None;
        for _ in 0..$warmup {
            $spans.lock().unwrap().clear();
            last = Some($call.await.unwrap());
        }
        let mut host_us = Vec::with_capacity($iters);
        let mut task_us = Vec::with_capacity($iters);
        let mut last_spans = Vec::new();
        for iter in 0..$iters {
            $spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = $call.await.unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let iter_spans: Vec<NpuSpan> = $spans.lock().unwrap().drain(..).collect();
            let t_us = task_us_from_spans(&iter_spans);
            println!(
                "ITER tag={} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
                $tag,
                t_us.map_or_else(|| "none".to_owned(), |v| format!("{v:.2}")),
                iter_spans.len()
            );
            host_us.push(dt);
            if let Some(v) = t_us {
                task_us.push(v);
            }
            if iter + 1 == $iters {
                last_spans = iter_spans;
            }
            last = Some(out);
        }
        if let Some(path) = $trace_out {
            write_trace(path, &last_spans);
        }
        (last.unwrap(), host_us, task_us)
    }};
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
    let mode = std::env::var("MODE").unwrap_or_else(|_| "gdn_r256".to_owned());
    let pattern = std::env::var("PATTERN").unwrap_or_else(|_| "balanced".to_owned());
    let trace_out = std::env::var("TRACE_OUT").ok();
    let balanced = pattern == "balanced";

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let mut device = Device::new(qwen4_35b_gdn_layer.topology()).unwrap();

        match mode.as_str() {
            "gdn_r256" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis::SIZE as i32);
                let layer = build_gdn_r256(&mut device, balanced, 1.0 / 2048.0).await;
                let input: LayerRows =
                    upload_layer_input::<LayerRowAxis>(&mut device, balanced).await;
                let mut state = upload_gdn_state(&mut device).await;
                let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = format!("gdn_r256_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_gdn_layer,
                        (&mut device, &layer, &mut state, &input, &gates, &live)
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "gdn_r512" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis512::SIZE as i32);
                let layer = build_gdn_r512(&mut device, balanced, 1.0 / 2048.0).await;
                let input: LayerRows512 =
                    upload_layer_input::<LayerRowAxis512>(&mut device, balanced).await;
                let mut state = upload_gdn_state(&mut device).await;
                let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = format!("gdn_r512_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_gdn_layer_r512,
                        (&mut device, &layer, &mut state, &input, &gates, &live)
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "qsa_r256" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis::SIZE as i32);
                let layer = build_qsa_r256(&mut device, balanced, 1.0 / 2048.0).await;
                let input: LayerRows =
                    upload_layer_input::<LayerRowAxis>(&mut device, balanced).await;
                let (iq, ik, it, kv): (Q4IndexQuery, Q4IndexKeys, Q4IndexTable, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = format!("qsa_r256_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_qsa_layer,
                        (&mut device, &layer, &input, &iq, &ik, &it, &kv, &live)
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "qsa_r512" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis512::SIZE as i32);
                let layer = build_qsa_r512(&mut device, balanced, 1.0 / 2048.0).await;
                let input: LayerRows512 =
                    upload_layer_input::<LayerRowAxis512>(&mut device, balanced).await;
                let (iq, ik, it, kv): (Q4IndexQuery512, Q4IndexKeys, Q4IndexTable512, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis512>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = format!("qsa_r512_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_qsa_layer_r512,
                        (&mut device, &layer, &input, &iq, &ik, &it, &kv, &live)
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "step_40l" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis::SIZE as i32);
                // Small branch scale preserves the per-row balanced routing signal across all 40 layers.
                let model = Step40L {
                    gdn: build_gdn_r256(&mut device, balanced, 1.0 / 16384.0).await,
                    qsa: build_qsa_r256(&mut device, balanced, 1.0 / 16384.0).await,
                };
                let input: LayerRows =
                    upload_layer_input::<LayerRowAxis>(&mut device, balanced).await;
                let mut state = upload_gdn_state(&mut device).await;
                let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(&mut device).await;
                let (iq, ik, it, kv): (Q4IndexQuery, Q4IndexKeys, Q4IndexTable, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = if live_rows == LayerRowAxis::SIZE as i32 {
                    format!("step_40l_r256_{pattern}")
                } else {
                    format!("step_40l_r256_b{live_rows}_{pattern}")
                };
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_step_40l,
                        (
                            &mut device,
                            &model,
                            &mut state,
                            &input,
                            &gates,
                            &iq,
                            &ik,
                            &it,
                            &kv,
                            &live
                        )
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "step_40l_r512" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis512::SIZE as i32);
                // Small branch scale preserves the per-row balanced routing signal across all 40 layers.
                let model = Step40L512 {
                    gdn: build_gdn_r512(&mut device, balanced, 1.0 / 16384.0).await,
                    qsa: build_qsa_r512(&mut device, balanced, 1.0 / 16384.0).await,
                };
                let input: LayerRows512 =
                    upload_layer_input::<LayerRowAxis512>(&mut device, balanced).await;
                let mut state = upload_gdn_state(&mut device).await;
                let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(&mut device).await;
                let (iq, ik, it, kv): (Q4IndexQuery512, Q4IndexKeys, Q4IndexTable512, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis512>(&mut device).await;
                let live = upload_live(&mut device, live_rows).await;
                let tag = format!("step_40l_r512_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_step_40l_r512,
                        (
                            &mut device,
                            &model,
                            &mut state,
                            &input,
                            &gates,
                            &iq,
                            &ik,
                            &it,
                            &kv,
                            &live
                        )
                    )
                );
                let host_out = out
                    .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                report_summary(&tag, &host_out, host_us, task_us);
            }
            "full_step_40l" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis::SIZE as i32);
                let conv: GdnConv =
                    CausalConv1d::new(upload_bf16::<m![ConvTaps, LocalQkvzWidth]>(&mut device, 0.25).await);
                let conv_state: GdnConvState =
                    upload_bf16::<m![ConvTaps, LocalQkvzWidth]>(&mut device, 0.0).await;
                let final_norm = RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                ));
                let lm_head = RowSelectedLmHead::new(
                    upload_fp8::<Hidden, LocalVocabPad>(&mut device, 0.5, 1.0 / 2048.0).await,
                );
                let vocab_ranks: Vec<i32> = (0..LocalVocabPad::SIZE)
                    .map(|v| (LocalVocabPad::SIZE - 1 - v) as i32)
                    .collect();
                let sampler = ArgmaxSampler::new(
                    upload_i32_vec::<m![LocalVocabPad]>(&mut device, vocab_ranks).await,
                );
                let model = FullStep40L {
                    gdn: GdnFullLayer {
                        base: build_gdn_r256(&mut device, balanced, 1.0 / 16384.0).await,
                        conv,
                    },
                    qsa: build_qsa_r256(&mut device, balanced, 1.0 / 16384.0).await,
                    ple: HostPleResidual::<2>,
                    final_norm,
                    lm_head,
                    sampler,
                };
                let input: LayerRows =
                    upload_layer_input::<LayerRowAxis>(&mut device, balanced).await;
                let mut state = (upload_gdn_state(&mut device).await, conv_state);
                let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(&mut device).await;
                let (iq, ik, it, kv): (Q4IndexQuery, Q4IndexKeys, Q4IndexTable, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis>(&mut device).await;
                let host_ple: LayerStreams =
                    upload_bf16::<m![LayerRowAxis, Streams, Hidden]>(&mut device, 0.015625).await;
                let live = upload_live(&mut device, live_rows).await;
                let row_bytes = (Hidden::SIZE * size_of::<bf16>()) as i32;
                let max_sel = live_rows.min(32).max(1);
                let select_offsets: SelectedOffsets = upload_i32_vec::<m![SelectedRows]>(
                    &mut device,
                    (0..SelectedRows::SIZE)
                        .map(|r| ((r as i32) % max_sel) * row_bytes)
                        .collect(),
                )
                .await;
                let tag = if live_rows == LayerRowAxis::SIZE as i32 {
                    format!("full_step_40l_r256_{pattern}")
                } else {
                    format!("full_step_40l_r256_b{live_rows}_{pattern}")
                };
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_full_step_40l,
                        (
                            &mut device,
                            &model,
                            &mut state,
                            &input,
                            &gates,
                            &iq,
                            &ik,
                            &it,
                            &kv,
                            &host_ple,
                            &live,
                            &select_offsets
                        )
                    )
                );
                let host_tokens = out
                    .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let valid = host_tokens
                    .iter()
                    .step_by(4)
                    .all(|&t| t >= 0 && (t as usize) < LocalVocabPad::SIZE);
                let mut host_sorted = host_us.clone();
                host_sorted.sort_by(f64::total_cmp);
                let mut task_sorted = task_us.clone();
                task_sorted.sort_by(f64::total_cmp);
                let h_med = host_sorted[host_sorted.len() / 2];
                let t_med = task_sorted[task_sorted.len() / 2];
                let t_min = task_sorted[0];
                let t_max = *task_sorted.last().unwrap();
                println!(
                    "SUMMARY tag={tag} host_med_us={h_med:.2} task_med_us={t_med:.2} task_min_us={t_min:.2} task_max_us={t_max:.2} valid_tokens={valid} tok0={} n={}",
                    host_tokens[0],
                    SelectedRows::SIZE
                );
                assert!(valid, "{tag}: invalid argmax token id");
            }
            "full_step_40l_r512" => {
                let live_rows: i32 = std::env::var("LIVE_ROWS")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(LayerRowAxis512::SIZE as i32);
                let conv: GdnConv =
                    CausalConv1d::new(upload_bf16::<m![ConvTaps, LocalQkvzWidth]>(&mut device, 0.25).await);
                let conv_state: GdnConvState =
                    upload_bf16::<m![ConvTaps, LocalQkvzWidth]>(&mut device, 0.0).await;
                let final_norm = RmsNorm::new(Weight::new(
                    upload_bf16::<m![Hidden]>(&mut device, 1.0).await,
                ));
                let lm_head = RowSelectedLmHead::new(
                    upload_fp8::<Hidden, LocalVocabPad>(&mut device, 0.5, 1.0 / 2048.0).await,
                );
                let vocab_ranks: Vec<i32> = (0..LocalVocabPad::SIZE)
                    .map(|v| (LocalVocabPad::SIZE - 1 - v) as i32)
                    .collect();
                let sampler = ArgmaxSampler::new(
                    upload_i32_vec::<m![LocalVocabPad]>(&mut device, vocab_ranks).await,
                );
                let model = FullStep40L512 {
                    gdn: GdnFullLayer512 {
                        base: build_gdn_r512(&mut device, balanced, 1.0 / 16384.0).await,
                        conv,
                    },
                    qsa: build_qsa_r512(&mut device, balanced, 1.0 / 16384.0).await,
                    ple: HostPleResidual::<2>,
                    final_norm,
                    lm_head,
                    sampler,
                };
                let input: LayerRows512 =
                    upload_layer_input::<LayerRowAxis512>(&mut device, balanced).await;
                let mut state = (upload_gdn_state(&mut device).await, conv_state);
                let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(&mut device).await;
                let (iq, ik, it, kv): (Q4IndexQuery512, Q4IndexKeys, Q4IndexTable512, Q4QsaCache) =
                    upload_qsa_inputs::<LayerRowAxis512>(&mut device).await;
                let host_ple: LayerStreams512 =
                    upload_bf16::<m![LayerRowAxis512, Streams, Hidden]>(&mut device, 0.015625)
                        .await;
                let live = upload_live(&mut device, live_rows).await;
                let row_bytes = (Hidden::SIZE * size_of::<bf16>()) as i32;
                let select_offsets: SelectedOffsets = upload_i32_vec::<m![SelectedRows]>(
                    &mut device,
                    (0..SelectedRows::SIZE)
                        .map(|r| (r as i32) * row_bytes)
                        .collect(),
                )
                .await;
                let tag = format!("full_step_40l_r512_{pattern}");
                let (out, host_us, task_us) = run_timed!(
                    &tag,
                    warmup,
                    iters,
                    spans,
                    trace_out.as_deref(),
                    launch(
                        qwen4_35b_full_step_40l_r512,
                        (
                            &mut device,
                            &model,
                            &mut state,
                            &input,
                            &gates,
                            &iq,
                            &ik,
                            &it,
                            &kv,
                            &host_ple,
                            &live,
                            &select_offsets
                        )
                    )
                );
                let host_tokens = out
                    .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
                    .await
                    .unwrap()
                    .into_vec();
                let valid = host_tokens
                    .iter()
                    .step_by(4)
                    .all(|&t| t >= 0 && (t as usize) < LocalVocabPad::SIZE);
                let mut host_sorted = host_us.clone();
                host_sorted.sort_by(f64::total_cmp);
                let mut task_sorted = task_us.clone();
                task_sorted.sort_by(f64::total_cmp);
                let h_med = host_sorted[host_sorted.len() / 2];
                let t_med = task_sorted[task_sorted.len() / 2];
                let t_min = task_sorted[0];
                let t_max = *task_sorted.last().unwrap();
                println!(
                    "SUMMARY tag={tag} host_med_us={h_med:.2} task_med_us={t_med:.2} task_min_us={t_min:.2} task_max_us={t_max:.2} valid_tokens={valid} tok0={} n={}",
                    host_tokens[0],
                    SelectedRows::SIZE
                );
                assert!(valid, "{tag}: invalid argmax token id");
            }
            other => panic!("unknown MODE={other}"),
        }
    });
}
