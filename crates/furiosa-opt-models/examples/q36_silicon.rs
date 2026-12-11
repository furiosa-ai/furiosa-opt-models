//! Runs the scheduler-emitted 2-chip Qwen3.6 MoE kernels (`q36_layer` 9-op skeleton and
//! `q36_moe_layer` full routed 256-expert top-8 MoE) on real silicon.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::layers::{
    ATTN_SCALE, AttnBlocks, AttnMoeFused, AttnMoeFused512, AttnMoeLayer, AttnMoeLayer512,
    AttnPages, AttnPages512, AttnQGate, AttnRotation, AttnRotation512, AttnWindows, ConvTaps,
    DeltaChunks, DeltaChunks512, DeltaGroups, DeltaKeyHead, DeltaValHead, FullStep40L,
    FullStep40L512, Gather, GdnConv, GdnConvState, GdnFullState, GdnLayerGates, GdnLayerGates512,
    GdnLayerState, GdnMoeFused, GdnMoeFused512, GdnMoeLayer, GdnMoeLayer512, LayerRowAxis,
    LayerRowAxis512, LocalKvHeads, LocalKvWidth, LocalQkvzWidth, LocalQueries, LocalValWidth,
    MlpPrep, Q36LogitRouter, Q36Routed512, SelectedOffsets, SelectedRows, ShardLayerRows512,
    ShardRows512, Step40L, Step40L512, q36_attn_moe_layer, q36_attn_moe_layer_r512,
    q36_full_step_40l, q36_full_step_40l_r512, q36_gdn_moe_layer, q36_gdn_moe_layer_r512,
    q36_step_40l, q36_step_40l_r512,
};
use furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::{
    Chips, Experts, Fp8Linear, Head, Hidden, LocalIntermediate, LocalKeyHeads, NpuLayer,
    NpuMoeLayer, Q36Routed, Q36Router, Reduce, RoutedExperts, Scatter, ShardLayerRows, ShardRows,
    Vocabulary, q36_layer, q36_moe_layer,
};
use furiosa_opt_models::ops::attention::geometry::{QueryGroups, QueryWidth};
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::collective::{
    GatherLinear, LinearScatter, LinearScatterNorm, LinearScatterRms, Pieces,
};
use furiosa_opt_models::ops::convolution::causal::CausalConv1d;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::grouped_moe::{
    StackedFp8, WithResidual, pack_down_fp8, pack_down_scales, pack_gate_up_fp8,
    pack_gate_up_scales,
};
use furiosa_opt_models::ops::linear::{
    ColumnSlice, DequantizeRows, Linear, Quantized, RowSelectedLmHead,
};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::SwiGlu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::ops::pointwise::gated::SigmoidMul;
use furiosa_opt_models::ops::recurrent::gated_delta::{ChunkWy, GdnGates};
use furiosa_opt_models::ops::reduction::ArgmaxSampler;
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

axes![CacheBlocks = 512];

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
    println!("WROTE_TRACE path={path} spans={}", spans.len());
}

fn report_summary(tag: &str, host_out: &[bf16], mut host_us: Vec<f64>, mut task_us: Vec<f64>) {
    let (mut nan_count, mut inf_count) = (0usize, 0usize);
    let (mut min_v, mut max_v, mut sum_v) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
    for &b in host_out {
        let v = b.to_f32();
        if v.is_nan() {
            nan_count += 1;
        } else if v.is_infinite() {
            inf_count += 1;
        } else {
            min_v = min_v.min(v);
            max_v = max_v.max(v);
            sum_v += f64::from(v);
        }
    }
    let mean_v = sum_v / (host_out.len().max(1) as f64);
    host_us.sort_by(|a, b| a.total_cmp(b));
    task_us.sort_by(|a, b| a.total_cmp(b));
    let task_med = if task_us.is_empty() {
        "none".to_owned()
    } else {
        format!(
            "{:.2} (min={:.2}, max={:.2})",
            task_us[task_us.len() / 2],
            task_us[0],
            task_us[task_us.len() - 1]
        )
    };
    println!(
        "SILICON_SUMMARY tag={tag} elems={} nan={} inf={} min={:.6} max={:.6} mean={:.6} task_2ghz_median_us={} host_median_us={:.2}",
        host_out.len(),
        nan_count,
        inf_count,
        min_v,
        max_v,
        mean_v,
        task_med,
        host_us[host_us.len() / 2],
    );
    assert_eq!(nan_count, 0, "NaN in silicon output ({tag})");
    assert_eq!(inf_count, 0, "Inf in silicon output ({tag})");
    assert!(max_v > 0.0, "expected non-zero finite output ({tag})");
}

async fn upload_fp8<In: AxisName, Out: AxisName>(
    device: &mut Device,
    code: f32,
    scale: f32,
) -> Fp8Linear<In, Out> {
    let n = <m![{ Chips }, Out, In] as M>::SIZE;
    let raw =
        HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(vec![f8e4m3::from_f32(code); n]);
    let codes = grouped::pack_packets::<In, Out, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let sn = <m![{ Chips }, Out] as M>::SIZE;
    let scales = HostTensor::<f32, m![{ Chips }, Out]>::from_vec(vec![scale; sn])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_fp8_vec<In: AxisName, Out: AxisName>(
    device: &mut Device,
    per_chip_codes: Vec<f8e4m3>,
    scale: f32,
) -> Fp8Linear<In, Out> {
    let mut full = Vec::with_capacity(per_chip_codes.len() * 2);
    full.extend_from_slice(&per_chip_codes);
    full.extend_from_slice(&per_chip_codes);
    let raw = HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(full);
    let codes = grouped::pack_packets::<In, Out, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let sn = <m![{ Chips }, Out] as M>::SIZE;
    let scales = HostTensor::<f32, m![{ Chips }, Out]>::from_vec(vec![scale; sn])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn run_skeleton(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    type LocalQuery = QueryWidth<2048>;
    let norm1_w = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let q_proj = upload_fp8::<Hidden, LocalQuery>(device, 1.0, 1.0 / 2048.0).await;
    let o_proj = upload_fp8::<LocalQuery, Hidden>(device, 1.0, 1.0 / 2048.0).await;
    let norm2_w = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let gu_w =
        upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
            .await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await;

    let layer = NpuLayer {
        norm1: RmsNorm::new(Weight::new(norm1_w)),
        q_proj,
        o_proj,
        reduce: Reduce::default(),
        norm2: RmsNorm::new(Weight::new(norm2_w)),
        gate_up: Linear::new(Weight::new(gu_w)),
        swiglu: Quantized(SwiGlu),
        down,
        scatter: Scatter::default(),
    };

    let in_elems = <m![{ Chips }, { Symbol<Pieces<ShardRows, 2>> }, Hidden] as M>::SIZE;
    let per_chip = in_elems / 2;
    let mut in_vec = Vec::with_capacity(in_elems);
    for chip in 0..2 {
        let scale = 1.0 + 0.25 * (chip as f32);
        for idx in 0..per_chip {
            let row = idx / Hidden::SIZE;
            in_vec.push(bf16::from_f32(scale * (0.25 + 0.0625 * ((row % 8) as f32))));
        }
    }
    let input =
        HostTensor::<bf16, m![{ Chips }, { Symbol<Pieces<ShardRows, 2>> }, Hidden]>::from_vec(
            in_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(q36_layer, (&mut *device, &layer, &input))
                .await
                .unwrap(),
        );
    }
    let mut host_us = Vec::with_capacity(iters);
    let mut task_us = Vec::with_capacity(iters);
    let mut last_spans = Vec::new();
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(q36_layer, (&mut *device, &layer, &input))
            .await
            .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag=skeleton idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary("skeleton", &host_out, host_us, task_us);
}

async fn run_moe(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    type LocalQuery = QueryWidth<2048>;
    let balanced = pattern == "balanced";
    let norm1_w = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let (q_proj, o_proj, router_w) = if balanced {
        let mut eye = vec![f8e4m3::from_f32(0.0); Hidden::SIZE * Hidden::SIZE];
        for i in 0..Hidden::SIZE {
            eye[i * Hidden::SIZE + i] = f8e4m3::from_f32(1.0);
        }
        let q_proj = upload_fp8_vec::<Hidden, LocalQuery>(device, eye.clone(), 1.0).await;
        let o_proj = upload_fp8_vec::<LocalQuery, Hidden>(device, eye, 1.0).await;
        let mut rw = vec![bf16::from_f32(0.0); Experts::SIZE * Hidden::SIZE];
        for e in 0..Experts::SIZE {
            for k in 0..8 {
                let block = (e + Experts::SIZE - k) % Experts::SIZE;
                for f in 0..8 {
                    rw[e * Hidden::SIZE + block * 8 + f] = bf16::from_f32(1.0);
                }
            }
        }
        let router_w = upload_bf16_vec::<m![Experts, Hidden]>(device, rw).await;
        (q_proj, o_proj, router_w)
    } else {
        let q_proj = upload_fp8::<Hidden, LocalQuery>(device, 1.0, 1.0 / 2048.0).await;
        let o_proj = upload_fp8::<LocalQuery, Hidden>(device, 1.0, 1.0 / 2048.0).await;
        let router_w = upload_bf16::<m![Experts, Hidden]>(device, 1.0 / 2048.0).await;
        (q_proj, o_proj, router_w)
    };
    let norm2_w = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let gu_w =
        upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(device, 1.0 / 2048.0)
            .await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await;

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
    let rows = <Pieces<ShardRows, 2> as AxisName>::SIZE;
    let mut row_ranks_vec = vec![0i32; rows * 2];
    for r in 0..rows {
        row_ranks_vec[r * 2] = ((rows - 1 - r) as i32) << 8;
    }
    let row_ranks =
        upload_i32_vec::<m![{ Symbol<Pieces<ShardRows, 2>> }, 1 # 2]>(device, row_ranks_vec).await;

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
        1.0 / 256.0;
        down_scale_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let moe_weights = StackedFp8::new(moe_gu_codes, moe_gu_scales, moe_down_codes, moe_down_scales);

    let layer = NpuMoeLayer {
        norm1: RmsNorm::new(Weight::new(norm1_w)),
        q_proj,
        o_proj,
        reduce: Reduce::default(),
        norm2: RmsNorm::new(Weight::new(norm2_w)),
        gate_up: Linear::new(Weight::new(gu_w)),
        swiglu: Quantized(SwiGlu),
        down,
        moe: RoutedExperts::new(
            Q36Router::new(Linear::new(Weight::new(router_w)), router_ranks),
            Q36Routed::new(moe_weights, local_ids, row_ranks),
            (),
        ),
        add: Add,
        scatter: Scatter::default(),
    };

    let per_chip = rows * Hidden::SIZE;
    let mut in_per_chip = vec![bf16::from_f32(if balanced { 0.125 } else { 0.5 }); per_chip];
    if balanced {
        for r in 0..rows {
            for f in 0..8 {
                in_per_chip[r * Hidden::SIZE + r * 8 + f] = bf16::from_f32(4.0);
            }
        }
    }
    let input =
        upload_bf16_vec::<m![{ Symbol<Pieces<ShardRows, 2>> }, Hidden]>(device, in_per_chip).await;

    let tag = format!("moe_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(q36_moe_layer, (&mut *device, &layer, &input))
                .await
                .unwrap(),
        );
    }
    let mut host_us = Vec::with_capacity(iters);
    let mut task_us = Vec::with_capacity(iters);
    let mut last_spans = Vec::new();
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(q36_moe_layer, (&mut *device, &layer, &input))
            .await
            .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

fn balanced_route_table() -> [[usize; 8]; 256] {
    // 8-regular map: k=0 identity preserves 40L routing; k=1..7 random bijections match E[active(B)].
    let mut table = [[0usize; 8]; 256];
    for r in 0..256 {
        table[r][0] = r;
    }
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next_u64 = || -> u64 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    for k in 1..8 {
        let mut perm: Vec<usize> = (0..256).collect();
        for i in (1..256).rev() {
            let j = (next_u64() as usize) % (i + 1);
            perm.swap(i, j);
        }
        for r in 0..256 {
            let collides = |row: usize, cand: usize, t: &[[usize; 8]; 256]| -> bool {
                (0..k).any(|prev| t[row][prev] == cand)
            };
            if collides(r, perm[r], &table) {
                for j in 0..256 {
                    if j != r && !collides(r, perm[j], &table) && !collides(j, perm[r], &table) {
                        perm.swap(r, j);
                        break;
                    }
                }
            }
        }
        for r in 0..256 {
            table[r][k] = perm[r];
        }
    }
    table
}

fn count_active_experts(live_rows: usize) -> usize {
    let table = balanced_route_table();
    let mut seen = [false; 256];
    for r in 0..live_rows.min(256) {
        for &e in &table[r] {
            seen[e] = true;
        }
    }
    seen.iter().filter(|&&v| v).count()
}

async fn upload_balanced_router_and_moe<R: AxisName, W: AxisName>(
    device: &mut Device,
    balanced: bool,
    preserve_40l: bool,
) -> (
    Q36Router,
    furiosa_opt_models::ops::linear::grouped_moe::StackedSwiGlu<
        R,
        Hidden,
        LocalIntermediate,
        Experts,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::Selected,
        W,
        Chips,
    >,
) {
    let router_w = if balanced {
        let table = balanced_route_table();
        let mut rw = vec![bf16::from_f32(0.0); Experts::SIZE * Hidden::SIZE];
        for (block, experts) in table.iter().enumerate() {
            for (k, &e) in experts.iter().enumerate() {
                let weight = if preserve_40l {
                    if k == 0 { 1.0 } else { 0.25 }
                } else {
                    1.0
                };
                for f in 0..8 {
                    rw[e * Hidden::SIZE + block * 8 + f] = bf16::from_f32(weight);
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
    let gu_scale_val = if balanced && preserve_40l {
        1.0 / 128.0
    } else {
        1.0 / 2048.0
    };
    let moe_gu_scales = pack_gate_up_scales::<Experts, LocalIntermediate, Chips>(&vec![
        gu_scale_val;
        gu_scale_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let raw_down_codes = if balanced && preserve_40l {
        let mut raw = vec![f8e4m3::from_f32(0.0); down_code_elems];
        let exp_elems = Hidden::SIZE * LocalIntermediate::SIZE;
        for chip in 0..<Chips as M>::SIZE {
            for e in 0..Experts::SIZE {
                let exp_base = (chip * Experts::SIZE + e) * exp_elems;
                for f in 0..8 {
                    let h = e * 8 + f;
                    let row_base = exp_base + h * LocalIntermediate::SIZE;
                    raw[row_base..row_base + LocalIntermediate::SIZE].fill(f8e4m3::from_f32(1.0));
                }
            }
        }
        raw
    } else {
        vec![f8e4m3::from_f32(1.0); down_code_elems]
    };
    let moe_down_codes =
        pack_down_fp8::<Experts, Hidden, LocalIntermediate, Chips>(&raw_down_codes)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let moe_down_scales = pack_down_scales::<Experts, Hidden, LocalIntermediate, Chips>(&vec![
        1.0 / 256.0;
        down_scale_elems
    ])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let weights = StackedFp8::new(moe_gu_codes, moe_gu_scales, moe_down_codes, moe_down_scales);
    (
        Q36Router::new(Linear::new(Weight::new(router_w)), router_ranks),
        furiosa_opt_models::ops::linear::grouped_moe::StackedSwiGlu::new(
            weights, local_ids, row_ranks,
        ),
    )
}

async fn upload_shard_input<S: AxisName>(
    device: &mut Device,
    balanced: bool,
) -> HbmTensor<bf16, Chips, m![S, Hidden]> {
    let mut full =
        vec![bf16::from_f32(if balanced { 0.125 } else { 0.5 }); 2 * S::SIZE * Hidden::SIZE];
    if balanced {
        for chip in 0..2 {
            for local_r in 0..S::SIZE {
                let global_r = chip * S::SIZE + local_r;
                let blk = global_r % Experts::SIZE;
                let base = (chip * S::SIZE + local_r) * Hidden::SIZE + blk * 8;
                for f in 0..8 {
                    full[base + f] = bf16::from_f32(4.0);
                }
            }
        }
    }
    HostTensor::<bf16, m![{ Chips }, S, Hidden]>::from_vec(full)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

fn eye_fp8() -> Vec<f8e4m3> {
    let mut eye = vec![f8e4m3::from_f32(0.0); Hidden::SIZE * Hidden::SIZE];
    for i in 0..Hidden::SIZE {
        eye[i * Hidden::SIZE + i] = f8e4m3::from_f32(1.0);
    }
    eye
}

async fn upload_qkvz_proj(
    device: &mut Device,
    balanced: bool,
) -> Fp8Linear<Hidden, LocalQkvzWidth> {
    let n = <m![{ Chips }, LocalQkvzWidth, Hidden] as M>::SIZE;
    let raw =
        if balanced {
            let mut per_chip = vec![f8e4m3::from_f32(0.0); LocalQkvzWidth::SIZE * Hidden::SIZE];
            for r in 0..4096 {
                for c in 0..Hidden::SIZE {
                    per_chip[r * Hidden::SIZE + c] = f8e4m3::from_f32(0.5);
                }
            }
            for i in 0..Hidden::SIZE {
                per_chip[(4096 + i) * Hidden::SIZE + i] = f8e4m3::from_f32(1.0);
            }
            let mut full = Vec::with_capacity(n);
            full.extend_from_slice(&per_chip);
            full.extend_from_slice(&per_chip);
            HostTensor::<f8e4m3, m![{ Chips }, LocalQkvzWidth, Hidden]>::from_vec(full)
        } else {
            HostTensor::<f8e4m3, m![{ Chips }, LocalQkvzWidth, Hidden]>::from_vec(vec![
            f8e4m3::from_f32(0.5);
            n
        ])
        };
    let codes = grouped::pack_packets::<Hidden, LocalQkvzWidth, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let per_chip_scales: Vec<f32> = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else if balanced && col >= 4096 {
                1.0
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

async fn upload_q_gate(
    device: &mut Device,
    balanced: bool,
    preserve_40l: bool,
) -> Fp8Linear<Hidden, AttnQGate> {
    if balanced {
        let mut w = vec![f8e4m3::from_f32(0.0); AttnQGate::SIZE * Hidden::SIZE];
        for r in 0..Hidden::SIZE {
            for c in 0..Hidden::SIZE {
                w[r * Hidden::SIZE + c] = f8e4m3::from_f32(0.25);
            }
        }
        if preserve_40l {
            for r in Hidden::SIZE..AttnQGate::SIZE {
                for c in 0..Hidden::SIZE {
                    w[r * Hidden::SIZE + c] = f8e4m3::from_f32(-0.5);
                }
            }
            for i in 0..Hidden::SIZE {
                w[(Hidden::SIZE + i) * Hidden::SIZE + i] = f8e4m3::from_f32(8.0);
            }
        } else {
            for i in 0..Hidden::SIZE {
                w[(Hidden::SIZE + i) * Hidden::SIZE + i] = f8e4m3::from_f32(1.0);
            }
        }
        upload_fp8_vec::<Hidden, AttnQGate>(device, w, 1.0).await
    } else {
        upload_fp8::<Hidden, AttnQGate>(device, 0.5, 1.0 / 2048.0).await
    }
}

async fn upload_attn_cache(device: &mut Device) -> AttnBlocks {
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    }
}

async fn upload_attn_pages<R: AxisName>(device: &mut Device) -> Pages<R, AttnWindows, Chips> {
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, R, AttnWindows, BlockIndex] as M>::SIZE;
    let table_vec: Vec<i32> = (0..table_elems)
        .map(|idx| ((idx % BlockIndex::SIZE) as i32) * stride)
        .collect();
    let table = HostTensor::<i32, m![{ Chips }, R, AttnWindows, BlockIndex]>::from_vec(table_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows, R] as M>::SIZE;
    let lengths: BlockCounts<R, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, R]>::from_vec(vec![16; len_elems])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let bias_elems = <m![{ Chips }, R, AttnWindows, Cache] as M>::SIZE;
    let bias_vec: Vec<f32> = (0..bias_elems)
        .map(|idx| {
            if idx % Cache::SIZE < 256 {
                0.0
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let bias = HostTensor::<f32, m![{ Chips }, R, AttnWindows, Cache]>::from_vec(bias_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    Pages {
        table,
        lengths,
        bias,
        rest,
    }
}

async fn upload_gdn_state(device: &mut Device) -> GdnLayerState {
    let n = <m![
        { Chips },
        LocalKeyHeads,
        DeltaGroups,
        DeltaValHead / 8,
        DeltaKeyHead,
        DeltaValHead % 8
    ] as M>::SIZE;
    HostTensor::<
        f32,
        m![
            { Chips },
            LocalKeyHeads,
            DeltaGroups,
            DeltaValHead / 8,
            DeltaKeyHead,
            DeltaValHead % 8
        ],
    >::from_vec(vec![0.0; n])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap()
}

async fn upload_gdn_gates<C: AxisName>(
    device: &mut Device,
    decay_val: f32,
    beta_val: f32,
) -> GdnGates<C, LocalKeyHeads, DeltaGroups, Chips> {
    let n = <m![{ Chips }, C, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, C, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![decay_val; n],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, C, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![beta_val; n],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    }
}

async fn run_gdn_moe_r256(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let (router, routed) = upload_balanced_router_and_moe::<
        LayerRowAxis,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::MoeWave,
    >(device, balanced, false)
    .await;
    let out_proj = if balanced {
        upload_fp8_vec::<LocalValWidth, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalValWidth, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let layer = GdnMoeLayer {
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        qkvz_proj: GatherLinear::new(upload_qkvz_proj(device, balanced).await),
        recurrence: ChunkWy::new(),
        out_scatter_norm: LinearScatterRms::new(
            out_proj,
            Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
        ),
        mlp_prep: MlpPrep::new(
            Linear::new(Weight::new(
                upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                    device,
                    1.0 / 2048.0,
                )
                .await,
            )),
            router.gate,
        ),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
        moe_scatter: LinearScatter::new(WithResidual(RoutedExperts::new(
            Q36LogitRouter::new((), router.ranks),
            routed,
            (),
        ))),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device, balanced).await;
    let mut state = upload_gdn_state(device).await;
    let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(device, 0.9, 0.05).await;
    let tag = format!("gdn_moe_r256_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_gdn_moe_layer,
                (&mut *device, &layer, &mut state, &input, &gates),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_gdn_moe_layer,
            (&mut *device, &layer, &mut state, &input, &gates),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn run_attn_moe_r256(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let (router, routed) = upload_balanced_router_and_moe::<
        LayerRowAxis,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::MoeWave,
    >(device, balanced, false)
    .await;
    let o_proj = if balanced {
        upload_fp8_vec::<LocalQueries, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalQueries, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let layer = AttnMoeLayer {
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        attn_gather: Gather::default(),
        q_gate: upload_q_gate(device, balanced, false).await,
        kv_proj: upload_fp8::<Hidden, LocalKvWidth>(device, 0.5, 1.0 / 2048.0).await,
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        out_scatter_norm: LinearScatterRms::new(
            o_proj,
            Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
        ),
        mlp_prep: MlpPrep::new(
            Linear::new(Weight::new(
                upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                    device,
                    1.0 / 2048.0,
                )
                .await,
            )),
            router.gate,
        ),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
        moe_scatter: LinearScatter::new(WithResidual(RoutedExperts::new(
            Q36LogitRouter::new((), router.ranks),
            routed,
            (),
        ))),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device, balanced).await;
    let rotation = AttnRotation {
        low: upload_bf16::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;
    let pages: AttnPages = upload_attn_pages::<LayerRowAxis>(device).await;
    let tag = format!("attn_moe_r256_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_attn_moe_layer,
                (&mut *device, &layer, &input, &rotation, &cache, &pages),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_attn_moe_layer,
            (&mut *device, &layer, &input, &rotation, &cache, &pages),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .0
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn run_gdn_moe_r512(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let (router, routed): (Q36Router, Q36Routed512) = upload_balanced_router_and_moe::<
        LayerRowAxis512,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::layers::MoeWave512,
    >(device, balanced, false)
    .await;
    let out_proj = if balanced {
        upload_fp8_vec::<LocalValWidth, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalValWidth, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let layer = GdnMoeLayer512 {
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        qkvz_proj: GatherLinear::new(upload_qkvz_proj(device, balanced).await),
        recurrence: ChunkWy::new(),
        out_scatter_norm: LinearScatterRms::new(
            out_proj,
            Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
        ),
        mlp_prep: MlpPrep::new(
            Linear::new(Weight::new(
                upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                    device,
                    1.0 / 2048.0,
                )
                .await,
            )),
            router.gate,
        ),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
        moe_scatter: LinearScatter::new(WithResidual(RoutedExperts::new(
            Q36LogitRouter::new((), router.ranks),
            routed,
            (),
        ))),
    };
    let input: ShardLayerRows512 = upload_shard_input::<ShardRows512>(device, balanced).await;
    let mut state = upload_gdn_state(device).await;
    let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(device, 0.9, 0.05).await;
    let tag = format!("gdn_moe_r512_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_gdn_moe_layer_r512,
                (&mut *device, &layer, &mut state, &input, &gates),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_gdn_moe_layer_r512,
            (&mut *device, &layer, &mut state, &input, &gates),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn run_attn_moe_r512(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let (router, routed): (Q36Router, Q36Routed512) = upload_balanced_router_and_moe::<
        LayerRowAxis512,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::layers::MoeWave512,
    >(device, balanced, false)
    .await;
    let o_proj = if balanced {
        upload_fp8_vec::<LocalQueries, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalQueries, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let layer = AttnMoeLayer512 {
        attn_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        attn_gather: Gather::default(),
        q_gate: upload_q_gate(device, balanced, false).await,
        kv_proj: upload_fp8::<Hidden, LocalKvWidth>(device, 0.5, 1.0 / 2048.0).await,
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        out_scatter_norm: LinearScatterRms::new(
            o_proj,
            Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
        ),
        mlp_prep: MlpPrep::new(
            Linear::new(Weight::new(
                upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                    device,
                    1.0 / 2048.0,
                )
                .await,
            )),
            router.gate,
        ),
        swiglu: Quantized(SwiGlu),
        down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
        moe_scatter: LinearScatter::new(WithResidual(RoutedExperts::new(
            Q36LogitRouter::new((), router.ranks),
            routed,
            (),
        ))),
    };
    let input: ShardLayerRows512 = upload_shard_input::<ShardRows512>(device, balanced).await;
    let rotation = AttnRotation512 {
        low: upload_bf16::<m![LayerRowAxis512, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis512, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;
    let pages: AttnPages512 = upload_attn_pages::<LayerRowAxis512>(device).await;
    let tag = format!("attn_moe_r512_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_attn_moe_layer_r512,
                (&mut *device, &layer, &input, &rotation, &cache, &pages),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_attn_moe_layer_r512,
            (&mut *device, &layer, &input, &rotation, &cache, &pages),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .0
        .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn upload_gdn_conv(device: &mut Device) -> GdnConv {
    let taps = [0.05f32, 0.05, 0.10, 0.80];
    let mut per_chip = Vec::with_capacity(ConvTaps::SIZE * LocalQkvzWidth::SIZE);
    for &t in &taps {
        per_chip.extend(std::iter::repeat_n(bf16::from_f32(t), LocalQkvzWidth::SIZE));
    }
    CausalConv1d::new(upload_bf16_vec::<m![ConvTaps, LocalQkvzWidth]>(device, per_chip).await)
}

async fn upload_gdn_full_state(device: &mut Device) -> GdnFullState {
    let ssm = upload_gdn_state(device).await;
    let conv: GdnConvState = upload_bf16::<m![ConvTaps, LocalQkvzWidth]>(device, 0.0).await;
    (ssm, conv)
}

async fn upload_live_rows(device: &mut Device, live: usize) -> Value<Chips> {
    HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![live as i32; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into()
}

async fn build_decode_pages(device: &mut Device, live_rows: usize, ctx_len: usize) -> AttnPages {
    let rows = LayerRowAxis::SIZE;
    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let windows = ctx_len.div_ceil(Cache::SIZE).max(1);
    assert!(windows <= win_n);
    let stride = AttnBlocks::BLOCK_STRIDE;

    let mut table_vec = vec![0i32; 2 * rows * win_n * blk_n];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    let phys = (w * blk_n + blk + (r % 4) * 2) % CacheBlocks::SIZE;
                    table_vec[chip * per_chip_t + (r * win_n + w) * blk_n + blk] =
                        (phys as i32) * stride;
                }
            }
        }
    }
    let table = HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
        table_vec,
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();

    let mut len_vec = vec![0i32; 2 * win_n * rows];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            let win_toks = ctx_len.saturating_sub(w * Cache::SIZE).min(Cache::SIZE);
            let win_blks = win_toks.div_ceil(Block::SIZE) as i32;
            for r in 0..rows {
                len_vec[chip * per_chip_l + w * rows + r] = if r < live_rows {
                    win_blks
                } else if w == 0 {
                    1
                } else {
                    0
                };
            }
        }
    }
    let lengths: BlockCounts<LayerRowAxis, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(len_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    let mut bias_vec = vec![f32::NEG_INFINITY; 2 * rows * win_n * Cache::SIZE];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let valid = if r < live_rows {
                    ctx_len.saturating_sub(w * Cache::SIZE).min(Cache::SIZE)
                } else if w == 0 {
                    1
                } else {
                    0
                };
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                for t in 0..valid {
                    bias_vec[base + t] = 0.0;
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![(windows - 1) as i32; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    Pages {
        table,
        lengths,
        bias,
        rest,
    }
}

async fn build_mixed_pages(
    device: &mut Device,
    decode_rows: usize,
    decode_ctx: usize,
) -> AttnPages {
    let rows = LayerRowAxis::SIZE;
    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let dec_windows = decode_ctx.div_ceil(Cache::SIZE).max(1);
    assert!(dec_windows <= win_n);
    let stride = AttnBlocks::BLOCK_STRIDE;

    let mut table_vec = vec![0i32; 2 * rows * win_n * blk_n];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..dec_windows {
                for blk in 0..blk_n {
                    let phys = (w * blk_n + blk) % CacheBlocks::SIZE;
                    table_vec[chip * per_chip_t + (r * win_n + w) * blk_n + blk] =
                        (phys as i32) * stride;
                }
            }
        }
    }
    let table = HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
        table_vec,
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();

    let mut len_vec = vec![0i32; 2 * win_n * rows];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..dec_windows {
            for r in 0..rows {
                let n_blks = if r < decode_rows {
                    decode_ctx
                        .saturating_sub(w * Cache::SIZE)
                        .min(Cache::SIZE)
                        .div_ceil(Block::SIZE) as i32
                } else if w == 0 {
                    ((r - decode_rows) + 1).div_ceil(Block::SIZE) as i32
                } else {
                    0
                };
                len_vec[chip * per_chip_l + w * rows + r] = n_blks;
            }
        }
    }
    let lengths: BlockCounts<LayerRowAxis, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(len_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    let mut bias_vec = vec![f32::NEG_INFINITY; 2 * rows * win_n * Cache::SIZE];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..dec_windows {
                let valid = if r < decode_rows {
                    decode_ctx.saturating_sub(w * Cache::SIZE).min(Cache::SIZE)
                } else if w == 0 {
                    ((r - decode_rows) + 1).min(Cache::SIZE)
                } else {
                    0
                };
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                for t in 0..valid {
                    bias_vec[base + t] = 0.0;
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![(dec_windows - 1) as i32; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    Pages {
        table,
        lengths,
        bias,
        rest,
    }
}

async fn build_chunked_pages_r512(device: &mut Device, prefix_len: usize) -> AttnPages512 {
    assert!(prefix_len.is_multiple_of(Cache::SIZE));
    let rows = LayerRowAxis512::SIZE;
    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let prefix_windows = prefix_len / Cache::SIZE;
    let windows = prefix_windows + 1;
    assert!(windows <= win_n);
    let stride = AttnBlocks::BLOCK_STRIDE;

    let mut table_vec = vec![0i32; 2 * rows * win_n * blk_n];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    let phys = (w * blk_n + blk) % CacheBlocks::SIZE;
                    table_vec[chip * per_chip_t + (r * win_n + w) * blk_n + blk] =
                        (phys as i32) * stride;
                }
            }
        }
    }
    let table =
        HostTensor::<i32, m![{ Chips }, LayerRowAxis512, AttnWindows, BlockIndex]>::from_vec(
            table_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();

    let mut len_vec = vec![0i32; 2 * win_n * rows];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            for r in 0..rows {
                len_vec[chip * per_chip_l + w * rows + r] = if w < prefix_windows {
                    blk_n as i32
                } else {
                    (r + 1).div_ceil(Block::SIZE) as i32
                };
            }
        }
    }
    let lengths: BlockCounts<LayerRowAxis512, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis512]>::from_vec(len_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    let mut bias_vec = vec![f32::NEG_INFINITY; 2 * rows * win_n * Cache::SIZE];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let valid = if w < prefix_windows {
                    Cache::SIZE
                } else {
                    (r + 1).min(Cache::SIZE)
                };
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                for t in 0..valid {
                    bias_vec[base + t] = 0.0;
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis512, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![(windows - 1) as i32; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    Pages {
        table,
        lengths,
        bias,
        rest,
    }
}

async fn build_step_40l_model(device: &mut Device, balanced: bool) -> Step40L {
    let (gdn_router, gdn_routed) = upload_balanced_router_and_moe::<
        LayerRowAxis,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::MoeWave,
    >(device, balanced, balanced)
    .await;
    let (attn_router, attn_routed) = upload_balanced_router_and_moe::<
        LayerRowAxis,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::MoeWave,
    >(device, balanced, balanced)
    .await;
    let out_proj = if balanced {
        upload_fp8_vec::<LocalValWidth, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalValWidth, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let o_proj = if balanced {
        upload_fp8_vec::<LocalQueries, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalQueries, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let shared_scale = if balanced {
        1.0 / 16384.0
    } else {
        1.0 / 2048.0
    };
    Step40L {
        entry_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        gdn: GdnMoeFused {
            qkvz_proj: GatherLinear::new(upload_qkvz_proj(device, balanced).await),
            conv: upload_gdn_conv(device).await,
            recurrence: ChunkWy::new(),
            out_scatter_norm: LinearScatterRms::new(
                out_proj,
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
            mlp_prep: MlpPrep::new(
                Linear::new(Weight::new(
                    upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                        device,
                        shared_scale,
                    )
                    .await,
                )),
                gdn_router.gate,
            ),
            swiglu: Quantized(SwiGlu),
            down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
            moe_scatter_norm: LinearScatterNorm::new(
                WithResidual(RoutedExperts::new(
                    Q36LogitRouter::new((), gdn_router.ranks),
                    gdn_routed,
                    (),
                )),
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
        },
        attn: AttnMoeFused {
            attn_gather: Gather::default(),
            q_gate: upload_q_gate(device, balanced, true).await,
            kv_proj: upload_fp8::<Hidden, LocalKvWidth>(device, 0.5, 1.0 / 2048.0).await,
            rotary: ColumnSlice::new(Rotary::new()),
            attend: Windowed::<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>::default(),
            gate_mul: ColumnSlice::new(SigmoidMul),
            out_scatter_norm: LinearScatterRms::new(
                o_proj,
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
            mlp_prep: MlpPrep::new(
                Linear::new(Weight::new(
                    upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                        device,
                        shared_scale,
                    )
                    .await,
                )),
                attn_router.gate,
            ),
            swiglu: Quantized(SwiGlu),
            down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
            moe_scatter_norm: LinearScatterNorm::new(
                WithResidual(RoutedExperts::new(
                    Q36LogitRouter::new((), attn_router.ranks),
                    attn_routed,
                    (),
                )),
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
        },
        dequant: DequantizeRows,
    }
}

async fn build_step_40l_r512_model(device: &mut Device, balanced: bool) -> Step40L512 {
    let (gdn_router, gdn_routed) = upload_balanced_router_and_moe::<
        LayerRowAxis512,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::layers::MoeWave512,
    >(device, balanced, balanced)
    .await;
    let (attn_router, attn_routed) = upload_balanced_router_and_moe::<
        LayerRowAxis512,
        furiosa_opt_models::models::decoder::hybrid::qwen3_6_moe::layers::MoeWave512,
    >(device, balanced, balanced)
    .await;
    let out_proj = if balanced {
        upload_fp8_vec::<LocalValWidth, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalValWidth, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let o_proj = if balanced {
        upload_fp8_vec::<LocalQueries, Hidden>(device, eye_fp8(), 1.0).await
    } else {
        upload_fp8::<LocalQueries, Hidden>(device, 1.0, 1.0 / 2048.0).await
    };
    let shared_scale = if balanced {
        1.0 / 16384.0
    } else {
        1.0 / 2048.0
    };
    Step40L512 {
        entry_norm: Quantized(RmsNorm::new(Weight::new(
            upload_bf16::<m![Hidden]>(device, 1.0).await,
        ))),
        gdn: GdnMoeFused512 {
            qkvz_proj: GatherLinear::new(upload_qkvz_proj(device, balanced).await),
            conv: upload_gdn_conv(device).await,
            recurrence: ChunkWy::new(),
            out_scatter_norm: LinearScatterRms::new(
                out_proj,
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
            mlp_prep: MlpPrep::new(
                Linear::new(Weight::new(
                    upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                        device,
                        shared_scale,
                    )
                    .await,
                )),
                gdn_router.gate,
            ),
            swiglu: Quantized(SwiGlu),
            down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
            moe_scatter_norm: LinearScatterNorm::new(
                WithResidual(RoutedExperts::new(
                    Q36LogitRouter::new((), gdn_router.ranks),
                    gdn_routed,
                    (),
                )),
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
        },
        attn: AttnMoeFused512 {
            attn_gather: Gather::default(),
            q_gate: upload_q_gate(device, balanced, true).await,
            kv_proj: upload_fp8::<Hidden, LocalKvWidth>(device, 0.5, 1.0 / 2048.0).await,
            rotary: ColumnSlice::new(Rotary::new()),
            attend: Windowed::<LocalKvHeads, QueryGroups<8>, Head, ATTN_SCALE>::default(),
            gate_mul: ColumnSlice::new(SigmoidMul),
            out_scatter_norm: LinearScatterRms::new(
                o_proj,
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
            mlp_prep: MlpPrep::new(
                Linear::new(Weight::new(
                    upload_bf16::<m![{ Symbol<GateUp<LocalIntermediate>> }, Hidden]>(
                        device,
                        shared_scale,
                    )
                    .await,
                )),
                attn_router.gate,
            ),
            swiglu: Quantized(SwiGlu),
            down: upload_fp8::<LocalIntermediate, Hidden>(device, 1.0, 1.0 / 256.0).await,
            moe_scatter_norm: LinearScatterNorm::new(
                WithResidual(RoutedExperts::new(
                    Q36LogitRouter::new((), attn_router.ranks),
                    attn_routed,
                    (),
                )),
                Weight::new(upload_bf16::<m![Hidden]>(device, 1.0).await),
            ),
        },
        dequant: DequantizeRows,
    }
}

async fn run_step_40l_r256(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let model = build_step_40l_model(device, balanced).await;
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device, balanced).await;
    let mut state = upload_gdn_full_state(device).await;
    let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(
        device,
        if balanced { 0.5 } else { 0.9 },
        if balanced { 0.005 } else { 0.05 },
    )
    .await;
    let rotation = AttnRotation {
        low: upload_bf16::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;
    let pages: AttnPages = upload_attn_pages::<LayerRowAxis>(device).await;
    let live_rows = upload_live_rows(device, LayerRowAxis::SIZE).await;
    let tag = format!("step_40l_r256_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_step_40l,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                    &live_rows,
                ),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_step_40l,
            (
                &mut *device,
                &model,
                &mut state,
                &input,
                &gates,
                &rotation,
                &cache,
                &pages,
                &live_rows,
            ),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn run_step_40l_r512(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    pattern: &str,
    trace_out: Option<&str>,
) {
    let balanced = pattern == "balanced";
    let model = build_step_40l_r512_model(device, balanced).await;
    let input: ShardLayerRows512 = upload_shard_input::<ShardRows512>(device, balanced).await;
    let mut state = upload_gdn_full_state(device).await;
    let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(device, 0.9, 0.05).await;
    let rotation = AttnRotation512 {
        low: upload_bf16::<m![LayerRowAxis512, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis512, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;
    let pages: AttnPages512 = upload_attn_pages::<LayerRowAxis512>(device).await;
    let tag = format!("step_40l_r512_{pattern}");
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_step_40l_r512,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                ),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_step_40l_r512,
            (
                &mut *device,
                &model,
                &mut state,
                &input,
                &gates,
                &rotation,
                &cache,
                &pages,
            ),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={tag} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(path) = trace_out {
        write_trace(path, &last_spans);
    }
    let host_out = last
        .unwrap()
        .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    report_summary(&tag, &host_out, host_us, task_us);
}

async fn run_iter11_curve(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_dir: Option<&str>,
) {
    let model = build_step_40l_model(device, true).await;
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device, true).await;
    let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(device, 0.5, 0.005).await;
    let rotation = AttnRotation {
        low: upload_bf16::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;

    let scenarios: Vec<(&str, usize, AttnPages)> = vec![
        ("B1_1k", 1, build_decode_pages(device, 1, 1024).await),
        ("B8_1k", 8, build_decode_pages(device, 8, 1024).await),
        ("B32_1k", 32, build_decode_pages(device, 32, 1024).await),
        ("B64_1k", 64, build_decode_pages(device, 64, 1024).await),
        ("B128_1k", 128, build_decode_pages(device, 128, 1024).await),
        ("B128_4k", 128, build_decode_pages(device, 128, 4096).await),
        (
            "R256_h0",
            256,
            upload_attn_pages::<LayerRowAxis>(device).await,
        ),
        (
            "Mixed_d32_p224",
            256,
            build_mixed_pages(device, 32, 1024).await,
        ),
    ];

    for (label, live_n, pages) in scenarios {
        let active_e = count_active_experts(live_n);
        println!(
            "SCENARIO label={label} live_rows={live_n} distinct_active_experts={active_e}/256"
        );
        let live_rows = upload_live_rows(device, live_n).await;
        let mut state = upload_gdn_full_state(device).await;
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q36_step_40l,
                    (
                        &mut *device,
                        &model,
                        &mut state,
                        &input,
                        &gates,
                        &rotation,
                        &cache,
                        &pages,
                        &live_rows,
                    ),
                )
                .await
                .unwrap(),
            );
        }
        let (mut host_us, mut task_us, mut last_spans) = (
            Vec::with_capacity(iters),
            Vec::with_capacity(iters),
            Vec::new(),
        );
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q36_step_40l,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                    &live_rows,
                ),
            )
            .await
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
            let t_us = task_us_from_spans(&iter_spans);
            println!(
                "ITER tag={label} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
            last = Some(out);
        }
        if let Some(dir) = trace_dir {
            write_trace(&format!("{dir}/q36_iter11_{label}.tsv"), &last_spans);
        }
        let host_out = last
            .unwrap()
            .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        report_summary(label, &host_out, host_us, task_us);
    }
}

async fn run_iter11_r512(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_dir: Option<&str>,
) {
    let model = build_step_40l_r512_model(device, true).await;
    let input: ShardLayerRows512 = upload_shard_input::<ShardRows512>(device, true).await;
    let gates: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(device, 0.5, 0.005).await;
    let rotation = AttnRotation512 {
        low: upload_bf16::<m![LayerRowAxis512, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis512, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;

    let scenarios: Vec<(&str, AttnPages512)> = vec![
        ("C512_h0", build_chunked_pages_r512(device, 0).await),
        ("C512_h4k", build_chunked_pages_r512(device, 4096).await),
    ];

    for (label, pages) in scenarios {
        let mut state = upload_gdn_full_state(device).await;
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q36_step_40l_r512,
                    (
                        &mut *device,
                        &model,
                        &mut state,
                        &input,
                        &gates,
                        &rotation,
                        &cache,
                        &pages,
                    ),
                )
                .await
                .unwrap(),
            );
        }
        let (mut host_us, mut task_us, mut last_spans) = (
            Vec::with_capacity(iters),
            Vec::with_capacity(iters),
            Vec::new(),
        );
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q36_step_40l_r512,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                ),
            )
            .await
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
            let t_us = task_us_from_spans(&iter_spans);
            println!(
                "ITER tag={label} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
            last = Some(out);
        }
        if let Some(dir) = trace_dir {
            write_trace(&format!("{dir}/q36_iter11_{label}.tsv"), &last_spans);
        }
        let host_out = last
            .unwrap()
            .to_host::<m![{ Chips }, ShardRows512, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        report_summary(label, &host_out, host_us, task_us);
    }
}

async fn run_iter11_full_step(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_dir: Option<&str>,
) {
    let base = build_step_40l_model(device, true).await;
    let final_norm_w = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let lm_proj = upload_fp8::<Hidden, Vocabulary>(device, 0.25, 1.0 / 2048.0).await;
    let ranks: Vec<i32> = (0..Vocabulary::SIZE)
        .map(|i| (Vocabulary::SIZE - 1 - i) as i32)
        .collect::<Vec<_>>()
        .repeat(2);
    let indices = HostTensor::<i32, m![{ Chips }, Vocabulary]>::from_vec(ranks.clone())
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let model = FullStep40L {
        entry_norm: base.entry_norm,
        gdn: base.gdn,
        attn: base.attn,
        dequant: base.dequant,
        final_norm: RmsNorm::new(Weight::new(final_norm_w)),
        final_gather: Gather::default(),
        lm_head: RowSelectedLmHead::new(lm_proj),
        sampler: ArgmaxSampler::new(indices),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device, true).await;
    let gates: GdnLayerGates = upload_gdn_gates::<DeltaChunks>(device, 0.5, 0.005).await;
    let rotation = AttnRotation {
        low: upload_bf16::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache = upload_attn_cache(device).await;
    let row_bytes = (Hidden::SIZE * size_of::<bf16>()) as i32;
    let offset_vals: Vec<i32> = (0..SelectedRows::SIZE)
        .map(|r| (r as i32) * row_bytes)
        .collect::<Vec<_>>()
        .repeat(2);
    let select_offsets: SelectedOffsets =
        HostTensor::<i32, m![{ Chips }, SelectedRows]>::from_vec(offset_vals)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    let scenarios: Vec<(&str, usize, AttnPages)> = vec![
        ("FULL_B1_1k", 1, build_decode_pages(device, 1, 1024).await),
        (
            "FULL_B128_1k",
            128,
            build_decode_pages(device, 128, 1024).await,
        ),
        (
            "FULL_Mixed_d32_p224",
            256,
            build_mixed_pages(device, 32, 1024).await,
        ),
    ];

    for (label, live_n, pages) in scenarios {
        let live_rows = upload_live_rows(device, live_n).await;
        let mut state = upload_gdn_full_state(device).await;
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q36_full_step_40l,
                    (
                        &mut *device,
                        &model,
                        &mut state,
                        &input,
                        &gates,
                        &rotation,
                        &cache,
                        &pages,
                        &live_rows,
                        &select_offsets,
                    ),
                )
                .await
                .unwrap(),
            );
        }
        let (mut host_us, mut task_us, mut last_spans) = (
            Vec::with_capacity(iters),
            Vec::with_capacity(iters),
            Vec::new(),
        );
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q36_full_step_40l,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                    &live_rows,
                    &select_offsets,
                ),
            )
            .await
            .unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
            let t_us = task_us_from_spans(&iter_spans);
            println!(
                "ITER tag={label} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
            last = Some(out);
        }
        if let Some(dir) = trace_dir {
            write_trace(&format!("{dir}/q36_iter11_{label}.tsv"), &last_spans);
        }
        let tokens = last
            .unwrap()
            .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let sample: Vec<i32> = (0..SelectedRows::SIZE).map(|r| tokens[r * 4]).collect();
        for &tok in &sample {
            assert!(
                tok >= 0 && (tok as usize) < Vocabulary::SIZE,
                "invalid token {tok} ({label})"
            );
        }
        host_us.sort_by(|a, b| a.total_cmp(b));
        task_us.sort_by(|a, b| a.total_cmp(b));
        let task_med = task_us[task_us.len() / 2];
        println!(
            "SILICON_SUMMARY tag={label} tokens={} first4={:?} task_2ghz_median_us={:.2} (min={:.2}, max={:.2}) host_median_us={:.2}",
            sample.len(),
            &sample[..4],
            task_med,
            task_us[0],
            task_us[task_us.len() - 1],
            host_us[host_us.len() / 2]
        );
    }

    drop(model);
    let base512 = build_step_40l_r512_model(device, true).await;
    let final_norm_w512 = upload_bf16::<m![Hidden]>(device, 1.0).await;
    let lm_proj512 = upload_fp8::<Hidden, Vocabulary>(device, 0.25, 1.0 / 2048.0).await;
    let indices512 = HostTensor::<i32, m![{ Chips }, Vocabulary]>::from_vec(ranks)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let model512 = FullStep40L512 {
        entry_norm: base512.entry_norm,
        gdn: base512.gdn,
        attn: base512.attn,
        dequant: base512.dequant,
        final_norm: RmsNorm::new(Weight::new(final_norm_w512)),
        final_gather: Gather::default(),
        lm_head: RowSelectedLmHead::new(lm_proj512),
        sampler: ArgmaxSampler::new(indices512),
    };
    let input512: ShardLayerRows512 = upload_shard_input::<ShardRows512>(device, true).await;
    let gates512: GdnLayerGates512 = upload_gdn_gates::<DeltaChunks512>(device, 0.5, 0.005).await;
    let rotation512 = AttnRotation512 {
        low: upload_bf16::<m![LayerRowAxis512, Head]>(device, 1.0).await,
        high: upload_bf16::<m![LayerRowAxis512, Head]>(device, 0.0).await,
    };
    let pages512 = build_chunked_pages_r512(device, 0).await;
    let mut state512 = upload_gdn_full_state(device).await;
    let label = "FULL_C512_h0";
    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q36_full_step_40l_r512,
                (
                    &mut *device,
                    &model512,
                    &mut state512,
                    &input512,
                    &gates512,
                    &rotation512,
                    &cache,
                    &pages512,
                    &select_offsets,
                ),
            )
            .await
            .unwrap(),
        );
    }
    let (mut host_us, mut task_us, mut last_spans) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
    );
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q36_full_step_40l_r512,
            (
                &mut *device,
                &model512,
                &mut state512,
                &input512,
                &gates512,
                &rotation512,
                &cache,
                &pages512,
                &select_offsets,
            ),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ITER tag={label} idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        last = Some(out);
    }
    if let Some(dir) = trace_dir {
        write_trace(&format!("{dir}/q36_iter11_{label}.tsv"), &last_spans);
    }
    let tokens = last
        .unwrap()
        .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let sample: Vec<i32> = (0..SelectedRows::SIZE).map(|r| tokens[r * 4]).collect();
    for &tok in &sample {
        assert!(
            tok >= 0 && (tok as usize) < Vocabulary::SIZE,
            "invalid token {tok} ({label})"
        );
    }
    host_us.sort_by(|a, b| a.total_cmp(b));
    task_us.sort_by(|a, b| a.total_cmp(b));
    let task_med = task_us[task_us.len() / 2];
    println!(
        "SILICON_SUMMARY tag={label} tokens={} first4={:?} task_2ghz_median_us={:.2} (min={:.2}, max={:.2}) host_median_us={:.2}",
        sample.len(),
        &sample[..4],
        task_med,
        task_us[0],
        task_us[task_us.len() - 1],
        host_us[host_us.len() / 2]
    );
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _ = tracing::subscriber::set_global_default(NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    });

    let mode = std::env::var("MODE").unwrap_or_else(|_| "both".to_owned());
    let pattern = std::env::var("ROUTE_PATTERN").unwrap_or_else(|_| "balanced".to_owned());
    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let trace_skeleton = std::env::var("TRACE_SKELETON").ok();
    let trace_moe = std::env::var("TRACE_MOE").ok();
    let trace_gdn = std::env::var("TRACE_GDN").ok();
    let trace_attn = std::env::var("TRACE_ATTN").ok();
    let trace_gdn512 = std::env::var("TRACE_GDN512").ok();
    let trace_attn512 = std::env::var("TRACE_ATTN512").ok();
    let trace_step40l = std::env::var("TRACE_STEP40L").ok();
    let trace_step40l512 = std::env::var("TRACE_STEP40L512").ok();
    let trace_dir = std::env::var("TRACE_DIR").ok();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let mut device = Device::new(q36_layer.topology()).unwrap();
        if mode == "skeleton" || mode == "both" || mode == "all" {
            run_skeleton(
                &mut device,
                &spans,
                warmup,
                iters,
                trace_skeleton.as_deref(),
            )
            .await;
        }
        if mode == "moe" || mode == "both" || mode == "all" {
            run_moe(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_moe.as_deref(),
            )
            .await;
        }
        if mode == "gdn" || mode == "hybrid" || mode == "all" {
            run_gdn_moe_r256(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_gdn.as_deref(),
            )
            .await;
        }
        if mode == "attn" || mode == "hybrid" || mode == "all" {
            run_attn_moe_r256(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_attn.as_deref(),
            )
            .await;
        }
        if mode == "gdn512" || mode == "r512" || mode == "all" {
            run_gdn_moe_r512(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_gdn512.as_deref(),
            )
            .await;
        }
        if mode == "attn512" || mode == "r512" || mode == "all" {
            run_attn_moe_r512(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_attn512.as_deref(),
            )
            .await;
        }
        if mode == "step40l" || mode == "steps" || mode == "all" {
            run_step_40l_r256(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_step40l.as_deref(),
            )
            .await;
        }
        if mode == "step40l512" || mode == "steps" || mode == "all" {
            run_step_40l_r512(
                &mut device,
                &spans,
                warmup,
                iters,
                &pattern,
                trace_step40l512.as_deref(),
            )
            .await;
        }
        if mode == "iter11_curve" || mode == "iter11_all" {
            run_iter11_curve(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
        }
        if mode == "iter11_r512" || mode == "iter11_all" {
            run_iter11_r512(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
        }
        if mode == "iter11_full" || mode == "iter11_all" {
            run_iter11_full_step(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
        }
    });
}
