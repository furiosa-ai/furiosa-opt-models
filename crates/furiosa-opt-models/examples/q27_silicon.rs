//! Runs the scheduler-emitted 2-chip Dense 27B block (`qwen3_5::q27_layer`) on real silicon,
//! reporting `2 GHz Task` spans, host timing, and analytical numerical parity.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen3_5::layers::{
    ATTN_SCALE, AttnBlocks, AttnFusedLayer, AttnFusedLayer1k, AttnLayer, AttnLayer1k, AttnPages,
    AttnPages1k, AttnQkvGate, AttnRotation, AttnRotation1k, AttnTailLayer, AttnTailLayer1k,
    AttnWindows, AttnWindows1k, ConvTaps, DeltaChunks, DeltaChunks1k, DeltaGroups, DeltaKeyHead,
    DeltaValHead, GdnConv, GdnConvState, GdnFullState, GdnFusedLayer, GdnFusedLayer1k, GdnLayer,
    GdnLayer1k, GdnLayerGates, GdnLayerGates1k, GdnLayerState, LayerRowAxis, LayerRowAxis1k,
    LocalKvHeads, LocalKvWidth, LocalQkvzWidth, LocalQueries, LocalValWidth, ShardLayerRows1k,
    ShardRows1k, SmallRows, Step64L, Step64L1k, q27_attn_layer, q27_attn_layer_r1024,
    q27_conv1d_r256, q27_conv1d_r1024, q27_conv1d_small, q27_gdn_layer, q27_gdn_layer_r1024,
    q27_step_64l, q27_step_64l_r1024,
};
use furiosa_opt_models::models::decoder::hybrid::qwen3_5::{
    Chips, Fp8Linear, Gather, Head, Hidden, LocalIntermediate, LocalKeyHeads, NpuLayer, Reduce,
    Scatter, ShardLayerRows, ShardRows, q27_layer,
};
use furiosa_opt_models::ops::attention::geometry::QueryGroups;
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::collective::{GatherLinear, LinearScatter, LinearScatterNorm, Pieces};
use furiosa_opt_models::ops::convolution::causal::CausalConv1d;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::{
    ColumnSlice, DequantizeRows, ExtractUnits, Linear, QuantizeRows, Quantized,
};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{SwiGlu, gated::SigmoidMul};
use furiosa_opt_models::ops::recurrent::gated_delta::{ChunkWy, GdnGates};
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory::{self, Dm};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

axes![CacheBlocks = 32, DecodeCacheBlocks = 1024];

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

async fn upload<S: M + 'static>(device: &mut Device, value: f32) -> HbmTensor<bf16, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    let host = HostTensor::<bf16, m![{ Chips }, { S }]>::from_vec(vec![bf16::from_f32(value); n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_gdn_conv(device: &mut Device) -> GdnConv {
    CausalConv1d::new(upload::<m![ConvTaps, LocalQkvzWidth]>(device, 0.25).await)
}

async fn upload_gdn_full_state(device: &mut Device) -> GdnFullState {
    let state_elems = <m![
        { Chips },
        LocalKeyHeads,
        DeltaGroups,
        DeltaValHead / 8,
        DeltaKeyHead,
        DeltaValHead % 8
    ] as M>::SIZE;
    let gdn_state: GdnLayerState = HostTensor::<
        f32,
        m![
            { Chips },
            LocalKeyHeads,
            DeltaGroups,
            DeltaValHead / 8,
            DeltaKeyHead,
            DeltaValHead % 8
        ],
    >::from_vec(vec![0.0; state_elems])
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let conv_state: GdnConvState = upload::<m![ConvTaps, LocalQkvzWidth]>(device, 0.0).await;
    (gdn_state, conv_state)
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

fn summarize_bf16(label: &str, host_out: &[bf16], host_us: &mut [f64], task_us: &mut [f64]) {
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
        "{label}_SUMMARY elems={} nan={} inf={} min={:.6} max={:.6} mean={:.6} task_2ghz_median_us={} host_median_us={:.2}",
        host_out.len(),
        nan_count,
        inf_count,
        min_v,
        max_v,
        mean_v,
        task_med,
        host_us[host_us.len() / 2],
    );
    assert_eq!(nan_count, 0, "{label}: NaN in silicon output");
    assert_eq!(inf_count, 0, "{label}: Inf in silicon output");
}

async fn upload_shard_input<S: AxisName>(
    device: &mut Device,
) -> HbmTensor<bf16, Chips, m![S, Hidden]> {
    let in_elems = <m![{ Chips }, S, Hidden] as M>::SIZE;
    let per_chip = in_elems / 2;
    let mut in_vec = Vec::with_capacity(in_elems);
    for chip in 0..2 {
        let scale = 1.0 + 0.25 * (chip as f32);
        for idx in 0..per_chip {
            let row = idx / Hidden::SIZE;
            in_vec.push(bf16::from_f32(scale * (0.5 + 0.0625 * ((row % 8) as f32))));
        }
    }
    HostTensor::<bf16, m![{ Chips }, S, Hidden]>::from_vec(in_vec)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_fp8_scales<In: AxisName, Out: AxisName>(
    device: &mut Device,
    code: f32,
    scales_per_chip: Vec<f32>,
) -> Fp8Linear<In, Out> {
    let n = <m![{ Chips }, Out, In] as M>::SIZE;
    let raw =
        HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(vec![f8e4m3::from_f32(code); n]);
    let codes = grouped::pack_packets::<In, Out, Chips, grouped::DefaultTile>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let mut scales = Vec::with_capacity(scales_per_chip.len() * 2);
    scales.extend_from_slice(&scales_per_chip);
    scales.extend_from_slice(&scales_per_chip);
    let scales = HostTensor::<f32, m![{ Chips }, Out]>::from_vec(scales)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn run_attn(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let attn_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 3072.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gate_up = upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;

    let layer = AttnLayer {
        attn_norm: Quantized(RmsNorm::new(Weight::new(attn_norm_w))),
        attn_gather: Gather::default(),
        q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(down),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let rotation = AttnRotation {
        low: upload::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut table_vec = Vec::with_capacity(table_elems);
    for idx in 0..table_elems {
        let blk = idx % BlockIndex::SIZE;
        table_vec.push((blk as i32) * stride);
    }
    let table = HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
        table_vec,
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let lengths: BlockCounts<LayerRowAxis, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(vec![16; len_elems])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = Vec::with_capacity(bias_elems);
    for idx in 0..bias_elems {
        let tok = idx % Cache::SIZE;
        bias_vec.push(if tok < 256 { 0.0 } else { f32::NEG_INFINITY });
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    let pages: AttnPages = Pages {
        table,
        lengths,
        bias,
        rest,
    };

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_attn_layer,
                (&mut *device, &layer, &input, &rotation, &cache, &pages),
            )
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
        let out = launch(
            q27_attn_layer,
            (&mut *device, &layer, &input, &rotation, &cache, &pages),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ATTN_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
    let (hidden_out, kv_out) = last.unwrap();
    let host_hidden = hidden_out
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let host_kv = kv_out
        .to_host::<m![{ Chips }, LayerRowAxis, LocalKvWidth]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    summarize_bf16("ATTN", &host_hidden, &mut host_us, &mut task_us);
    let kv_nan = host_kv.iter().filter(|b| b.to_f32().is_nan()).count();
    assert_eq!(kv_nan, 0, "ATTN_KV: NaN in kv output");
}

async fn run_gdn(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let attn_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gate_up = upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;

    let conv = upload_gdn_conv(device).await;
    let layer = GdnLayer {
        attn_norm: Quantized(RmsNorm::new(Weight::new(attn_norm_w))),
        attn_gather: Gather::default(),
        qkvz_proj,
        conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(down),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_gdn_layer,
                (&mut *device, &layer, &mut state, &input, &gates),
            )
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
        let out = launch(
            q27_gdn_layer,
            (&mut *device, &layer, &mut state, &input, &gates),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "GDN_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
    summarize_bf16("GDN", &host_out, &mut host_us, &mut task_us);
}

async fn run_attn_r1024(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let attn_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 3072.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gate_up = upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;

    let layer = AttnLayer1k {
        attn_norm: Quantized(RmsNorm::new(Weight::new(attn_norm_w))),
        q_gate_kv: GatherLinear::new(q_gate_kv),
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(down),
    };
    let input: ShardLayerRows1k = upload_shard_input::<ShardRows1k>(device).await;
    let rotation = AttnRotation1k {
        low: upload::<m![LayerRowAxis1k, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis1k, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex] as M>::SIZE;
    let mut table_vec = Vec::with_capacity(table_elems);
    for idx in 0..table_elems {
        let blk = idx % BlockIndex::SIZE;
        table_vec.push((blk as i32) * stride);
    }
    let table =
        HostTensor::<i32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex]>::from_vec(
            table_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows1k, LayerRowAxis1k] as M>::SIZE;
    let lengths: BlockCounts<LayerRowAxis1k, AttnWindows1k, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows1k, LayerRowAxis1k]>::from_vec(vec![
            16;
            len_elems
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let bias_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache] as M>::SIZE;
    let mut bias_vec = Vec::with_capacity(bias_elems);
    for idx in 0..bias_elems {
        let tok = idx % Cache::SIZE;
        bias_vec.push(if tok < 256 { 0.0 } else { f32::NEG_INFINITY });
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    let pages: AttnPages1k = Pages {
        table,
        lengths,
        bias,
        rest,
    };

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_attn_layer_r1024,
                (&mut *device, &layer, &input, &rotation, &cache, &pages),
            )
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
        let out = launch(
            q27_attn_layer_r1024,
            (&mut *device, &layer, &input, &rotation, &cache, &pages),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "ATTN_R1024_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
    let (hidden_out, kv_out) = last.unwrap();
    let host_hidden = hidden_out
        .to_host::<m![{ Chips }, ShardRows1k, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let host_kv = kv_out
        .to_host::<m![{ Chips }, LayerRowAxis1k, LocalKvWidth]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    summarize_bf16("ATTN_R1024", &host_hidden, &mut host_us, &mut task_us);
    let kv_nan = host_kv.iter().filter(|b| b.to_f32().is_nan()).count();
    assert_eq!(kv_nan, 0, "ATTN_R1024_KV: NaN in kv output");
}

async fn run_gdn_r1024(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let attn_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gate_up = upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;

    let conv = upload_gdn_conv(device).await;
    let layer = GdnLayer1k {
        attn_norm: Quantized(RmsNorm::new(Weight::new(attn_norm_w))),
        qkvz_proj: GatherLinear::new(qkvz_proj),
        conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(down),
    };
    let input: ShardLayerRows1k = upload_shard_input::<ShardRows1k>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates1k = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_gdn_layer_r1024,
                (&mut *device, &layer, &mut state, &input, &gates),
            )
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
        let out = launch(
            q27_gdn_layer_r1024,
            (&mut *device, &layer, &mut state, &input, &gates),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "GDN_R1024_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        .to_host::<m![{ Chips }, ShardRows1k, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    summarize_bf16("GDN_R1024", &host_out, &mut host_us, &mut task_us);
}

async fn run_step_64l(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let entry_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let gdn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_conv = upload_gdn_conv(device).await;
    let gdn = GdnFusedLayer {
        attn_gather: Gather::default(),
        qkvz_proj,
        conv: gdn_conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(gdn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gdn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(gdn_down, Weight::new(gdn_next_norm_w)),
    };

    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let attn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let attn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn = AttnFusedLayer {
        attn_gather: Gather::default(),
        q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(attn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(attn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(attn_down, Weight::new(attn_next_norm_w)),
    };

    let tail_q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let tail_o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let tail_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let tail_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let tail_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_tail = AttnTailLayer {
        attn_gather: Gather::default(),
        q_gate_kv: tail_q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(tail_o_proj, Weight::new(tail_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(tail_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(tail_down),
    };

    let _ = attn_tail;
    let model = Step64L {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        dequant: DequantizeRows,
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };
    let rotation = AttnRotation {
        low: upload::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut table_vec = Vec::with_capacity(table_elems);
    for idx in 0..table_elems {
        let blk = idx % BlockIndex::SIZE;
        table_vec.push((blk as i32) * stride);
    }
    let table = HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
        table_vec,
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let lengths: BlockCounts<LayerRowAxis, AttnWindows, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(vec![16; len_elems])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = Vec::with_capacity(bias_elems);
    for idx in 0..bias_elems {
        let tok = idx % Cache::SIZE;
        bias_vec.push(if tok < 256 { 0.0 } else { f32::NEG_INFINITY });
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    let pages: AttnPages = Pages {
        table,
        lengths,
        bias,
        rest,
    };
    let live_rows =
        HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![LayerRowAxis::SIZE as i32; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_step_64l,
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
    let mut host_us = Vec::with_capacity(iters);
    let mut task_us = Vec::with_capacity(iters);
    let mut last_spans = Vec::new();
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q27_step_64l,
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
            "STEP64L_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
    summarize_bf16("STEP64L", &host_out, &mut host_us, &mut task_us);
}

async fn run_step_64l_r1024(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_out: Option<&str>,
) {
    let entry_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let gdn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_conv = upload_gdn_conv(device).await;
    let gdn = GdnFusedLayer1k {
        qkvz_proj: GatherLinear::new(qkvz_proj),
        conv: gdn_conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(gdn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gdn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(gdn_down, Weight::new(gdn_next_norm_w)),
    };

    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let attn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let attn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn = AttnFusedLayer1k {
        q_gate_kv: GatherLinear::new(q_gate_kv),
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(attn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(attn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(attn_down, Weight::new(attn_next_norm_w)),
    };

    let tail_q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let tail_o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let tail_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let tail_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let tail_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_tail = AttnTailLayer1k {
        q_gate_kv: GatherLinear::new(tail_q_gate_kv),
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(tail_o_proj, Weight::new(tail_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(tail_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(tail_down),
    };

    let _ = attn_tail;
    let model = Step64L1k {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        dequant: DequantizeRows,
    };
    let input: ShardLayerRows1k = upload_shard_input::<ShardRows1k>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates1k = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks1k, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };
    let rotation = AttnRotation1k {
        low: upload::<m![LayerRowAxis1k, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis1k, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex] as M>::SIZE;
    let mut table_vec = Vec::with_capacity(table_elems);
    for idx in 0..table_elems {
        let blk = idx % BlockIndex::SIZE;
        table_vec.push((blk as i32) * stride);
    }
    let table =
        HostTensor::<i32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex]>::from_vec(
            table_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows1k, LayerRowAxis1k] as M>::SIZE;
    let lengths: BlockCounts<LayerRowAxis1k, AttnWindows1k, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows1k, LayerRowAxis1k]>::from_vec(vec![
            16;
            len_elems
        ])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let bias_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache] as M>::SIZE;
    let mut bias_vec = Vec::with_capacity(bias_elems);
    for idx in 0..bias_elems {
        let tok = idx % Cache::SIZE;
        bias_vec.push(if tok < 256 { 0.0 } else { f32::NEG_INFINITY });
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();
    let pages: AttnPages1k = Pages {
        table,
        lengths,
        bias,
        rest,
    };

    let mut last = None;
    for _ in 0..warmup {
        spans.lock().unwrap().clear();
        last = Some(
            launch(
                q27_step_64l_r1024,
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
    let mut host_us = Vec::with_capacity(iters);
    let mut task_us = Vec::with_capacity(iters);
    let mut last_spans = Vec::new();
    for iter in 0..iters {
        spans.lock().unwrap().clear();
        let t0 = Instant::now();
        let out = launch(
            q27_step_64l_r1024,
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
            "STEP64L_R1024_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        .to_host::<m![{ Chips }, ShardRows1k, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    summarize_bf16("STEP64L_R1024", &host_out, &mut host_us, &mut task_us);
}

async fn run_conv1d_parity(device: &mut Device) {
    let ch = LocalQkvzWidth::SIZE;
    let w_per_chip: Vec<f32> = (0..ConvTaps::SIZE * ch)
        .map(|i| {
            let tap = i / ch;
            let c = i % ch;
            bf16::from_f32((tap as f32 + 1.0) * 0.25 + (c % 8) as f32 * 0.03125).to_f32()
        })
        .collect();
    let mut w_all = Vec::with_capacity(2 * w_per_chip.len());
    w_all.extend_from_slice(&w_per_chip);
    w_all.extend_from_slice(&w_per_chip);
    let weight = HostTensor::<bf16, m![{ Chips }, ConvTaps, LocalQkvzWidth]>::from_vec(
        w_all.iter().map(|&v| bf16::from_f32(v)),
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let conv: GdnConv = CausalConv1d::new(weight);

    let check_case = |label: &str,
                      rows: usize,
                      step: usize,
                      x_per_chip: &[f32],
                      out: &[bf16],
                      hist: &mut [Vec<f32>]| {
        let mut max_abs = 0.0f32;
        for r in 0..rows {
            let cur = &x_per_chip[r * ch..(r + 1) * ch];
            for c in 0..ch {
                let expected = bf16::from_f32(
                    hist[0][c] * w_per_chip[c]
                        + hist[1][c] * w_per_chip[ch + c]
                        + hist[2][c] * w_per_chip[2 * ch + c]
                        + cur[c] * w_per_chip[3 * ch + c],
                )
                .to_f32();
                let got0 = out[r * ch + c].to_f32();
                let got1 = out[rows * ch + r * ch + c].to_f32();
                max_abs = max_abs
                    .max((got0 - expected).abs())
                    .max((got1 - expected).abs());
            }
            hist[0] = hist[1].clone();
            hist[1] = hist[2].clone();
            hist[2] = cur.to_vec();
        }
        println!("CONV1D_PARITY_{label} step={step} rows={rows} max_abs_diff={max_abs:.6}");
        assert!(
            max_abs <= 1e-2,
            "CONV1D_PARITY_{label} step={step} mismatch: {max_abs}"
        );
    };

    let mut st8: GdnConvState = upload::<m![ConvTaps, LocalQkvzWidth]>(device, 0.0).await;
    let mut h8 = vec![vec![0.0f32; ch]; 3];
    for step in 0..2 {
        let x: Vec<f32> = (0..SmallRows::SIZE * ch)
            .map(|i| {
                let r = i / ch;
                let c = i % ch;
                bf16::from_f32(((step * 8 + r + 1) % 13) as f32 * 0.125 + (c % 7) as f32 * 0.0625)
                    .to_f32()
            })
            .collect();
        let mut x2 = Vec::with_capacity(2 * x.len());
        x2.extend_from_slice(&x);
        x2.extend_from_slice(&x);
        let inp = HostTensor::<bf16, m![{ Chips }, SmallRows, LocalQkvzWidth]>::from_vec(
            x2.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(q27_conv1d_small, (&mut *device, &conv, &mut st8, &inp))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, SmallRows, LocalQkvzWidth]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check_case("SMALL_R8", SmallRows::SIZE, step, &x, &out, &mut h8);
    }

    let mut st256: GdnConvState = upload::<m![ConvTaps, LocalQkvzWidth]>(device, 0.0).await;
    let mut h256 = vec![vec![0.0f32; ch]; 3];
    for step in 0..2 {
        let x: Vec<f32> = (0..LayerRowAxis::SIZE * ch)
            .map(|i| {
                let r = i / ch;
                let c = i % ch;
                bf16::from_f32(
                    ((step * 256 + r + 1) % 19) as f32 * 0.0625 + (c % 7) as f32 * 0.03125,
                )
                .to_f32()
            })
            .collect();
        let mut x2 = Vec::with_capacity(2 * x.len());
        x2.extend_from_slice(&x);
        x2.extend_from_slice(&x);
        let inp = HostTensor::<bf16, m![{ Chips }, LayerRowAxis, LocalQkvzWidth]>::from_vec(
            x2.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(q27_conv1d_r256, (&mut *device, &conv, &mut st256, &inp))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, LayerRowAxis, LocalQkvzWidth]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check_case("FULL_R256", LayerRowAxis::SIZE, step, &x, &out, &mut h256);
    }

    let mut st1024: GdnConvState = upload::<m![ConvTaps, LocalQkvzWidth]>(device, 0.0).await;
    let mut h1024 = vec![vec![0.0f32; ch]; 3];
    for step in 0..2 {
        let x: Vec<f32> = (0..LayerRowAxis1k::SIZE * ch)
            .map(|i| {
                let r = i / ch;
                let c = i % ch;
                bf16::from_f32(
                    ((step * 1024 + r + 1) % 23) as f32 * 0.0625 + (c % 7) as f32 * 0.03125,
                )
                .to_f32()
            })
            .collect();
        let mut x2 = Vec::with_capacity(2 * x.len());
        x2.extend_from_slice(&x);
        x2.extend_from_slice(&x);
        let inp = HostTensor::<bf16, m![{ Chips }, LayerRowAxis1k, LocalQkvzWidth]>::from_vec(
            x2.iter().map(|&v| bf16::from_f32(v)),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
        let out = launch(q27_conv1d_r1024, (&mut *device, &conv, &mut st1024, &inp))
            .await
            .unwrap()
            .to_host::<m![{ Chips }, LayerRowAxis1k, LocalQkvzWidth]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        check_case(
            "FULL_R1024",
            LayerRowAxis1k::SIZE,
            step,
            &x,
            &out,
            &mut h1024,
        );
    }
}

async fn run_attn_causal_parity(device: &mut Device) {
    let attn_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 3072.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gate_up = upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let layer = AttnLayer {
        attn_norm: Quantized(RmsNorm::new(Weight::new(attn_norm_w))),
        attn_gather: Gather::default(),
        q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(down),
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let rotation = AttnRotation {
        low: upload::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let mut cache_vec = Vec::with_capacity(cache_elems);
    let per_tok = <m![KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let per_chip = cache_elems / 2;
    for idx in 0..cache_elems {
        let local = idx % per_chip;
        let tok = local / per_tok;
        let val = if tok < 256 {
            0.125 + 0.002 * (tok as f32)
        } else {
            f32::NAN
        };
        cache_vec.push(bf16::from_f32(val));
    }
    let cache_buf = HostTensor::<
        bf16,
        m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
    >::from_vec(cache_vec)
    .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut shared_table_vec = Vec::with_capacity(table_elems);
    for idx in 0..table_elems {
        let blk = idx % BlockIndex::SIZE;
        shared_table_vec.push((blk as i32) * stride);
    }
    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = Vec::with_capacity(bias_elems);
    let per_chip_bias = bias_elems / 2;
    for idx in 0..bias_elems {
        let local = idx % per_chip_bias;
        let row = local / (AttnWindows::SIZE * Cache::SIZE);
        let tok = local % Cache::SIZE;
        bias_vec.push(if tok <= row { 0.0 } else { f32::NEG_INFINITY });
    }
    let mut hetero_table_vec = shared_table_vec.clone();
    let per_chip_table = table_elems / 2;
    let blk_n = BlockIndex::SIZE;
    let win_n = AttnWindows::SIZE;
    for chip in 0..2 {
        hetero_table_vec[chip * per_chip_table + (blk_n - 1)] = 0;
    }
    let mut causal_lengths_vec = vec![16i32; len_elems];
    let per_chip_len = len_elems / 2;
    for chip in 0..2 {
        for r in 0..LayerRowAxis::SIZE {
            causal_lengths_vec[chip * per_chip_len + r] = (r + 1).div_ceil(Block::SIZE) as i32;
        }
    }
    let shared_pages: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            shared_table_vec.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(
            causal_lengths_vec.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(
            bias_vec.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let hetero_pages: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            hetero_table_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(
            causal_lengths_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(
            bias_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![0; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let (out_shared, _) = launch(
        q27_attn_layer,
        (
            &mut *device,
            &layer,
            &input,
            &rotation,
            &cache,
            &shared_pages,
        ),
    )
    .await
    .unwrap();
    let (out_hetero, _) = launch(
        q27_attn_layer,
        (
            &mut *device,
            &layer,
            &input,
            &rotation,
            &cache,
            &hetero_pages,
        ),
    )
    .await
    .unwrap();
    let a = out_shared
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let b = out_hetero
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mut max_abs = 0.0f32;
    let mut nan_a = 0usize;
    let mut nan_b = 0usize;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let (xf, yf) = (x.to_f32(), y.to_f32());
        if xf.is_nan() {
            nan_a += 1;
        }
        if yf.is_nan() {
            nan_b += 1;
        }
        max_abs = max_abs.max((xf - yf).abs());
    }
    println!(
        "ATTN_CAUSAL_PARITY elems={} nan_shared={} nan_hetero={} max_abs_diff={:.6}",
        a.len(),
        nan_a,
        nan_b,
        max_abs
    );
    assert_eq!(nan_a, 0, "NaN in shared causal path");
    assert_eq!(nan_b, 0, "NaN in hetero causal path");
    assert!(
        max_abs <= 0.03125,
        "shared vs hetero causal mismatch: {max_abs}"
    );

    let mut mw_table = vec![0i32; table_elems];
    let mut mw_len = vec![0i32; len_elems];
    let mut mw_bias = vec![f32::NEG_INFINITY; bias_elems];
    for chip in 0..2 {
        for r in 0..LayerRowAxis::SIZE {
            for w in 0..3 {
                for blk in 0..blk_n {
                    let phys = (w * 3 + blk) % 16;
                    mw_table[chip * per_chip_table + (r * win_n + w) * blk_n + blk] =
                        (phys as i32) * stride;
                }
                let n_blks = if w < 2 {
                    16
                } else {
                    (r + 1).div_ceil(Block::SIZE) as i32
                };
                mw_len[chip * per_chip_len + w * LayerRowAxis::SIZE + r] = n_blks;
                let base = chip * per_chip_bias + (r * win_n + w) * Cache::SIZE;
                let valid = if w < 2 { 256 } else { (r + 1).min(256) };
                mw_bias[base..base + valid].fill(0.0);
            }
        }
    }
    let mut mw_hetero_table = mw_table.clone();
    for chip in 0..2 {
        mw_hetero_table[chip * per_chip_table + (192 * win_n + 2) * blk_n + (blk_n - 1)] = stride;
    }
    let mw_shared: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            mw_table,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(
            mw_len.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(
            mw_bias.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![2; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let mw_hetero: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            mw_hetero_table,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(mw_len)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(mw_bias)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![2; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let (mw_a, _) = launch(
        q27_attn_layer,
        (&mut *device, &layer, &input, &rotation, &cache, &mw_shared),
    )
    .await
    .unwrap();
    let (mw_b, _) = launch(
        q27_attn_layer,
        (&mut *device, &layer, &input, &rotation, &cache, &mw_hetero),
    )
    .await
    .unwrap();
    let ma = mw_a
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let mb = mw_b
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let (mut mw_max, mut mw_nan_a, mut mw_nan_b) = (0.0f32, 0usize, 0usize);
    for (&x, &y) in ma.iter().zip(mb.iter()) {
        let (xf, yf) = (x.to_f32(), y.to_f32());
        if xf.is_nan() {
            mw_nan_a += 1;
        }
        if yf.is_nan() {
            mw_nan_b += 1;
        }
        mw_max = mw_max.max((xf - yf).abs());
    }
    println!(
        "ATTN_MULTIWIN_PARITY elems={} nan_shared={} nan_hetero={} max_abs_diff={:.6}",
        ma.len(),
        mw_nan_a,
        mw_nan_b,
        mw_max
    );
    assert_eq!(mw_nan_a, 0, "NaN in multiwin shared path");
    assert_eq!(mw_nan_b, 0, "NaN in multiwin hetero path");
    assert!(
        mw_max <= 0.03125,
        "multiwin shared vs hetero mismatch: {mw_max}"
    );

    let mut mx_table = vec![0i32; table_elems];
    let mut mx_len = vec![0i32; len_elems];
    let mut mx_bias = vec![f32::NEG_INFINITY; bias_elems];
    for chip in 0..2 {
        for r in 0..LayerRowAxis::SIZE {
            for w in 0..4 {
                for blk in 0..blk_n {
                    let phys = if r < 32 {
                        (r + w * 3 + blk) % 16
                    } else {
                        (w * 2 + blk) % 16
                    };
                    mx_table[chip * per_chip_table + (r * win_n + w) * blk_n + blk] =
                        (phys as i32) * stride;
                }
                let n_blks = if r < 32 {
                    16
                } else if w < 2 {
                    16
                } else if w == 2 {
                    (r - 32 + 1).div_ceil(Block::SIZE).min(16) as i32
                } else {
                    0
                };
                mx_len[chip * per_chip_len + w * LayerRowAxis::SIZE + r] = n_blks;
                let base = chip * per_chip_bias + (r * win_n + w) * Cache::SIZE;
                if r < 32 || w < 2 {
                    mx_bias[base..base + 256].fill(0.0);
                } else if w == 2 {
                    let valid = (r - 32 + 1).min(256);
                    mx_bias[base..base + valid].fill(0.0);
                }
            }
        }
    }
    let mut mx_hetero_table = mx_table.clone();
    for chip in 0..2 {
        mx_hetero_table[chip * per_chip_table + (192 * win_n + 2) * blk_n + (blk_n - 1)] = stride;
    }
    let mx_shared: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            mx_table,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(
            mx_len.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(
            mx_bias.clone(),
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![3; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let mx_hetero: AttnPages = Pages {
        table: HostTensor::<i32, m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex]>::from_vec(
            mx_hetero_table,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        lengths: HostTensor::<i32, m![{ Chips }, AttnWindows, LayerRowAxis]>::from_vec(mx_len)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        bias: HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(mx_bias)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap(),
        rest: HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![3; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into(),
    };
    let (mx_a, _) = launch(
        q27_attn_layer,
        (&mut *device, &layer, &input, &rotation, &cache, &mx_shared),
    )
    .await
    .unwrap();
    let (mx_b, _) = launch(
        q27_attn_layer,
        (&mut *device, &layer, &input, &rotation, &cache, &mx_hetero),
    )
    .await
    .unwrap();
    let xa = mx_a
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let xb = mx_b
        .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let (mut mx_max, mut mx_nan_a, mut mx_nan_b) = (0.0f32, 0usize, 0usize);
    for (&x, &y) in xa.iter().zip(xb.iter()) {
        let (xf, yf) = (x.to_f32(), y.to_f32());
        if xf.is_nan() {
            mx_nan_a += 1;
        }
        if yf.is_nan() {
            mx_nan_b += 1;
        }
        mx_max = mx_max.max((xf - yf).abs());
    }
    println!(
        "ATTN_MIXED_PARITY elems={} nan_shared={} nan_hetero={} max_abs_diff={:.6}",
        xa.len(),
        mx_nan_a,
        mx_nan_b,
        mx_max
    );
    assert_eq!(mx_nan_a, 0, "NaN in mixed shared path");
    assert_eq!(mx_nan_b, 0, "NaN in mixed hetero path");
    assert!(
        mx_max <= 0.03125,
        "mixed shared vs hetero mismatch: {mx_max}"
    );
}

async fn build_decode_pages(device: &mut Device, batch: usize, kv_len: usize) -> AttnPages {
    assert!(kv_len.is_multiple_of(Cache::SIZE) && kv_len / Cache::SIZE <= AttnWindows::SIZE);
    let windows = kv_len / Cache::SIZE;
    let rest_val = (windows - 1) as i32;
    let stride = AttnBlocks::BLOCK_STRIDE;

    let rows = LayerRowAxis::SIZE;
    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut table_vec = vec![0i32; table_elems];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    let phys = if r < batch {
                        (r * 7 + w * blk_n + blk) % DecodeCacheBlocks::SIZE
                    } else {
                        0
                    };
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

    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let mut len_vec = vec![0i32; len_elems];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            for r in 0..rows {
                let n_blks = if r < batch {
                    blk_n as i32
                } else if w == 0 {
                    1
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

    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = vec![f32::NEG_INFINITY; bias_elems];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                if r < batch {
                    bias_vec[base..base + Cache::SIZE].fill(0.0);
                } else if w == 0 {
                    bias_vec[base] = 0.0;
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![rest_val; 2])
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

async fn run_step_64l_decode(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_dir: Option<&str>,
) {
    let entry_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let gdn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_conv = upload_gdn_conv(device).await;
    let gdn = GdnFusedLayer {
        attn_gather: Gather::default(),
        qkvz_proj,
        conv: gdn_conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(gdn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gdn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(gdn_down, Weight::new(gdn_next_norm_w)),
    };

    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let attn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let attn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn = AttnFusedLayer {
        attn_gather: Gather::default(),
        q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(attn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(attn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(attn_down, Weight::new(attn_next_norm_w)),
    };

    let tail_q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let tail_o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let tail_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let tail_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let tail_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_tail = AttnTailLayer {
        attn_gather: Gather::default(),
        q_gate_kv: tail_q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(tail_o_proj, Weight::new(tail_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(tail_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(tail_down),
    };

    let _ = attn_tail;
    let model = Step64L {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        dequant: DequantizeRows,
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };
    let rotation = AttnRotation {
        low: upload::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![
        { Chips },
        DecodeCacheBlocks,
        Block,
        KeyValue,
        LocalKvHeads,
        Head
    ] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![
            { Chips },
            DecodeCacheBlocks,
            Block,
            KeyValue,
            LocalKvHeads,
            Head
        ],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![DecodeCacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };

    let cells = [
        ("B1_1k", 1usize, 1024usize),
        ("B8_1k", 8, 1024),
        ("B8_32k", 8, 32768),
        ("B128_1k", 128, 1024),
        ("B128_4k", 128, 4096),
    ];
    for (label, batch, kv_len) in cells {
        let pages = build_decode_pages(device, batch, kv_len).await;
        let live_rows = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![batch as i32; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q27_step_64l,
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
        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q27_step_64l,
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
                "DECODE_{label}_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
            let path = format!("{dir}/q27_decode_{label}_trace.tsv");
            write_trace(&path, &last_spans);
        }
        let host_out = last
            .unwrap()
            .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        summarize_bf16(
            &format!("DECODE_{label}"),
            &host_out,
            &mut host_us,
            &mut task_us,
        );
    }
}

async fn build_chunked_pages(device: &mut Device, prefix_len: usize) -> AttnPages {
    assert!(prefix_len.is_multiple_of(Cache::SIZE));
    let rows = LayerRowAxis::SIZE;
    let total_kv = prefix_len + rows;
    let windows = total_kv.div_ceil(Cache::SIZE);
    assert!(windows <= AttnWindows::SIZE);
    let prefix_windows = prefix_len / Cache::SIZE;
    let rest_val = (windows - 1) as i32;
    let stride = AttnBlocks::BLOCK_STRIDE;

    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut table_vec = vec![0i32; table_elems];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    let phys = (w * blk_n + blk) % DecodeCacheBlocks::SIZE;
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

    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let mut len_vec = vec![0i32; len_elems];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            for r in 0..rows {
                let n_blks = if w < prefix_windows {
                    blk_n as i32
                } else {
                    (r + 1).div_ceil(Block::SIZE) as i32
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

    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = vec![f32::NEG_INFINITY; bias_elems];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                if w < prefix_windows {
                    bias_vec[base..base + Cache::SIZE].fill(0.0);
                } else {
                    bias_vec[base..base + (r + 1).min(Cache::SIZE)].fill(0.0);
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![rest_val; 2])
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
    decode_kv: usize,
    prefill_prefix: usize,
) -> AttnPages {
    let rows = LayerRowAxis::SIZE;
    assert!(decode_rows < rows);
    assert!(decode_kv.is_multiple_of(Cache::SIZE) && prefill_prefix.is_multiple_of(Cache::SIZE));
    let prefill_rows = rows - decode_rows;
    let decode_windows = decode_kv / Cache::SIZE;
    let prefill_prefix_windows = prefill_prefix / Cache::SIZE;
    let prefill_total_windows = (prefill_prefix + prefill_rows).div_ceil(Cache::SIZE);
    let windows = decode_windows.max(prefill_total_windows);
    assert!(windows <= AttnWindows::SIZE);
    let rest_val = (windows - 1) as i32;
    let stride = AttnBlocks::BLOCK_STRIDE;

    let win_n = AttnWindows::SIZE;
    let blk_n = BlockIndex::SIZE;
    let table_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, BlockIndex] as M>::SIZE;
    let mut table_vec = vec![0i32; table_elems];
    let per_chip_t = rows * win_n * blk_n;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                for blk in 0..blk_n {
                    let phys = if r < decode_rows {
                        (r * 7 + w * blk_n + blk) % DecodeCacheBlocks::SIZE
                    } else {
                        (w * blk_n + blk) % DecodeCacheBlocks::SIZE
                    };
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

    let len_elems = <m![{ Chips }, AttnWindows, LayerRowAxis] as M>::SIZE;
    let mut len_vec = vec![0i32; len_elems];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            for r in 0..rows {
                let n_blks = if r < decode_rows {
                    if w < decode_windows { blk_n as i32 } else { 0 }
                } else {
                    let p_pos = r - decode_rows;
                    if w < prefill_prefix_windows {
                        blk_n as i32
                    } else if w < prefill_total_windows {
                        (p_pos + 1).div_ceil(Block::SIZE) as i32
                    } else {
                        0
                    }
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

    let bias_elems = <m![{ Chips }, LayerRowAxis, AttnWindows, Cache] as M>::SIZE;
    let mut bias_vec = vec![f32::NEG_INFINITY; bias_elems];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                if r < decode_rows {
                    if w < decode_windows {
                        bias_vec[base..base + Cache::SIZE].fill(0.0);
                    }
                } else {
                    let p_pos = r - decode_rows;
                    if w < prefill_prefix_windows {
                        bias_vec[base..base + Cache::SIZE].fill(0.0);
                    } else if w < prefill_total_windows {
                        bias_vec[base..base + (p_pos + 1).min(Cache::SIZE)].fill(0.0);
                    }
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis, AttnWindows, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![rest_val; 2])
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

async fn run_step_64l_chunked_mixed(
    device: &mut Device,
    spans: &Arc<Mutex<Vec<NpuSpan>>>,
    warmup: usize,
    iters: usize,
    trace_dir: Option<&str>,
    run_chunked: bool,
    run_mixed: bool,
) {
    let entry_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let qkvz_scales = (0..LocalQkvzWidth::SIZE)
        .map(|col| {
            if col < 2048 {
                1.0 / 49152.0
            } else {
                1.0 / 3072.0
            }
        })
        .collect();
    let qkvz_proj = upload_fp8_scales::<Hidden, LocalQkvzWidth>(device, 0.5, qkvz_scales).await;
    let gdn_conv = upload_gdn_conv(device).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let gdn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn = GdnFusedLayer {
        attn_gather: Gather::default(),
        qkvz_proj,
        conv: gdn_conv,
        recurrence: ChunkWy::new(),
        quant_out: QuantizeRows::new(),
        out_scatter_norm: LinearScatterNorm::new(out_proj, Weight::new(gdn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(gdn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(gdn_down, Weight::new(gdn_next_norm_w)),
    };
    let q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let attn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let attn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let attn = AttnFusedLayer {
        attn_gather: Gather::default(),
        q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(o_proj, Weight::new(attn_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(attn_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter_norm: LinearScatterNorm::new(attn_down, Weight::new(attn_next_norm_w)),
    };
    let tail_q_gate_kv = upload_fp8::<Hidden, AttnQkvGate>(device, 0.5, 1.0 / 4096.0).await;
    let tail_o_proj = upload_fp8::<LocalQueries, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let tail_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let tail_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let tail_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let attn_tail = AttnTailLayer {
        attn_gather: Gather::default(),
        q_gate_kv: tail_q_gate_kv,
        extract_kv: ExtractUnits::new(),
        rotary: ColumnSlice::new(Rotary::new()),
        attend: Windowed::<LocalKvHeads, QueryGroups<6>, Head, ATTN_SCALE>::default(),
        gate_mul: ColumnSlice::new(SigmoidMul),
        quant_o: QuantizeRows::new(),
        o_scatter_norm: LinearScatterNorm::new(tail_o_proj, Weight::new(tail_mlp_norm_w)),
        gate_up: GatherLinear::new(Dm(tail_gate_up)),
        swiglu: Quantized(SwiGlu),
        down_scatter: LinearScatter::new(tail_down),
    };
    let _ = attn_tail;
    let model = Step64L {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        dequant: DequantizeRows,
    };
    let input: ShardLayerRows = upload_shard_input::<ShardRows>(device).await;
    let mut state: GdnFullState = upload_gdn_full_state(device).await;
    let gate_elems = <m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8] as M>::SIZE;
    let gates: GdnLayerGates = GdnGates {
        decay: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.9; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
        beta: HostTensor::<f32, m![{ Chips }, DeltaChunks, LocalKeyHeads, DeltaGroups, 1 # 8]>::from_vec(
            vec![0.05; gate_elems],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap(),
    };
    let rotation = AttnRotation {
        low: upload::<m![LayerRowAxis, Head]>(device, 1.0).await,
        high: upload::<m![LayerRowAxis, Head]>(device, 0.0).await,
    };
    let cache_elems = <m![
        { Chips },
        DecodeCacheBlocks,
        Block,
        KeyValue,
        LocalKvHeads,
        Head
    ] as M>::SIZE;
    let cache_buf = HostTensor::<
        bf16,
        m![
            { Chips },
            DecodeCacheBlocks,
            Block,
            KeyValue,
            LocalKvHeads,
            Head
        ],
    >::from_vec(vec![bf16::from_f32(0.25); cache_elems])
    .to_hbm::<Chips, m![DecodeCacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
    .await
    .unwrap()
    .into_buffer();
    let cache: AttnBlocks = Blocks {
        tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
            .unwrap()
            .into(),
    };
    let live_rows = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![256; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
        .into();

    let mut scenarios: Vec<(&str, AttnPages)> = Vec::new();
    if run_chunked {
        scenarios.push(("C256_h2k", build_chunked_pages(device, 2048).await));
        scenarios.push(("C256_h4k", build_chunked_pages(device, 4096).await));
        scenarios.push(("C256_h16k", build_chunked_pages(device, 16384).await));
    }
    if run_mixed {
        scenarios.push((
            "MIXED_d32_p224",
            build_mixed_pages(device, 32, 4096, 2048).await,
        ));
    }

    for (label, pages) in scenarios {
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q27_step_64l,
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
        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q27_step_64l,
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
                "{label}_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
            write_trace(&format!("{dir}/q27_{label}_trace.tsv"), &last_spans);
        }
        let host_out = last
            .unwrap()
            .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        summarize_bf16(label, &host_out, &mut host_us, &mut task_us);
    }
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _ = tracing::subscriber::set_global_default(NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    });

    let mode = std::env::var("Q27_MODE").unwrap_or_else(|_| "core".to_owned());
    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let trace_out = std::env::var("TRACE_OUT").ok();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();

    rt.block_on(async move {
        let mut device = Device::new(q27_layer.topology()).unwrap();

        if mode == "attn" {
            run_attn(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "gdn" {
            run_gdn(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "attn_r1024" {
            run_attn_r1024(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "gdn_r1024" {
            run_gdn_r1024(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "step_64l" {
            run_step_64l(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "step_64l_r1024" {
            run_step_64l_r1024(&mut device, &spans, warmup, iters, trace_out.as_deref()).await;
            return;
        }
        if mode == "conv1d_parity" {
            run_conv1d_parity(&mut device).await;
            return;
        }
        if mode == "attn_causal_parity" {
            run_attn_causal_parity(&mut device).await;
            return;
        }
        if mode == "decode" {
            let trace_dir = std::env::var("TRACE_DIR").ok();
            run_step_64l_decode(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
            return;
        }
        if mode == "chunked" {
            let trace_dir = std::env::var("TRACE_DIR").ok();
            run_step_64l_chunked_mixed(
                &mut device,
                &spans,
                warmup,
                iters,
                trace_dir.as_deref(),
                true,
                false,
            )
            .await;
            return;
        }
        if mode == "mixed" {
            let trace_dir = std::env::var("TRACE_DIR").ok();
            run_step_64l_chunked_mixed(
                &mut device,
                &spans,
                warmup,
                iters,
                trace_dir.as_deref(),
                false,
                true,
            )
            .await;
            return;
        }
        if mode == "chunked_mixed" {
            let trace_dir = std::env::var("TRACE_DIR").ok();
            run_step_64l_chunked_mixed(
                &mut device,
                &spans,
                warmup,
                iters,
                trace_dir.as_deref(),
                true,
                true,
            )
            .await;
            return;
        }

        let attn_norm_w = upload::<m![Hidden]>(&mut device, 1.0).await;
        let q_proj = upload_fp8::<Hidden, LocalQueries>(&mut device, 0.75, 1.0 / 3072.0).await;
        let o_proj = upload_fp8::<LocalQueries, Hidden>(&mut device, 0.75, 1.0 / 3072.0).await;
        let mlp_norm_w = upload::<m![Hidden]>(&mut device, 1.0).await;
        let gate_up =
            upload_fp8::<Hidden, GateUp<LocalIntermediate>>(&mut device, 0.75, 1.0 / 3072.0).await;
        let down =
            upload_fp8::<LocalIntermediate, Hidden>(&mut device, 0.75, 1.0 / 6144.0).await;

        let layer = NpuLayer {
            attn_norm: RmsNorm::new(Weight::new(attn_norm_w)),
            q_proj,
            o_proj,
            reduce: Reduce::default(),
            mlp_norm: RmsNorm::new(Weight::new(mlp_norm_w)),
            gate_up: Dm(gate_up),
            swiglu: SwiGlu,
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
                in_vec.push(bf16::from_f32(scale * (0.5 + 0.0625 * ((row % 8) as f32))));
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
            last = Some(launch(q27_layer, (&mut device, &layer, &input)).await.unwrap());
        }

        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(q27_layer, (&mut device, &layer, &input)).await.unwrap();
            let dt = t0.elapsed().as_secs_f64() * 1e6;
            let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
            let t_us = task_us_from_spans(&iter_spans);
            println!(
                "ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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

        if let Some(path) = &trace_out {
            write_trace(path, &last_spans);
        }

        let host_out = last
            .unwrap()
            .to_host::<m![{ Chips }, ShardRows, Hidden]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();

        let (mut nan_count, mut inf_count) = (0usize, 0usize);
        let (mut min_v, mut max_v, mut sum_v) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
        for &b in &host_out {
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
        let gate_up_val = 5120.0_f64 / 4096.0;
        let swiglu_val = (gate_up_val / (1.0 + (-gate_up_val).exp())) * gate_up_val;
        let expected = 2.0 * (LocalIntermediate::SIZE as f64 / 8192.0) * swiglu_val;
        let rel_err = (mean_v - expected).abs() / expected;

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
            "SILICON_SUMMARY elems={} nan={} inf={} min={:.6} max={:.6} mean={:.6} expected={:.6} rel_err={:.6} task_2ghz_median_us={} host_median_us={:.2}",
            host_out.len(),
            nan_count,
            inf_count,
            min_v,
            max_v,
            mean_v,
            expected,
            rel_err,
            task_med,
            host_us[host_us.len() / 2],
        );
        assert_eq!(nan_count, 0, "NaN in silicon output");
        assert_eq!(inf_count, 0, "Inf in silicon output");
        assert!(
            rel_err < 0.02,
            "mean {mean_v:.6} deviated from analytical expectation {expected:.6} (rel_err={rel_err:.6})"
        );
        if mode == "all" {
            run_attn(&mut device, &spans, warmup, iters, None).await;
            run_gdn(&mut device, &spans, warmup, iters, None).await;
        }
    });
}
