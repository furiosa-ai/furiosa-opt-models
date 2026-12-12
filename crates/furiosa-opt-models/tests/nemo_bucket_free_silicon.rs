//! Single bucket-free rolled 40-layer Mistral-NeMo-12B Static FP8 (TP2, 2-chip RNGD) silicon
//! runner covering all 13 decode and prefill cells through ONE compiled `#[device(chip = 2)]`
//! kernel binary over ONE shared weight layout.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::mistral::sp2::{
    AttnBlocks, AttnPages, AttnRotation, AttnWindows, Chips, DecodeItems, HalfHidden, HalvesOut,
    KvRows, Layer, LiveCount, LocalIntermediate, LocalKvHeads, LocalKvWidth, LocalQkvWidth,
    MaxRows, NemoAttend, Step40L, TailLayer, TotalQueries, step_40l_schedule,
};
use furiosa_opt_models::models::decoder::attention::mistral::{Head, Hidden, NORM_EPSILON};
use furiosa_opt_models::ops::attention::full::paged::{
    CausalChunkMasks, CausalChunkPages, ChunkTiles, Items, Plan, ReachRows, ReadItemsShape, Tiling,
    Waves, WideTime128,
};
use furiosa_opt_models::ops::attention::geometry::QueryGroups;
use furiosa_opt_models::ops::linear::stationary::gated::StationaryGated;
use furiosa_opt_models::ops::linear::stationary::halves::{
    HalvesHeadGather, HalvesRmsNorm, StationaryMlpHalves, StationaryMlpHalvesNorm,
};
use furiosa_opt_models::ops::linear::stationary::{
    Slabs, StationaryGrouped, StationaryLinear, Wide, pack_stationary,
};
use furiosa_opt_models::ops::linear::{ColumnSlice, ExtractUnits, ReadLive};
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::memory;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, HostBufferSlice, launch};
use tracing::field::{Field, Visit};

axes![CacheBlocks = 4096];

const LAYERS: usize = 40;
const DECODE_BLOCK_OFFSET: usize = 1024;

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

#[device(chip = 2)]
fn run_nemo_step_40l(
    device: &mut Device,
    model: &Step40L,
    input: &HalvesOut,
    rotation: &AttnRotation,
    caches: &[AttnBlocks; LAYERS],
    items: &DecodeItems,
    pages: &AttnPages,
    live: &LiveCount,
) -> (HalvesOut, KvRows) {
    step_40l_schedule::nemo_step_40l(
        device,
        model,
        &mut (),
        input,
        rotation,
        caches,
        items,
        pages,
        live,
    )
}

async fn upload_const<S: M + 'static>(
    device: &mut Device,
    value: f32,
) -> HbmTensor<bf16, Chips, S> {
    let n = <m![{ Chips }, { S }] as M>::SIZE;
    HostTensor::<bf16, m![{ Chips }, { S }]>::from_vec(vec![bf16::from_f32(value); n])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_scale(device: &mut Device, value: f32) -> HbmTensor<f32, Chips, m![1 # 8]> {
    let mut v = vec![0.0_f32; <m![{ Chips }, 1 # 8] as M>::SIZE];
    for c in 0..2 {
        v[c * 8] = value;
    }
    HostTensor::<f32, m![{ Chips }, 1 # 8]>::from_vec(v)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_live(device: &mut Device, live: usize) -> LiveCount {
    HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![live as i32; 2])
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn upload_stat_const<In: AxisName, Out: AxisName>(
    device: &mut Device,
    code: f32,
) -> HbmTensor<f8e4m3, Chips, Slabs<In, Out>> {
    let n = <m![{ Chips }, Out, In] as M>::SIZE;
    let raw =
        HostTensor::<f8e4m3, m![{ Chips }, Out, In]>::from_vec(vec![f8e4m3::from_f32(code); n]);
    pack_stationary::<In, Out, Chips>(raw)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap()
}

async fn build_decode_items(device: &mut Device, batch: usize, kv_len: usize) -> DecodeItems {
    assert!(
        batch <= Wide::SIZE,
        "decode items support at most {} rows, got {batch}",
        Wide::SIZE
    );
    let blks_per_row = kv_len.div_ceil(Block::SIZE);
    let decode_pool = CacheBlocks::SIZE - DECODE_BLOCK_OFFSET;
    let mut segments = Vec::with_capacity(batch);
    let mut ids = Vec::new();
    for r in 0..batch {
        let table_start = ids.len() as i32;
        for b in 0..blks_per_row {
            ids.push((DECODE_BLOCK_OFFSET + (r * 61 + b) % decode_pool) as i32);
        }
        let pad = blks_per_row.next_multiple_of(16) - blks_per_row;
        ids.extend(std::iter::repeat_n(0i32, pad));
        segments.push([
            r as i32,
            1,
            (kv_len - 1) as i32,
            table_start,
            blks_per_row as i32,
        ]);
    }
    if ids.len() < 16 {
        ids.resize(16, 0);
    }
    let plan = Plan::<f8e4m3>::new_records::<
        LocalKvHeads,
        QueryGroups<4>,
        Head,
        Waves<64>,
        ReachRows<Wide>,
        WideTime128,
    >(&segments, &ids, Tiling::Adaptive);
    let mut buffers = Vec::new();
    for (read, words) in plan.reads() {
        let mut buf = HbmBuffer::alloc_shared(device, words * size_of::<i32>()).unwrap();
        let bytes: Vec<u8> = read.iter().flat_map(|w| w.to_le_bytes()).collect();
        if !bytes.is_empty() {
            for chip in 0..2 {
                let target = buf.slice_mut(chip..chip + 1, ..bytes.len()).unwrap();
                device
                    .pdma
                    .to_hbm([(HostBufferSlice::from(&bytes[..]), target)])
                    .await
                    .unwrap();
            }
        }
        buffers.push(buf);
    }
    let mut iter = buffers.into_iter();
    Items::bind(|| Ok(iter.next().unwrap())).unwrap()
}

async fn build_causal_chunk_pages(
    device: &mut Device,
    masks: &CausalChunkMasks<AttnWindows>,
    chunk: usize,
    prefix_tokens: usize,
) -> AttnPages {
    let total_tokens = prefix_tokens + chunk;
    let blocks = total_tokens.div_ceil(Block::SIZE);
    assert!(blocks <= ChunkTiles::<AttnWindows>::TABLE);
    assert!(blocks <= DECODE_BLOCK_OFFSET);
    let stride = AttnBlocks::BLOCK_STRIDE;
    let table_offsets: Vec<i32> = (0..blocks).map(|b| (b as i32) * stride).collect();
    CausalChunkPages::upload(device, masks, chunk, prefix_tokens, &table_offsets)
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
}

enum CellKind {
    Decode { batch: usize, kv_len: usize },
    Prefill { chunk: usize, prefix: usize },
}

#[tokio::test(flavor = "current_thread")]
async fn nemo_12b_fp8_bucket_free_step_40l_silicon() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });

    let mut device = Device::new(run_nemo_step_40l.topology()).expect("open 2-chip RNGD");
    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(2);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(6);
    let trace_dir = std::env::var("TRACE_DIR").ok();

    let (o_code, gu_code, down_code) = (0.5_f32, 0.5_f32, 0.5_f32);
    let o_scale = |l: usize| (0.8 + ((l % 5) as f32) * 0.1) / 2048.0_f32;
    let gu_scale = |l: usize| (0.8 + ((l % 4) as f32) * 0.1) / 5120.0_f32;
    let down_scale = |l: usize| (0.8 + ((l % 3) as f32) * 0.1) / 7168.0_f32;
    let prefill_v = |l: usize| 0.25_f32 + ((l % 4) as f32) * 0.0625_f32;
    let decode_v = |l: usize| 0.1875_f32 + ((l % 3) as f32) * 0.0625_f32;
    let input_row_val = |r: usize| 0.25_f32 + ((r % 17) as f32) * 0.05_f32;

    let entry_nw = upload_const::<m![{ Symbol<HalfHidden> }]>(&mut device, 1.0).await;
    let mut layer_vec = Vec::with_capacity(LAYERS - 1);
    for l in 0..(LAYERS - 1) {
        let qkv = upload_stat_const::<Hidden, LocalQkvWidth>(&mut device, 0.5).await;
        let o = upload_stat_const::<TotalQueries, HalfHidden>(&mut device, o_code).await;
        let mlp_nw = upload_const::<m![{ Symbol<HalfHidden> }]>(&mut device, 1.0).await;
        let gate = upload_stat_const::<Hidden, LocalIntermediate>(&mut device, gu_code).await;
        let up = upload_stat_const::<Hidden, LocalIntermediate>(&mut device, gu_code).await;
        let down = upload_stat_const::<LocalIntermediate, Hidden>(&mut device, down_code).await;
        let next_nw = upload_const::<m![{ Symbol<HalfHidden> }]>(&mut device, 1.0).await;
        layer_vec.push(Layer {
            qkv_proj: StationaryLinear::new(qkv, upload_scale(&mut device, 1.0 / 5120.0).await),
            extract_kv: ExtractUnits::new(),
            rotary: ColumnSlice::new(Rotary::new()),
            attend: NemoAttend::default(),
            head_gather: HalvesHeadGather::default(),
            o_proj: StationaryGrouped::new(o, upload_scale(&mut device, o_scale(l)).await),
            o_norm: HalvesRmsNorm::new(mlp_nw),
            mlp_down_norm: StationaryMlpHalvesNorm::new(
                StationaryGated::new(
                    gate,
                    up,
                    upload_scale(&mut device, gu_scale(l)).await,
                    upload_scale(&mut device, gu_scale(l)).await,
                ),
                down,
                upload_scale(&mut device, down_scale(l)).await,
                next_nw,
            ),
        });
    }
    let layers: [Layer; LAYERS - 1] = layer_vec.try_into().ok().unwrap();

    let last = LAYERS - 1;
    let t_qkv = upload_stat_const::<Hidden, LocalQkvWidth>(&mut device, 0.5).await;
    let t_o = upload_stat_const::<TotalQueries, HalfHidden>(&mut device, o_code).await;
    let t_mlp_nw = upload_const::<m![{ Symbol<HalfHidden> }]>(&mut device, 1.0).await;
    let t_gate = upload_stat_const::<Hidden, LocalIntermediate>(&mut device, gu_code).await;
    let t_up = upload_stat_const::<Hidden, LocalIntermediate>(&mut device, gu_code).await;
    let t_down = upload_stat_const::<LocalIntermediate, Hidden>(&mut device, down_code).await;

    let model = Step40L {
        read_live: ReadLive::new(),
        read_items: ReadItemsShape,
        entry_norm: HalvesRmsNorm::new(entry_nw),
        layers,
        tail: TailLayer {
            qkv_proj: StationaryLinear::new(t_qkv, upload_scale(&mut device, 1.0 / 5120.0).await),
            extract_kv: ExtractUnits::new(),
            rotary: ColumnSlice::new(Rotary::new()),
            attend: NemoAttend::default(),
            head_gather: HalvesHeadGather::default(),
            o_proj: StationaryGrouped::new(t_o, upload_scale(&mut device, o_scale(last)).await),
            o_norm: HalvesRmsNorm::new(t_mlp_nw),
            mlp_down: StationaryMlpHalves::new(
                StationaryGated::new(
                    t_gate,
                    t_up,
                    upload_scale(&mut device, gu_scale(last)).await,
                    upload_scale(&mut device, gu_scale(last)).await,
                ),
                t_down,
                upload_scale(&mut device, down_scale(last)).await,
            ),
        },
    };

    let mut input_vec =
        Vec::with_capacity(<m![{ Chips }, MaxRows, { Symbol<HalfHidden> }] as M>::SIZE);
    for _chip in 0..2 {
        for r in 0..MaxRows::SIZE {
            let v = bf16::from_f32(input_row_val(r));
            input_vec.extend(std::iter::repeat_n(v, HalfHidden::SIZE));
        }
    }
    let input: HalvesOut =
        HostTensor::<bf16, m![{ Chips }, MaxRows, { Symbol<HalfHidden> }]>::from_vec(input_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rotation = AttnRotation {
        low: upload_const::<m![MaxRows, Head]>(&mut device, 1.0).await,
        high: upload_const::<m![MaxRows, Head]>(&mut device, 0.0).await,
    };
    let block_elems = <m![Block, KeyValue, LocalKvHeads, Head] as M>::SIZE;
    let chip_cache_elems = CacheBlocks::SIZE * block_elems;
    let mut cache_vec = Vec::with_capacity(LAYERS);
    for l in 0..LAYERS {
        let pv = f8e4m3::from_f32(prefill_v(l));
        let dv = f8e4m3::from_f32(decode_v(l));
        let mut raw = vec![dv; 2 * chip_cache_elems];
        for chip in 0..2 {
            let base = chip * chip_cache_elems;
            raw[base..base + DECODE_BLOCK_OFFSET * block_elems].fill(pv);
        }
        let cache_buf = HostTensor::<
            f8e4m3,
            m![{ Chips }, CacheBlocks, Block, KeyValue, LocalKvHeads, Head],
        >::from_vec(raw)
        .to_hbm::<Chips, m![CacheBlocks, Block, KeyValue, LocalKvHeads, Head]>(&mut device.pdma)
        .await
        .unwrap()
        .into_buffer();
        cache_vec.push(Blocks {
            tokens: memory::blocks(cache_buf, AttnBlocks::BLOCK_STRIDE as usize)
                .unwrap()
                .into(),
        });
    }
    let caches: [AttnBlocks; LAYERS] = cache_vec.try_into().ok().unwrap();

    let eps = f64::from(f32::from_bits(NORM_EPSILON as u32));
    let expected_row = |row: usize, is_prefill: bool| -> f64 {
        let mut res = f64::from(bf16::from_f32(input_row_val(row)).to_f32());
        for l in 0..LAYERS {
            let v_val = if is_prefill {
                prefill_v(l)
            } else {
                decode_v(l)
            };
            let v_f8 = f64::from(f8e4m3::from_f32(v_val).to_f32());
            let o_sum =
                (TotalQueries::SIZE as f64) * v_f8 * f64::from(o_code) * f64::from(o_scale(l));
            let res1 = f64::from(bf16::from_f32((res + o_sum) as f32).to_f32());
            let norm1 = res1 / (res1 * res1 + eps).sqrt();
            let n_f8 = f64::from(f8e4m3::from_f32(norm1 as f32).to_f32());
            let gu = (Hidden::SIZE as f64) * n_f8 * f64::from(gu_code) * f64::from(gu_scale(l));
            let swiglu = (gu / (1.0 + (-gu).exp())) * gu;
            let s_f8 = f64::from(f8e4m3::from_f32(swiglu as f32).to_f32());
            let mlp = 2.0
                * (LocalIntermediate::SIZE as f64)
                * s_f8
                * f64::from(down_code)
                * f64::from(down_scale(l));
            res = f64::from(bf16::from_f32((res1 + mlp) as f32).to_f32());
        }
        res
    };

    let masks = CausalChunkMasks::<AttnWindows>::new(&mut device)
        .await
        .unwrap();
    let dummy_items = build_decode_items(&mut device, 1, 16).await;
    let empty_pages = CausalChunkPages::empty(&mut device, &masks).await.unwrap();

    let cells = [
        (
            "D1_1536",
            CellKind::Decode {
                batch: 1,
                kv_len: 1536,
            },
        ),
        (
            "D8_1536",
            CellKind::Decode {
                batch: 8,
                kv_len: 1536,
            },
        ),
        (
            "D1_8704",
            CellKind::Decode {
                batch: 1,
                kv_len: 8704,
            },
        ),
        (
            "D32_1536",
            CellKind::Decode {
                batch: 32,
                kv_len: 1536,
            },
        ),
        (
            "D32_8704",
            CellKind::Decode {
                batch: 32,
                kv_len: 8704,
            },
        ),
        (
            "D64_1536",
            CellKind::Decode {
                batch: 64,
                kv_len: 1536,
            },
        ),
        (
            "D64_8704",
            CellKind::Decode {
                batch: 64,
                kv_len: 8704,
            },
        ),
        (
            "D128_1536",
            CellKind::Decode {
                batch: 128,
                kv_len: 1536,
            },
        ),
        (
            "D256_1536",
            CellKind::Decode {
                batch: 256,
                kv_len: 1536,
            },
        ),
        (
            "P128_h0",
            CellKind::Prefill {
                chunk: 128,
                prefix: 0,
            },
        ),
        (
            "P256_h0",
            CellKind::Prefill {
                chunk: 256,
                prefix: 0,
            },
        ),
        (
            "P1024_h0",
            CellKind::Prefill {
                chunk: 1024,
                prefix: 0,
            },
        ),
        (
            "P2048_h0",
            CellKind::Prefill {
                chunk: 2048,
                prefix: 0,
            },
        ),
        (
            "P2048_h2048",
            CellKind::Prefill {
                chunk: 2048,
                prefix: 2048,
            },
        ),
        (
            "P2048_h4096",
            CellKind::Prefill {
                chunk: 2048,
                prefix: 4096,
            },
        ),
    ];

    for (label, kind) in cells {
        let (live_rows, is_prefill, decode_items, chunk_pages) = match kind {
            CellKind::Decode { batch, kv_len } => (
                batch,
                false,
                Some(build_decode_items(&mut device, batch, kv_len).await),
                None,
            ),
            CellKind::Prefill { chunk, prefix } => (
                chunk,
                true,
                None,
                Some(build_causal_chunk_pages(&mut device, &masks, chunk, prefix).await),
            ),
        };
        let items_ref = decode_items.as_ref().unwrap_or(&dummy_items);
        let pages_ref = chunk_pages.as_ref().unwrap_or(&empty_pages);
        let live_val = upload_live(&mut device, live_rows).await;

        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    run_nemo_step_40l,
                    (
                        &mut device,
                        &model,
                        &input,
                        &rotation,
                        &caches,
                        items_ref,
                        pages_ref,
                        &live_val,
                    ),
                )
                .await
                .unwrap(),
            );
        }
        let mut host_ms = Vec::with_capacity(iters);
        let mut task_ms = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                run_nemo_step_40l,
                (
                    &mut device,
                    &model,
                    &input,
                    &rotation,
                    &caches,
                    items_ref,
                    pages_ref,
                    &live_val,
                ),
            )
            .await
            .unwrap();
            let dt_ms = t0.elapsed().as_secs_f64() * 1e3;
            let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
            host_ms.push(dt_ms);
            if let Some(t_us) = task_us_from_spans(&iter_spans) {
                task_ms.push(t_us / 1000.0);
            }
            if iter + 1 == iters {
                last_spans = iter_spans;
            }
            last = Some(out);
        }
        if let Some(dir) = trace_dir.as_deref() {
            write_trace(&format!("{dir}/nemo_single_40l_{label}.tsv"), &last_spans);
        }
        assert!(
            !task_ms.is_empty(),
            "{label}: missing Task span in NPU trace"
        );
        let (out_hbm, kv_hbm) = last.unwrap();
        let host_out = out_hbm
            .to_host::<m![{ Chips }, MaxRows, { Symbol<HalfHidden> }]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let host_kv = kv_hbm
            .to_host::<m![{ Chips }, MaxRows, LocalKvWidth]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let chip_stride = MaxRows::SIZE * HalfHidden::SIZE;
        let kv_chip_stride = MaxRows::SIZE * LocalKvWidth::SIZE;
        let (mut nan, mut inf, mut err_sq, mut ref_sq) = (0usize, 0usize, 0.0_f64, 0.0_f64);
        let mut kv_nonfinite = 0usize;
        for chip in 0..2 {
            let base = chip * chip_stride;
            let kv_base = chip * kv_chip_stride;
            for r in 0..live_rows {
                let want = expected_row(r, is_prefill);
                let row_start = base + r * HalfHidden::SIZE;
                for &v in &host_out[row_start..row_start + HalfHidden::SIZE] {
                    let f = f64::from(v.to_f32());
                    if f.is_nan() {
                        nan += 1;
                    } else if f.is_infinite() {
                        inf += 1;
                    } else {
                        let d = f - want;
                        err_sq += d * d;
                        ref_sq += want * want;
                    }
                }
                let kv_start = kv_base + r * LocalKvWidth::SIZE;
                for &v in &host_kv[kv_start..kv_start + LocalKvWidth::SIZE] {
                    if !v.to_f32().is_finite() {
                        kv_nonfinite += 1;
                    }
                }
            }
        }
        let rel_l2 = (err_sq / ref_sq.max(1e-18)).sqrt();
        host_ms.sort_by(f64::total_cmp);
        task_ms.sort_by(f64::total_cmp);
        let med_h = host_ms[host_ms.len() / 2];
        let med_t = task_ms[task_ms.len() / 2];
        println!(
            "NEMO_SINGLE_40L_{label} live={live_rows} task_2ghz_median_ms={med_t:.3} host_median_ms={med_h:.3} per_layer_us={:.1} nan={nan} inf={inf} kv_nonfinite={kv_nonfinite} rel_l2={rel_l2:.6} expected0={:.6} sample0={:.6}",
            med_t * 1000.0 / (LAYERS as f64),
            expected_row(0, is_prefill),
            host_out[0].to_f32(),
        );
        assert_eq!(nan, 0, "{label}: NaN detected");
        assert_eq!(inf, 0, "{label}: Inf detected");
        assert_eq!(kv_nonfinite, 0, "{label}: non-finite extracted KV detected");
        assert!(rel_l2 < 1e-2, "{label}: parity rel_l2={rel_l2} >= 1e-2");
    }
}
