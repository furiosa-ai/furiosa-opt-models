//! Dedicated full-step (`64L + GDN causal conv1d + row-selected lm_head + argmax`) 2-chip
//! Dense 27B (`qwen3_5`) silicon harness covering all 11 decode, chunked, mixed, and 1k TTFT cells.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::hybrid::qwen3_5::layers::{
    ATTN_SCALE, AttnBlocks, AttnFusedLayer, AttnFusedLayer1k, AttnPages, AttnPages1k, AttnQkvGate,
    AttnRotation, AttnRotation1k, AttnTailLayer, AttnTailLayer1k, AttnWindows, AttnWindows1k,
    ConvTaps, DeltaChunks, DeltaChunks1k, DeltaGroups, DeltaKeyHead, DeltaValHead, FullStep64L,
    FullStep64L1k, GdnConv, GdnConvState, GdnFullState, GdnFusedLayer, GdnFusedLayer1k,
    GdnLayerGates, GdnLayerGates1k, GdnLayerState, LayerRowAxis, LayerRowAxis1k, LocalKvHeads,
    LocalQkvzWidth, LocalQueries, LocalValWidth, LocalVocabulary, SelectedOffsets, SelectedRows,
    ShardLayerRows1k, ShardRows1k, q27_full_step_64l, q27_full_step_64l_r1024,
};
use furiosa_opt_models::models::decoder::hybrid::qwen3_5::{
    Chips, Fp8Linear, Gather, Head, Hidden, LocalIntermediate, LocalKeyHeads, ShardLayerRows,
    ShardRows, Vocabulary,
};
use furiosa_opt_models::ops::attention::geometry::QueryGroups;
use furiosa_opt_models::ops::attention::gqa::{Cache, Pages, Windowed};
use furiosa_opt_models::ops::collective::{GatherLinear, LinearScatter, LinearScatterNorm};
use furiosa_opt_models::ops::convolution::causal::CausalConv1d;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::{
    ColumnSlice, ExtractUnits, Linear, QuantizeRows, Quantized, RowSelectedLmHead,
};
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::{SwiGlu, gated::SigmoidMul};
use furiosa_opt_models::ops::recurrent::gated_delta::{ChunkWy, GdnGates};
use furiosa_opt_models::ops::reduction::ArgmaxSampler;
use furiosa_opt_models::ops::rotary::Rotary;
use furiosa_opt_models::ops::swiglu::GateUp;
use furiosa_opt_models::tensor::cache::{Block, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::{Weight, fp8, grouped};
use furiosa_opt_models::tensor::memory::{self, Dm};
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;
use tracing::field::{Field, Visit};

axes![DecodeCacheBlocks = 1024];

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
            "pid" | "chip" => self.pid = value,
            "tid" | "cluster" => self.tid = value,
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
    fn enabled(&self, metadata: &tracing::Metadata<'_>) -> bool {
        metadata.target() == "span::npu"
    }

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut span = NpuSpan::default();
            attrs.record(&mut span);
            self.spans.lock().unwrap().push(span);
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _span: &tracing::span::Id, _values: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _span: &tracing::span::Id, _follows: &tracing::span::Id) {}

    fn event(&self, _event: &tracing::Event<'_>) {}

    fn enter(&self, _span: &tracing::span::Id) {}

    fn exit(&self, _span: &tracing::span::Id) {}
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
        let dur_us = s.end.saturating_sub(s.begin) as f64 / 2000.0;
        writeln!(
            w,
            "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}\t{}",
            s.name, s.kind, s.pid, s.tid, s.begin, s.end, dur_us, s.instruction
        )
        .unwrap();
    }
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
    let n = <m![{ Chips }, { grouped::Packets<In, Out> }] as M>::SIZE;
    let codes = HostTensor::<f8e4m3, m![{ Chips }, { grouped::Packets<In, Out> }]>::from_vec(
        vec![f8e4m3::from_f32(code); n],
    )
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

async fn upload_fp8_scales<In: AxisName, Out: AxisName>(
    device: &mut Device,
    code: f32,
    per_col_scales: Vec<f32>,
) -> Fp8Linear<In, Out> {
    assert_eq!(per_col_scales.len(), Out::SIZE);
    let n = <m![{ Chips }, { grouped::Packets<In, Out> }] as M>::SIZE;
    let codes = HostTensor::<f8e4m3, m![{ Chips }, { grouped::Packets<In, Out> }]>::from_vec(
        vec![f8e4m3::from_f32(code); n],
    )
    .to_hbm(&mut device.pdma)
    .await
    .unwrap();
    let mut s_all = Vec::with_capacity(Out::SIZE * 2);
    s_all.extend_from_slice(&per_col_scales);
    s_all.extend_from_slice(&per_col_scales);
    let scales = HostTensor::<f32, m![{ Chips }, Out]>::from_vec(s_all)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    Linear::new(Weight::new(fp8::Rows::new(codes, scales)))
}

async fn upload_shard_input<SR: AxisName>(
    device: &mut Device,
) -> HbmTensor<bf16, Chips, m![SR, Hidden]> {
    let n = <m![{ Chips }, SR, Hidden] as M>::SIZE;
    let host =
        HostTensor::<bf16, m![{ Chips }, SR, Hidden]>::from_vec(vec![bf16::from_f32(1.0); n]);
    host.to_hbm(&mut device.pdma).await.unwrap()
}

async fn upload_sampler_and_offsets(
    device: &mut Device,
) -> (
    RowSelectedLmHead<Fp8Linear<Hidden, LocalVocabulary>>,
    ArgmaxSampler<LocalVocabulary, Chips>,
    SelectedOffsets,
) {
    let target_tok: usize = std::env::var("Q27_TARGET_TOK")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(42);
    assert!(target_tok < Vocabulary::SIZE);
    let valid_per_chip = Vocabulary::SIZE / 2;
    let mut lm_scales = vec![0.0_f32; 2 * LocalVocabulary::SIZE];
    for chip in 0..2 {
        let base = chip * LocalVocabulary::SIZE;
        for col in 0..valid_per_chip {
            lm_scales[base + col] = 1.0 / 4096.0;
        }
    }
    let target_chip = target_tok / valid_per_chip;
    let target_local = target_tok % valid_per_chip;
    lm_scales[target_chip * LocalVocabulary::SIZE + target_local] = 2.0 / 4096.0;
    let n = <m![{ Chips }, { grouped::Packets<Hidden, LocalVocabulary> }] as M>::SIZE;
    let codes =
        HostTensor::<f8e4m3, m![{ Chips }, { grouped::Packets<Hidden, LocalVocabulary> }]>::from_vec(
            vec![f8e4m3::from_f32(0.25); n],
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let scales = HostTensor::<f32, m![{ Chips }, LocalVocabulary]>::from_vec(lm_scales)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let lm_proj: Fp8Linear<Hidden, LocalVocabulary> =
        Linear::new(Weight::new(fp8::Rows::new(codes, scales)));
    let ranks = ArgmaxSampler::<LocalVocabulary, Chips>::sharded_ranks_padded(2, Vocabulary::SIZE);
    let indices = HostTensor::<i32, m![{ Chips }, LocalVocabulary]>::from_vec(ranks)
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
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
    (
        RowSelectedLmHead::new(lm_proj),
        ArgmaxSampler::new(indices),
        select_offsets,
    )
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

async fn run_full_step_256(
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
    let final_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let (lm_head, sampler, select_offsets) = upload_sampler_and_offsets(device).await;
    let model = FullStep64L {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        attn_tail,
        final_norm: RmsNorm::new(Weight::new(final_norm_w)),
        final_gather: Gather::default(),
        lm_head,
        sampler,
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

    let scenarios = [
        (
            "FULL_B1_1k",
            1i32,
            build_decode_pages(device, 1, 1024).await,
        ),
        ("FULL_B8_1k", 8, build_decode_pages(device, 8, 1024).await),
        ("FULL_B8_32k", 8, build_decode_pages(device, 8, 32768).await),
        (
            "FULL_B128_1k",
            128,
            build_decode_pages(device, 128, 1024).await,
        ),
        (
            "FULL_B128_4k",
            128,
            build_decode_pages(device, 128, 4096).await,
        ),
        ("FULL_C256_h0", 256, build_chunked_pages(device, 0).await),
        (
            "FULL_C256_h2k",
            256,
            build_chunked_pages(device, 2048).await,
        ),
        (
            "FULL_C256_h4k",
            256,
            build_chunked_pages(device, 4096).await,
        ),
        (
            "FULL_C256_h16k",
            256,
            build_chunked_pages(device, 16384).await,
        ),
        (
            "FULL_MIXED_d32_p224",
            256,
            build_mixed_pages(device, 32, 4096, 2048).await,
        ),
    ];

    for (label, live_n, pages) in scenarios {
        let live_rows = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![live_n; 2])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap()
            .into();
        let mut last = None;
        for _ in 0..warmup {
            spans.lock().unwrap().clear();
            last = Some(
                launch(
                    q27_full_step_64l,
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
        let mut host_us = Vec::with_capacity(iters);
        let mut task_us = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        for iter in 0..iters {
            spans.lock().unwrap().clear();
            let t0 = Instant::now();
            let out = launch(
                q27_full_step_64l,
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
        let host_tokens = last
            .unwrap()
            .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
            .await
            .unwrap()
            .into_vec();
        let valid_tokens = (0..SelectedRows::SIZE)
            .all(|r| (0..Vocabulary::SIZE as i32).contains(&host_tokens[r * 4]));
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
            "{label}_SUMMARY tokens={} valid={} first_tok={} task_2ghz_median_us={} host_median_us={:.2}",
            SelectedRows::SIZE,
            valid_tokens,
            host_tokens[0],
            task_med,
            host_us[host_us.len() / 2]
        );
    }
}

async fn run_full_step_r1024(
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
    let gdn_conv = upload_gdn_conv(device).await;
    let out_proj = upload_fp8::<LocalValWidth, Hidden>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_mlp_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let gdn_gate_up =
        upload_fp8::<Hidden, GateUp<LocalIntermediate>>(device, 0.75, 1.0 / 3072.0).await;
    let gdn_down = upload_fp8::<LocalIntermediate, Hidden>(device, 0.75, 1.0 / 6144.0).await;
    let gdn_next_norm_w = upload::<m![Hidden]>(device, 1.0).await;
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
    let final_norm_w = upload::<m![Hidden]>(device, 1.0).await;
    let (lm_head, sampler, select_offsets) = upload_sampler_and_offsets(device).await;
    let model = FullStep64L1k {
        entry_norm: Quantized(RmsNorm::new(Weight::new(entry_norm_w))),
        gdn,
        attn,
        attn_tail,
        final_norm: RmsNorm::new(Weight::new(final_norm_w)),
        final_gather: Gather::default(),
        lm_head,
        sampler,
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
    let stride = AttnBlocks::BLOCK_STRIDE;
    let rows = LayerRowAxis1k::SIZE;
    let win_n = AttnWindows1k::SIZE;
    let blk_n = BlockIndex::SIZE;
    let windows = rows / Cache::SIZE;
    let table_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex] as M>::SIZE;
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
    let table =
        HostTensor::<i32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, BlockIndex]>::from_vec(
            table_vec,
        )
        .to_hbm(&mut device.pdma)
        .await
        .unwrap();
    let len_elems = <m![{ Chips }, AttnWindows1k, LayerRowAxis1k] as M>::SIZE;
    let mut len_vec = vec![0i32; len_elems];
    let per_chip_l = win_n * rows;
    for chip in 0..2 {
        for w in 0..windows {
            for r in 0..rows {
                let n_blks = if r + 1 > w * Cache::SIZE {
                    ((r + 1) - w * Cache::SIZE)
                        .min(Cache::SIZE)
                        .div_ceil(Block::SIZE) as i32
                } else {
                    0
                };
                len_vec[chip * per_chip_l + w * rows + r] = n_blks;
            }
        }
    }
    let lengths: BlockCounts<LayerRowAxis1k, AttnWindows1k, Chips> =
        HostTensor::<i32, m![{ Chips }, AttnWindows1k, LayerRowAxis1k]>::from_vec(len_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let bias_elems = <m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache] as M>::SIZE;
    let mut bias_vec = vec![f32::NEG_INFINITY; bias_elems];
    let per_chip_b = rows * win_n * Cache::SIZE;
    for chip in 0..2 {
        for r in 0..rows {
            for w in 0..windows {
                let base = chip * per_chip_b + (r * win_n + w) * Cache::SIZE;
                if r + 1 > w * Cache::SIZE {
                    let valid = ((r + 1) - w * Cache::SIZE).min(Cache::SIZE);
                    bias_vec[base..base + valid].fill(0.0);
                }
            }
        }
    }
    let bias =
        HostTensor::<f32, m![{ Chips }, LayerRowAxis1k, AttnWindows1k, Cache]>::from_vec(bias_vec)
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
    let rest = HostTensor::<i32, m![{ Chips }, 1]>::from_vec(vec![(windows - 1) as i32; 2])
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
                q27_full_step_64l_r1024,
                (
                    &mut *device,
                    &model,
                    &mut state,
                    &input,
                    &gates,
                    &rotation,
                    &cache,
                    &pages,
                    &select_offsets,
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
            q27_full_step_64l_r1024,
            (
                &mut *device,
                &model,
                &mut state,
                &input,
                &gates,
                &rotation,
                &cache,
                &pages,
                &select_offsets,
            ),
        )
        .await
        .unwrap();
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        let iter_spans: Vec<NpuSpan> = spans.lock().unwrap().drain(..).collect();
        let t_us = task_us_from_spans(&iter_spans);
        println!(
            "FULL_TTFT_1k_ITER idx={iter} host_us={dt:.2} task_2ghz_us={} spans={}",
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
        write_trace(&format!("{dir}/q27_FULL_TTFT_1k_trace.tsv"), &last_spans);
    }
    let host_tokens = last
        .unwrap()
        .to_host::<m![{ Chips }, SelectedRows, 1 # 4]>(&mut device.pdma)
        .await
        .unwrap()
        .into_vec();
    let valid_tokens =
        (0..SelectedRows::SIZE).all(|r| (0..Vocabulary::SIZE as i32).contains(&host_tokens[r * 4]));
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
        "FULL_TTFT_1k_SUMMARY tokens={} valid={} first_tok={} task_2ghz_median_us={} host_median_us={:.2}",
        SelectedRows::SIZE,
        valid_tokens,
        host_tokens[0],
        task_med,
        host_us[host_us.len() / 2]
    );
}

fn main() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _ = tracing::subscriber::set_global_default(NpuSubscriber {
        spans: spans.clone(),
        next_id: AtomicU64::new(1),
    });
    let mode = std::env::var("Q27_FULL_MODE").unwrap_or_else(|_| "all".to_owned());
    let warmup: usize = std::env::var("WARMUP")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    let iters: usize = std::env::var("ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(10);
    let trace_dir = std::env::var("TRACE_DIR").ok();

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(async move {
        let mut device = Device::new(q27_full_step_64l.topology()).unwrap();
        if mode == "all" || mode == "r256" {
            run_full_step_256(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
        }
        if mode == "all" || mode == "r1024" {
            run_full_step_r1024(&mut device, &spans, warmup, iters, trace_dir.as_deref()).await;
        }
    });
}
