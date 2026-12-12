//! Single-layer DiT-Large BF16 adaptive-norm diffusion block (`Hidden = 1024, Intermediate = 4096,
//! M = 64, ctx = 1024`, DM `LayerNorm` + adaLN-Zero `Modulate`/`GateAdd` + `NewGelu`) `@generated`
//! silicon runner.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::models::diffusion::dit;
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::ops::normalization::LayerNorm;
use furiosa_opt_models::ops::pointwise::activation::NewGelu;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, KvRows, Rows, SelfAttention,
};
use furiosa_opt_models::schedule::diffusion::adaptive::{AdaptiveMlp, AdaptiveMlpOp, ModulateMsa};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderQueries, SpreadActivation,
};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks, KeyValue};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use tracing::field::{Field, Visit};

type DitRows = BlockRows<EncoderHidden>;
type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type PageTable = HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>;
type Queries = EncoderQueries;

#[derive(DeviceSend)]
struct ModFactors {
    scale_msa: DitRows,
    shift_msa: DitRows,
    gate_msa: DitRows,
    scale_mlp: DitRows,
    shift_mlp: DitRows,
    gate_mlp: DitRows,
}

#[derive(Clone, Default)]
struct NpuSpan {
    name: String,
    kind: String,
    pid: u64,
    tid: u64,
    begin: u64,
    end: u64,
}

struct NpuSubscriber {
    spans: Arc<Mutex<Vec<NpuSpan>>>,
    next_id: AtomicU64,
}

impl Visit for NpuSpan {
    fn record_debug(&mut self, f: &Field, v: &dyn std::fmt::Debug) {
        if f.name() == "name" && self.name.is_empty() {
            self.name = format!("{v:?}");
        } else if f.name() == "kind" && self.kind.is_empty() {
            self.kind = format!("{v:?}");
        }
    }

    fn record_i64(&mut self, f: &Field, v: i64) {
        self.record_u64(f, v as u64);
    }

    fn record_str(&mut self, f: &Field, v: &str) {
        match f.name() {
            "name" => self.name = v.to_owned(),
            "kind" => self.kind = v.to_owned(),
            _ => {}
        }
    }

    fn record_u64(&mut self, f: &Field, v: u64) {
        match f.name() {
            "begin_cycle" => self.begin = v,
            "end_cycle" => self.end = v,
            "pid" | "chip" => self.pid = v,
            "tid" | "cluster" => self.tid = v,
            _ => {}
        }
    }
}

impl tracing::Subscriber for NpuSubscriber {
    fn enabled(&self, meta: &tracing::Metadata<'_>) -> bool {
        meta.target() == "span::npu"
    }

    fn enter(&self, _: &tracing::span::Id) {}
    fn event(&self, _: &tracing::Event<'_>) {}
    fn exit(&self, _: &tracing::span::Id) {}

    fn new_span(&self, attrs: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        if attrs.metadata().target() == "span::npu" {
            let mut sp = NpuSpan::default();
            attrs.record(&mut sp);
            if let Ok(mut g) = self.spans.lock() {
                g.push(sp);
            }
        }
        tracing::span::Id::from_u64(self.next_id.fetch_add(1, Ordering::Relaxed))
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}
    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}
}

fn fill_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
    let (mut tile, mut st) = ([bf16::from_f32(0.0); 4096], seed | 1);
    for slot in &mut tile {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        *slot = bf16::from_f32((((st & 0xFFFF) as f32 / 32768.0) - 1.0) * scale);
    }
    (0..len)
        .map(|i| tile[(i ^ (i >> 12).wrapping_mul(31)) & 4095])
        .collect()
}

async fn layer_norm(device: &mut Device, seed: u64) -> EncoderLayerNorm {
    let weight: Vec<bf16> = fill_bf16(Hidden::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect();
    let bias = fill_bf16(Hidden::SIZE, seed ^ 0x55, 0.05);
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

async fn matrix<Out: AxisName, In: AxisName>(
    device: &mut Device,
    seed: u64,
) -> Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()> {
    let w = HostTensor::<bf16, m![Out, In]>::from_vec(fill_bf16(Out::SIZE * In::SIZE, seed, 0.02))
        .to_hbm::<Chip, m![Out, In]>(&mut device.pdma)
        .await
        .expect("upload matrix");
    Affine::new(w, ())
}

async fn modulation(device: &mut Device, seed: u64, offset: f32, scale: f32) -> DitRows {
    let vals: Vec<bf16> = fill_bf16(Rows::SIZE * Hidden::SIZE, seed, scale)
        .into_iter()
        .map(|v| bf16::from_f32(offset + v.to_f32()))
        .collect();
    HostTensor::<bf16, m![Rows, Hidden]>::from_vec(vals)
        .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("upload modulation")
}

#[device(chip = 1)]
fn run_dit_block(
    device: &mut Device,
    block: &dit::Block,
    input: &DitRows,
    mods: &ModFactors,
    kv_blocks: &Blocks<KvHeads, Head>,
    table: &PageTable,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    live: &Value,
    k_out: &mut KvRows<KvWidth>,
    v_out: &mut KvRows<KvWidth>,
) -> DitRows {
    let mut state = dit::BlockState {
        attn: BlockState {
            paged: gqa::Paged {
                blocks: kv_blocks,
                table,
                lengths,
            },
            bias,
            rest,
            k_out,
            v_out,
        },
        scale_msa: &mods.scale_msa,
        shift_msa: &mods.shift_msa,
        gate_msa: &mods.gate_msa,
        scale_mlp: &mods.scale_mlp,
        shift_mlp: &mods.shift_mlp,
        gate_mlp: &mods.gate_mlp,
    };
    block.forward_scheduled(device, &mut state, input, live)
}

fn write_bf16_bin(path: &Path, values: &[bf16]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    File::create(path)
        .expect("create dump")
        .write_all(&bytes)
        .expect("write dump");
}

#[tokio::test(flavor = "current_thread")]
async fn dit_large_generated_adaptive_block_m64_ctx1k() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let block = dit::Block {
        stage_in: Default::default(),
        norm1: layer_norm(&mut device, 0x111).await,
        attend: ModulateMsa,
        self_attn: SelfAttention::<Hidden, Queries, KvWidth, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvWidth, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvWidth, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        mlp: AdaptiveMlp {
            norm: layer_norm(&mut device, 0x311).await,
            up_proj: matrix::<Intermediate, Hidden>(&mut device, 0x411).await,
            act: SpreadActivation(NewGelu),
            down_proj: matrix::<Hidden, Intermediate>(&mut device, 0x412).await,
            attend: AdaptiveMlpOp,
        },
        stage_out: Default::default(),
    };
    let mods = ModFactors {
        scale_msa: modulation(&mut device, 0x701, 1.0, 0.1).await,
        shift_msa: modulation(&mut device, 0x702, 0.0, 0.05).await,
        gate_msa: modulation(&mut device, 0x703, 0.5, 0.1).await,
        scale_mlp: modulation(&mut device, 0x704, 1.0, 0.1).await,
        shift_mlp: modulation(&mut device, 0x705, 0.0, 0.05).await,
        gate_mlp: modulation(&mut device, 0x706, 0.5, 0.1).await,
    };
    let input = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(fill_bf16(
        Rows::SIZE * Hidden::SIZE,
        0x511,
        0.5,
    ))
    .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
    .await
    .expect("upload input");
    let env_u = |k: &str, default: usize| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let live_rows = env_u("DIT_LIVE", 64).min(Rows::SIZE);
    let windows = env_u("DIT_WINDOWS", 2).clamp(1, ContextWindows::SIZE);
    let active_blocks = windows * Cache::SIZE / KvBlock::SIZE;
    let (warmup, iters) = (env_u("DIT_WARMUP", 1), env_u("DIT_ITERS", 1));

    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let kv_buf = HbmBuffer::alloc(&device, active_blocks * stride).expect("alloc KV HBM");
    let mut kv_blocks = Blocks::<KvHeads, Head>::from_buffers([kv_buf]).expect("wrap KV blocks");
    for b in 0..active_blocks {
        let vals = fill_bf16(stride / size_of::<bf16>(), 0x610 + b as u64, 0.125);
        HostTensor::<bf16, m![KvBlock, KeyValue, KvHeads, Head]>::from_vec(vals)
            .to_hbm(&mut device.pdma)
            .output(&mut kv_blocks.tokens[b])
            .await
            .expect("upload KV");
    }
    let mut table_vals = vec![0i32; Rows::SIZE * ContextWindows::SIZE * BlockIndex::SIZE];
    let mut length_vals = vec![0i32; ContextWindows::SIZE * Rows::SIZE];
    let mut bias_vals = vec![f32::NEG_INFINITY; Rows::SIZE * ContextWindows::SIZE * Cache::SIZE];
    for r in 0..live_rows {
        for w in 0..windows {
            length_vals[w * Rows::SIZE + r] = BlockIndex::SIZE as i32;
            let t_base = (r * ContextWindows::SIZE + w) * BlockIndex::SIZE;
            for b in 0..BlockIndex::SIZE {
                let i = w * BlockIndex::SIZE + b;
                table_vals[t_base + b] =
                    ((i + r) % active_blocks) as i32 * Blocks::<KvHeads, Head>::BLOCK_STRIDE;
            }
            let b_base = (r * ContextWindows::SIZE + w) * Cache::SIZE;
            for t in 0..Cache::SIZE {
                bias_vals[b_base + t] = 0.0;
            }
        }
    }
    let table = HostTensor::<i32, m![Rows, ContextWindows, BlockIndex]>::from_vec(table_vals)
        .to_hbm::<Chip, m![Rows, ContextWindows, BlockIndex]>(&mut device.pdma)
        .await
        .expect("upload table");
    let lengths = HostTensor::<i32, m![ContextWindows, Rows]>::from_vec(length_vals)
        .to_hbm::<Chip, m![ContextWindows, Rows]>(&mut device.pdma)
        .await
        .expect("upload lengths");
    let bias = HostTensor::<f32, m![Rows, ContextWindows, Cache]>::from_vec(bias_vals)
        .to_hbm::<Chip, m![Rows, ContextWindows, Cache]>(&mut device.pdma)
        .await
        .expect("upload bias");
    let rest = HostTensor::<i32, m![1]>::from_vec(vec![(windows - 1) as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload rest");
    let mut k_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc k");
    let mut v_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc v");

    let (mut host_ms, mut task_ms, mut last_spans, mut last_out) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
        None,
    );
    let live = HostTensor::<i32, m![1]>::from_vec(vec![live_rows as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload live");
    for step in 0..warmup + iters {
        spans.lock().expect("lock").clear();
        let t0 = Instant::now();
        let out = launch(
            run_dit_block,
            (
                &mut device,
                &block,
                &input,
                &mods,
                &kv_blocks,
                &table,
                &lengths,
                &bias,
                &rest,
                &live,
                &mut k_out,
                &mut v_out,
            ),
        )
        .await
        .expect("launch");
        if step >= warmup {
            host_ms.push(t0.elapsed().as_secs_f64() * 1e3);
            let cap = spans.lock().expect("lock").clone();
            let cyc = cap
                .iter()
                .filter(|s| s.name == "Task")
                .map(|s| s.end.saturating_sub(s.begin))
                .max()
                .unwrap_or(0);
            task_ms.push(cyc as f64 / 2e6);
            if step + 1 == warmup + iters {
                last_spans = cap;
            }
        }
        last_out = Some(out);
    }
    let out_h = last_out
        .expect("out")
        .to_host::<m![Rows, Hidden]>(&mut device.pdma)
        .await
        .expect("h")
        .into_vec();
    let k_h = k_out
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("k")
        .into_vec();
    let v_h = v_out
        .to_host::<m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("v")
        .into_vec();
    let out_live = &out_h[..live_rows * Hidden::SIZE];
    let k_live = &k_h[..live_rows * KvWidth::SIZE];
    let v_live = &v_h[..live_rows * KvWidth::SIZE];
    assert!(
        out_live
            .iter()
            .chain(k_live)
            .chain(v_live)
            .all(|v| v.to_f32().is_finite())
    );
    let l2: f64 = out_live
        .iter()
        .map(|v| f64::from(v.to_f32()).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(l2 > 1.0, "non-trivial output norm expected, got {l2}");
    eprintln!(
        "DIT_ABBA_SUMMARY live={live_rows} ctx={} host_ms={host_ms:?} task_ms={task_ms:?} spans={} out_l2={l2:.6}",
        windows * Cache::SIZE,
        last_spans.len()
    );
    if let Ok(dump) = std::env::var("DIT_DUMP_DIR") {
        let dir = Path::new(&dump);
        fs::create_dir_all(dir).expect("mkdir");
        write_bf16_bin(&dir.join("out_hidden.bin"), out_live);
        write_bf16_bin(&dir.join("out_k.bin"), k_live);
        write_bf16_bin(&dir.join("out_v.bin"), v_live);
        let mut f = File::create(dir.join("spans.tsv")).expect("spans");
        writeln!(f, "name\tkind\tpid\ttid\tbegin\tend\tdur_us").expect("hdr");
        for s in &last_spans {
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{:.3}",
                s.name,
                s.kind,
                s.pid,
                s.tid,
                s.begin,
                s.end,
                s.end.saturating_sub(s.begin) as f64 / 2e3
            )
            .expect("row");
        }
        writeln!(
            File::create(dir.join("timing.json")).expect("timing"),
            "{{\"host_ms\":{host_ms:?},\"task_ms\":{task_ms:?},\"out_l2\":{l2:.8},\"span_count\":{}}}",
            last_spans.len()
        )
        .expect("t");
    }
}
