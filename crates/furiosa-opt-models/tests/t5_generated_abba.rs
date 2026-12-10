//! Single-layer T5-Large BF16 cross-attention encoder-decoder block (`Hidden = 1024,
//! Intermediate = 4096, M = 64, self_ctx = 1024, cross_ctx = 1024`) `@generated` silicon runner.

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
use furiosa_opt_models::models::encoder_decoder::t5;
use furiosa_opt_models::ops::attention::gqa::{self, Cache};
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::ops::normalization::RmsNorm;
use furiosa_opt_models::ops::pointwise::activation::Relu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, BlockState, ContextWindows, KvRows, Rows, SelfAttention,
};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderMlp, EncoderQueries,
    SpreadActivation,
};
use furiosa_opt_models::schedule::encoder_decoder::{CrossAttention, CrossDecoderLayerState};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks, KeyValue};
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::{HbmBuffer, launch};
use tracing::field::{Field, Visit};

const KV_BLOCKS: usize = ContextWindows::SIZE * Cache::SIZE / KvBlock::SIZE;
const T5_EPSILON: usize = 1e-6_f32.to_bits() as usize;

type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type Queries = EncoderQueries;
type T5Rows = BlockRows<Hidden>;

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

async fn norm(device: &mut Device, seed: u64) -> RmsNorm<Hidden, T5_EPSILON, Chip> {
    let vals: Vec<bf16> = fill_bf16(Hidden::SIZE, seed, 0.25)
        .into_iter()
        .map(|v| bf16::from_f32(1.0 + v.to_f32()))
        .collect();
    let w = HostTensor::<bf16, m![Hidden]>::from_vec(vals)
        .to_hbm::<Chip, m![Hidden]>(&mut device.pdma)
        .await
        .expect("upload norm");
    RmsNorm::new(Weight::new(w))
}

#[device(chip = 1)]
fn run_t5_block(
    device: &mut Device,
    block: &t5::Block,
    input: &T5Rows,
    self_kv: &Blocks<KvHeads, Head>,
    cross_kv: &Blocks<KvHeads, Head>,
    table: &HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    k_out: &mut KvRows<KvWidth>,
    v_out: &mut KvRows<KvWidth>,
    cross_k_out: &mut KvRows<KvWidth>,
    cross_v_out: &mut KvRows<KvWidth>,
) -> T5Rows {
    let mut state = CrossDecoderLayerState {
        self_state: BlockState {
            paged: gqa::Paged {
                blocks: self_kv,
                table,
                lengths,
            },
            bias,
            rest,
            k_out,
            v_out,
        },
        cross_state: BlockState {
            paged: gqa::Paged {
                blocks: cross_kv,
                table,
                lengths,
            },
            bias,
            rest,
            k_out: cross_k_out,
            v_out: cross_v_out,
        },
    };
    block.forward_scheduled(device, &mut state, input)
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

async fn upload_kv(device: &mut Device, seed: u64) -> Blocks<KvHeads, Head> {
    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let kv_buf = HbmBuffer::alloc(device, KV_BLOCKS * stride).expect("alloc KV HBM");
    let mut kv_blocks = Blocks::<KvHeads, Head>::from_buffers([kv_buf]).expect("wrap KV blocks");
    for b in 0..KV_BLOCKS {
        let vals = fill_bf16(stride / size_of::<bf16>(), seed + b as u64, 0.125);
        HostTensor::<bf16, m![KvBlock, KeyValue, KvHeads, Head]>::from_vec(vals)
            .to_hbm(&mut device.pdma)
            .output(&mut kv_blocks.tokens[b])
            .await
            .expect("upload KV");
    }
    kv_blocks
}

#[tokio::test(flavor = "current_thread")]
async fn t5_large_generated_cross_decoder_block_m64_ctx1k() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let block = t5::Block {
        stage_in: Default::default(),
        norm1: norm(&mut device, 0x111).await,
        self_attn: SelfAttention::<Hidden, Queries, KvWidth, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvWidth, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvWidth, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        self_add: Add,
        norm2: norm(&mut device, 0x222).await,
        cross_attn: CrossAttention {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x231).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x234).await,
        },
        cross_add: Add,
        norm3: norm(&mut device, 0x311).await,
        mlp: EncoderMlp {
            up_proj: matrix::<Intermediate, Hidden>(&mut device, 0x411).await,
            act: SpreadActivation(Relu),
            down_proj: matrix::<Hidden, Intermediate>(&mut device, 0x412).await,
        },
        mlp_add: Add,
        stage_out: Default::default(),
    };
    let input = HostTensor::<bf16, m![Rows, Hidden]>::from_vec(fill_bf16(
        Rows::SIZE * Hidden::SIZE,
        0x511,
        0.5,
    ))
    .to_hbm::<Chip, m![Rows, Hidden]>(&mut device.pdma)
    .await
    .expect("upload input");
    let self_kv = upload_kv(&mut device, 0x610).await;
    let cross_kv = upload_kv(&mut device, 0x710).await;
    let table_vals: Vec<i32> = (0..Rows::SIZE)
        .flat_map(|r| {
            (0..ContextWindows::SIZE * BlockIndex::SIZE)
                .map(move |i| ((i + r) % KV_BLOCKS) as i32 * Blocks::<KvHeads, Head>::BLOCK_STRIDE)
        })
        .collect();
    let table = HostTensor::<i32, m![Rows, ContextWindows, BlockIndex]>::from_vec(table_vals)
        .to_hbm::<Chip, m![Rows, ContextWindows, BlockIndex]>(&mut device.pdma)
        .await
        .expect("upload table");
    let lengths = HostTensor::<i32, m![ContextWindows, Rows]>::from_vec(vec![
        BlockIndex::SIZE
            as i32;
        ContextWindows::SIZE
            * Rows::SIZE
    ])
    .to_hbm::<Chip, m![ContextWindows, Rows]>(&mut device.pdma)
    .await
    .expect("upload lengths");
    let bias = HostTensor::<f32, m![Rows, ContextWindows, Cache]>::from_vec(vec![
        0.0f32;
        Rows::SIZE * ContextWindows::SIZE
            * Cache::SIZE
    ])
    .to_hbm::<Chip, m![Rows, ContextWindows, Cache]>(&mut device.pdma)
    .await
    .expect("upload bias");
    let rest = HostTensor::<i32, m![1]>::from_vec(vec![(ContextWindows::SIZE - 1) as i32])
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
    let mut cross_k_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc ck");
    let mut cross_v_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc cv");

    let env_u = |k: &str| {
        std::env::var(k)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1)
    };
    let (warmup, iters) = (env_u("T5_WARMUP"), env_u("T5_ITERS"));
    let (mut host_ms, mut task_ms, mut last_spans, mut last_out) = (
        Vec::with_capacity(iters),
        Vec::with_capacity(iters),
        Vec::new(),
        None,
    );
    for step in 0..warmup + iters {
        spans.lock().expect("lock").clear();
        let t0 = Instant::now();
        let out = launch(
            run_t5_block,
            (
                &mut device,
                &block,
                &input,
                &self_kv,
                &cross_kv,
                &table,
                &lengths,
                &bias,
                &rest,
                &mut k_out,
                &mut v_out,
                &mut cross_k_out,
                &mut cross_v_out,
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
    assert!(
        out_h
            .iter()
            .chain(&k_h)
            .chain(&v_h)
            .all(|v| v.to_f32().is_finite())
    );
    let l2: f64 = out_h
        .iter()
        .map(|v| f64::from(v.to_f32()).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(l2 > 1.0, "non-trivial output norm expected, got {l2}");
    eprintln!(
        "T5_ABBA_SUMMARY host_ms={host_ms:?} task_ms={task_ms:?} spans={} out_l2={l2:.6}",
        last_spans.len()
    );
    if let Ok(dump) = std::env::var("T5_DUMP_DIR") {
        let dir = Path::new(&dump);
        fs::create_dir_all(dir).expect("mkdir");
        write_bf16_bin(&dir.join("out_hidden.bin"), &out_h);
        write_bf16_bin(&dir.join("out_k.bin"), &k_h);
        write_bf16_bin(&dir.join("out_v.bin"), &v_h);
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
