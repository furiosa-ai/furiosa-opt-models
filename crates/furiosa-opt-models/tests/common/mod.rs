use std::fs::{self, File};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::ops::attention::gqa::Cache;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::linear::Affine;
use furiosa_opt_models::schedule::decoder::block::{AttentionBias, ContextWindows, Rows};
use furiosa_opt_models::tensor::cache::{Block as KvBlock, Blocks, KeyValue};
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::HbmBuffer;
use tracing::field::{Field, Visit};

pub const POOL_BLOCKS: usize = 2048;

#[derive(Clone, Default)]
pub struct NpuSpan {
    pub name: String,
    pub kind: String,
    pub pid: u64,
    pub tid: u64,
    pub begin: u64,
    pub end: u64,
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

pub struct NpuSubscriber {
    pub spans: Arc<Mutex<Vec<NpuSpan>>>,
    pub next_id: AtomicU64,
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

pub fn fill_bf16(len: usize, seed: u64, scale: f32) -> Vec<bf16> {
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

pub async fn matrix<Out: AxisName, In: AxisName>(
    device: &mut Device,
    seed: u64,
) -> Affine<HbmTensor<bf16, Chip, m![Out, In]>, ()> {
    let w = HostTensor::<bf16, m![Out, In]>::from_vec(fill_bf16(Out::SIZE * In::SIZE, seed, 0.02))
        .to_hbm::<Chip, m![Out, In]>(&mut device.pdma)
        .await
        .expect("upload matrix");
    Affine::new(w, ())
}

pub async fn upload_kv_pool(device: &mut Device, seed: u64) -> Blocks<KvHeads, Head> {
    let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE as usize;
    let kv_buf = HbmBuffer::alloc(device, POOL_BLOCKS * stride).expect("alloc KV HBM");
    let mut kv_blocks = Blocks::<KvHeads, Head>::from_buffers([kv_buf]).expect("wrap KV blocks");
    let elems = stride / size_of::<bf16>();
    for b in 0..POOL_BLOCKS {
        let vals = fill_bf16(elems, seed + b as u64, 0.125);
        HostTensor::<bf16, m![KvBlock, KeyValue, KvHeads, Head]>::from_vec(vals)
            .to_hbm(&mut device.pdma)
            .output(&mut kv_blocks.tokens[b])
            .await
            .expect("upload KV");
    }
    kv_blocks
}

#[derive(Clone, Copy)]
pub enum ScenarioKind {
    Decode {
        batch: usize,
        ctx: usize,
    },
    ChunkedPrefill {
        prefix: usize,
        chunk: usize,
    },
    Mixed {
        decode: usize,
        prefill: usize,
        ctx: usize,
    },
    Bidirectional {
        seq: usize,
    },
}

#[derive(Clone, Copy)]
pub struct Scenario {
    pub name: &'static str,
    pub kind: ScenarioKind,
}

impl Scenario {
    pub fn live_rows(self) -> usize {
        match self.kind {
            ScenarioKind::Decode { batch, .. } => batch,
            ScenarioKind::ChunkedPrefill { chunk, .. } => chunk,
            ScenarioKind::Mixed {
                decode, prefill, ..
            } => decode + prefill,
            ScenarioKind::Bidirectional { seq } => seq,
        }
    }

    pub fn rest(self) -> usize {
        let max_len = match self.kind {
            ScenarioKind::Decode { ctx, .. } => ctx,
            ScenarioKind::ChunkedPrefill { prefix, chunk } => prefix + chunk,
            ScenarioKind::Mixed { prefill, ctx, .. } => ctx + prefill,
            ScenarioKind::Bidirectional { seq } => seq,
        };
        max_len.div_ceil(Cache::SIZE).saturating_sub(1)
    }

    pub fn build_host(self) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let stride = Blocks::<KvHeads, Head>::BLOCK_STRIDE;
        let wins = ContextWindows::SIZE;
        let bidx = BlockIndex::SIZE;
        let cache = Cache::SIZE;
        let rows = Rows::SIZE;
        let rest = self.rest();

        let mut table = vec![0i32; rows * wins * bidx];
        let mut lengths = vec![0i32; wins * rows];
        let mut bias = vec![f32::NEG_INFINITY; rows * wins * cache];

        for r in 0..rows {
            for w in 0..=rest {
                let (vis_in_win, distinct_row) = match self.kind {
                    ScenarioKind::Decode { batch, ctx } => {
                        let vis = if r < batch {
                            ctx.saturating_sub(w * cache).min(cache)
                        } else {
                            0
                        };
                        (vis, true)
                    }
                    ScenarioKind::ChunkedPrefill { prefix, chunk } => {
                        let total = if r < chunk { prefix + r + 1 } else { 0 };
                        (total.saturating_sub(w * cache).min(cache), false)
                    }
                    ScenarioKind::Mixed {
                        decode,
                        prefill,
                        ctx,
                    } => {
                        if r < decode {
                            (ctx.saturating_sub(w * cache).min(cache), true)
                        } else if r < decode + prefill {
                            let p = r - decode;
                            let total = ctx + p + 1;
                            (total.saturating_sub(w * cache).min(cache), false)
                        } else {
                            (0, false)
                        }
                    }
                    ScenarioKind::Bidirectional { seq } => {
                        let vis = if r < seq {
                            seq.saturating_sub(w * cache).min(cache)
                        } else {
                            0
                        };
                        (vis, false)
                    }
                };

                lengths[w * rows + r] = vis_in_win.div_ceil(KvBlock::SIZE) as i32;
                let t_base = (r * wins + w) * bidx;
                for b in 0..bidx {
                    let blk = if distinct_row {
                        (w * bidx + b + r * 37) % POOL_BLOCKS
                    } else {
                        (w * bidx + b) % POOL_BLOCKS
                    };
                    table[t_base + b] = blk as i32 * stride;
                }
                let b_base = (r * wins + w) * cache;
                for t in 0..vis_in_win {
                    bias[b_base + t] = 0.0;
                }
            }
        }
        (table, lengths, bias)
    }
}

pub const DECODER_SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "B1@1k",
        kind: ScenarioKind::Decode {
            batch: 1,
            ctx: 1024,
        },
    },
    Scenario {
        name: "B1@32k",
        kind: ScenarioKind::Decode {
            batch: 1,
            ctx: 32768,
        },
    },
    Scenario {
        name: "B32@1k",
        kind: ScenarioKind::Decode {
            batch: 32,
            ctx: 1024,
        },
    },
    Scenario {
        name: "B128@1k",
        kind: ScenarioKind::Decode {
            batch: 128,
            ctx: 1024,
        },
    },
    Scenario {
        name: "B128@4k",
        kind: ScenarioKind::Decode {
            batch: 128,
            ctx: 4096,
        },
    },
    Scenario {
        name: "Prefill_C256@h0",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 0,
            chunk: 256,
        },
    },
    Scenario {
        name: "Prefill_C256@h256",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 256,
            chunk: 256,
        },
    },
    Scenario {
        name: "Prefill_C256@h512",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 512,
            chunk: 256,
        },
    },
    Scenario {
        name: "Prefill_C256@h768",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 768,
            chunk: 256,
        },
    },
    Scenario {
        name: "Chunked_C256@h1k",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 1024,
            chunk: 256,
        },
    },
    Scenario {
        name: "Chunked_C256@h2k",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 2048,
            chunk: 256,
        },
    },
    Scenario {
        name: "Chunked_C256@h4k",
        kind: ScenarioKind::ChunkedPrefill {
            prefix: 4096,
            chunk: 256,
        },
    },
    Scenario {
        name: "Mixed_d32+p224@1k",
        kind: ScenarioKind::Mixed {
            decode: 32,
            prefill: 224,
            ctx: 1024,
        },
    },
];

pub const NON_DECODER_SCENARIOS: &[Scenario] = &[
    Scenario {
        name: "M1",
        kind: ScenarioKind::Bidirectional { seq: 1 },
    },
    Scenario {
        name: "M32",
        kind: ScenarioKind::Bidirectional { seq: 32 },
    },
    Scenario {
        name: "M64",
        kind: ScenarioKind::Bidirectional { seq: 64 },
    },
    Scenario {
        name: "M128",
        kind: ScenarioKind::Bidirectional { seq: 128 },
    },
    Scenario {
        name: "M256",
        kind: ScenarioKind::Bidirectional { seq: 256 },
    },
];

pub async fn upload_scenario(
    device: &mut Device,
    scenario: Scenario,
    override_live: Option<usize>,
) -> (
    HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>,
    BlockCounts<Rows, ContextWindows>,
    AttentionBias,
    Value,
    Value,
) {
    let (table_v, lengths_v, bias_v) = scenario.build_host();
    let table = HostTensor::<i32, m![Rows, ContextWindows, BlockIndex]>::from_vec(table_v)
        .to_hbm::<Chip, m![Rows, ContextWindows, BlockIndex]>(&mut device.pdma)
        .await
        .expect("upload table");
    let lengths = HostTensor::<i32, m![ContextWindows, Rows]>::from_vec(lengths_v)
        .to_hbm::<Chip, m![ContextWindows, Rows]>(&mut device.pdma)
        .await
        .expect("upload lengths");
    let bias = HostTensor::<f32, m![Rows, ContextWindows, Cache]>::from_vec(bias_v)
        .to_hbm::<Chip, m![Rows, ContextWindows, Cache]>(&mut device.pdma)
        .await
        .expect("upload bias");
    let rest = HostTensor::<i32, m![1]>::from_vec(vec![scenario.rest() as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload rest");
    let live_val = override_live.unwrap_or_else(|| scenario.live_rows());
    let live = HostTensor::<i32, m![1]>::from_vec(vec![live_val as i32])
        .to_hbm::<Chip, m![1]>(&mut device.pdma)
        .await
        .expect("upload live");
    (table, lengths, bias, rest, live)
}

pub fn median(vals: &[f64]) -> f64 {
    let mut s = vals.to_vec();
    s.sort_by(|a, b| a.total_cmp(b));
    let n = s.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

pub fn write_bf16_bin(path: &Path, values: &[bf16]) {
    let bytes: Vec<u8> = values
        .iter()
        .flat_map(|v| v.to_bits().to_le_bytes())
        .collect();
    File::create(path)
        .expect("create dump")
        .write_all(&bytes)
        .expect("write dump");
}

pub fn dump_scenario(
    dump_root: &str,
    scenario: Scenario,
    hidden_width: usize,
    kv_width: usize,
    out_h: &[bf16],
    k_h: &[bf16],
    v_h: &[bf16],
    host_ms: &[f64],
    task_ms: &[f64],
    task_cycles: &[u64],
    last_spans: &[NpuSpan],
) {
    let live = scenario.live_rows();
    let live_out = &out_h[..live * hidden_width];
    let live_k = &k_h[..live * kv_width];
    let live_v = &v_h[..live * kv_width];
    assert!(
        live_out
            .iter()
            .chain(live_k)
            .chain(live_v)
            .all(|v| v.to_f32().is_finite()),
        "non-finite output in scenario {}",
        scenario.name
    );
    let l2: f64 = live_out
        .iter()
        .map(|v| f64::from(v.to_f32()).powi(2))
        .sum::<f64>()
        .sqrt();
    assert!(l2 > 0.1, "trivial output norm {l2} in {}", scenario.name);

    let med_task = median(task_ms);
    let med_host = median(host_ms);
    eprintln!(
        "SWEEP_SCENARIO name={} live={} rest={} task_med_ms={:.4} host_med_ms={:.4} out_l2={:.6} spans={} task_ms={:?}",
        scenario.name,
        live,
        scenario.rest(),
        med_task,
        med_host,
        l2,
        last_spans.len(),
        task_ms,
    );

    if dump_root.is_empty() {
        return;
    }
    let dir = Path::new(dump_root).join(scenario.name);
    fs::create_dir_all(&dir).expect("mkdir");
    write_bf16_bin(&dir.join("out_hidden.bin"), live_out);
    write_bf16_bin(&dir.join("out_k.bin"), live_k);
    write_bf16_bin(&dir.join("out_v.bin"), live_v);
    let mut f = File::create(dir.join("spans.tsv")).expect("spans");
    writeln!(f, "name\tkind\tpid\ttid\tbegin\tend\tdur_us").expect("hdr");
    for s in last_spans {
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
        "{{\"name\":\"{}\",\"live\":{},\"rest\":{},\"task_med_ms\":{:.6},\"host_med_ms\":{:.6},\"task_ms\":{:?},\"task_cycles\":{:?},\"host_ms\":{:?},\"out_l2\":{:.8},\"span_count\":{}}}",
        scenario.name,
        live,
        scenario.rest(),
        med_task,
        med_host,
        task_ms,
        task_cycles,
        host_ms,
        l2,
        last_spans.len(),
    )
    .expect("timing json");
}

pub fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

pub fn env_opt_usize(key: &str) -> Option<usize> {
    std::env::var(key).ok().and_then(|v| v.parse().ok())
}
