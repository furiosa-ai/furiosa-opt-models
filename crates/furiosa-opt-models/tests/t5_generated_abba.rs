//! Single-layer T5-Large BF16 bucket-free cross-decoder block (`Rows<256>`) sequence sweep runner.

#![feature(register_tool)]
#![feature(proc_macro_hygiene)]
#![register_tool(furiosa_opt)]

mod common;

use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use common::{
    NON_DECODER_SCENARIOS, NpuSpan, NpuSubscriber, dump_scenario, env_opt_usize, env_usize,
    fill_bf16, matrix, upload_kv_pool, upload_scenario,
};
use furiosa_opt_models::models::decoder::attention::{Head, KvHeads};
use furiosa_opt_models::models::encoder_decoder::t5;
use furiosa_opt_models::ops::attention::gqa;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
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
use furiosa_opt_models::tensor::cache::Blocks;
use furiosa_opt_models::tensor::form::Weight;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

const T5_EPSILON: usize = 1e-6_f32.to_bits() as usize;
type T5Rows = BlockRows<EncoderHidden>;
type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type Queries = EncoderQueries;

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
    live: &Value,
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
    block.forward_scheduled(device, &mut state, input, live)
}

#[tokio::test(flavor = "current_thread")]
async fn t5_large_sequence_sweep() {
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
        attn_add: Add,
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
    let self_kv = upload_kv_pool(&mut device, 0x610).await;
    let cross_kv = upload_kv_pool(&mut device, 0x710).await;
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

    let warmup = env_usize("SWEEP_WARMUP", 2);
    let iters = env_usize("SWEEP_ITERS", 8);
    let force_live = env_opt_usize("SWEEP_FORCE_LIVE");
    let dump_root = std::env::var("SWEEP_DUMP_DIR").unwrap_or_default();

    for &scenario in NON_DECODER_SCENARIOS {
        let (table, lengths, bias, rest, live) =
            upload_scenario(&mut device, scenario, force_live).await;
        let mut host_ms = Vec::with_capacity(iters);
        let mut task_ms = Vec::with_capacity(iters);
        let mut task_cycles = Vec::with_capacity(iters);
        let mut last_spans = Vec::new();
        let mut last_out = None;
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
                    &live,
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
                task_cycles.push(cyc);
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
        dump_scenario(
            &dump_root,
            scenario,
            Hidden::SIZE,
            KvWidth::SIZE,
            &out_h,
            &k_h,
            &v_h,
            &host_ms,
            &task_ms,
            &task_cycles,
            &last_spans,
        );
    }
}
