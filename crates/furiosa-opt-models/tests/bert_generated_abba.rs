//! Single-layer BERT-Large BF16 bucket-free post-norm encoder block (`Rows<256>`) sequence sweep runner.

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
use furiosa_opt_models::models::encoder::bert;
use furiosa_opt_models::ops::attention::gqa;
use furiosa_opt_models::ops::index::table::{BlockCounts, BlockIndex};
use furiosa_opt_models::ops::normalization::LayerNorm;
use furiosa_opt_models::ops::pointwise::activation::Gelu;
use furiosa_opt_models::ops::pointwise::add::Add;
use furiosa_opt_models::schedule::decoder::block::{
    AttentionBias, BlockRows, ContextWindows, KvRows, Rows, SelfAttention,
};
use furiosa_opt_models::schedule::encoder::{
    EncoderGroups, EncoderHidden, EncoderIntermediate, EncoderKvWidth, EncoderLayerNorm,
    EncoderMlp, EncoderQueries, EncoderState, SpreadActivation,
};
use furiosa_opt_models::tensor::cache::Blocks;
use furiosa_opt_models::tensor::parallel::Chip;
use furiosa_opt_models::tensor::scalar::Value;
use furiosa_opt_std::prelude::*;
use furiosa_opt_std::runtime::launch;

type BertRows = BlockRows<EncoderHidden>;
type Hidden = EncoderHidden;
type Intermediate = EncoderIntermediate;
type KvWidth = EncoderKvWidth;
type Queries = EncoderQueries;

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

#[device(chip = 1)]
fn run_bert_block(
    device: &mut Device,
    block: &bert::Block,
    input: &BertRows,
    kv_blocks: &Blocks<KvHeads, Head>,
    table: &HbmTensor<i32, Chip, m![Rows, ContextWindows, BlockIndex]>,
    lengths: &BlockCounts<Rows, ContextWindows>,
    bias: &AttentionBias,
    rest: &Value,
    live: &Value,
    k_out: &mut KvRows<KvWidth>,
    v_out: &mut KvRows<KvWidth>,
) -> BertRows {
    let mut state = EncoderState {
        paged: gqa::Paged {
            blocks: kv_blocks,
            table,
            lengths,
        },
        bias,
        rest,
        k_out,
        v_out,
    };
    block.forward_scheduled(device, &mut state, input, live)
}

#[tokio::test(flavor = "current_thread")]
async fn bert_large_sequence_sweep() {
    let spans = Arc::new(Mutex::new(Vec::<NpuSpan>::new()));
    let _guard = tracing::subscriber::set_default(NpuSubscriber {
        spans: Arc::clone(&spans),
        next_id: AtomicU64::new(1),
    });
    let mut device = Device::new(Topology { chips: 1, pes: 8 }).expect("open 1-chip RNGD");
    let block = bert::Block {
        stage_in: Default::default(),
        self_attn: SelfAttention::<Hidden, Queries, KvWidth, EncoderGroups> {
            q_proj: matrix::<Queries, Hidden>(&mut device, 0x211).await,
            k_proj: matrix::<KvWidth, Hidden>(&mut device, 0x212).await,
            v_proj: matrix::<KvWidth, Hidden>(&mut device, 0x213).await,
            attend: Default::default(),
            o_proj: matrix::<Hidden, Queries>(&mut device, 0x214).await,
        },
        attn_add: Add,
        attn_norm: layer_norm(&mut device, 0x111).await,
        mlp: EncoderMlp {
            up_proj: matrix::<Intermediate, Hidden>(&mut device, 0x411).await,
            act: SpreadActivation(Gelu),
            down_proj: matrix::<Hidden, Intermediate>(&mut device, 0x412).await,
        },
        mlp_add: Add,
        mlp_norm: layer_norm(&mut device, 0x311).await,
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
    let kv_blocks = upload_kv_pool(&mut device, 0x610).await;
    let mut k_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc k");
    let mut v_out = HostTensor::<bf16, m![Rows, KvWidth]>::zero()
        .to_hbm::<Chip, m![Rows, KvWidth]>(&mut device.pdma)
        .await
        .expect("alloc v");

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
                run_bert_block,
                (
                    &mut device,
                    &block,
                    &input,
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
