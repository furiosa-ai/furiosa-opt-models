//! The forward calls the bench workflow measures: for each text checkpoint it lists, one call of
//! each nightly serving workload of the model inventory, repeated, in a Chrome trace that CI
//! reads forward and kernel metrics from.
//!
//! - A workload's calls are the histories its steps reach: the prompt's last chunk, and a decode
//!   step halfway through the output for one request and for each concurrency every nightly
//!   workload runs. A workload past the checkpoint's context is not served and not measured.
//! - A case's measured calls are `forward` spans of its `case` and `step`, in
//!   `trace/<org>--<name>/forward.json`; kernel spans join them under `FURIOSA_OPT_PROFILE`.

use std::io;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_engine::decoder::{self, Adapter, Cache, Keep, Request, Rows};
use furiosa_opt_engine::{Checkpoint, Decoder, Weights};
use furiosa_opt_std::prelude::{Device, HostBufferSlice, Topology};
use safetensors::Dtype;
use safetensors::tensor::TensorView;
use serde_json::{Value, json};
use tracing::Instrument;

/// Unmeasured calls before a case's samples, while the device and the host's caches settle.
const WARMUPS: usize = 3;
/// Measured calls of a case, whose median CI records.
const REPETITIONS: usize = 20;
/// Cached tokens for the catalog-tree adapter decode cases.
const LORA_DECODE_CACHED: usize = 128;
/// Each catalog-tree adapter case measures one decode token per request.
const LORA_DECODE_TOKENS: usize = 1;

/// Each checkpoint, at the hub revision these tests read, measured as `measure` says.
macro_rules! forward {
    ($($test:ident: $hub:expr;)*) => {$(
        #[test]
        #[ignore = "measures forward latency; run alone"]
        fn $test() {
            measure($hub);
        }
    )*};
}

forward! {
    qwen3_0_6b_forward: ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca");
    qwen3_1_7b_forward: ("Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e");
    qwen3_4b_forward: ("Qwen/Qwen3-4B", "1cfa9a7208912126459214e8b04321603b3df60c");
    qwen3_8b_forward: ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218");
    llama31_8b_nvfp4_forward: ("nvidia/Llama-3.1-8B-Instruct-NVFP4", "bdb54e24298451af785c0ac63c1b485e9b7400a2");
    llama31_8b_fp8_forward: ("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic", "442e7f522277df12f53d63e8384087af31fbfc4b");
    llama3_8b_forward: ("NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061");
    mistral_7b_v0_3_forward:
        ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1");
}

/// One call of each case the workloads reach on the decoder that the checkpoint of hub `repo` at
/// `revision` selects, repeated. Timing reads no cache values, so the histories stay unwritten.
fn measure((repo, revision): (&str, &str)) {
    let checkpoint = Checkpoint::new(snapshot((repo, revision)), None).unwrap();
    let mut device = furiosa_opt_models::tests::open(Topology { chips: 1, pes: 8 });
    // The gate forward benchmark for Qwen3-0.6B also records the adapter path below.
    let options = if repo == "Qwen/Qwen3-0.6B" {
        decoder::Options::new().adapters()
    } else {
        decoder::Options::new()
    };
    let model = Decoder::new(&checkpoint, options).unwrap();
    let weights = model.load(&mut device, &checkpoint).unwrap();
    let limits = model.limits();
    let (chunk, block) = (
        limits.rows,
        limits.cache.pools[limits.cache.groups[0].pool].block,
    );
    let (lengths, widths) = workloads();
    // Each case: its name, the positions cached before the call, a request's tokens, the requests.
    let mut cases: Vec<(String, usize, usize, usize)> = lengths
        .iter()
        .flat_map(|&(input, output)| {
            let decode = std::iter::once(1)
                .chain(widths.iter().copied())
                .map(move |rows| {
                    let case = format!("in-{input}-out-{output}-decode-rows-{rows}");
                    (case, input + output / 2, 1, rows)
                });
            let chunk = input.min(chunk);
            let prefill = format!("in-{input}-prefill-chunk-{chunk}");
            std::iter::once((prefill, input - chunk, chunk, 1)).chain(decode)
        })
        .filter(|&(_, cached, tokens, rows)| cached + tokens <= limits.window && rows <= chunk)
        .collect();
    // Workloads of one input length share their prompt.
    cases.sort();
    cases.dedup();
    let used = |cached: usize, tokens: usize| (cached + tokens).div_ceil(block);
    let blocks = (cases.iter())
        .map(|&(_, cached, tokens, _)| used(cached, tokens))
        .max()
        .unwrap();
    let lora_rows = [1, 4, 16, 64]
        .into_iter()
        .filter(|&rows| rows <= chunk)
        .collect::<Vec<_>>();
    let rows = cases.iter().map(|&(.., rows)| rows).max().unwrap();
    let adapters = (repo == "Qwen/Qwen3-0.6B").then(|| lora_slots(&model, &mut device));
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    // Profiling attaches to functions as they load, at their first call.
    let _trace = trace(repo);
    runtime.block_on(async {
        let cache = Cache::new(&device, &limits.cache, blocks * rows).unwrap();
        let zeros = vec![0_u8; chunk * size_of::<i32>()];
        let ids = HostBufferSlice::from(&zeros[..])
            .to_hbm(&mut device.pdma)
            .await
            .unwrap();
        for (case, cached, tokens, count) in cases {
            let requests: Vec<Request> = (0..count)
                .map(|row| Request {
                    rows: vec![
                        (0..used(cached, tokens))
                            .map(|block| (block + row * blocks) as u32)
                            .collect(),
                    ],
                    cached,
                    tokens: Rows::new(&ids, row * tokens..(row + 1) * tokens).unwrap(),
                    keep: Keep::Last,
                    adapter: None,
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                })
                .collect();
            for sample in 0..WARMUPS + REPETITIONS {
                let span = match sample.checked_sub(WARMUPS) {
                    Some(step) => tracing::info_span!("forward", case, step = step + 1),
                    None => tracing::Span::none(),
                };
                async {
                    let _rows = model
                        .forward(&mut device, &weights, &cache, &requests, &[])
                        .await?;
                    // Profile readbacks record a launch's kernel spans after it ends, so the
                    // call's span closes only once the device and those readbacks are done.
                    device.synchronize().await.map_err(io::Error::other)
                }
                .instrument(span)
                .await
                .unwrap();
            }
        }
        drop(cache);
        if let Some(adapters) = &adapters {
            let blocks = used(LORA_DECODE_CACHED, LORA_DECODE_TOKENS);
            let rows = lora_rows.iter().copied().max().unwrap();
            let lora_cache = Cache::new(&device, &limits.cache, blocks * rows).unwrap();
            measure_catalog_lora_decode(
                &model,
                &weights,
                &mut device,
                &lora_cache,
                &ids,
                blocks,
                block,
                &lora_rows,
                adapters,
            )
            .await;
        }
    });
}

/// Measures the current adapter projection path through Qwen3's catalog-tree decoder.
/// Rank-8 and rank-32 adapters exercise fixed-rank padding; mixed cases exercise base/adapted row
/// shares and both adapter slots. Base-only cases at the same row counts and cache length provide
/// a decode-time control. Every measured forward call uses the same cached-token count and one
/// decode token per request; the bench workflow records these spans without a new pass threshold.
async fn measure_catalog_lora_decode(
    model: &Decoder,
    weights: &Weights,
    device: &mut Device,
    cache: &Cache,
    ids: &furiosa_opt_std::prelude::HbmBuffer,
    blocks: usize,
    cache_block: usize,
    widths: &[usize],
    adapters: &[Adapter; 2],
) {
    let held = [Some(&adapters[0]), Some(&adapters[1])];
    let patterns: [(&str, bool, fn(usize, usize) -> Option<usize>); 5] = [
        ("base-only", false, |_, _| None),
        ("rank8-all", true, |_, _| Some(0)),
        ("rank32-all", true, |_, _| Some(1)),
        ("rank8-half-base", true, |row: usize, _: usize| {
            (row % 2 == 0).then_some(0)
        }),
        ("rank8-rank32-split", true, |row: usize, rows: usize| {
            Some(row * 2 / rows)
        }),
    ];
    let cached = LORA_DECODE_CACHED;
    let block_count = (cached + LORA_DECODE_TOKENS).div_ceil(cache_block);
    for (pattern, bind_adapters, select) in patterns {
        for &width in widths {
            if width == 1 && (pattern.ends_with("half-base") || pattern.ends_with("split")) {
                continue;
            }
            let case = format!("catalog-lora-decode-{pattern}-rows-{width}");
            let requests = (0..width)
                .map(|row| Request {
                    rows: vec![
                        (0..block_count)
                            .map(|block| (row * blocks + block) as u32)
                            .collect(),
                    ],
                    cached,
                    tokens: Rows::new(
                        ids,
                        row * LORA_DECODE_TOKENS..(row + 1) * LORA_DECODE_TOKENS,
                    )
                    .unwrap(),
                    keep: Keep::Last,
                    adapter: select(row, width),
                    positions: None,
                    mask: None,
                    overrides: Vec::new(),
                })
                .collect::<Vec<_>>();
            let bound = if bind_adapters { &held[..] } else { &[] };
            for sample in 0..WARMUPS + REPETITIONS {
                let span = match sample.checked_sub(WARMUPS) {
                    Some(step) => tracing::info_span!("forward", case, step = step + 1),
                    None => tracing::Span::none(),
                };
                async {
                    model
                        .forward(device, weights, cache, &requests, bound)
                        .await?;
                    device.synchronize().await.map_err(io::Error::other)
                }
                .instrument(span)
                .await
                .unwrap();
            }
        }
    }
}

/// Loads rank-8 and rank-32 synthetic PEFT adapters into the two reusable HBM slots. Zero factors
/// keep the benchmark focused on the adapter flag and row-selection path rather than LoRA values.
fn lora_slots(model: &Decoder, device: &mut Device) -> [Adapter; 2] {
    let loader = model
        .adapters()
        .expect("the Qwen3 benchmark loads adapters");
    let directories = [(); 2].map(|()| tempfile::tempdir().unwrap());
    let hosts = [8, 32].map(|rank| {
        let directory = &directories[usize::from(rank == 32)];
        let checkpoint = lora_checkpoint(directory.path(), rank);
        loader.stage(&checkpoint).unwrap()
    });
    let mut slots = [(); 2].map(|()| loader.alloc(device).unwrap());
    for (slot, host) in slots.iter_mut().zip(&hosts) {
        loader.load(slot, host, device).unwrap();
    }
    slots
}

/// Writes a minimal zero-valued PEFT checkpoint targeting every projection in all Qwen3-0.6B
/// layers. It still takes the normal staging and rank-padding path used by serving.
fn lora_checkpoint(directory: &std::path::Path, rank: usize) -> Checkpoint {
    const MODULES: [(&str, usize, usize); 7] = [
        ("self_attn.q_proj", 2048, 1024),
        ("self_attn.k_proj", 1024, 1024),
        ("self_attn.v_proj", 1024, 1024),
        ("self_attn.o_proj", 1024, 2048),
        ("mlp.gate_proj", 3072, 1024),
        ("mlp.up_proj", 3072, 1024),
        ("mlp.down_proj", 1024, 3072),
    ];
    let config: Value = json!({"peft_type": "LORA", "r": rank, "lora_alpha": rank});
    let mut tensors = Vec::new();
    for layer in 0..28 {
        for (module, outputs, inputs) in MODULES {
            for (factor, shape, count) in [
                ("lora_A", vec![rank, inputs], rank * inputs),
                ("lora_B", vec![outputs, rank], outputs * rank),
            ] {
                let name =
                    format!("base_model.model.model.layers.{layer}.{module}.{factor}.weight");
                let data = std::iter::repeat_n(0.0f32, count)
                    .flat_map(f32::to_le_bytes)
                    .collect::<Vec<_>>();
                tensors.push((name, shape, data));
            }
        }
    }
    let views = tensors
        .iter()
        .map(|(name, shape, data)| {
            (
                name.as_str(),
                TensorView::new(Dtype::F32, shape.clone(), data).unwrap(),
            )
        })
        .collect::<Vec<_>>();
    let file = directory.join("adapter_model.safetensors");
    std::fs::write(file, safetensors::serialize(views, &None).unwrap()).unwrap();
    Checkpoint::new(directory, Some(config)).unwrap()
}

/// The nightly serving workloads of the inventory as input and output tokens, and the
/// concurrencies every one of them runs.
fn workloads() -> (Vec<(usize, usize)>, Vec<usize>) {
    let inventory = include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/models/inventory.json"
    ));
    let inventory: serde_json::Value = serde_json::from_str(inventory).unwrap();
    let nightly = inventory["tasks"]["text"]["serving"]["nightly"]
        .as_array()
        .unwrap();
    let size = |value: &serde_json::Value| value.as_u64().unwrap() as usize;
    let widths = |workload: &serde_json::Value| -> Vec<usize> {
        workload["widths"]
            .as_array()
            .unwrap()
            .iter()
            .map(size)
            .collect()
    };
    let lengths = nightly
        .iter()
        .map(|workload| (size(&workload["input"]), size(&workload["output"])))
        .collect();
    let common = widths(&nightly[0])
        .into_iter()
        .filter(|width| {
            nightly
                .iter()
                .all(|workload| widths(workload).contains(width))
        })
        .collect();
    (lengths, common)
}

/// Records spans in `<trace-root>/<org>--<name>/forward.json` until both guards drop; CI reads
/// forward and kernel metrics from the workspace trace root.
fn trace(
    repo: &str,
) -> (
    tracing::subscriber::DefaultGuard,
    tracing_chrometrace::Trace<std::fs::File>,
) {
    use tracing_subscriber::prelude::*;
    let root = std::env::var_os("FURIOSA_OPT_TRACE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("trace"));
    let directory = root.join(repo.to_lowercase().replace('/', "--"));
    std::fs::create_dir_all(&directory).unwrap();
    let file = std::fs::File::create(directory.join("forward.json")).unwrap();
    let (layer, trace) = tracing_chrometrace::ChromeLayer::with_writer(file);
    (
        tracing::subscriber::set_default(tracing_subscriber::registry().with(layer)),
        trace,
    )
}

/// The directory of the weights and configs of hub checkpoint `repo` at `revision`, fetched into
/// the hub cache once.
fn snapshot((repo, revision): (&str, &str)) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repo, "--revision", revision, "--quiet"]);
    command.args(["--include", "*.json", "--include", "*.safetensors"]);
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repo} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}
