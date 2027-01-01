//! The forward calls the bench workflow measures: for each text checkpoint it lists, one call of
//! each nightly serving workload of the model inventory, repeated, in a Chrome trace that CI
//! reads forward and kernel metrics from.
//!
//! - A workload's calls are the histories its steps reach: the prompt's last chunk, and a decode
//!   step halfway through the output for one request and for each concurrency every nightly
//!   workload runs. A workload past the checkpoint's context is not served and not measured.
//! - A case's measured calls are `forward` spans of its `case` and `step`, in
//!   `trace/<org>--<name>/forward.json`; kernel spans join them under `FURIOSA_OPT_PROFILE`.

use std::ops::Range;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Error, Tensor, host};
use furiosa_opt_std::prelude::{Device, Topology};
use tracing::Instrument;

/// Unmeasured calls before a case's samples, while the device and the host's caches settle.
const WARMUPS: usize = 3;
/// Measured calls of a case, whose median CI records.
const REPETITIONS: usize = 20;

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
    qwen3_8b_fp8_forward: ("furiosa-ai/Qwen3-8B-FP8", "187ef89f2eecd7685df013bebd2fe46108aecd12");
    llama31_8b_fp8_forward: ("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic", "442e7f522277df12f53d63e8384087af31fbfc4b");
    llama31_8b_nvfp4_forward: ("nvidia/Llama-3.1-8B-Instruct-NVFP4", "bdb54e24298451af785c0ac63c1b485e9b7400a2");
    llama3_8b_forward: ("NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061");
    mistral_7b_v0_3_forward:
        ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1");
    deepseek_v4_flash_forward:
        ("deepseek-ai/DeepSeek-V4-Flash-0731", "7872f01b1d1fe23eabc4c98b48bffcef5a386062");
}

/// One call of each case the workloads reach on the decoder that the checkpoint of hub `repo` at
/// `revision` selects, repeated. A partitioned cache's prompts also fill the calls of the decoder
/// that holds more rows. Timing reads no cache values, so the histories stay unwritten.
fn measure((repo, revision): (&str, &str)) {
    let mut checkpoint = Checkpoint::open(snapshot((repo, revision))).unwrap();
    if repo.ends_with("NVFP4") {
        // The published config quantizes activations too; the model keeps them in BF16.
        let quantization =
            &mut checkpoint.configs.get_mut("config.json").unwrap()["quantization_config"];
        quantization["quant_algo"] = "W4A16_NVFP4".into();
        quantization["config_groups"]["group_0"]["input_activations"] = serde_json::Value::Null;
    }
    let stored = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new()).unwrap();
    let mut device = furiosa_opt_kernels::tests::open(Topology {
        chips: stored.spec().chips.try_into().unwrap(),
        pes: 8,
    });
    let limits = stored.spec();
    let wider = matches!(limits.cache[0], cache::Spec::Partitioned { .. }).then(|| {
        let options = decoder::Options::new().rows(limits.rows + 1);
        CausalLM::<host::Storage>::new(&checkpoint, options).unwrap()
    });
    // Profiling attaches to functions as they load, at their first call.
    let _trace = trace(repo);
    time(&mut device, &stored, false);
    if let Some(wider) = wider {
        time(&mut device, &wider, true);
    }
}

/// Times the cases of `stored` on `device`: those of single requests' prompts and of decode steps,
/// or, where it `fills` its calls, those of a prompt on every chip.
fn time(device: &mut Device, stored: &CausalLM<host::Storage>, fills: bool) {
    let model = stored.to_device(device).unwrap();
    let limits = model.spec();
    let spec = &limits.cache[0];
    // A sequence of a partitioned cache runs on one chip, which holds its share of a call's rows.
    let chunk = match spec {
        cache::Spec::Partitioned { chips, .. } => limits.rows / chips,
        _ => limits.rows,
    };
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
            let requests = if fills { limits.chips } else { 1 };
            let prefill = match requests {
                1 => prefill,
                _ => format!("{prefill}-requests-{requests}"),
            };
            std::iter::once((prefill, input - chunk, chunk, requests))
                .chain(decode.filter(move |_| !fills))
        })
        .filter(|&(_, cached, tokens, rows)| {
            cached + tokens <= limits.window && rows * tokens <= limits.rows
        })
        .collect();
    // Workloads of one input length share their prompt.
    cases.sort();
    cases.dedup();
    let longest = (cases.iter())
        .map(|&(_, cached, tokens, _)| cached + tokens)
        .max()
        .unwrap();
    let rows = cases.iter().map(|&(.., rows)| rows).max().unwrap();
    let count = match spec {
        cache::Spec::Paged { block_size, .. } => longest.div_ceil(*block_size) * rows,
        cache::Spec::Partitioned { pages, .. } => *pages,
        _ => panic!("{spec:?} holds no blocks"),
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let mut cache = Cache::new(device, spec, count).unwrap();
        let zeros = Tensor::<host::Dram>::empty(vec![limits.rows], Dtype::I32).unwrap();
        let ids = zeros.to_device(device).await.unwrap();
        for (case, cached, tokens, count) in cases {
            let total = count * tokens;
            let input = Input::Ids(ids.slice(0..total).unwrap());
            let sequences: Vec<_> = (0..count)
                .map(|row| Sequence {
                    len: tokens.try_into().unwrap(),
                    past: cached,
                    cache: vec![table(spec, row, cached..cached + tokens, longest)],
                    position: Position::Sequential,
                    mask: Mask::Causal,
                    keep: Keep::Last,
                    adapter: None,
                    sampling: None,
                })
                .collect();
            let metadata = model
                .metadata(&sequences, &[&cache])
                .unwrap()
                .to_device(device)
                .await
                .unwrap();
            for sample in 0..WARMUPS + REPETITIONS {
                let span = match sample.checked_sub(WARMUPS) {
                    Some(step) => tracing::info_span!("forward", case, step = step + 1),
                    None => tracing::Span::none(),
                };
                async {
                    let _rows = model.forward(device, &input, &metadata, &mut [&mut cache])?;
                    // Profile readbacks record a launch's kernel spans after it ends, so the
                    // call's span closes only once the device and those readbacks are done.
                    device.synchronize().await.map_err(Error::from)
                }
                .instrument(span)
                .await
                .unwrap();
            }
        }
    });
}

/// The blocks of `spec` that request `row` of a call reaches by appending `positions`, apart from
/// those of the other requests, none of which passes `longest` positions.
fn table(spec: &cache::Spec, row: usize, positions: Range<usize>, longest: usize) -> cache::Table {
    match spec {
        cache::Spec::Paged { block_size, .. } => {
            let first = row * longest.div_ceil(*block_size);
            let blocks = first..first + positions.end.div_ceil(*block_size);
            cache::Table::Paged(blocks.map(|block| block as u32).collect())
        }
        cache::Spec::Partitioned {
            blocks,
            chips,
            roles,
            ..
        } => {
            let reached = |role: &cache::Role| {
                let start = match role.window {
                    cache::Window::Sliding(width) => positions.start.saturating_sub(width - 1),
                    cache::Window::Chunked(width) => positions.start / width * width,
                    _ => 0,
                };
                start / role.block_size..positions.end.div_ceil(role.block_size)
            };
            let held: usize = roles.iter().map(|role| reached(role).len()).sum();
            // The first ID of a chip names no block.
            let mut next = row % chips * blocks + 1 + row / chips * held;
            let tables = roles.iter().map(|role| {
                let reached = reached(role);
                let mut table = vec![0; reached.start];
                table.extend((next..next + reached.len()).map(|block| block as u32));
                next += reached.len();
                table
            });
            cache::Table::Partitioned(tables.collect())
        }
        _ => panic!("{spec:?} holds no blocks"),
    }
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

/// Records spans as a Chrome trace in `trace/<org>--<name>/forward.json` until both guards drop;
/// CI reads forward and kernel metrics from it.
fn trace(
    repo: &str,
) -> (
    tracing::subscriber::DefaultGuard,
    tracing_chrometrace::Trace<std::fs::File>,
) {
    use tracing_subscriber::prelude::*;
    let directory = std::path::Path::new("trace").join(repo.to_lowercase().replace('/', "--"));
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
