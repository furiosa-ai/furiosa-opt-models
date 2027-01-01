//! The forward calls the bench workflow measures: for each text checkpoint it lists, one call of
//! each nightly serving workload of the model inventory, repeated, in a Chrome trace that CI
//! reads forward and kernel metrics from.
//!
//! - A workload's calls are the histories its steps reach: the prompt's last chunk, and a decode
//!   step halfway through the output for one request and for each concurrency the workload runs.
//! - A call past the checkpoint's context, a launch's rows or the memory left for the cache is not
//!   measured.
//! - A case's measured calls are `forward` spans of its `case` and `step`, in
//!   `trace/<org>--<name>/forward.json`; kernel spans join them under `FURIOSA_OPT_PROFILE`.

use std::collections::BTreeMap;
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use furiosa_opt_models::checkpoint;
use furiosa_opt_models::decoder::{self, Cache, Input, Keep, Mask, Position, Sequence, cache};
use furiosa_opt_models::{CausalLM, Checkpoint, Dtype, Error, Tensor, host};
use furiosa_opt_std::prelude::Topology;
use tracing::Instrument;

/// Unmeasured calls before a case's samples, while the device and the host's caches settle.
const WARMUPS: usize = 3;
/// Measured calls of a case, whose median CI records.
const REPETITIONS: usize = 20;
/// Percent of the memory the weights leave that the cache may take; a call's buffers need the rest.
const CACHE_PERCENT: usize = 85;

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
    llama31_8b_fp8_forward: ("RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic", "442e7f522277df12f53d63e8384087af31fbfc4b");
    llama3_8b_forward: ("NousResearch/Meta-Llama-3-8B", "315b20096dc791d381d514deb5f8bd9c8d6d3061");
    mistral_7b_v0_3_forward:
        ("mistralai/Mistral-7B-v0.3", "caa1feb0e54d415e2df31207e5f4e273e33509b1");
}

/// Writes the SHA-256 of the kernel each checkpoint of the inventory launches to
/// `trace/fingerprints.json`, which the bench workflow compares between runs.
#[test]
#[ignore = "reads the hub for the bench workflow; needs no device"]
fn fingerprints() {
    let inventory = inventory();
    let digests: BTreeMap<&str, String> = (inventory["models"].as_array().unwrap().iter())
        .map(|row| {
            let [id, revision, architecture] =
                ["id", "revision", "architecture"].map(|key| row[key].as_str().unwrap());
            let configs = checkpoint::configs(snapshot((id, revision), &["config.json"])).unwrap();
            let source = Checkpoint {
                configs,
                ..Default::default()
            };
            let options = decoder::Options::new().architecture(architecture);
            (id, sha256(decoder::kernel(&source, &options).unwrap()))
        })
        .collect();
    std::fs::create_dir_all("trace").unwrap();
    let digests = serde_json::to_string_pretty(&digests).unwrap();
    std::fs::write("trace/fingerprints.json", digests).unwrap();
}

/// The SHA-256 of `bytes` in hex.
fn sha256(bytes: &[u8]) -> String {
    let mut child = Command::new("sha256sum")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(bytes).unwrap();
    let printed = String::from_utf8(child.wait_with_output().unwrap().stdout).unwrap();
    printed.split_whitespace().next().unwrap().into()
}

/// One call of each case the workloads reach on the decoder that the checkpoint of hub `repo` at
/// `revision` selects, repeated. Timing reads no cache values, so the histories stay unwritten.
fn measure((repo, revision): (&str, &str)) {
    let checkpoint =
        Checkpoint::open(snapshot((repo, revision), &["*.json", "*.safetensors"])).unwrap();
    let mut device = furiosa_opt_kernels::tests::open(Topology { chips: 1, pes: 8 });
    let model = CausalLM::<host::Storage>::new(&checkpoint, decoder::Options::new())
        .unwrap()
        .to_device(&mut device)
        .unwrap();
    let limits = model.spec();
    let chunk = limits.rows;
    let spec = &limits.cache[0];
    let &cache::Spec::Paged {
        block_size: block, ..
    } = spec
    else {
        panic!("{spec:?} is not paged");
    };
    let room = spec.fit(device.memory().usage().largest / 100 * CACHE_PERCENT);
    let used = |cached: usize, tokens: usize| (cached + tokens).div_ceil(block);
    // Each case: its name, the positions cached before the call, a request's tokens, the requests.
    let mut cases: Vec<(String, usize, usize, usize)> = workloads()
        .into_iter()
        .flat_map(|(input, output, widths)| {
            let decode = std::iter::once(1).chain(widths).map(move |rows| {
                let case = format!("in-{input}-out-{output}-decode-rows-{rows}");
                (case, input + output / 2, 1, rows)
            });
            let chunk = input.min(chunk);
            let prefill = format!("in-{input}-prefill-chunk-{chunk}");
            std::iter::once((prefill, input - chunk, chunk, 1)).chain(decode)
        })
        .filter(|&(_, cached, tokens, rows)| {
            cached + tokens <= limits.window && rows <= chunk && used(cached, tokens) * rows <= room
        })
        .collect();
    // Workloads of one input length share their prompt.
    cases.sort();
    cases.dedup();
    let blocks = (cases.iter())
        .map(|&(_, cached, tokens, rows)| used(cached, tokens) * rows)
        .max()
        .unwrap();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    // Profiling attaches to functions as they load, at their first call.
    let _trace = trace(repo);
    runtime.block_on(async {
        let mut cache = Cache::new(&device, spec, blocks).unwrap();
        let zeros = Tensor::<host::Dram>::empty(vec![chunk], Dtype::I32).unwrap();
        let ids = zeros.to_device(&mut device).await.unwrap();
        for (case, cached, tokens, count) in cases {
            let total = count * tokens;
            let blocks = used(cached, tokens);
            let input = Input::Ids(ids.slice(0..total).unwrap());
            let sequences: Vec<_> = (0..count)
                .map(|row| Sequence {
                    len: tokens.try_into().unwrap(),
                    past: cached,
                    cache: vec![cache::Table::Paged(
                        (row * blocks..(row + 1) * blocks)
                            .map(|block| block as u32)
                            .collect(),
                    )],
                    position: Position::Sequential,
                    mask: Mask::Causal,
                    keep: Keep::Last,
                    adapter: None,
                })
                .collect();
            let metadata = model
                .metadata(&sequences, &[&cache])
                .unwrap()
                .to_device(&mut device)
                .await
                .unwrap();
            for sample in 0..WARMUPS + REPETITIONS {
                let span = match sample.checked_sub(WARMUPS) {
                    Some(step) => tracing::info_span!("forward", case, step = step + 1),
                    None => tracing::Span::none(),
                };
                async {
                    let _rows = model.forward(&mut device, &input, &metadata, &mut [&mut cache])?;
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

fn inventory() -> serde_json::Value {
    serde_json::from_str(include_str!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../docs/models/inventory.json"
    )))
    .unwrap()
}

/// The nightly serving workloads of the inventory: each one's input and output tokens, and the
/// concurrencies it runs.
fn workloads() -> Vec<(usize, usize, Vec<usize>)> {
    let inventory = inventory();
    let size = |value: &serde_json::Value| value.as_u64().unwrap() as usize;
    let nightly = &inventory["tasks"]["text"]["serving"]["nightly"];
    (nightly.as_array().unwrap().iter())
        // A shared-prefix workload has no one input length.
        .filter_map(|workload| {
            let input = size(workload.get("input")?);
            let widths = workload["widths"].as_array().unwrap();
            Some((
                input,
                size(&workload["output"]),
                widths.iter().map(size).collect(),
            ))
        })
        .collect()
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

/// The directory of hub checkpoint `repo` at `revision`, its files that match `patterns` fetched
/// into the hub cache once.
fn snapshot((repo, revision): (&str, &str), patterns: &[&str]) -> PathBuf {
    let mut command = Command::new("uvx");
    command.args(["--from", "huggingface-hub", "hf", "download"]);
    command.args([repo, "--revision", revision, "--quiet"]);
    command.args(patterns.iter().flat_map(|pattern| ["--include", pattern]));
    let output = command
        .stderr(Stdio::inherit())
        .output()
        .expect("uvx fetches the test checkpoint");
    assert!(output.status.success(), "the {repo} download failed");
    String::from_utf8(output.stdout).unwrap().trim().into()
}
