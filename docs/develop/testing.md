{% from "commands.md" import vllm_serve, vllm_bench with context %}
{%- set served = benchmarks.models | selectattr("tier", "equalto", "gate") | selectattr("task", "equalto", "text") | first -%}
# Testing and benchmarking

Model and framework test fixtures use `uv` to download checkpoints. Model tests also need `cargo-furiosa-opt` on `PATH`; see [Installation](../getting-started/installation.md).

## Test a model

Run the model type's tests on a chip. They load the checkpoint, decode on the device and check the output against Transformers:

```bash
cargo furiosa-opt test -p furiosa-opt-engine --release --test qwen3_bf16 \
  -- --include-ignored --test-threads 1
```

Some tests that open a device are marked `#[ignore]`. Use `--include-ignored` to run them with the others.
The first build on a new compiler revision is slow.
To test one numerical operation, run a models test such as `adds_elementwise` with `-p furiosa-opt-models`.

The engine's tests of a published checkpoint's config and strict load fetch no weights: the first run reads each checkpoint's `config.json` and safetensors headers from the Hugging Face hub, at the revision the test names, into the hub's cache (`$HF_HOME`, else `~/.cache/huggingface`).
Later runs read the cache and need no network.
A gated checkpoint needs the token that `hf auth login` stores there.

## Run the framework tests

Framework adapter suites require RNGD. Install the relevant plugin as in [Installation](../getting-started/installation.md), with the vLLM `omni` extra, then run its tests ([what they check](../design/testing.md)):

```bash
python -m pytest integrations/furiosa-opt-vllm/tests    # vLLM
python -m pytest integrations/furiosa-opt-sglang/tests  # SGLang
```

A test that compares with [reference outputs](#reference-outputs) reads them from [`FURIOSA_OPT_REFERENCES`](../reference/environment.md#tests).

## Test MiniMax H3

The H3 kernel and composition tests use synthetic inputs and run in the normal models test suite on up to four RNGD chips.
To run the four-chip attention and exchange case, select four free chips before starting.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
cargo furiosa-opt test -p furiosa-opt-models --release --lib \
  ops::collective::prefix::tests::attention::compact_live_attention_feeds_whole_exchange_in_one_module_launch \
  -- --exact --test-threads 1
```

The normal engine suite skips residency tests marked `#[ignore]`.
Depending on the case, these tests require explicitly selected chips, page-locked host memory from `/dev/dma_heap/system`, or both.
Select four free chips and use a host that provides page-locked memory to run the full residency group.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
cargo furiosa-opt test -p furiosa-opt-engine --release --lib residency:: \
  -- --include-ignored --test-threads 1
```

### H3 reference tests

Install the vLLM plugin with its `omni` extra.
Supply a local FL2VA checkpoint and place the private GPU reference files in `MiniMaxAI--MiniMax-H3@42ed227/` under [`FURIOSA_OPT_REFERENCES`](../reference/environment.md#tests).
The tag directory contains `manifest.json`, `inputs.safetensors`, and `outputs.safetensors`.
Select four free chips and pass `--h3` to enable the tests.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
FURIOSA_H3_CHECKPOINT=/path/to/MiniMax-H3/FL2VA \
FURIOSA_OPT_REFERENCES=/private/references \
python -m pytest --h3 integrations/furiosa-opt-vllm/tests/test_minimax_h3.py
```

`test_raw_reference` supplies the recorded GPU conditioning for a 77-token prompt, runs 50 denoising steps, and compares five decoded frames and the full stereo waveform with the GPU reference.
The test enters after text encoding and calls the Omni components directly.
Text-encoder numerical comparison and HTTP serving measurements require separate runs.
The same test file covers callback failure, cache recovery, and queued reset.
The tests compare media in memory and fail if the local checkpoint or reference files are missing or incompatible.
Keep reference files and test logs in private storage.

## Run shared host-transfer tests

These tests cover engine transfer helpers and do not exercise RNGD kernels. Install either serving plugin to provide the engine package, then run:

```bash
python -m pytest integrations/furiosa-opt-engine/tests
```

The nightly contract job runs the shared suite once against the installed engine wheel and runs each framework suite in a separate RNGD environment.

## Run host-only transfer adapter tests

These tests need no serving process or RNGD device. The engine suite covers host-slot transfers. Adapter tests mock NIXL and Mooncake transport calls and engine copies; SGLang's `test_cache_transfer.py` exercises host file I/O with temporary files. Install the relevant CPU framework plugin before running its tests:

```bash
python -m pytest integrations/furiosa-opt-engine/tests/test_cache_transfer.py

python -m pytest \
  integrations/furiosa-opt-vllm/tests/test_staging.py \
  integrations/furiosa-opt-vllm/tests/test_nixl_staging.py \
  integrations/furiosa-opt-vllm/tests/test_mooncake.py

python -m pytest \
  integrations/furiosa-opt-sglang/tests/test_cache_transfer.py \
  integrations/furiosa-opt-sglang/tests/test_nixl.py \
  integrations/furiosa-opt-sglang/tests/test_pages.py \
  integrations/furiosa-opt-sglang/tests/test_registration.py \
  integrations/furiosa-opt-sglang/tests/test_staging.py \
  integrations/furiosa-opt-sglang/tests/test_mooncake_transfer.py
```

## Reference outputs

A reference output is what the upstream framework returns for one fixed request, recorded on the hardware it runs on.
A test compares with it when that framework cannot run beside the test, as vLLM-Omni's GPU pipeline cannot run beside an RNGD test.
It is never our own output, which would only pin today's behavior ([Assert against an oracle](../design/testing.md#assert-against-an-oracle)).

The [H3 reference tests](#h3-reference-tests) use the same tag layout with private files supplied locally.
The following workflow applies to checkpoints with a published inventory reference.

Each reference is a release of this repository, tagged `references/<org>--<name>@<revision>` with the first seven characters of the checkpoint revision.
An inventory row names it in `reference`.
The [`checkpoints` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/checkpoints/action.yml) downloads the release into `$FURIOSA_OPT_REFERENCES/<tag>` and checks every file against the digests in its `manifest.json`; a test reads it through the `reference` fixture.
To run such a test locally, download the release the same way:

```bash
export FURIOSA_OPT_REFERENCES=~/.cache/furiosa-opt-models/references
tag=references/<org>--<checkpoint>@<revision>
gh release download "$tag" --repo furiosa-ai/furiosa-opt-models --dir "$FURIOSA_OPT_REFERENCES/$tag"
```

Publish a reference with a newly served checkpoint, and a new one for a new checkpoint revision or upstream version:

1. Record the request with the upstream framework at the checkpoint revision the row pins.
   Hooks that read values must not change the computation: a second request without them gives the same outputs.
2. Keep only what the test reads and asserts, in the smallest dtype that holds it, such as sampled video frames as `uint8`.
3. Write `manifest.json` with the capture command, the software versions, the checkpoint revision, the workload and the `sha256` of every other file.
   Attach the capture script and the environment's `pip freeze`, so the recording can be repeated.
4. Create the release:

    ```bash
    gh release create references/<org>--<name>@<revision> --prerelease \
      --title "Reference outputs: <org>/<name>@<revision>" --notes "<the request>" \
      manifest.json inputs.safetensors outputs.safetensors capture.py freeze.txt
    ```

5. Set the row's `revision` and `reference`.

A tag is never changed: CI caches a reference by its tag and never downloads it again, and past results were checked against it.
A new recording gets a new tag, and the row moves to it.

## Reproduce a benchmark

To reproduce kernel and forward figures, run a checkpoint's forward test with `FURIOSA_OPT_PROFILE=info`, which kernel spans need:

```bash
FURIOSA_OPT_PROFILE=info cargo furiosa-opt test -p furiosa-opt-engine \
  --release --test forward {{ served.forward }} -- --include-ignored --test-threads 1
```

The trace lands in `trace/<org>--<checkpoint>/forward.json`, a Chrome trace that [Perfetto](https://ui.perfetto.dev) opens.

To reproduce a serving figure, start the server as CI does, with the engine core in the server process:

```bash
VLLM_ENABLE_V1_MULTIPROCESSING=0 {{ vllm_serve(served) }}
```

Once it logs `Application startup complete`, run one width of the pull-request workload from another shell:

```bash
{{ vllm_bench(served.id, benchmarks.tasks.text.serving.gate[0], benchmarks.tasks.text.serving.gate[0].widths[0]) }}
```

Stop the server with Ctrl+C after the measurement.
To reproduce the request latency of a task that no command serves, run its contract test, which writes `trace/<org>--<checkpoint>/request.json`.
CI runs every width of each workload through the [`serving` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/serving/action.yml); [Models](../models/index.md#what-is-measured) lists the workloads.

## Measurement implementation

How CI records the three levels defined in [Models](../models/index.md#what-is-measured):

| Level | Span | Recorded by |
| --- | --- | --- |
| Kernel | `NPU` span in a `forward` span | Chrome trace |
| Forward | `forward` span | Chrome trace |
| Serving | Client-observed request, or a whole request of another task | `vllm bench serve`, or the contract test's Chrome trace |

- A contract test of a task that `vllm bench serve` cannot send writes one complete `request` event per measured request to `trace/<org>--<checkpoint>/request.json` in the repository; the event's duration is the request's latency.
- Kernel time is `begin_cycle` to `end_cycle`, aggregated per kernel. Forward time is recorded in microseconds and published in milliseconds.
- The [`metrics` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/action.yml) turns traces and serving summaries into records, taking the median across steps and across requests. Steps run one at a time, so a kernel span belongs to the `forward` span it is recorded in.
- The [`datadog` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/datadog/action.yml) publishes them. For a pull request it compares against the baseline revision within each level's budget in [`.github/benchmarks.json`](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/benchmarks.json).
- Serving records median time to first token, time per output token and whole-request latency per concurrency width and workload, using `vllm.benchmarks.sweep.serve` in the [`serving` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/serving/action.yml).
