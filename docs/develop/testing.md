{% from "commands.md" import vllm_serve, vllm_bench with context %}
{%- set served = inventory.models | selectattr("task", "equalto", "text") | first -%}
# Testing and benchmarking

Test a model and run the framework tests. You need an RNGD device, `uv` (fixtures download checkpoints with it) and `cargo-furiosa-opt` on your `PATH`; see [Installation](../getting-started/installation.md).

## Test a model

Run the model type's tests on a chip. They load the checkpoint, decode on the device and check the output against Transformers:

```bash
cargo furiosa-opt test -p furiosa-opt-engine --release --test qwen3_bf16 \
  -- --test-threads 1
```

The first build on a new compiler revision is slow.
To test one numerical operation, run a models test such as `adds_elementwise` with `-p furiosa-opt-models`.
A test that opens several chips needs that many free RNGD chips; Rust tests open devices through `furiosa_opt_models::tests::open` and `.config/nextest.toml` caps default nextest concurrency to 10 workers, matching CI's single-pass [dynamic chip leasing](../design/ci.md#2-cost).

The engine's tests of a published checkpoint's config and strict load fetch no weights: the first run reads each checkpoint's `config.json` and safetensors headers from the Hugging Face hub, at the revision the test names, into the hub's cache (`$HF_HOME`, else `~/.cache/huggingface`).
Later runs read the cache and need no network.
A gated checkpoint needs the token that `hf auth login` stores there.

## Run the framework tests

Install each plugin with its `test` extra as in [Installation](../getting-started/installation.md), in separate environments because their dependencies conflict.
The vLLM and SGLang H3 tests additionally require their `omni` and `diffusion` extras, respectively; the SGLang H3 contract tests import native Diffusion APIs.
Each plugin splits chip-free unit tests (`tests/cpu`) from device tests (`tests/npu`); see [what the tests check](../design/testing.md).

```bash
# In the vLLM environment:
python -m pytest integrations/furiosa-opt-vllm/tests/cpu
python -m pytest integrations/furiosa-opt-vllm/tests/npu
# In the SGLang environment:
python -m pytest integrations/furiosa-opt-sglang/tests/cpu
python -m pytest integrations/furiosa-opt-sglang/tests/npu
```

On a multi-chip host, pass `-n <workers> --dist loadgroup` to run NPU tests concurrently; `Device.open` coordinates single- and multi-chip tests in one pass.
By default, inventory-parametrized tests run representative witnesses; pass `--all-models` to run every inventory checkpoint as nightly CI does.
A test that compares with [reference outputs](#reference-outputs) reads them from `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references`, or from the directory passed to `--references <dir>`.

## Test MiniMax H3

The H3 kernel and composition tests use synthetic inputs and run in the normal models test suite on up to four RNGD chips.
To run the four-chip attention and exchange case, make four free chips available before starting.

```bash
cargo furiosa-opt test -p furiosa-opt-models --release --lib \
  ops::collective::prefix::tests::attention::compact_live_attention_feeds_whole_exchange_in_one_module_launch \
  -- --exact --test-threads 1
```

Use a host with four free chips and page-locked memory from `/dev/dma_heap/system` to run the full residency group.

```bash
cargo furiosa-opt test -p furiosa-opt-engine --release --lib residency:: \
  -- --test-threads 1
```

### H3 framework tests

Both framework suites use `--h3` to opt in and `--h3-checkpoint` for the local FL2VA directory. This H3-specific option is needed because FL2VA is a composite Diffusion checkpoint, not an inventory model; ordinary model tests select checkpoints through inventory rows. vLLM and SGLang use the same options and four-chip selection.
The vLLM-Omni test compares denoising and decode outputs with a pinned private GPU capture. That capture stores encoder embeddings, not the prompt input used by SGLang's full `DiffGenerator` request, so it is not a verified oracle for SGLang. The SGLang test checks full video/audio shapes, nonconstant video, and finite nonzero audio.

For vLLM-Omni, install the `omni` extra and place the private reference files in `MiniMaxAI--MiniMax-H3@42ed227/` under the references directory (default `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references`, or pass `--references <dir>`).
The tag directory contains `manifest.json`, `inputs.safetensors`, and `outputs.safetensors`.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
python -m pytest --h3 --h3-checkpoint /path/to/MiniMax-H3/FL2VA \
  --references /private/references integrations/furiosa-opt-vllm/tests/npu/test_minimax_h3.py
```

`test_raw_reference` supplies the recorded GPU conditioning for a 77-token prompt, runs 50 denoising steps, and compares five decoded frames and the full stereo waveform with the GPU reference.
The test enters after text encoding and calls the Omni components directly.
Text-encoder numerical comparison and HTTP serving measurements require separate runs.
The same test file covers callback failure, cache recovery, and queued reset.
The tests compare media in memory and fail if the local checkpoint or reference files are missing or incompatible.
Keep reference files and test logs in private storage.

For SGLang Diffusion, install the `diffusion` extra and the system `ffmpeg` and `ffprobe` tools.
The opt-in request uses the same local checkpoint and four-chip selection:

```bash
SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu \
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
python -m pytest --h3 --h3-checkpoint /path/to/MiniMax-H3/FL2VA \
  integrations/furiosa-opt-sglang/tests/npu/test_minimax_h3.py
```

The ordinary plugin test command does not pass `--h3`; the H3 device test therefore remains opt-in, like the vLLM-Omni H3 tests.

## Reference outputs

A reference output is what the upstream framework returns for one fixed request, recorded on the hardware it runs on.
A test compares with it when that framework cannot run beside the test, as vLLM-Omni's GPU pipeline cannot run beside an RNGD test.
It is never our own output, which would only pin today's behavior ([Assert against an oracle](../design/testing.md#assert-against-an-oracle)).

The [vLLM-Omni H3 reference test](#test-minimax-h3) uses the same tag layout with private files supplied locally.
The following workflow applies to checkpoints with a published inventory reference.

Each reference is a release of this repository, tagged `references/<org>--<name>@<revision>` with the first seven characters of the checkpoint revision.
An inventory row names it in `reference`.
The [`checkpoints` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/setup/checkpoints/action.yml) downloads the release into `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references/<tag>` and checks every file against the digests in its `manifest.json`; a test reads it through the `reference` fixture (override the directory with `--references <dir>`).
To run such a test locally, download the release the same way:

```bash
refs="${XDG_CACHE_HOME:-$HOME/.cache}/furiosa-opt-models/references"
tag=references/<org>--<checkpoint>@<revision>
gh release download "$tag" --repo furiosa-ai/furiosa-opt-models --dir "$refs/$tag"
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
{{ vllm_bench(served.id, inventory.tasks.text.serving.pr[0], inventory.tasks.text.serving.pr[0].widths[0]) }}
```

Stop the server with Ctrl+C after the measurement.
The [bench workflow](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/workflows/bench.yml) sweeps the widths of each workload; [Models](../models/index.md#what-is-measured) lists the workloads.

## Measurement implementation

How CI records the three levels defined in [Models](../models/index.md#what-is-measured):

| Level | Span | Recorded by |
| --- | --- | --- |
| Kernel | `NPU` span in a `forward` span | Chrome trace |
| Forward | `forward` span | Chrome trace |
| Serving | Client-observed request | `vllm bench serve` |

- Kernel time is `begin_cycle` to `end_cycle`, aggregated per kernel. Forward time is recorded in microseconds and published in milliseconds.
- The [`metrics/collect` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/collect/action.yml) downloads traces and serving summaries and turns them into records, taking the median across steps and across requests. Steps run one at a time, so a kernel span belongs to the `forward` span it is recorded in.
- The [`metrics/publish` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/publish/action.yml) publishes them. For a pull request it compares against the baseline revision within each level's budget in the [model inventory](../models/inventory.json).
- Serving records median time to first token, time per output token and whole-request latency per concurrency width and workload, using vLLM's sweep tool in the [bench workflow](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/workflows/bench.yml).
