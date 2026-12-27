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
Feature-specific tests may require additional extras; install those documented for the feature.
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
See the feature's serving guide for any additional test setup and model-specific inputs.
A test that compares with [reference outputs](#reference-outputs) reads them from `${XDG_CACHE_HOME:-~/.cache}/furiosa-opt-models/references`, or from the directory passed to `--references <dir>`.

Shared test setup lives in `integrations/conftest.py`, `checkpoints.py`, and `features.py`: chip leases, inventory and reference selection, explicit local inputs, and feature marks are common to both frameworks.
`integrations/vllm_test_support.py` supplies vLLM's typed `LLM` options, process shutdown, and server fixtures. SGLang's tests use its own runtime APIs and need only their feature-mark hook; they do not need a second copy of the vLLM support module.
Shared engine input contracts are tested in the engine Python CPU suite. The optional native binding reference and lifecycle module uses vLLM as its conditioning harness and runs in that NPU suite. Each frontend has a separate, matching full-generation case.

## Reference outputs

A reference output is what the upstream framework returns for one fixed request, recorded on the hardware it runs on.
A test compares with it when that framework cannot run beside the test host.
It is never our own output, which would only pin today's behavior ([Assert against an oracle](../design/testing.md#assert-against-an-oracle)).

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

## Evaluate a model

[Evaluation principles](../design/evaluation.md) explains what each tool measures. Run them from the repository root, in the vLLM environment.

Compare a text checkpoint's next-token distribution with the upstream model's, which the host computes in FP32 (this also needs `pyarrow`):

```bash
python -m integrations.evaluation.fidelity --model {{ served.id }} --output records.jsonl
```

Measure a sweep with its energy. `power run` samples the boards of the chips the command opens; pass `--save-detailed` to `vllm bench serve`, whose request times place each window:

```bash
python -m integrations.evaluation.power run --output power.jsonl -- \
  python -m vllm.benchmarks.sweep.serve --output-dir sweep/<checkpoint> --experiment-name 128-128 ...
python -m integrations.evaluation.serving --sweep sweep --framework vllm \
  --model {{ served.id }} --power power.jsonl --output records.jsonl
```

Drive an image server, vLLM-Omni's or SGLang Diffusion's, and record its rows the same way:

```bash
python -m integrations.evaluation.images --model <checkpoint> --steps 28 --output sweep/<checkpoint>
```

Score a running server on a task:

```bash
uvx --from 'lm-eval[api]==0.4.13' lm-eval run --model local-completions \
  --model_args "model={{ served.id }},base_url=http://localhost:8000/v1/completions,num_concurrent=64,tokenizer_backend=None,tokenized_requests=False" \
  --tasks {{ inventory.tasks.text.accuracy | join(",") }} --gen_kwargs temperature=0 --output_path results
python -m integrations.evaluation.accuracy --results results --framework vllm \
  --model {{ served.id }} --output records.jsonl
```

## Measurement implementation

How CI records the three levels defined in [Models](../models/index.md#what-is-measured):

| Level | Span | Recorded by |
| --- | --- | --- |
| Kernel | `NPU` span in a `forward` span | Chrome trace |
| Forward | `forward` span | Chrome trace |
| Serving | Client-observed request | `vllm bench serve`, for vLLM and SGLang |

- Kernel time is `begin_cycle` to `end_cycle`, aggregated per kernel. Forward time is recorded in microseconds and published in milliseconds.
- The [`metrics/collect` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/collect/action.yml) downloads traces and turns them into records, taking the median across steps, and gathers the records the evaluation tools wrote. Steps run one at a time, so a kernel span belongs to the `forward` span it is recorded in.
- The [`metrics/publish` action](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/actions/metrics/publish/action.yml) publishes them. For a pull request it compares against the baseline revision within each level's budget in the [model inventory](../models/inventory.json).
- Serving records median time to first token, time per output token and whole-request latency per concurrency width and workload, using vLLM's sweep tool in the [bench workflow](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/.github/workflows/bench.yml).
