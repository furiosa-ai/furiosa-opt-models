# Diffusion serving

vLLM-Omni and SGLang Diffusion use their native plugin APIs; `furiosa-opt-serve` exposes the MiniMax H3 profile through its Rust HTTP API.
This page documents MiniMax H3 FL2VA and the diffusion plugin workflows. The HTTP request and response contract is in the [opt-serve reference](../reference/serve.md#media-encoding-and-video-generation).
To run a pipeline's components without a serving engine, see [Diffusion pipelines](../reference/models.md#diffusion-pipelines).

## Serving-engine integrations

Each integration has an optional package extra. Install it from the linked guide, then use the serving-engine API shown in a supported model profile.

| Serving-engine API | Plugin extra | Install guide |
| --- | --- | --- |
| vLLM-Omni | `furiosa-opt-vllm[omni]` | [Install vLLM](../getting-started/installation.md#vllm) |
| SGLang Diffusion | `furiosa-opt-sglang[diffusion]` | [Install SGLang](../getting-started/installation.md#sglang) |

The profile defines the supported checkpoint, task, model limits, and resource requirements. Support for this profile does not imply support for every diffusion model or task available in an upstream serving engine.

## TeaCache

TeaCache reuses transformer residuals on selected denoising steps. vLLM-Omni selects it with its native `--cache-backend tea_cache` and `--cache-config` options; availability and thresholds depend on the supported model profile.

## Example: MiniMax H3 FL2VA

MiniMax H3 FL2VA is one supported diffusion profile. It specifies the checkpoint revision, request shape, serving commands, model-specific tests, and serving-engine limits.
See [Testing and benchmarking](../develop/testing.md) for the general test workflow.

### Selected profile

| Setting | Profile |
| --- | --- |
| Checkpoint | `MiniMaxAI/MiniMax-H3`, revision pinned in the [model inventory](../models/inventory.json), FL2VA |
| Placement | Four RNGD chips; one serving-engine worker |
| Requests | One active request; batch size one |
| Audio | Stereo, 32 kHz |
| Text | Runtime prompt length up to 2048 tokens |

The HTTP route's request fields and fixed video geometry are defined in the [opt-serve reference](../reference/serve.md#media-encoding-and-video-generation).

The denoiser and video/audio decoders remain resident.
The text encoder keeps a memory-sized prefix of its first 50 layers resident and streams the rest across the same four chips.
It returns rows before final normalization.
Text length counts tokens after tokenization and prompt formatting, before padding.
Runtime valid lengths control visibility; requests exceeding the configured capacity are rejected.

The fixed output frame and audio-sample counts make the returned media slightly longer than the requested five seconds.

### Serving

Point the command at the `FL2VA` directory for the inventory-pinned revision.
Each plugin uses one control worker to drive four selected chips; replace the example chip IDs with yours.

=== "vLLM-Omni"

    Use eager mode:

    ```bash
    FURIOSA_VISIBLE_CHIPS=4,5,6,7 vllm serve /path/to/MiniMax-H3/FL2VA \
      --omni --trust-remote-code --task-type t2va --enforce-eager \
      --stage-init-timeout 900 --init-timeout 900 \
      --host 127.0.0.1 --port 8000
    ```

    This example runs without TeaCache by default. The validated H3 setting is:

    ```bash
    --cache-backend tea_cache --cache-config '{"rel_l1_thresh": 0.17}'
    ```

    The vLLM-Omni hook owns probe and residual state in its worker process and drives the denoiser's stateless `embed()`, `blocks()`, and `head()` stages over device tensors.

=== "SGLang Diffusion"

    Install the system `ffmpeg` and `ffprobe` tools required by SGLang's output path.

    SGLang uses `model_path` as the sole selector for this fixed FL2VA profile. Leave `model_variant` and `model_subfolder` unset; explicit values, including `fl2va`, are rejected as redundant selectors. A Hub ID or local repository root resolves to `FL2VA`; a direct FL2VA directory is used as supplied.

    ```bash
    SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu \
    FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
    SGLANG_EXTERNAL_MODEL_PACKAGE=furiosa_opt_sglang.diffusion \
    python - <<'PY'
    from sglang.multimodal_gen import DiffGenerator

    generator = DiffGenerator.from_pretrained(
        model_path="/path/to/MiniMax-H3/FL2VA",
        backend="sglang",
        num_gpus=1,
        batching_max_size=1,
    )
    try:
        result = generator.generate(
            {
                "prompt": "A paper lantern floats over a quiet lake at dusk.",
                "task": "t2va",
                "conditions": [],
                "target": {
                    "short_edge": 768,
                    "aspect_ratio": "16:9",
                    "duration_seconds": 5.0,
                },
                "num_inference_steps": 50,
                "seed": 424242424251,
            }
        )
    finally:
        generator.shutdown()
    PY
    ```

    Set `SGLANG_EXTERNAL_MODEL_PACKAGE` so SGLang registers the out-of-tree pipeline for `MiniMaxAI/MiniMax-H3`.
    The custom pipeline keeps SGLang's text, timestep, solver, and media orchestration; furiosa-opt-models components own the model computations.

### Rust HTTP path

The `furiosa-opt-serve` HTTP serving engine exposes video generation through `POST /v1/videos/sync`. Its request fields, fixed input geometry, and MP4 response are documented in the [HTTP reference](../reference/serve.md#media-encoding-and-video-generation).

`furiosa-opt-engine` coordinates the H3 pipeline across the four selected RNGD chips and runs the model components supplied by `furiosa-opt-models`.
vLLM-Omni requires eager execution and `--trust-remote-code` to construct component skeletons from this checkpoint.
Its startup timeouts accommodate observed loading time; they are startup limits, not request latency targets.
Startup reads the whole checkpoint, about 144 GB, so it takes longer on a slower disk; raise both timeouts there.

### Unsupported scope

Only FL2VA text-to-video-and-audio requests without conditioning media are supported. Ref2VA, other H3 tasks, additional resolutions or media shapes, batching or concurrent requests, LoRA, and FastH3 adapter fusion are outside this profile.
Extra encoder chips and separate resident text stages are also outside scope.

SGLang refuses multiple workers, request batching, compilation, ComfyUI execution, Cache-DiT, Spectrum, incompatible attention metadata, and streaming frame callbacks. `furiosa-opt-engine` serializes active inference on its one H3 pipeline.
vLLM-Omni refuses sleep/wake, weight offloading, quantization overrides, LoRA adapters, multiple Omni workers, and execution without eager mode.
`furiosa-opt-engine` refuses still-image decoding, KV-cache options, batch-invariant attention tiling, and partial-layer loading.
Lifecycle support in other models does not establish H3 support.

### Tests

H3 device tests use the `model(name="MiniMaxAI/MiniMax-H3")` marker for selection and the generic `local_checkpoint` marker for local inputs.
They run only when `--checkpoint PATH` is supplied and require four free chips. The checkpoint option is registered by the selected NPU suite; include its test path in the command.
Download the pinned checkpoint once and reuse its Hugging Face cache:

```bash
H3_REVISION="$(python -c 'import json; print(next(f["revision"] for f in json.load(open("docs/models/inventory.json"))["fixtures"] if f["id"] == "MiniMaxAI/MiniMax-H3"))')"
hf download MiniMaxAI/MiniMax-H3 \
  --revision "$H3_REVISION" --include 'FL2VA/**'
```

#### furiosa-opt-models tests

The H3 kernel and composition tests use synthetic inputs and run in the normal models test suite on up to four RNGD chips.
To run the four-chip attention and exchange case, make four free chips available before starting.

```bash
cargo furiosa-opt test -p furiosa-opt-kernels --release --lib \
  ops::collective::prefix::tests::attention::compact_live_attention_feeds_whole_exchange_in_one_module_launch \
  -- --exact --test-threads 1
```

#### Plugin generation

Each plugin runs one opt-in full-generation case with the same text prompt, seed, 50 denoising steps, shift settings, and output profile. `furiosa-opt-engine` uses the seed to initialize its deterministic noise stream; the frontends do not promise byte-identical media across serving engines. The cases check the generated video/audio container rather than compare numerical values.

=== "vLLM-Omni"

    Install the `omni` extra:

    ```bash
    python -m pytest -m 'model(name="MiniMaxAI/MiniMax-H3")' --checkpoint /path/to/the/downloaded/snapshot/FL2VA \
      integrations/furiosa-opt-vllm/tests/npu/test_minimax_h3.py
    ```

=== "SGLang Diffusion"

    Install the `diffusion` extra:

    ```bash
    python -m pytest -m 'model(name="MiniMaxAI/MiniMax-H3")' --checkpoint /path/to/the/downloaded/snapshot/FL2VA \
      integrations/furiosa-opt-sglang/tests/npu/test_minimax_h3.py
    ```

#### Native binding reference and lifecycle

A separate vLLM NPU module preserves the recorded GPU conditioning, raw frame/waveform oracle, and composable submodule equivalence checks. It uses vLLM as a conditioning harness and requires the `omni` extra, four free chips, and the pinned private capture under `MiniMaxAI--MiniMax-H3@<first-seven-revision-characters>/` (`manifest.json`, `inputs.safetensors`, `outputs.safetensors`).

```bash
python -m pytest -m 'model(name="MiniMaxAI/MiniMax-H3")' --checkpoint /path/to/the/downloaded/snapshot/FL2VA \
  --references /private/references integrations/furiosa-opt-vllm/tests/npu/test_minimax_h3_native.py
```

`test_raw_reference` supplies the recorded GPU conditioning for a 77-token prompt, runs 50 denoising steps, and compares five decoded frames and the full stereo waveform with the GPU reference. It enters after text encoding and calls the components directly. The submodule equivalence case uses deterministic synthetic conditioning and verifies that `embed -> blocks -> head` matches `Denoiser.forward` with only the local checkpoint; only the raw-reference case requires private capture assets.
Keep reference files and test logs in private storage. The reference oracle is independent of the two frontend generation contracts; neither frontend requires a separate SGLang-specific oracle.

### Checkpoint access

MiniMax H3 weights are not included.
Obtain them from MiniMax under the [MiniMax H3 Community License and Acceptable Use Policy](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
