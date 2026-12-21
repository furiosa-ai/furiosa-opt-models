# Diffusion serving

Diffusion support uses each framework's native API, and the engine runs supported model computation on RNGD.
The plugin translates native requests to complete Rust model execution; the serving framework keeps its Python and HTTP request/response APIs.

## Framework integrations

Each integration has an optional package extra. Install it from the linked guide, then use the framework API shown in a supported model profile.

| Framework API | Plugin extra | Install guide |
| --- | --- | --- |
| vLLM-Omni | `furiosa-opt-vllm[omni]` | [Install vLLM](../getting-started/installation.md#vllm) |
| SGLang Diffusion | `furiosa-opt-sglang[diffusion]` | [Install SGLang](../getting-started/installation.md#sglang) |

The profile defines the supported checkpoint, task, input shape, and resource limits. Support for one profile does not imply support for every diffusion model or task that a framework can load.

| Model profile | vLLM-Omni | SGLang Diffusion |
| --- | --- | --- |
| [MiniMax H3 FL2VA](#example-minimax-h3-fl2va) | Video with stereo audio | Video with stereo audio |
| [Wan 2.1 T2V 14B and Wan 2.2 T2V A14B](#wan-21-and-22) | Silent video | Silent video |

SGLang can register both families with `SGLANG_EXTERNAL_MODEL_PACKAGE=furiosa_opt_sglang.diffusion`.
The model-specific H3 package remains available with the same selector semantics.
For both profiles, vLLM-Omni checks native cancellation between completed engine steps. SGLang 0.5.22 reports step progress, but its synchronous diffusion stage API supplies no request cancellation state to the model, so an in-flight generation cannot be stopped between steps through that API.

## TeaCache

TeaCache reuses transformer residuals on selected denoising steps. vLLM-Omni selects it with its native `--cache-backend tea_cache` and `--cache-config` options; availability and thresholds depend on the supported model profile.

## Example: MiniMax H3 FL2VA

MiniMax H3 FL2VA is a supported diffusion profile. It specifies the checkpoint revision, request shape, serving commands, model-specific tests, and framework limits.
See [Testing and benchmarking](../develop/testing.md) for the general test workflow.

### Selected profile

| Setting | Profile |
| --- | --- |
| Checkpoint | `MiniMaxAI/MiniMax-H3`, revision pinned in the [model inventory](../models/inventory.json), FL2VA |
| Placement | Four RNGD chips; one framework worker |
| Requests | One active request; batch size one |
| Video | 1344 × 768, 124 frames at 24 FPS |
| Requested duration | Five seconds |
| Audio | Stereo, 32 kHz |
| Text | Runtime prompt length up to 2048 tokens |

The denoiser and video/audio decoders remain resident.
The text encoder keeps a memory-sized prefix of its first 50 layers resident and streams the rest across the same four chips.
It returns rows before final normalization.
Text length counts tokens after tokenization and prompt formatting, before padding.
Runtime valid lengths control visibility; requests exceeding the configured capacity are rejected.

Five seconds is the request value: 124 frames at 24 FPS represent about 5.167 seconds, and the audio profile contains 165600 samples per channel (5.175 seconds).
Returned duration therefore extends beyond the requested five seconds.

### Serving

Point the command at the `FL2VA` directory for the inventory-pinned revision.
Each framework uses one control worker to drive four selected chips; replace the example chip IDs with yours.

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

    The engine retains H3 probe and residual rows; Omni applies the scalar policy and resets retained rows for each generation.

=== "SGLang Diffusion"

    Install the system `ffmpeg` and `ffprobe` tools required by SGLang's output path.

    SGLang uses `model_path` as the sole selector for this fixed FL2VA profile. Leave `model_variant` and `model_subfolder` unset; explicit values, including `fl2va`, are rejected as redundant selectors. A Hub ID or local repository root resolves to `FL2VA`; a direct FL2VA directory is used as supplied.

    ```bash
    SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu \
    FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
    SGLANG_EXTERNAL_MODEL_PACKAGE=furiosa_opt_sglang.minimax_h3 \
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
    The custom pipeline keeps SGLang's native token formatting, independent seeded noise streams, progress and media delivery. Rust owns text encoding, sigma schedules, solver updates and decoding.

The engine owns H3 computation and all four RNGD chips in both examples.
vLLM-Omni requires eager execution and `--trust-remote-code` to construct component skeletons from this checkpoint.
Its startup timeouts accommodate observed loading time; they are startup limits, not request latency targets.
Startup reads the whole checkpoint, about 144 GB, so it takes longer on a slower disk; raise both timeouts there.

### Sampling and execution

The common `diffusion.Pipeline` selects H3 from the checkpoint and executes a tagged H3 request. vLLM supports its native `step_execution=True` protocol for one request. Progressive `streaming_output=True` remains unsupported. The pinned Omni step runner refuses cache backends, so step execution with `tea_cache` is rejected at startup; whole-request TeaCache remains supported. Euler is available through both native adapters; vLLM also exposes its native `res_multistep` sampler and same-canvas `latent_refine` option. SGLang retains its native minimum-step admission and Euler-only interface, and executes the same Rust session to completion inside one native stage. These native option differences are separate from checkpoint/profile selection.

The existing native vLLM `additional_information.encoder_output` handoff remains supported. The engine accepts its BF16 hidden states and matching text-role token tags (all 1) as one typed conditioning value, without requiring or re-tokenizing a prompt. Upstream tag 0 selects video modulation, which the compiled text stream does not implement; it is rejected before device submission instead of silently executing as text. Source media and latent-editing inputs remain outside the fixed T2VA profile and are explicitly refused.

Both adapters map their native options into `GenerationRequest.h3` and preserve the native H3 noise recipe: two CPU generators are independently reset to the same seed, one for raw video and one for channel-major audio. Latent statistics, solver history and decoded pixel normalization stay in Rust.

vLLM uses strict sigma-grid admission; SGLang uses unique-consecutive sigmas. Their default grids agree. For an extreme shift such as `1e12`, SGLang may execute fewer steps after collapsing FP32 duplicates, while vLLM rejects the grid. The framework boundary is described in [Integrating frameworks](../engine/frameworks.md#diffusion-pipeline-ownership).

The engine checkpoints a generation before text encoding, after preparation, at each completed step, and after decoding. A callback failure keeps its original Python exception; failed or cancelled generation releases the H3 state lease and its retained cache.

### Stepped sessions and external schedulers

`Pipeline.begin(request)` owns one accepted request through prediction, update and decode. A managed H3/Wan session supports `step()` and final `decode()`; `Pipeline.generate(request)` drains that identical lifecycle in Rust. The native vLLM H3 adapter maps `prepare_encode`, `denoise_step`, `step_scheduler` and `post_decode` to begin, predict, advance and decode. Its request state holds the Session and real two-dimensional video rows. Audio velocity remains in Rust until advance applies both solver updates. Step mode rejects multiple outputs, `quality=high`, latent refinement, distributed offloading and progressive streaming.

An external scheduler such as [Difflet's pinned H3 backend](https://github.com/ai-decentralized/Difflet/blob/c50e8804bc6afc5d1c476c6e5619417420052be0/difflet/backends/furiosa/minimax_h3/resident.py) uses an explicit H3 external request. Its tokenized or precomputed text is encoded once during begin; each `H3StepInput` contains normalized FP32 video/audio rows and the caller's timestep pair. `H3Prediction` contains velocities. The caller applies its scheduler and eventually passes normalized `H3Latents` to decode. Checkpoint statistics, canonical positions/packing and both decoders remain in the Engine; no standalone component views are exposed.

```python
import torch
from furiosa_opt_engine import HostTensor
from furiosa_opt_engine.diffusion import GenerationRequest, H3Latents, H3StepInput

session = pipeline.begin(
    GenerationRequest.h3_external(
        tokens=token_ids,
        steps=len(video_scheduler.timesteps),
    )
)
try:
    for video_t, audio_t in zip(video_scheduler.timesteps, audio_scheduler.timesteps, strict=True):
        prediction = session.predict(
            H3StepInput(
                HostTensor.from_dlpack(video_rows[0].contiguous()),
                HostTensor.from_dlpack(audio_rows[0].contiguous()),
                (float(video_t), float(audio_t)),
            ),
            decide=cache_decision,
        )
        video_rows = video_scheduler.step(
            torch.from_numpy(prediction.video_velocity).unsqueeze(0),
            video_t,
            video_rows,
            return_dict=False,
        )[0]
        audio_rows = audio_scheduler.step(
            torch.from_numpy(prediction.audio_velocity).unsqueeze(0),
            audio_t,
            audio_rows,
            return_dict=False,
        )[0]
    output = session.decode(
        H3Latents(
            HostTensor.from_dlpack(video_rows[0].contiguous()),
            HostTensor.from_dlpack(audio_rows[0].contiguous()),
        )
    )
finally:
    session.cancel()
```

The example preserves the pinned Difflet scheduler’s batched FP32 latent rows, removing the singleton batch only at the typed Engine row boundary. The external request count is the number of actual prediction calls: Difflet uses N grid points and N-1 timesteps, with at least two grid points. A `decide(means)` callback enables external TeaCache and returns whether to run the full transformer; `means` is `None` before a reusable cache exists, otherwise the FP32 delta/norm pair. The first call always computes without a reusable cache. Omitting it disables external caching. Managed requests use their stored Rust cache policy and accept no external decision override.

A Session holds context-wide exclusive admission even while idle. Each public operation transfers same-thread reentry tracking if a frontend changes threads. Cancel, execution errors, callback errors and drop release numerical state/cache and the lease; no incomplete request decodes. vLLM explicitly cancels a Session when its scheduler retires the request, even if the native cached input batch still holds that state. SGLang retains its existing progress hook and whole-stage lifecycle.

### Unsupported scope

Only FL2VA text-to-video-and-audio requests without conditioning media are supported. Ref2VA, other H3 tasks, additional resolutions or media shapes, batching or concurrent requests, LoRA, and FastH3 adapter fusion are outside this profile.
Extra encoder chips and separate resident text stages are also outside scope.

SGLang refuses multiple workers, request batching, framework compilation, ComfyUI execution, TeaCache, Cache-DiT, Spectrum, incompatible attention metadata, and streaming frame callbacks. The engine serializes active inference on its one H3 pipeline.
vLLM-Omni refuses sleep/wake, framework weight offloading, quantization overrides, LoRA adapters, multiple Omni workers, and execution without eager mode.
The engine refuses KV-cache options, batch-invariant attention tiling, and partial-layer loading.
Lifecycle support in other models does not establish H3 support.

### H3 tests

H3 device tests use the `model(name="MiniMaxAI/MiniMax-H3")` marker for selection and the generic `local_checkpoint` marker for local inputs.
They run only when `--checkpoint PATH` is supplied and require four free chips. The checkpoint option is registered by the selected NPU suite; include its test path in the command.
Download the pinned checkpoint once and reuse its Hugging Face cache:

```bash
H3_REVISION="$(python -c 'import json; print(next(f["revision"] for f in json.load(open("docs/models/inventory.json"))["fixtures"] if f["id"] == "MiniMaxAI/MiniMax-H3"))')"
hf download MiniMaxAI/MiniMax-H3 \
  --revision "$H3_REVISION" --include 'FL2VA/**'
```

#### Engine tests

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

#### Framework generation

Each frontend runs one opt-in full-generation case with the same text prompt, seed, 50 denoising steps, shift settings, and output profile. The cases check the generated video/audio container rather than compare numerical values.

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

#### Whole-request numerical reference and lifecycle

A focused vLLM NPU module supplies recorded GPU conditioning through the shared whole-request Pipeline and checks the raw frame/waveform oracle. It uses the current native request adapter and requires the `omni` extra, four free chips, and the pinned private capture under `MiniMaxAI--MiniMax-H3@<first-seven-revision-characters>/` (`manifest.json`, `inputs.safetensors`, `outputs.safetensors`).

```bash
python -m pytest -m 'model(name="MiniMaxAI/MiniMax-H3")' --checkpoint /path/to/the/downloaded/snapshot/FL2VA \
  --references /private/references integrations/furiosa-opt-vllm/tests/npu/test_minimax_h3_reference.py
```

`test_raw_reference` supplies the recorded GPU conditioning for a 77-token prompt, runs 50 denoising steps, and compares five decoded frames and the full stereo waveform with the GPU reference. It submits precomputed text conditioning through the native request adapter. Shared Rust lifecycle tests cover cancellation and lease recovery; a CPU adapter contract test checks the H3 TeaCache option mapping. The raw-reference case requires private capture assets.
Keep reference files and test logs in private storage. The reference oracle is independent of the two frontend generation contracts; neither frontend requires a separate SGLang-specific oracle.

### Checkpoint access

MiniMax H3 weights are not included.
Obtain them from MiniMax under the [MiniMax H3 Community License and Acceptable Use Policy](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).

## Wan 2.1 and 2.2

Wan generates a silent video from a text prompt and an optional negative prompt.
One vLLM-Omni or SGLang control worker uses four RNGD chips for UMT5 prompt encoding, both predictions at each step, classifier-free guidance, UniPC updates and video decoding.
The framework tokenizes the prompts, draws the initial noise and packages the video.
The engine selects the sampling schedule from the checkpoint.

### Checkpoint and settings

Point the server at a Diffusers snapshot containing `model_index.json`, `tokenizer/`, `text_encoder/`, `transformer/`, `scheduler/` and `vae/`.
Wan 2.2 also requires `transformer_2/`.
The pipeline selects the sampling settings from the checkpoint.

| Checkpoint | Default steps | Flow shift | Guidance scale |
| --- | ---: | ---: | --- |
| [Wan 2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/tree/38ec498cb3208fb688890f8cc7e94ede2cbd7f68) | 50 | 3 | 5 |
| [Wan 2.2 T2V A14B](https://huggingface.co/Wan-AI/Wan2.2-T2V-A14B-Diffusers/tree/5be7df9619b54f4e2667b2755bc6a756675b5cd7) | 40 | 12 | 4 for high noise, 3 for low noise |

Wan 2.1 keeps one transformer on the four chips across requests.
For Wan 2.2, allow about 52 GiB of page-locked host memory for the two sets of transformer blocks in addition to the memory needed to load the checkpoint.
The worker packs the weights once at startup and transfers one set of blocks at a time to the same four chips.
The 480p sampling schedule overrides the checkpoint's stored flow shift of 3 with 12.
At the default 40 steps, the high-noise expert handles the first 26 steps and the low-noise expert handles the remaining 14.
For other step counts the switch still occurs when the timestep falls below 875.

| Setting | Supported values |
| --- | --- |
| Size | 832 × 480 pixels |
| Frames | 9 or 81, default 81 |
| Prompt length | Each prompt uses up to 512 tokens, including the end-of-sequence token. Longer prompts are truncated on the right. |
| Sampling | UniPC with 1–128 steps |
| Concurrency | One request at a time, one video per request |

Use eager mode with a single sequence and no diffusion cache.
The pipeline accepts text only and runs without quantization, LoRA adapters, framework offloading or sleep mode.

### vLLM-Omni serving

Follow [Installation](../getting-started/installation.md) to install the vLLM plugin with the `omni` extra.
Set `FURIOSA_VISIBLE_CHIPS` to four free RNGD chips on the host.
Each chip must have all eight PEs available.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 vllm serve /path/to/Wan2.2-T2V-A14B-Diffusers \
    --omni --enforce-eager --cache-backend none --max-num-seqs 1 \
    --stage-init-timeout 3600 --init-timeout 3600 --host 127.0.0.1 --port 8000
```

After the worker loads the checkpoint and completes warmup, send a multipart request to the synchronous video endpoint.
Set `width` and `height` together and choose `num_frames=9` or `num_frames=81`.
Omni treats `num_frames=1` as an omitted frame count, so both select the 81-frame default.
This example uses the loaded checkpoint’s default steps and guidance and saves an 81-frame MP4 at 16 FPS.

```bash
curl --fail-with-body --output wan.mp4 http://127.0.0.1:8000/v1/videos/sync \
    -F 'prompt=A red tram crosses a bridge in the morning mist. The camera tracks it from the riverbank.' \
    -F 'negative_prompt=blur, text, watermark' \
    -F width=832 -F height=480 -F num_frames=81 -F fps=16 \
    -F seed=42
```

### SGLang Diffusion serving

Install the SGLang plugin with the `diffusion` extra and the system `ffmpeg` and `ffprobe` tools.
Use SGLang's native `model_path`, `revision` and `model_subfolder` options to select the checkpoint.
The external package registers both H3 and Wan; H3 retains its fixed `model_path` selector.
SGLang keeps its prompt, seed and output-file semantics. The engine owns the complete Wan generation.

```bash
SGLANG_DIFFUSION_PLATFORM_OVERRIDE=cpu \
FURIOSA_VISIBLE_CHIPS=4,5,6,7 \
SGLANG_EXTERNAL_MODEL_PACKAGE=furiosa_opt_sglang.diffusion \
python - <<'PYTHON'
from sglang.multimodal_gen import DiffGenerator

generator = DiffGenerator.from_pretrained(
    model_path="/path/to/Wan2.2-T2V-A14B-Diffusers",
    backend="sglang",
    num_gpus=1,
    batching_max_size=1,
)
try:
    result = generator.generate(
        {
            "prompt": "A kite flies above a beach",
            "negative_prompt": "blur",
            "width": 832,
            "height": 480,
            "num_frames": 9,
            "seed": 42,
        }
    )
finally:
    generator.shutdown()
PYTHON
```

SGLang returns its native generated-media result and writes MP4 output through its own output path.
Wan requires one CPU control worker, native seeded CPU generators and all engine compute components.
Compilation, framework caches, component offloading, LoRA, alternate precision, conditioning media and trajectory outputs are refused.
The compiled engine accepts exactly 9 or 81 frames; SGLang's synthetic warmup uses 9.

### Wan tests

The vLLM-Omni and SGLang Diffusion NPU cases each run 9, 81, then 9 frames in one worker. They use two steps for Wan 2.1 and three for Wan 2.2, which reaches both experts. Replaying the short request checks seeded noise and causal decoder state. Select the model marker and local checkpoint path for the Wan version under test; these commands show Wan 2.2.

=== "vLLM-Omni"

    Install the `omni` extra, then run:

    ```bash
    python -m pytest -m 'model(name="Wan-AI/Wan2.2-T2V-A14B-Diffusers")' \
      --checkpoint /path/to/Wan2.2-T2V-A14B-Diffusers \
      integrations/furiosa-opt-vllm/tests/npu/test_wan.py
    ```

=== "SGLang Diffusion"

    Install the `diffusion` extra, then run:

    ```bash
    python -m pytest -m 'model(name="Wan-AI/Wan2.2-T2V-A14B-Diffusers")' \
      --checkpoint /path/to/Wan2.2-T2V-A14B-Diffusers \
      integrations/furiosa-opt-sglang/tests/npu/test_wan.py
    ```
