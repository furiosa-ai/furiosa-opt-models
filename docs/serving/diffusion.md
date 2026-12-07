# Diffusion serving

Diffusion support uses each framework's native API, and the engine runs supported model computation on RNGD.
The plugin adapts component calls; the serving framework keeps its Python and HTTP request/response APIs.

## Framework integrations

Each integration has an optional package extra. Install it from the linked guide, then use the framework API shown in a supported model profile.

| Framework API | Plugin extra | Install guide |
| --- | --- | --- |
| vLLM-Omni | `furiosa-opt-vllm[omni]` | [Install vLLM](../getting-started/installation.md#vllm) |
| SGLang Diffusion | `furiosa-opt-sglang[diffusion]` | [Install SGLang](../getting-started/installation.md#sglang) |

The profile defines the supported checkpoint, task, input shape, and resource limits. Support for one profile does not imply support for every diffusion model or task that a framework can load.

## Example: MiniMax H3 FL2VA

MiniMax H3 FL2VA is the currently validated diffusion profile. It uses the framework integrations above and specifies the supported checkpoint revision, request shape, serving commands, and framework-specific limits.
See [Test MiniMax H3](../develop/testing.md#test-minimax-h3) for engine tests and opt-in framework tests.

### Selected profile

| Setting | Profile |
| --- | --- |
| Checkpoint | `MiniMaxAI/MiniMax-H3`, revision `42ed227ee7df40d41602854ae760620d6eb651fe`, FL2VA |
| Placement | Four explicitly selected RNGD chips; one framework worker |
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

Point the command at the `FL2VA` directory for the revision above.
Each framework uses one control worker to drive four selected chips; replace the example chip IDs with yours.

=== "vLLM-Omni"

    Use eager mode:

    ```bash
    FURIOSA_VISIBLE_CHIPS=4,5,6,7 vllm serve /path/to/MiniMax-H3/FL2VA \
      --omni --trust-remote-code --task-type t2va --enforce-eager \
      --stage-init-timeout 900 --init-timeout 900 \
      --host 127.0.0.1 --port 8000
    ```

    The command runs without TeaCache.

=== "SGLang Diffusion"

    Install the system `ffmpeg` and `ffprobe` tools required by SGLang's output path.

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
    The custom pipeline keeps SGLang's text, timestep, solver, and media orchestration; engine components own the model computations.

The engine owns H3 computation and all four RNGD chips in both examples.
vLLM-Omni requires eager execution and `--trust-remote-code` to construct component skeletons from this checkpoint.
Its startup timeouts accommodate observed loading time; they are startup limits, not request latency targets.
Startup reads the whole checkpoint, about 144 GB, so it takes longer on a slower disk; raise both timeouts there.

### TeaCache

To enable the H3 TeaCache policy, append these flags to the serving command:

```bash
--cache-backend tea_cache --cache-config '{"rel_l1_thresh": 0.17}'
```

TeaCache reuses transformer residuals on selected denoising steps.
The engine retains the probe and residual rows, while Omni applies the scalar policy.
Each new generation resets the retained rows.

### Unsupported scope

Only FL2VA text-to-video-and-audio requests without conditioning media are supported. Ref2VA, other H3 tasks, additional resolutions or media shapes, batching or concurrent requests, LoRA, and FastH3 adapter fusion are outside this profile.
Extra encoder chips and separate resident text stages are also outside scope.

SGLang refuses multiple workers, request batching, framework compilation, Cache-DiT, Spectrum, incompatible attention metadata, and streaming frame callbacks. The engine serializes active inference on its one H3 pipeline.
vLLM-Omni refuses sleep/wake, framework weight offloading, quantization overrides, LoRA adapters, multiple Omni workers, and execution without eager mode.
The engine refuses KV-cache options, batch-invariant attention tiling, and partial-layer loading.
Lifecycle support in other models does not establish H3 support.

### Weights

MiniMax H3 weights are not included.
Obtain them from MiniMax under the [MiniMax H3 Community License and Acceptable Use Policy](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
