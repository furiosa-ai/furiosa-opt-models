---
hide: [toc]
---

# MiniMax H3

MiniMax H3 generates video with stereo audio from text on four RNGD chips.
See [Test MiniMax H3](../develop/testing.md#test-minimax-h3) for the Rust tests and opt-in GPU reference comparison.

## MiniMaxAI/MiniMax-H3

The published checkpoint runs with the fixed four-chip profile below.

### Selected profile

The selected profile fixes placement and media dimensions while allowing variable prompt length.

| Setting | Profile |
| --- | --- |
| Checkpoint | `MiniMaxAI/MiniMax-H3`, revision `42ed227ee7df40d41602854ae760620d6eb651fe`, FL2VA |
| Placement | Four explicitly selected RNGD chips; one frontend worker |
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

Follow [Installation](../getting-started/installation.md) and install the `furiosa-opt-vllm` plugin with its `omni` extra.
Point the command at the `FL2VA` directory from the checkpoint revision above.
Select four free chips explicitly; replace the example IDs with your selected chips.
The command runs without TeaCache.

=== "vLLM-Omni"

    ```bash
    FURIOSA_VISIBLE_CHIPS=4,5,6,7 vllm serve /path/to/MiniMax-H3/FL2VA \
      --omni --trust-remote-code --task-type t2va --enforce-eager \
      --stage-init-timeout 900 --init-timeout 900 \
      --host 127.0.0.1 --port 8000
    ```

One Omni worker drives all four chips.
Eager execution is required.
The frontend loads checkpoint code to construct component skeletons, so `--trust-remote-code` is required for this checkpoint.
The explicit startup timeouts accommodate the observed loading time; they are startup limits, not request latency targets.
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

Additional resolutions or media shapes, batching or concurrent requests, image/video conditioning, LoRA, and FastH3 adapter fusion are outside this profile.
Extra encoder chips and separate resident text stages are also outside scope.

The H3 integration refuses sleep/wake, frontend weight offloading, quantization overrides, LoRA adapters, multiple Omni workers, and execution without eager mode.
The engine refuses KV-cache options, batch-invariant attention tiling, and partial-layer loading.
Lifecycle support in other models does not establish H3 support.

### Weights

MiniMax H3 weights are not included.
Obtain them from MiniMax under the [MiniMax H3 Community License and Acceptable Use Policy](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE).
