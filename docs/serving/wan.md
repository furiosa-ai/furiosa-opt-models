---
hide: [toc]
---

# Wan 2.1 and 2.2

Wan generates a silent video from a text prompt and an optional negative prompt.
One vLLM-Omni or SGLang control worker uses four RNGD chips for UMT5 prompt encoding, both predictions at each step, classifier-free guidance, UniPC updates and video decoding.
The framework tokenizes the prompts, draws the initial noise and packages the video.
The engine selects the sampling schedule from the checkpoint.

## Checkpoint and settings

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

## vLLM-Omni serving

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

## SGLang Diffusion serving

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
