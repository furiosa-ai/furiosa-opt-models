---
hide: [toc]
---

# Wan 2.1

Wan 2.1 T2V 14B generates a silent video from a text prompt and an optional negative prompt.
One vLLM-Omni worker keeps the UMT5 encoder, transformer and video decoder resident on four RNGD chips across requests.
RNGD runs both prompt encodings, the positive and negative predictions at each step, classifier-free guidance, the UniPC updates and the causal decoder.
The host tokenizes the prompts, draws the initial noise, prepares the schedule and packages the video.

## Checkpoint and settings

Use the [Wan 2.1 T2V 14B Diffusers checkpoint](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers/tree/38ec498cb3208fb688890f8cc7e94ede2cbd7f68).
For a local snapshot, point the server at the folder containing `model_index.json`, `tokenizer/`, `text_encoder/`, `transformer/`, `scheduler/` and `vae/`.

| Setting | Supported values |
| --- | --- |
| Size | 832 × 480 pixels |
| Frames | 9 or 81, default 81 |
| Prompt length | Each prompt uses up to 512 tokens, including the end-of-sequence token. Longer prompts are truncated on the right. |
| Sampling | UniPC with a flow shift of 3 and 1–128 steps, default 50 |
| Guidance scale | 5.0 |
| Concurrency | One request at a time, one video per request |

Use eager mode with a single sequence and no diffusion cache.
The pipeline accepts text only and runs without quantization, LoRA adapters, offloading or sleep mode.

## Serving

Follow [Installation](../getting-started/installation.md) to install the vLLM plugin with the `omni` extra.
Set `FURIOSA_VISIBLE_CHIPS` to four free RNGD chips on the host.
Each chip must have all eight PEs available.

```bash
FURIOSA_VISIBLE_CHIPS=4,5,6,7 vllm serve /path/to/Wan2.1-T2V-14B-Diffusers \
    --omni --enforce-eager --cache-backend none --max-num-seqs 1 \
    --stage-init-timeout 3600 --init-timeout 3600 --host 127.0.0.1 --port 8000
```

After the worker loads the checkpoint and completes warmup, send a multipart request to the synchronous video endpoint.
Set `width` and `height` together and choose `num_frames=9` or `num_frames=81`.
Omni treats `num_frames=1` as an omitted frame count, so both select the 81-frame default.
This example saves an 81-frame MP4 at 16 FPS.

```bash
curl --fail-with-body --output wan.mp4 http://127.0.0.1:8000/v1/videos/sync \
    -F 'prompt=A red tram crosses a bridge in the morning mist. The camera tracks it from the riverbank.' \
    -F 'negative_prompt=blur, text, watermark' \
    -F width=832 -F height=480 -F num_frames=81 -F fps=16 \
    -F num_inference_steps=50 -F guidance_scale=5.0 -F seed=42
```
