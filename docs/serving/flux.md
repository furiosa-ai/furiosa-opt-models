---
hide: [toc]
---

# FLUX.1-dev

FLUX.1-dev generates an image from text on one RNGD chip.
CLIP-L, T5-XXL, the transformer and the VAE decoder all run on the chip; vLLM-Omni or SGLang Diffusion tokenizes, schedules the denoising steps and post-processes the image.
See [Test FLUX.1-dev](../develop/testing.md#test-flux1-dev) for the component tests.

## black-forest-labs/FLUX.1-dev

### Selected profile

| Setting | Profile |
| --- | --- |
| Checkpoint | `black-forest-labs/FLUX.1-dev`, revision `45d95c497444bbaebe766e1528792fc9158c0c3a` (gated) |
| Placement | One RNGD chip; one framework worker |
| Requests | Batch rows run one after another |
| Image | 1024 × 1024 |
| Text | CLIP's 77 tokens and T5's 512 tokens (`max_sequence_length` 512) |
| Guidance | The transformer's learned guidance (`guidance_scale`); no true classifier-free guidance |

Every component's weights stay resident on the chip, about 34 GB in BF16.
Another image size or `max_sequence_length` is refused.

### Latency

Measured on one chip, one 1024 × 1024 image with 28 steps and guidance 3.5:

| Stage | vLLM-Omni `Omni.generate` | SGLang `DiffGenerator.generate` |
| --- | --- | --- |
| One image, end to end | 14.2 s | 14.1 s |
| One transformer step | 0.46 s | 0.46 s |
| VAE decoder | 0.74 s | 0.73 s |
| T5-XXL and CLIP-L encoders | 0.51 s | 0.51 s |

The rest of an image, about 0.3 s, is CLIP, the framework's host work, and one launch per adaptive norm that computes every step's modulation ahead.

Each component agrees with diffusers' and Transformers' FP32 computation of the same inputs: the transformer's velocity within 1.3% relative RMS, the VAE's image within 0.6%, CLIP's pooled embedding within 0.9%.
T5-XXL's rows are within 6.4%, as Transformers' own BF16 encoder is within 5.5%.

### Serving

Follow [Installation](../getting-started/installation.md) and install the `furiosa-opt-vllm` plugin with its `omni` extra, or the `furiosa-opt-sglang` plugin with its `diffusion` extra.
Accept the checkpoint's license on the Hugging Face Hub and point the command at the downloaded pipeline directory.
Select one free chip explicitly; replace the example ID with your selected chip.

=== "vLLM-Omni"

    ```bash
    FURIOSA_VISIBLE_CHIPS=3 vllm serve /path/to/FLUX.1-dev \
      --omni --enforce-eager \
      --stage-init-timeout 900 --init-timeout 900 \
      --host 127.0.0.1 --port 8000
    ```

    Eager execution is required.
    Startup reads the whole checkpoint, about 34 GB of the components the chip computes; raise both timeouts on a slower disk.

=== "SGLang"

    ```bash
    FURIOSA_VISIBLE_CHIPS=3 sglang serve --model-type diffusion \
      --model-path /path/to/FLUX.1-dev \
      --host 127.0.0.1 --port 8000
    ```

    The plugin selects its diffusion platform and serves SGLang's `FluxPipeline` through the engine; the chip is the first one `FURIOSA_VISIBLE_CHIPS` lists.
    SGLang embeds `--embedded-cfg-scale` (3.5 by default) as the guidance, not a request's `guidance_scale`.
    A negative prompt, LoRA adapters, `--num-gpus` other than 1 and `--enable-torch-compile` are refused.
    SGLang's `diffusion` extra installs the CUDA-only `vsa` package, whose import fails on a host without CUDA; install the plugin's `diffusion` extra instead.

Images are requested through the OpenAI images API:

```bash
curl -s 127.0.0.1:8000/v1/images/generations -H 'Content-Type: application/json' \
  -d '{"prompt": "a red fox sitting in fresh snow, photograph", "size": "1024x1024",
       "num_inference_steps": 28, "seed": 0, "response_format": "b64_json"}'
```
