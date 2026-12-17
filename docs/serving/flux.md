---
hide: [toc]
---

# FLUX.1-dev

FLUX.1-dev generates an image from text on one RNGD chip.
CLIP-L, T5-XXL, the transformer and the VAE decoder all run on the chip; vLLM-Omni tokenizes, schedules the denoising steps and post-processes the image.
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

Measured through vLLM-Omni's offline `Omni.generate` on one chip, one 1024 × 1024 image with 28 steps and `guidance_scale` 3.5:

| Stage | Time |
| --- | --- |
| Load and warm-up | 28 s |
| One image, end to end | 18.3 s |
| One transformer step | 0.59 s |
| VAE decoder | 0.73 s |
| T5-XXL encoder | 0.86 s |

The rest of an image, about 0.3 s, is CLIP, the framework's host work, and one launch per adaptive norm that computes every step's modulation ahead.

Each component agrees with diffusers' and Transformers' FP32 computation of the same inputs: the transformer's velocity within 1.3% relative RMS, the VAE's image within 0.6%, CLIP's pooled embedding within 0.9%.
T5-XXL's rows are within 6.4%, as Transformers' own BF16 encoder is within 5.5%.

### Serving

Follow [Installation](../getting-started/installation.md) and install the `furiosa-opt-vllm` plugin with its `omni` extra.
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
