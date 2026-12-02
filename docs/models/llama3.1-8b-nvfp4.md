---
hide: [toc]
---

# Llama 3.1 8B NVFP4

The verified checkpoint is `nvidia/Llama-3.1-8B-Instruct-NVFP4` at revision
`bdb54e24298451af785c0ac63c1b485e9b7400a2`, using NVIDIA Model Optimizer (ModelOpt)'s native
NVFP4 format. Support covers the Llama 3.1 8B configuration the engine compiles: it loads NVFP4
projection weights and keeps activations and the KV cache in BF16. Startup refuses a different
geometry or quantization declaration.

The checkpoint metadata declares an FP8 KV cache scheme. vLLM derives FP8 from that metadata when
`--kv-cache-dtype` is `auto`, so its command explicitly selects BF16, the cache format compiled for
this model. The SGLang command also spells out BF16 to make the shared model requirement clear.

Cross-request prefix caching must be disabled for this model. Use
`--no-enable-prefix-caching` with vLLM or `--disable-radix-cache` with SGLang.
Each request retains its own BF16 KV cache.

=== "vLLM"

    ```bash
    vllm serve nvidia/Llama-3.1-8B-Instruct-NVFP4 \
      --revision bdb54e24298451af785c0ac63c1b485e9b7400a2 \
      --dtype bfloat16 --kv-cache-dtype bfloat16 --quantization modelopt_fp4 --max-model-len 40960 \
      --no-enable-prefix-caching
    ```

=== "SGLang"

    ```bash
    python -m sglang.launch_server \
      --model-path nvidia/Llama-3.1-8B-Instruct-NVFP4 \
      --revision bdb54e24298451af785c0ac63c1b485e9b7400a2 \
      --dtype bfloat16 --kv-cache-dtype bf16 --quantization modelopt_fp4 --context-length 40960 \
      --disable-radix-cache
    ```

{% include "benchmarks.md" %}
