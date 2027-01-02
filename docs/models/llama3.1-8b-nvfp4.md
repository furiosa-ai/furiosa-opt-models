---
hide: [toc]
---

# Llama 3.1 8B NVFP4

{%- set fixture = inventory.fixtures | selectattr("id", "equalto", "nvidia/Llama-3.1-8B-Instruct-NVFP4") | first -%}

`nvidia/Llama-3.1-8B-Instruct-NVFP4` declares NVFP4 weights and activations (W4A4). furiosa-opt-models runs its
weights with BF16 activations (W4A16), so startup refuses the checkpoint unless the command names W4A16
explicitly. Outputs can differ from W4A4.

Cross-request prefix caching must be disabled for this model, as both commands do.

=== "vLLM"

    ```bash
    vllm serve nvidia/Llama-3.1-8B-Instruct-NVFP4 \
      --revision {{ fixture.revision }} \
      --kv-cache-dtype bfloat16 --max-model-len 40960 --no-enable-prefix-caching \
      --hf-overrides '{"quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4",
      "ignore": ["lm_head"], "config_groups": {"group_0": {"targets": ["Linear"],
      "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
      "input_activations": null}},
      "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}}}'
    ```

=== "SGLang"

    ```bash
    python -m sglang.launch_server --model-path nvidia/Llama-3.1-8B-Instruct-NVFP4 \
      --revision {{ fixture.revision }} \
      --kv-cache-dtype bfloat16 --context-length 40960 --disable-radix-cache \
      --json-model-override-args '{"quantization_config": {"quant_method": "modelopt", "quant_algo": "W4A16_NVFP4",
      "ignore": ["lm_head"], "config_groups": {"group_0": {"targets": ["Linear"],
      "weights": {"dynamic": false, "num_bits": 4, "type": "float", "group_size": 16},
      "input_activations": null}},
      "kv_cache_scheme": {"dynamic": false, "num_bits": 8, "type": "float"}}}'
    ```
