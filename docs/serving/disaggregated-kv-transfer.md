# Disaggregated KV transfer

The vLLM and SGLang plugins can prefill a prompt on one server and continue decoding on another with NIXL or Mooncake over TCP. Each plugin keeps its framework's native control protocol and stages only the requested cache pages through bounded pinned host memory.

The shared Python serving package owns page leases and uses `PagePool` and `PageCopies` for contiguous host allocation and local HBM-to-host copies. The framework adapters map their remote block IDs, register the staging memory with NIXL or Mooncake, and release each lease after that transport reports completion. A remote connector does not use the other framework's control protocol.

## Supported scope

- The source and destination must use the same model, cache page size, layer layout and compatible framework configuration.
- Each worker uses one RNGD chip and ordinary attention KV. Recurrent-state caches, MLA, cache reshaping, tensor parallel transfer and mismatched peer page layouts are unsupported.
- vLLM supports its native NIXL pull/push connectors and the plugin's Mooncake connector over TCP. Each worker pins the configured staging capacity, which defaults to 1024 MiB via `kv_connector_extra_config.staging_buffer_size_mb`. A request too large for the configured capacity falls back to local prefill. The connectors can be composed with the plugin's RNGD host offloader through vLLM's `MultiConnector`.
- vLLM level-1 sleep/wake keeps the registered host pages and rebuilds the local copy bridge when the engine allocates replacement device caches.
- SGLang supports its native NIXL and Mooncake TCP backends with `--tp-size 1`; data-parallel replicas use their own one-chip staging pools. Set `SGLANG_DISAGG_STAGING_BUFFER=1` to enable its staging path; `SGLANG_DISAGG_STAGING_POOL_SIZE_MB` sets the bounded decode staging pool size. Mooncake requires `MC_FORCE_TCP=1`; its RDMA registration path cannot use the pinned staging allocation. Mooncake supports SGLang's P/D role switch; NIXL does not because SGLang's NIXL manager has no staging teardown hook. The manager also refuses NGRAM speculative decoding during disaggregation because SGLang passes a received request's token relay into the NGRAM draft path, which cannot consume that representation. A standalone draft model is supported.
- SGLang's engine-backed HiCache can reload source prefixes before transfer and reload remotely received decode pages. Its memory saver can release and reallocate the device cache while retaining the registered staging pages; combining memory saver with HiCache remains refused because that host tier is bound to the cache generation it was built over.
- The adapters do not connect vLLM to SGLang. MoRIIO, LMCache and other KV-transfer backends are not adapted.

Install the framework plugin and the optional backend extra for the transport you select. For NIXL, install `furiosa-opt-vllm[nixl]` or `furiosa-opt-sglang[nixl]`; the `[nixl]` extra supplies the NIXL runtime without making it a default product dependency. For Mooncake, install the corresponding `[mooncake]` extra, which supplies the non-CUDA transfer engine.

## vLLM

The plugin selects its bounded connector implementation when vLLM is configured with `NixlConnector`, `NixlPullConnector`, `NixlPushConnector` or `MooncakeConnector`; omit `kv_connector_module_path`. NIXL uses vLLM's CPU host-buffer mode:

```bash
FURIOSA_VISIBLE_CHIPS=0 vllm serve Qwen/Qwen3-0.6B --port 30000 \
  --tensor-parallel-size 1 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_producer","kv_buffer_device":"cpu"}'
FURIOSA_VISIBLE_CHIPS=1 vllm serve Qwen/Qwen3-0.6B --port 30001 \
  --tensor-parallel-size 1 \
  --kv-transfer-config '{"kv_connector":"NixlConnector","kv_role":"kv_consumer","kv_buffer_device":"cpu"}'
```

Send a request to the prefill server with `kv_transfer_params` containing `do_remote_decode: true` and `do_remote_prefill: false`, and `max_tokens` set to 1. Forward the returned `kv_transfer_params` to the decode server with the same request ID. vLLM's NIXL connector pairs the two requests.

For Mooncake, install `furiosa-opt-vllm[mooncake]`, force TCP, and give each server its own `engine_id`:

```bash
MC_FORCE_TCP=1 FURIOSA_VISIBLE_CHIPS=0 vllm serve Qwen/Qwen3-0.6B --port 30000 \
  --tensor-parallel-size 1 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","engine_id":"prefill","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
MC_FORCE_TCP=1 FURIOSA_VISIBLE_CHIPS=1 vllm serve Qwen/Qwen3-0.6B --port 30001 \
  --tensor-parallel-size 1 \
  --kv-transfer-config '{"kv_connector":"MooncakeConnector","kv_role":"kv_consumer","engine_id":"decode","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
```

The router supplies Mooncake's `kv_transfer_params`, including the peer engine ID, bootstrap address and transfer ID. See [vLLM options](vllm.md#options) for the plugin's other cache constraints.

## SGLang

SGLang's own prefill and decode managers retain room registration and request scheduling. Both servers must use the same bootstrap host, port and room for a request. The following NIXL pair uses separate chips:

```bash
SGLANG_DISAGG_STAGING_BUFFER=1 FURIOSA_VISIBLE_CHIPS=0 \
  python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --port 30000 \
    --disaggregation-mode prefill --disaggregation-transfer-backend nixl \
    --disaggregation-bootstrap-port 8998
SGLANG_DISAGG_STAGING_BUFFER=1 FURIOSA_VISIBLE_CHIPS=1 \
  python -m sglang.launch_server --model-path Qwen/Qwen3-0.6B --port 30001 \
    --disaggregation-mode decode --disaggregation-transfer-backend nixl
```

For Mooncake, install `furiosa-opt-sglang[mooncake]`, set `MC_FORCE_TCP=1` on both servers, and use `--disaggregation-transfer-backend mooncake`.

Send the same prompt and sampling parameters to both `/generate` endpoints with the same bootstrap fields. The decode endpoint returns the generated continuation:

```json
{
  "text": "A prompt to continue",
  "sampling_params": {"temperature": 0, "max_new_tokens": 16},
  "bootstrap_host": "127.0.0.1",
  "bootstrap_port": 8998,
  "bootstrap_room": 12345
}
```

See [SGLang options](sglang.md#options) for startup refusals and the framework's other cache constraints.
