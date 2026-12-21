# furiosa-opt-kvlink

Moves KV cache blocks between an NVIDIA GPU node and an RNGD node over RDMA (IPv4 RoCE v2), device memory to device memory, with no host copy on either side.
It is the transport under disaggregated prefill in both directions: a GPU vLLM instance can prefill for [`furiosa-opt-vllm`](../furiosa-opt-vllm/README.md) to decode, or an RNGD instance can prefill for a GPU vLLM instance to decode.

The package declares no Python dependencies and needs no `furiosa-opt-engine`, so the same wheel installs on both nodes; its vLLM connectors use the vLLM and PyTorch of the environment they run in.
At run time it loads `libibverbs.so.1` (with a dma-buf-capable NIC provider), and on the GPU node `libcuda.so.1` (requiring the open NVIDIA kernel modules).

For setup, options, behavior, and limits, see the [Disaggregated prefill](https://developer.furiosa.ai/furiosa-opt-models/serving/disaggregated-prefill/) documentation.

## Entry points

- **Producer connector (GPU prefills, RNGD decodes)**: `RNGDProducerConnector` in `furiosa_opt_kvlink.producer`, configured via vLLM's `--kv-transfer-config` with `"kv_role": "kv_producer"` and `"host"` in `kv_connector_extra_config`.
- **Consumer connector (RNGD prefills, GPU decodes)**: `RNGDConsumerConnector` in `furiosa_opt_kvlink.consumer`, configured via vLLM's `--kv-transfer-config` with `"kv_role": "kv_consumer"` (and `"kv_load_failure_policy": "recompute"`).
- **Proxy**: `python -m furiosa_opt_kvlink.proxy --prefill <url> --decode <url> [--host 0.0.0.0] [--port 8000] [--timeout 600]`, forwarding OpenAI completion requests through the prefill hop and streaming the decode response back.

## Modules

- `producer` — GPU-side vLLM producer connector (`RNGDProducerConnector`) that stages prompt rows in GPU memory and writes them into RNGD DRAM over RDMA.
- `consumer` — GPU-side vLLM consumer connector (`RNGDConsumerConnector`) that reads prefilled prompt rows from RNGD DRAM over RDMA on a background thread and scatters them into vLLM's cache blocks.
- `proxy` — HTTP proxy that runs the 1-token prefill hop on `--prefill` and forwards the prompt with `kv_transfer_params` to `--decode`.
- `verbs` — `ctypes` wrapper over `libibverbs` managing reliable-connection queue pairs, dma-buf memory regions, and one-sided RDMA reads and writes over IPv4 RoCE v2.
- `npu` — exports a range of RNGD chip DRAM (`/dev/rngd/npu<chip>bar4`) as a dma-buf for NIC registration.
- `cuda` — exports a 2 MiB-aligned range of CUDA GPU memory as a dma-buf via `cuMemGetHandleForAddressRange`.
- `layout` — describes cache group geometry, plans contiguous RDMA copies between staged rows and paged blocks, and groups a cache's layers into the memory regions that hold them.
- `codes` — encodes and decodes FP8 E4M3 KV cache codes (saturating at 448.0, round-to-nearest-even) under per-layer scales.
- `wire` — length-prefixed JSON framing over the TCP side channel between producer and consumer.
