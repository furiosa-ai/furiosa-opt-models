# Disaggregated prefill

Disaggregated prefill splits a request across an NVIDIA GPU instance of vLLM and an RNGD instance of vLLM, in either direction.
One instance prefills the prompt; the other decodes from the prompt's keys and values moved directly from device memory to device memory over RDMA, with no host copy on either side.

On the RNGD node, `furiosa-opt-vllm` provides `RNGDTransferConnector` (`furiosa_opt_vllm.kvlink`) and installs the transport package `furiosa-opt-kvlink` as a dependency.
On the GPU node, install the same `furiosa-opt-kvlink` wheel into the GPU vLLM environment; it declares no Python dependencies of its own (its connectors use the vLLM and PyTorch of the environment they run in) and loads `libibverbs.so.1` and `libcuda.so.1` at run time:

```bash
uv pip install ./integrations/furiosa-opt-kvlink
```

!!! warning "No authentication on the side channel"
    The TCP side channel and RDMA link between producer and consumer have no authentication or encryption. Run them on a trusted network.

## Configure the instances

The same RNGD connector (`RNGDTransferConnector`) serves both directions depending on `kv_role`.
On the GPU side, `RNGDProducerConnector` prefills and writes KV blocks to RNGD, and `RNGDConsumerConnector` reads prefilled KV blocks from RNGD to decode.

### GPU prefills, RNGD decodes

Start the GPU instance as the producer (`RNGDProducerConnector`):

```bash
vllm serve Qwen/Qwen3-8B --port 8100 \
  --kv-transfer-config '{
    "kv_connector": "RNGDProducerConnector",
    "kv_connector_module_path": "furiosa_opt_kvlink.producer",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "host": "<gpu-host>",
      "port": 14579,
      "rdma_device": "mlx5_0",
      "staging_tokens": 8192,
      "lease_seconds": 60
    }
  }'
```

Start the RNGD instance as the consumer (`RNGDTransferConnector`):

```bash
vllm serve Qwen/Qwen3-8B --port 8200 \
  --kv-transfer-config '{
    "kv_connector": "RNGDTransferConnector",
    "kv_connector_module_path": "furiosa_opt_vllm.kvlink",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "recompute"
  }'
```

The RNGD consumer exports its engine cache as a dma-buf and tells the GPU producer where the request's blocks lie; the GPU producer gathers the prompt's rows into a registered GPU staging buffer and writes them over RDMA into RNGD device memory.

### RNGD prefills, GPU decodes

Start the RNGD instance as the producer (`RNGDTransferConnector` with `kv_role` `kv_producer`):

```bash
vllm serve Qwen/Qwen3-8B --port 8100 \
  --kv-transfer-config '{
    "kv_connector": "RNGDTransferConnector",
    "kv_connector_module_path": "furiosa_opt_vllm.kvlink",
    "kv_role": "kv_producer",
    "kv_connector_extra_config": {
      "host": "<rngd-host>",
      "port": 14579,
      "lease_seconds": 60
    }
  }'
```

Start the GPU instance as the consumer (`RNGDConsumerConnector`):

```bash
vllm serve Qwen/Qwen3-8B --port 8200 \
  --kv-transfer-config '{
    "kv_connector": "RNGDConsumerConnector",
    "kv_connector_module_path": "furiosa_opt_kvlink.consumer",
    "kv_role": "kv_consumer",
    "kv_load_failure_policy": "recompute",
    "kv_connector_extra_config": {
      "rdma_device": "mlx5_0",
      "load_seconds": 30
    }
  }'
```

The RNGD producer exports its engine cache as a dma-buf and listens on the side channel; the GPU consumer reads the prompt's blocks over RDMA into a GPU staging buffer and copies them into vLLM's cache blocks.

`RNGDTransferConnector` also accepts `"kv_role": "kv_both"` (requiring `host` in `kv_connector_extra_config`) so one RNGD instance can act as both producer and consumer. This role is admitted but has not been exercised on hardware.

### Connector options

All connector-specific options go in `kv_connector_extra_config` inside `--kv-transfer-config`:

| Connector | Option | Default | Description |
| --- | --- | --- | --- |
| `RNGDProducerConnector` | `host` | Required | Address consumers connect to on the side channel. |
| `RNGDProducerConnector` | `port` | `kv_port` | TCP port for the side channel. |
| `RNGDProducerConnector` | `rdma_device` | First RDMA device | RDMA device name under `/sys/class/infiniband`. |
| `RNGDProducerConnector` | `staging_tokens` | `8192` | Maximum positions staged in one transfer per full-attention group. |
| `RNGDProducerConnector` | `lease_seconds` | `60` | Seconds a finished prompt's blocks stay held for a consumer. |
| `RNGDTransferConnector` | `host` | Required for `kv_producer` / `kv_both` | Address consumers connect to on the side channel. |
| `RNGDTransferConnector` | `port` | `kv_port` | TCP port for the side channel when producing. |
| `RNGDTransferConnector` | `lease_seconds` | `60` | Seconds a finished prompt's blocks stay held for a consumer. |
| `RNGDTransferConnector` | `rdma_device` | First RDMA device | RDMA device name under `/sys/class/infiniband` (all roles). |
| `RNGDTransferConnector` | `load_seconds` | `30` | Timeout in seconds for side-channel load and release calls when consuming. |
| `RNGDConsumerConnector` | `rdma_device` | First RDMA device | RDMA device name under `/sys/class/infiniband`. |
| `RNGDConsumerConnector` | `load_seconds` | `30` | Timeout in seconds for connecting to the producer and reading blocks. |

## Send requests

A client or proxy splits each completion request into two hops:

1. Send the prompt to the prefill instance with `max_tokens` set to `1`, `stream` set to `false`, and `"kv_transfer_params": {"do_remote_decode": true}`. A producer holds a finished prompt only for a request that asks for `do_remote_decode`; any other request frees its blocks as it finishes and returns no `kv_transfer_params`.
2. Read `kv_transfer_params` from the prefill response (carrying `do_remote_prefill`, `remote_request_id`, `remote_host`, `remote_port`, `remote_num_tokens`, and `remote_held_from`).
3. Send the original request with those `kv_transfer_params` to the decode instance.

`furiosa_opt_kvlink.proxy` runs both hops behind one OpenAI-compatible endpoint:

```bash
python -m furiosa_opt_kvlink.proxy --prefill http://<prefill-host>:8100 --decode http://<decode-host>:8200 --port 8000
```

Which URL is passed to `--prefill` and which to `--decode` sets the direction.
The proxy also accepts `--host` (default `0.0.0.0`), `--port` (default `8000`), and `--timeout` (default `600` seconds per instance).

For `POST` requests to `/v1/chat/completions` and `/v1/completions`, the proxy sends the unstreamed 1-token prefill hop first (removing `stream_options` and setting `max_tokens` and, if present, `max_completion_tokens` to `1`), attaches the returned `kv_transfer_params` to the client's original request, and streams the decode instance's answer back unchanged.
If the prefill hop fails or returns no `kv_transfer_params`, the proxy forwards the request without transfer parameters so the decode instance prefills the prompt itself.
Every other request goes directly to the decode instance.

## Transfer behavior

- **Last prompt position**: A consumer loads every prompt position except the last (`num_prompt_tokens - 1`) and computes the last position itself before decoding.
- **Local prefix-cache hits**: When the consumer already caches a prefix of the prompt locally, only the remaining positions up to the last are transferred. If the consumer already holds every position up to the last, nothing is transferred and the consumer tells the producer to free the prompt.
- **Sliding windows and `remote_held_from`**: Both producers return `remote_held_from`, the earliest position still held across windowed cache groups. Because a producer advances one position past the prompt to finish its 1-token prefill, its cache manager may have already evicted the block that the consumer's last prompt position still reads inside a sliding window. When `remote_held_from` is past what the consumer's sliding window reads, the consumer loads nothing, prefills locally, and tells the producer to free the prompt. This affects roughly one prompt length in sixteen past a sliding window. In the GPU-prefill direction, starting the GPU producer with vLLM's `--disable-hybrid-kv-cache-manager` keeps the blocks and avoids this fallback.
- **Prompt leases and release**: A producer frees a held prompt's blocks once its consumer took them, once its consumer declined them, or after `lease_seconds` (default `60`). On an RNGD producer, starting a fetch renews the lease for another `lease_seconds` while the GPU consumer reads.
- **Load failure policy**: Set `"kv_load_failure_policy": "recompute"` in `--kv-transfer-config` on consumers. vLLM's default (`"fail"`) fails the request when a transfer fails; `"recompute"` leaves the consumer to prefill the prompt locally instead.
- **BF16 and FP8 engine caches**: The RNGD engine cache may hold BF16 rows or FP8 E4M3 codes scaled by per-layer `k_scale` and `v_scale` tensors from the checkpoint's safetensors files. The RNGD connector advertises the row format and scales on connection, and the GPU connector converts between BF16 and E4M3 codes during staging.
- **Memory a peer reaches**: The RNGD instance registers only its cache layers with the NIC, one memory region for each run of layers that lie back to back in device memory, rounded out to whole 4 KiB pages. A connected peer can read and write those regions and nothing between them.
- **Protocol version**: Both sides of a pair must run the same `furiosa-opt-kvlink` release; a side that speaks another side-channel version is refused at connection.
- **Background loading**: Both consumers run transfers on a dedicated background thread (`kvlink-loader` on the GPU consumer, `kvlink-receiver` on the RNGD consumer), so running decode streams do not wait while another request loads.

## Requirements and limits

### RNGD instance

- **One chip per instance**: `--tensor-parallel-size 1`, `--pipeline-parallel-size 1`, and `--data-parallel-size 1`. Startup refuses other parallel degrees (see [vLLM options](vllm.md#options)).
- **No sleep mode**: `--enable-sleep-mode` is refused because sleeping frees the cache storage exported to the NIC.
- **No host KV offloading**: `--kv-offloading-size` cannot be combined with `RNGDTransferConnector`, because only one KV connector serves the cache.
- **Plain attention decoders only**: Startup refuses models with recurrent state or encoder memory, and refuses encoder-only instances.

### GPU node

- **Open NVIDIA kernel modules**: Required for dma-buf export of GPU memory through the CUDA driver (`cuMemGetHandleForAddressRange` in `libcuda.so.1`).
- **RDMA NIC with dma-buf support**: An RDMA NIC that registers dma-buf memory regions (`ibv_reg_dmabuf_mr`), `libibverbs` (`libibverbs.so.1`), and IPv4 RoCE v2 between the GPU and RNGD nodes.
- **Tested hardware**: Only an NVIDIA RTX PRO 6000 has been tried.

### Model and cache layout

- **Matching checkpoint**: Both instances must serve the same model and tokenizer.
- **Plain attention caches**: Both `RNGDProducerConnector` and `RNGDConsumerConnector` expect 4D BF16 cache layers shaped `[blocks, heads, positions, key and value]`, with row byte widths matching the RNGD cache.
- **Staging limit (GPU producer)**: In the GPU-prefill direction, one transfer stages at most `staging_tokens` positions per full-attention group (default `8192`). Raise `staging_tokens` for longer prompts.

## Measured results

Measured on one NVIDIA RTX PRO 6000 (vLLM 0.34) and one RNGD (vLLM 0.31), serving `Qwen/Qwen3-8B`.

### GPU prefill, RNGD decode

Time to first token on RNGD alone versus GPU prefill followed by RNGD decode:

| Prompt | RNGD alone | GPU prefill, RNGD decode |
| --- | --- | --- |
| 332 tokens | 164 ms | 58 ms |
| 1,243 tokens | 464 ms | 106 ms |
| 3,795 tokens | 1,394 ms | 227 ms |

A burst of four 1,298-token prompts with 32 output tokens each finished in 2.5 s on the RNGD alone and in 1.0 s with GPU prefill.

### RNGD prefill, GPU decode

On 306-, 1,421-, and 2,809-token prompts, `Qwen/Qwen3-8B` with RNGD prefill and GPU decode produced output identical to the RNGD alone.
