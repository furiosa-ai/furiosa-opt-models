# vLLM options

This page lists the vLLM options the plugin overrides or checks; other options keep vLLM's behavior.
For H3's `--omni`, eager-mode requirements and option refusals, see [MiniMax H3](minimax-h3.md).
[Serving](index.md) shows each serving task, and [Integrating frameworks](../engine/frameworks.md#return-the-rows-the-framework-needs) explains which steps take their tokens from the device.

## Options

The platform accepts these values:

| Option | Accepted values |
| --- | --- |
| `--dtype` | `auto` (for BF16 checkpoints), `bfloat16` |
| `--block-size` | The model's compiled cache block; a refused size names it |
| `--max-model-len` | At most the decoder's compiled window, which startup names otherwise |
| `--kv-cache-dtype` | `auto`, `bfloat16`; startup refuses a dtype the model does not cache in with the engine's reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
| `--tensor-parallel-size` | 1, or a chip count the model is compiled to split over; a refused count names the accepted ones |
| `--convert classify` | A checkpoint with a score head, or `classifier_from_token` over its vocabulary head |
| `head_dtype` in `--hf-overrides` | `float32`, the pooling default, for a score head |
| `rope_parameters` and `max_position_embeddings` in `--hf-overrides` | A `rope_type` the engine computes, with `rope_theta`, within the compiled window ([Extend the context](index.md#extend-the-context-past-the-trained-length)) |
| Data, prefill context and decode context parallel degrees, `--nnodes` | 1 |
| `--logits-processors` | Processors of vLLM's V1 interface, under `VLLM_USE_V2_MODEL_RUNNER=0` |
| `VLLM_BATCH_INVARIANT` | `0`, or `1` to load the model [batch invariant](index.md#keep-outputs-independent-of-the-batch) |
| `--ec-transfer-config` | An encoder-only instance (`ec_role` `ec_producer`) through `ECExampleConnector`, for a checkpoint whose media encoder the engine loads alone |
| `--kv-offloading-size` | Enables native offloading through `RNGDOffloadingConnector`; [KV cache offloading](#kv-cache-offloading) lists supported layouts, settings and limits |
| `--kv-transfer-config` | `RNGDOffloadingConnector`; use `secondary_tiers` for filesystem, Mooncake, or object storage, or a supported NIXL/Mooncake TCP transfer connector; see [disaggregated serving](#disaggregated-serving) |

## KV cache offloading

The plugin maps vLLM's offload chunks to engine-owned pinned host buffers and preserves vLLM's native chunk scheduling and file layout.

### Configure the host tier

Set `--kv-offloading-size` to the pinned host-tier capacity in GiB. The plugin uses vLLM's CPU offloading contract through `RNGDOffloadingConnector`. See the [serving task guide](index.md#offload-the-kv-cache-to-host-memory) for a filesystem launch command.

The filesystem tier uses vLLM's `TieringOffloadingSpec`. Its native `secondary_tiers` field belongs in `kv_connector_extra_config`; Furiosa supplies the tier manager over engine-pinned host buffers.

Keep `blocks_per_chunk` and `eviction_policy` in vLLM's `kv_connector_extra_config`.

### Coalesce worker-step loads

The Furiosa-only `coalescing` option defaults to `false`; set it to `true` beside `secondary_tiers` in `kv_connector_extra_config`. vLLM still tracks each load job separately while the engine combines that worker step's loads into one staging transfer. The [shared transfer guide](../engine/frameworks.md#optional-coalescing) documents staging cost and memory growth.

### Filesystem tier

The filesystem tier writes vLLM's native layer-major chunks, including trailing alignment padding, and leaves file capacity and stale-directory cleanup to the operator. It follows vLLM's `_use_o_direct` probe: aligned page views use direct vectored I/O, while unaligned or unsupported ranges fall back to buffered vectored I/O. Neither path adds a userspace scratch buffer; the buffered fallback retains Linux's page-cache copy and memory use. vLLM's configured storage worker counts remain in effect. See [Framework filesystem I/O](../engine/frameworks.md#framework-filesystem-io) for syscall and copy details.

### Page layout

`canonical_layout` requires a byte-identical engine page and one engine chip per vLLM worker. A prefix key can match while two tensor-parallel layouts put the same attention heads in different byte ranges. To keep direct DMA, startup checks the mapping and rejects any case that would need page conversion. With `canonical_layout` disabled, the adapter uses the worker's local layout and copies chip pages in rank order.

### Cache groups and parallelism

Offloading supports causal full-attention and sliding-window `Paged` cache groups; it does not support recurrent `State` or encoder `Cross` groups. It requires `CPUOffloadingSpec`, a compiled tensor-parallel chip count, pipeline and data parallel degrees of one, `kv_load_failure_policy` `fail`, and sleep mode off. A deployment remains single-replica because vLLM ranks each replica's worker among all data-parallel workers.

### Failures and metrics

The adapter propagates transfer errors through vLLM's native offload worker; the [shared transfer guide](../engine/frameworks.md#completion-and-failures) documents page reuse after failure. The `vllm:kv_offload_store_bytes` and `vllm:kv_offload_load_bytes` metrics count bytes moved in each direction. Set `HOST_TIMES=1` to emit per-copy `KV_JOB` timing records to stderr; the [shared transfer guide](../engine/frameworks.md#completion-and-failures) documents their fields and timestamp semantics.

## Storage tiers

vLLM's `TieringOffloadingSpec` keeps its CPU primary tier and schedules one or more secondary storage tiers. The plugin maps its native `fs`, `mooncake`, and `obj` choices to managers that use the engine's pinned host pages.

The pinned vLLM spec rejects `store_threshold >= 2`; this is an upstream `TieringOffloadingSpec` constraint.

Use `--kv-offloading-size` to size the CPU primary tier. vLLM's native `CPUOffloadingSpec` computes complete `num_chunks` from its aligned chunk size and requested budget; the engine allocates exactly those chunks' pages. See [Copier and host pools](../engine/frameworks.md#copier-and-host-pools) for the shared page-packing policy and allocation limits.

Install the plugin with its optional Mooncake dependency only when selecting Mooncake, then configure Mooncake with TCP:

```bash
CARGO=cargo-furiosa-opt uv pip install --torch-backend cpu \
  './integrations/furiosa-opt-vllm[mooncake]'
```

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "protocol": "tcp",
  "device_name": "",
  "mode": "embedded",
  "global_segment_size": "4gb",
  "enable_offload": true
}
```

Save this as `/etc/mooncake/store.json`. Select either backend or both in `secondary_tiers`:

```bash
MOONCAKE_CONFIG_PATH=/etc/mooncake/store.json \
MOONCAKE_OFFLOAD_FILE_STORAGE_PATH=/mnt/mooncake-ssd \
vllm serve Qwen/Qwen3-0.6B \
  --kv-offloading-size 16 \
  --kv-transfer-config '{"kv_connector_extra_config":{"secondary_tiers":[{"type":"fs","root_dir":"/mnt/kv-cache"},{"type":"mooncake"}]}}'
```

The filesystem tier uses vLLM's native block keys, scheduler policy and `root_dir`; files remain under operator-managed storage. The Mooncake tier uses the same keys and vLLM tier lifecycle, with configured read/write worker counts. Both register each engine allocation as a separate host range, so the full host pool need not be contiguous. Each page is contiguous within one allocation. Mooncake setup requires `MOONCAKE_CONFIG_PATH`; set `protocol` to `tcp`. The optional dependency supports Mooncake `>=0.3.12,<0.4.0`; vLLM is pinned to 0.31.0.

RNGD HBM↔host movement uses engine PDMA. Mooncake receives the existing pinned pages directly, with no adapter-side host-to-host payload copy. If embedded Mooncake SSD offload is enabled, set `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` to an absolute writable directory. This path belongs to Mooncake's SSD tier and is separate from the filesystem tier's `root_dir`.

vLLM can cascade each stored chunk to multiple configured secondary tiers. Enabling both filesystem and Mooncake therefore writes to both and uses their combined I/O and storage capacity. A lookup follows vLLM's configured tier order. Cross-framework key reuse and cross-TP canonical Store layouts (`store_tp_size` and `enable_store_tp_lcm`) are not supported. The top-level `cache_prefix` option is included in the Mooncake namespace; set it to a checkpoint revision when a model name can refer to changing weights.

These storage tiers support causal full-attention and sliding-window `Paged` groups under the existing RNGD offloading constraints. Reuse requires matching model, cache format and parallel layout. Recurrent `State`, encoder `Cross`, custom memory pools, `load_async=false`, and cross-TP Store layouts remain unsupported. Set Mooncake `protocol` to `tcp`; other transports are refused.

The object tier uses vLLM's NIXL OBJ backend and requires its optional NIXL OBJ support. Configure the native `store_config` with an S3-compatible bucket and endpoint; credentials may use the AWS SDK default provider chain or the native credential fields:

```json
{"type":"obj","store_config":{"bucket":"kv-cache","endpoint_override":"https://s3.example.com","scheme":"https"},"prefix":"model-revision","io_threads":4}
```

It writes page fragments under generation-specific keys and publishes a manifest only after all fragments finish, so incomplete stores are not visible to readers. Interrupted stores can leave unreferenced generation fragments; configure object-store lifecycle cleanup for the selected prefix. NIXL OBJ controls its own object-store I/O policy.

The plugin supports vLLM's built-in `fs` and `obj` secondary tiers plus its own out-of-tree Mooncake tier. It refuses the built-in `example` tier because it records key presence and reports successful loads without storing KV payloads. The pinned P2P handshake requires one contiguous primary span, while engine host pages are separate allocations. The pinned KVCR manager requires one contiguous `FrameworkDramInput` and a descriptor per key, and its optional package API is not pinned by this plugin. Although vLLM's factory accepts arbitrary `module_path` tiers, this Furiosa spec does not pass those through: only its mapped tiers are accepted, and its primary-view argument exposes stride metadata rather than the engine's page views.

## Disaggregated serving

The plugin keeps vLLM's native connector scheduling and request lifecycle while staging only active KV pages in a bounded engine-pinned host pool.

### Mooncake TCP

The connector supports the decoder attention cache at `tensor_parallel_size=1`. `staging_buffer_size_mb` in `kv_connector_extra_config` sets its fixed staging capacity, which defaults to 1024 MiB.

Receive admission waits for staging capacity before starting a remote load. A receive larger than the pool bypasses remote loading and recomputes locally. If sends temporarily occupy the shared staging pool, the receiver loop waits for a slot; pressure that lasts past vLLM's timeout fails the load and follows `kv_load_failure_policy`.

Large sends use a bounded depth-2 pipeline. The connector splits them into chunks whose two staging-slot reservations fit the configured pool, then copies the next chunk while Mooncake sends the current one. A one-page pool or competing transfers can require sequential progress. vLLM retains the request blocks until all chunks finish. Send-pool pressure retries until capacity becomes available or vLLM's timeout expires; sustained pressure can keep device cache blocks allocated longer.

An uncertain decode-side socket error leaves its receive slot reserved until process exit because the producer may still be writing to it.

The upstream connector pairs producer and consumer metadata through `engine_id`, `remote_engine_id`, `remote_bootstrap_addr` and `transfer_id`; the launch example is in the [paired-role guide](disaggregated-kv-transfer.md#mooncake-over-tcp).

### NIXL

`kv_buffer_device` must be `cpu`. The adapter uses vLLM's native NIXL handshake and pull/push control flow, and maps NIXL block IDs to reusable slots in a fixed-size host pool. The pool defaults to 1024 MiB and `staging_buffer_size_mb` in `kv_connector_extra_config` sizes it. It does not mirror the device cache. Page-layout conversion batches pages through two scratch buffers capped at 4 MiB each, except that one larger page sets the minimum. If a request cannot fit, vLLM recomputes it locally; the copy completes before NIXL sends blocks or reports them received. The decode server's `vllm:external_prefix_cache_hits` counts connector-hit prompt tokens, and `vllm:nixl_bytes_transferred` counts transferred bytes.

The handshake compares model, quantization and speculative method; name a request's LoRA adapter on both servers. NIXL supports data-parallel replicas and sleep mode. vLLM uses one worker for all chips while it awaits tensor-parallel ranks, so each connector serves one chip per replica. The adapter moves only attention cache pages; it refuses recurrent state, encoder memory, encoder-only instances, native device-memory connectors such as Mooncake and MoRIIO, and LMCache, which copies torch tensors directly.

### Combine remote transfer with local offloading

With a direct NIXL or Mooncake config, `--kv-offloading-size` preserves the remote connector and adds the plugin's `RNGDOffloadingConnector` in a `MultiConnector`. The remote connector comes first by default. For Mooncake, direct configs are set to TCP automatically; a Mooncake child in a manually configured `MultiConnector` must set `mooncake_protocol` to `tcp`.

Use `MultiConnector` to set connector order explicitly:

```bash
VLLM_NIXL_SIDE_CHANNEL_PORT=5601 vllm serve Qwen/Qwen3-0.6B --port 8200 --kv-transfer-config '{
  "kv_connector": "MultiConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"connectors": [
    {"kv_connector": "NixlConnector", "kv_role": "kv_consumer", "kv_buffer_device": "cpu"},
    {"kv_connector": "RNGDOffloadingConnector", "kv_connector_module_path": "furiosa_opt_vllm.offload",
     "kv_role": "kv_both", "kv_connector_extra_config": {"cpu_bytes_to_use": 17179869184}}]}}'
```

vLLM asks connectors in order and uses the first one reporting matched tokens; it does not merge hit lengths. It sends store hooks to each connector, which applies its own scheduling and eviction policy. Keep the remote connector first for remote-first lookup, or put offloading first for local-first lookup. The NIXL entry may be `NixlPushConnector`.

The remote connector's staging pool and vLLM's offloading region have separate ownership. A request stored by both paths can copy KV blocks twice, using extra host bandwidth and capacity; hits do not share copies. NIXL alone supports data-parallel replicas and sleep mode. With offloading, the offloading path requires data-parallel degree 1 and sleep mode off. For NIXL data-parallel replicas, route reloads to the replica that decoded the request (`X-data-parallel-rank`).

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- Dynamic KV scales and mixed layer KV dtypes (`kv_cache_dtype_skip_layers`).
- LoRA settings past the engine's adapter terms: `--enable-lora` with a model or an online quantization whose load runs no adapter, such as the block-scaled FP8 Qwen3 8B or `--quantization fp8_per_tensor`, `--max-lora-rank` above 32, `--max-loras` above 2, `--lora-target-modules` that leave out an attention or MLP projection, `--lora-dtype` other than `auto` or `bfloat16`, `--fully-sharded-loras`, and LoRA on vision towers, experts or classification heads; an adapter saved as `adapter_model.bin` is refused when it loads.
- Speculative decoding with a method other than `ngram`, `suffix` or `draft_model`, with a `rejection_sample_method` other than `standard`, or with a recurrent model; suffix decoding with a batch-size schedule (`num_speculative_tokens_per_batch_size`); a draft model with `draft_sample_method` `probabilistic`, `use_heterogeneous_vocab`, or a `kv_cache_dtype` outside the values above.
- Expert parallelism.
- KV connectors not listed in the accepted `--kv-transfer-config` values above, including vLLM's own `OffloadingConnector`, its native `MooncakeConnector`, MoRIIO, LMCache and arbitrary modules; an encoder cache connector other than the encoder-only one above (`--ec-transfer-config`); and weight offloading to the host (`--cpu-offload-gb`, `--offload-group-size`).
- Alternative KV-offload paths: LMCache (`--kv-offloading-backend lmcache`) and the simple CPU connector (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`).
- Quantizing at load: `--quantization` must name a quantized checkpoint's own method; a BF16 checkpoint takes only `fp8_per_tensor`, or `online` with `quantization_config.linear` `fp8_per_tensor`, without `ignore`, `targets` or an activation override.
- `--prefix-match-unit` for a hybrid model with `--mamba-cache-mode align`, because the plugin copies no cache blocks.

Watermarking and requested prompt-token scoring are supported.
