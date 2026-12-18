# vLLM options

This page lists the vLLM options the plugin overrides or checks; other options keep vLLM's behavior.
For H3's `--omni`, eager-mode requirements and option refusals, see [MiniMax H3](minimax-h3.md).
[Serving](index.md) shows each serving task, and [Integrating frameworks](../engine/frameworks.md#return-the-rows-the-framework-needs) explains which steps take their tokens from the device.

## Gemma 4 encoder-only producer

Run the media encoder with vLLM's example encoder cache connector:

```bash
vllm serve unsloth/gemma-4-12b-it-NVFP4 \
  --ec-transfer-config '{"ec_connector": "ECExampleConnector", "ec_role": "ec_producer", "ec_connector_extra_config": {"shared_storage_path": "/tmp/encoder-cache"}}'
```

The connector writes each item's rows, one for each placeholder token, to `<shared_storage_path>/<item hash>/encoder_cache.safetensors`. Pair this producer with a compatible language-only instance; the plugin does not serve the consumer.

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
| `--kv-transfer-config` | `RNGDOffloadingConnector`; use `secondary_tiers` for filesystem, Mooncake, or object storage |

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

The filesystem tier uses vLLM's native block keys, scheduler policy and `root_dir`; files remain under operator-managed storage. The Mooncake tier uses the same keys and vLLM tier lifecycle, with configured read/write worker counts. Both register each engine allocation as a separate host range, so the full host pool need not be contiguous. Each page is contiguous within one allocation. Mooncake setup requires `MOONCAKE_CONFIG_PATH`; its config example above sets `protocol` to `tcp`. The optional dependency supports Mooncake `>=0.3.12,<0.4.0`; vLLM is pinned to 0.31.0.

RNGD HBM↔host movement uses engine PDMA. Mooncake receives the existing pinned pages directly, with no adapter-side host-to-host payload copy. If embedded Mooncake SSD offload is enabled, set `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` to an absolute writable directory. This path belongs to Mooncake's SSD tier and is separate from the filesystem tier's `root_dir`.

vLLM can cascade each stored chunk to multiple configured secondary tiers. Enabling both filesystem and Mooncake therefore writes to both and uses their combined I/O and storage capacity. A lookup follows vLLM's configured tier order. Cross-TP canonical Store layouts (`store_tp_size` and `enable_store_tp_lcm`) are not supported. The top-level `cache_prefix` option is included in the Mooncake namespace; set it to a checkpoint revision when a model name can refer to changing weights.

These storage tiers support causal full-attention and sliding-window `Paged` groups under the [offloading constraints](#cache-groups-and-parallelism). Custom memory pools, `load_async=false`, and cross-TP Store layouts remain unsupported. See the [Mooncake setup](index.md#share-kv-pages-with-mooncake-store) for the shared model and cache compatibility requirements.

The `obj` secondary-tier entry selects vLLM's NIXL OBJ transport and requires its optional NIXL OBJ support. This adapter uses a Furiosa-specific object schema, however, and is not interoperable with the stock vLLM `ObjectStoreSecondaryTierManager`. Configure the native `store_config` with an S3-compatible bucket and endpoint; credentials may use the AWS SDK default provider chain or the native credential fields:

```json
{"type":"obj","store_config":{"bucket":"kv-cache","endpoint_override":"https://s3.example.com","scheme":"https"},"prefix":"model-revision","io_threads":4}
```

Engine host KV pages are separate allocations, so the adapter stores each page as a fragment under a unique generation key instead of assuming one contiguous object transfer. It publishes the generation manifest only after all fragment transfers finish. A lookup with no manifest is a cache miss; if a published manifest refers to a missing or expired fragment, the load transfer fails and the lookup is marked as a miss for recomputation.

Each successful overwrite leaves the previous generation's fragments unreferenced. An interrupted store can also leave fragments for an unpublished generation. Object-store lifecycle expiry is operator-managed over the configured prefix: it can remove orphaned generations, but it is not selective orphan collection and can also expire live manifests or fragments. NIXL OBJ controls its own object-store I/O policy.

The plugin supports vLLM's built-in `fs` and `obj` secondary tiers plus its own out-of-tree Mooncake tier. It refuses the built-in `example` tier because it records key presence and reports successful loads without storing KV payloads. The pinned P2P handshake requires one contiguous primary span, while engine host pages are separate allocations. The pinned KVCR manager requires one contiguous `FrameworkDramInput` and a descriptor per key, and its optional package API is not pinned by this plugin. Although vLLM's factory accepts arbitrary `module_path` tiers, this Furiosa spec does not pass those through: only its mapped tiers are accepted, and its primary-view argument exposes stride metadata rather than the engine's page views.

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- Dynamic KV scales and mixed layer KV dtypes (`kv_cache_dtype_skip_layers`).
- LoRA settings past the engine's adapter terms: `--enable-lora` with a model or an online quantization whose load runs no adapter, such as the block-scaled FP8 Qwen3 8B or `--quantization fp8_per_tensor`, `--max-lora-rank` above 32, `--max-loras` above 2, `--lora-target-modules` that leave out an attention or MLP projection, `--lora-dtype` other than `auto` or `bfloat16`, `--fully-sharded-loras`, and LoRA on vision towers, experts or classification heads; an adapter saved as `adapter_model.bin` is refused when it loads.
- Speculative decoding with a method other than `ngram`, `suffix` or `draft_model`, with a `rejection_sample_method` other than `standard`, or with a recurrent model; suffix decoding with a batch-size schedule (`num_speculative_tokens_per_batch_size`); a draft model with `draft_sample_method` `probabilistic`, `use_heterogeneous_vocab`, or a `kv_cache_dtype` outside the values above.
- Expert parallelism.
- KV connectors other than `RNGDOffloadingConnector` (`--kv-transfer-config`), among them vLLM's own `OffloadingConnector`; an encoder cache connector other than the encoder-only one above (`--ec-transfer-config`); and weight offloading to the host (`--cpu-offload-gb`, `--offload-group-size`).
- Alternative KV-offload paths: LMCache (`--kv-offloading-backend lmcache`) and the simple CPU connector (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`).
- Quantizing at load: `--quantization` must name a quantized checkpoint's own method; a BF16 checkpoint takes only `fp8_per_tensor`, or `online` with `quantization_config.linear` `fp8_per_tensor`, without `ignore`, `targets` or an activation override.
- `--prefix-match-unit` for a hybrid model with `--mamba-cache-mode align`, because the plugin copies no cache blocks.

Watermarking and requested prompt-token scoring are supported.
