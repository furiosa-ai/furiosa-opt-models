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
| `--kv-transfer-config` (Mooncake Store) | Selects `FuriosaMooncakeStoreConnector` for shared prompt-prefix storage; it can compose with local offloading in vLLM's `MultiConnector`; [Mooncake Store](#shared-mooncake-store-prefix-cache) lists its requirements and limits |
| `--kv-offloading-size` | Enables native offloading through `RNGDOffloadingConnector`; [KV cache offloading](#kv-cache-offloading) lists supported layouts, settings and limits |

## KV cache offloading

The plugin maps vLLM's offload chunks to engine-owned pinned host buffers and preserves vLLM's native chunk scheduling and file layout.

### Configure the host tier

Set `--kv-offloading-size` to the pinned host-tier capacity in GiB. The plugin uses vLLM's CPU offloading contract through `RNGDOffloadingConnector`. See the [serving task guide](index.md#offload-the-kv-cache-to-host-memory) for a filesystem launch command.

The filesystem tier uses vLLM's `TieringOffloadingSpec`. Its native `secondary_tiers` field belongs in `kv_connector_extra_config`; Furiosa supplies the tier manager over engine-pinned host buffers.

Keep `blocks_per_chunk` and `eviction_policy` in vLLM's `kv_connector_extra_config`.

### Coalesce worker-step loads

The Furiosa-only `coalescing` option defaults to `false`; set it to `true` beside `secondary_tiers` in `kv_connector_extra_config`. vLLM still tracks each load job separately while the engine combines that worker step's loads into one staging transfer. The [shared transfer guide](../engine/frameworks.md#optional-coalescing) documents staging cost and memory growth.

### Filesystem tier

The filesystem tier writes vLLM's native layer-major chunks, including trailing alignment padding, and leaves capacity and stale-directory cleanup to the operator. The adapter requests `O_DIRECT` and uses the shared transfer guide's 64 MiB file-batch limit; larger host buffers remain supported across multiple batches. This changes syscall grouping, not the stored bytes or the tier's ability to move a larger block. See [Aligned filesystem I/O](../engine/frameworks.md#aligned-filesystem-io) for alignment probing, buffered fallback, and scratch-buffer behavior.

### Page layout

`canonical_layout` requires a byte-identical engine page and one engine chip per vLLM worker. A prefix key can match while two tensor-parallel layouts put the same attention heads in different byte ranges. To keep direct DMA, startup checks the mapping and rejects any case that would need page conversion. With `canonical_layout` disabled, the adapter uses the worker's local layout and copies chip pages in rank order.

### Cache groups and parallelism

Offloading supports causal full-attention and sliding-window `Paged` cache groups; it does not support recurrent `State` or encoder `Cross` groups. It requires `CPUOffloadingSpec`, a compiled tensor-parallel chip count, pipeline and data parallel degrees of one, `kv_load_failure_policy` `fail`, and sleep mode off. A deployment remains single-replica because vLLM ranks each replica's worker among all data-parallel workers.

### Failures and metrics

The adapter propagates transfer errors through vLLM's native offload worker; the [shared transfer guide](../engine/frameworks.md#completion-and-failures) documents page reuse after failure. The `vllm:kv_offload_store_bytes` and `vllm:kv_offload_load_bytes` metrics count bytes moved in each direction. Set `HOST_TIMES=1` to emit per-copy `KV_JOB` timing records to stderr; the [shared transfer guide](../engine/frameworks.md#completion-and-failures) documents their fields and timestamp semantics.

## Shared Mooncake Store prefix cache

The native Store connector lets a server reuse prompt KV written by another server. Install the optional `mooncake` extra as described in [Installation](../getting-started/installation.md#install-optional-mooncake-storage-support), configure the Mooncake Store client, and select the Furiosa adapter for vLLM's native `MooncakeStoreConnector`:

```bash
MOONCAKE_CONFIG_PATH=/etc/mooncake/vllm.json \
vllm serve Qwen/Qwen3-0.6B \
  --kv-transfer-config '{"kv_connector":"FuriosaMooncakeStoreConnector","kv_connector_module_path":"furiosa_opt_vllm.mooncake_store","kv_role":"kv_both","kv_connector_extra_config":{"cache_prefix":"production","staging_buffer_size_mb":1024}}'
```

### Compatibility

The adapter must match the vLLM version pinned in `integrations/furiosa-opt-vllm/pyproject.toml`;
that manifest's optional `mooncake` extra owns the Mooncake version range. The [shared Mooncake
compatibility contract](../engine/frameworks.md#shared-mooncake-storage-compatibility) describes
upgrade validation.

#### Upgrade checks

This adapter follows vLLM's native Store scheduler and connector lifecycle, so recheck these upstream boundaries when upgrading vLLM or Mooncake:

- Review `FuriosaMooncakeStoreConnector` and `FuriosaMooncakeStoreWorker` in `integrations/furiosa-opt-vllm/furiosa_opt_vllm/mooncake_store.py`.
- Revalidate the inherited `MooncakeStoreScheduler` and `MooncakeStoreConnector` lifecycle: lookup, block pinning, completion metadata, request retirement, events, and shutdown.
- Revalidate `ChunkedTokenDatabase`, `ReqMeta`, coordinator masks, Store layout, and projection of cache groups into request metadata.
- Recheck engine group mapping, page byte counts, pinned-allocation registration, bounded staging-page reservations, and uncertain-I/O retention. Keep supported cache groups and namespace inputs aligned with this page's contract.
- The connector replaces upstream's receiver; preserve its disk GET budget, usable-ratio, batch splitting, and oversized-key failure behavior.
- Recheck `MooncakeStoreConfig`, `setup_mooncake_store`, `ReplicateConfig`, Store disk-budget configuration, and `VLLM_MOONCAKE_LOAD_RECV_THREADS`.
- The adapter uses `batch_is_exist`, `batch_get_into_multi_buffers`, and `batch_put_from_multi_buffers`; check their signatures and return shapes on upgrade, following the shared pointer-I/O contract above.

Use the same `cache_prefix` and model identifier on instances that share KV. The adapter adds an engine page-format, cache-spec, dtype, layout and parallelism namespace. vLLM's Store key does not fingerprint checkpoint revisions; change `cache_prefix` when weights change under the same model identifier. Use `kv_role` `kv_producer` or `kv_consumer` when an instance should only write or read.

The adapter registers each pinned allocation in its bounded staging pool and passes page buffers to Mooncake's native multi-buffer Store API. `staging_buffer_size_mb` controls the aggregate pinned capacity and defaults to 1024 MiB; each allocation is capped at 256 MiB. If the Mooncake Store service has its own disk tier, configure it on the Mooncake deployment; the vLLM connector uses that tier through the same Store API. This option is separate from the local filesystem `secondary_tiers` configuration above. The Mooncake disk path has not been performance-compared with the local filesystem tier.

The native Store connector requires asynchronous loads and supports Paged full and sliding-window attention. It does not support recurrent `State` or encoder `Cross` cache groups. It uses one Store send worker, matching vLLM's native sender; GET worker count follows `VLLM_MOONCAKE_LOAD_RECV_THREADS`.

Use `--kv-offloading-size` with Mooncake Store to add `RNGDOffloadingConnector` as a second child of vLLM's native `MultiConnector`. The Store is first by default; vLLM loads from the first child that reports a hit and saves to every child. To choose local-first lookup, configure the two children manually and put `RNGDOffloadingConnector` first. The two children own separate host pools, so a page stored by both can be copied twice and consumes capacity in both tiers.

## Features not supported yet

The plugin refuses these framework features at startup rather than ignore them:

- Dynamic KV scales and mixed layer KV dtypes (`kv_cache_dtype_skip_layers`).
- LoRA settings past the engine's adapter terms: `--enable-lora` with a model or an online quantization whose load runs no adapter, such as the block-scaled FP8 Qwen3 8B or `--quantization fp8_per_tensor`, `--max-lora-rank` above 32, `--max-loras` above 2, `--lora-target-modules` that leave out an attention or MLP projection, `--lora-dtype` other than `auto` or `bfloat16`, `--fully-sharded-loras`, and LoRA on vision towers, experts or classification heads; an adapter saved as `adapter_model.bin` is refused when it loads.
- Speculative decoding with a method other than `ngram`, `suffix` or `draft_model`, with a `rejection_sample_method` other than `standard`, or with a recurrent model; suffix decoding with a batch-size schedule (`num_speculative_tokens_per_batch_size`); a draft model with `draft_sample_method` `probabilistic`, `use_heterogeneous_vocab`, or a `kv_cache_dtype` outside the values above.
- Expert parallelism.
- Direct KV connectors selected through `--kv-transfer-config` other than `RNGDOffloadingConnector` and `FuriosaMooncakeStoreConnector`, including vLLM's own `OffloadingConnector`. The `secondary_tiers` setting above supports local filesystem storage within native offloading; use the direct Mooncake Store connector above for shared prefix storage.
- Encoder cache connectors other than the encoder-only one above (`--ec-transfer-config`).
- Weight offloading to the host (`--cpu-offload-gb`, `--offload-group-size`).
- KV offloading through LMCache (`--kv-offloading-backend lmcache`), the simple CPU connector (`VLLM_USE_SIMPLE_KV_OFFLOAD=1`), a custom offloading spec, `kv_load_failure_policy` `recompute`, over several vLLM workers (`--pipeline-parallel-size`) or replicas (`--data-parallel-size`), or with sleep mode (`--enable-sleep-mode`).
- Quantizing at load: `--quantization` must name a quantized checkpoint's own method; a BF16 checkpoint takes only `fp8_per_tensor`, or `online` with `quantization_config.linear` `fp8_per_tensor`, without `ignore`, `targets` or an activation override.
- `--prefix-match-unit` for a hybrid model with `--mamba-cache-mode align`, because the plugin copies no cache blocks.

## Offline generation

The offline `vllm.LLM.generate` API supports watermarking and requested prompt-token scoring; this does not change the serving API's greedy-only request contract.
