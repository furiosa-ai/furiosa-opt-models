# SGLang options

This page lists the SGLang options the plugin overrides or checks; other options keep SGLang's behavior.
[Serving](index.md) compares supported features, [Disaggregated KV transfer](disaggregated-kv-transfer.md) gives paired-role recipes, and [Integrating frameworks](../engine/frameworks.md) explains the shared engine data paths.

## Compatibility

The plugin targets SGLang 0.5.22's native manager, receiver and staging APIs. The pinned framework and optional NIXL/Mooncake dependency bounds are declared in `integrations/furiosa-opt-sglang/pyproject.toml`; the [transfer guide](disaggregated-kv-transfer.md#compatibility) owns shared transport constraints and upgrade policy. Recheck upstream lifecycle APIs, then run the SGLang adapter suite in [Testing](../develop/testing.md#run-the-framework-tests) before changing the framework pin.

## Options

The platform accepts these values:

| Option | Accepted values |
| --- | --- |
| `--kv-cache-dtype` | `auto`, `bf16`, `bfloat16`; startup refuses a dtype the model does not cache in with the engine's reason ([FP8 KV cache](index.md#features-not-supported-yet) is not supported yet) |
| `--dtype` | `auto`, `bfloat16` |
| `--load-format` | `auto`, `safetensors` |
| `--device` | Unset or `cpu` (framework tensors stay on the host; the model runs on RNGD) |
| `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` | Unset or `torch_native` (the engine runs attention) |
| `startup_weight_load_mode` | `serial` |
| `disaggregation_mode` | `null`, `prefill` or `decode`; uses `--disaggregation-transfer-backend mooncake_tcp` (Mooncake TCP) or `nixl`, with `SGLANG_DISAGG_STAGING_BUFFER=1` for either backend ([paired-role recipes](disaggregated-kv-transfer.md); [compatibility](#compatibility)) |
| Attention data, expert, context parallelism (`attn_dp_size`, `ep_size`, `dcp_size`, `attn_cp_size`) and `nnodes` | 1 |
| `--tp-size` | A chip count the model is compiled for; one scheduler drives every chip, so `/server_info` reports `tp_size` 1 |
| `--dp-size` | Any, or 1 with speculative decoding; replica `i` runs on the `--tp-size` chips from position `i` × `--tp-size` of `FURIOSA_VISIBLE_CHIPS`, or of every installed chip when it is unset |
| `--gpu-id-step` | Unset; the platform spaces the replicas by the tensor degree |
| `--context-length` | At most the decoder's compiled window, which startup names otherwise |
| `rope_parameters` or `rope_scaling` and `max_position_embeddings` in `--json-model-override-args` | A `rope_type` the engine computes, within the compiled window ([Extend the context](index.md#extend-the-context-past-the-trained-length)) |
| `--mem-fraction-static` | Unset defaults to 0.9, leaving the headroom a model split over chips needs |
| `--enable-deterministic-inference` | Off, or on to load the model [batch invariant](index.md#keep-outputs-independent-of-the-batch) with the radix cache on |
| `--enable-hierarchical-cache` | A model without recurrent state, with the host tier sized by `--hicache-ratio` or `--hicache-size`; see [Hierarchical cache](#hierarchical-cache) for required modes and storage options |

## Hierarchical cache

HiCache manages KV page residency across device, host and storage tiers; the adapter supplies engine-backed host pages and preserves SGLang's native storage-backend selection where its `HostKVCache` contract fits.

### Configure the host tier

Set the HiCache host-tier size with `--hicache-ratio` or `--hicache-size`. See the [serving task guide](index.md#offload-the-kv-cache-to-host-memory) for a filesystem launch command.

The engine exposes only complete pages that fit within the requested host budget. Startup reports usable page capacity and the number of backing allocations. See [Copier and host pools](../engine/frameworks.md#copier-and-host-pools) for page packing and allocation limits.

The adapter supports SGLang's `file`, `hf3fs`, `mooncake`, `mori` (UMBP), `nixl`, and `seaweedfs` storage selections through adapters over engine host pages. Set `--hicache-host-memory-mode cache`, `--hicache-io-backend kernel` and `--hicache-mem-layout page_first`.

SGLang 0.5.22 also registers `sim`, `shm`, `aibrix`, `eic`, `npu_memcache`, `simm`, and `tensorcast`. `sim` is a keys-only latency simulator for benchmark workloads; it does not retain KV payloads, so cache hits cannot restore valid model state. `shm` is rejected because its native no-op assumes that the HostKVCache itself is shared memory, while engine pages are process-local. Explicit `dynamic` selections use SGLang's factory, but the selected plugin must accept this adapter's single FULL `HostKVCache` pool and page-transfer contract; selecting `dynamic` alone does not establish compatibility.

The other built-in data-bearing backends need a backend-specific page or registration model beyond the current full-page adapters:

- `aibrix` stores NCLD tensors with a separate K/V dimension and an exclusive layer range. The engine provides per-layer K/V-interleaved page bytes and an inclusive layer boundary. Supporting it needs a tested NCLD page view and read bridge.
- `eic` stores separate contiguous `_k` and `_v` values for each MHA page. K and V in an engine page are interleaved by token, so those native values are not two contiguous ranges.
- `npu_memcache` registers tensor roots and derives separate `_k`/`_v` pointer objects for MHA. Engine pages are independent allocations containing one interleaved page.
- `simm` registers one host buffer as an MR and creates contiguous `BlockView` ranges for its separate K/V values. The engine pool has independent page regions and no contiguous K/V component ranges.
- `tensorcast`'s native MHA path uses separate K/V spans; allocator mode requires `TensorcastHostTensorAllocator`, while scratch mode needs a separate configured capacity and staging adapter. Engine pages do not provide the native host-pool objects or component spans.

Adapting these backends would require a backend-specific page/key representation or staging/registration model beyond the existing full-page bridges. SGLang's `flexkv` and `mmap` modules are not registered HiCache storage backends in this release; LMCache uses the separate `LMCacheUnifiedRadixCache` path.

NIXL with file `O_DIRECT` requires every engine host page address and size to be 4096-byte aligned; the adapter fails at registration if that condition is not met rather than copying through a bounce buffer. Automatic sizing from free host memory is available only for pools SGLang allocates itself.

The file adapter loads through SGLang's `dynamic` storage-backend factory and preserves SGLang's cache keys and file-tier lifecycle. It wraps each engine page as a byte tensor view and delegates reads and writes to `HiCacheFile`, retaining SGLang's file naming, admission, and eviction behavior. HF3FS keeps its native page keys, metadata manager, clients, and worker pool while passing the full engine page tensors to its native I/O clients and waiting for their futures. SeaweedFS keeps its native S3 path: reads materialize `Body.read()` bytes before copying them into the destination page, and writes materialize page bytes before `put_object`; the adapter holds the page lease until native calls finish. UMBP registers each pinned engine page and uses its native one-object page-envelope key. NIXL keeps its native tier keys, storage plugins and transfer completion; it registers each page allocation and passes its address and size directly to NIXL. Mooncake uses its native pointer Store API. See [Framework filesystem I/O](../engine/frameworks.md#framework-filesystem-io) for the vLLM segmented-file bridge.

SGLang's controller calls file storage synchronously from its prefetch and backup workers. The adapter keeps that path inline by default. Optional `n_read_threads` and `n_write_threads` values in `--hicache-storage-backend-extra-config` create per-direction pools for intra-batch I/O concurrency; the backend closes them when SGLang closes storage.

### Mooncake Store

Mooncake Store shares HiCache KV pages through Mooncake's Store API. Install the plugin with its optional `mooncake` dependency, then set a Mooncake config file that uses TCP and embedded storage:

```bash
CARGO=cargo-furiosa-opt uv pip install --prerelease=allow \
  './integrations/furiosa-opt-sglang[mooncake]'
```

```json
{
  "local_hostname": "localhost",
  "metadata_server": "http://127.0.0.1:8080/metadata",
  "master_server_address": "127.0.0.1:50051",
  "protocol": "tcp",
  "device_name": "",
  "global_segment_size": "4gb",
  "standalone_storage": false,
  "enable_ssd_offload": true,
  "ssd_offload_path": "/mnt/mooncake-ssd"
}
```

Select `mooncake` as HiCache's storage backend:

```bash
SGLANG_HICACHE_MOONCAKE_CONFIG_PATH=/etc/mooncake/sglang.json \
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --enable-hierarchical-cache --hicache-ratio 2 \
  --hicache-host-memory-mode cache --hicache-io-backend kernel \
  --hicache-mem-layout page_first --hicache-storage-backend mooncake
```

SGLang keeps its HiCache page selection, worker pool and keys. The adapter passes page addresses directly to Mooncake; RNGD HBM↔host movement uses engine PDMA. Each host page has its own pinned allocation. See [Copier and host pools](../engine/frameworks.md#copier-and-host-pools) for allocation details and [Mooncake Store copy behavior](index.md#share-kv-pages-with-mooncake-store) for TCP and SSD copy limits.

The strategy matches only SGLang's `FULL` component and registers one rank-local engine KV host pool. Windowed engine groups within that pool are supported. The adapter does not register a separate SWA component or sidecar pools; recurrent `State` and encoder `Cross` have no engine-owned host pool or transfer lifecycle in this path. MTP draft pools are also refused because the engine host pool covers only the target model. Reuse requires matching model, cache format and parallel layout. SGLang's cross-TP `should_split_heads` path is unsupported because the engine adapter exposes only its rank-local KV page layout. Standalone storage is unsupported because the engine owns the registered host memory. SGLang is pinned to 0.5.22; the optional Mooncake dependency is `>=0.3.12,<0.4.0`. SSD offload requires a Mooncake build that supports `enable_ssd_offload`.

### Coalesce page restores

The Furiosa-only `coalescing` option defaults to `false`; it applies to engine host-to-HBM restores independently of the storage backend. Mooncake Store GET/PUT still use the original registered page allocations; coalescing changes only the subsequent engine restore copy.

For each per-layer restore callback, the adapter applies coalescing to the selected pages for that layer. It does not combine different layers into one copy.

See [Optional coalescing](../engine/frameworks.md#optional-coalescing) for the shared costs and mechanics.

### Restore timing

SGLang normally makes a restored layer available as soon as it is ready. The adapter submits one engine copy for each layer across the selected pages, then reports that layer ready when its copy completes. This preserves SGLang's layer-ready overlap; it submits more DMA work than batching all layers into one copy. No NPU benchmark establishes whether either submission granularity is faster.

### Supported cache pages

The adapter transfers only engine-owned target-model attention KV pages, so recurrent state and MTP draft pools are unsupported.

### Memory saver

The memory saver cannot run with HiCache because it frees cache storage that the host tier still uses.

### Failures

Failed copies surface at SGLang's next HiCache completion check after the engine copy drains.

### Observe cache hits

A `/generate` response reports reused tokens by tier in `meta_info.cached_tokens_details`.

These features are not supported yet, and the plugin refuses them at startup rather than ignore them:

- LoRA and speculative algorithms other than NGRAM and STANDALONE.
- Speculative decoding with more than one candidate a position, adaptive speculation or an external n-gram corpus.
- Watermarking (`--enable-watermark`) and strict thinking (`--enable-strict-thinking`), which change the scores of each step.
- Quantization and quantization parameter files.
- The memory saver (`--enable-memory-saver`) with speculative decoding, whose worker and draft model keep device memory a release does not reach yet.
- Per-layer embedding offload (`ple_offload_embedding`).
- Returning hidden states, routed experts or indexer top-k.
- Diffusion LM algorithms (`dllm_algorithm`) and `prefill_only_disable_kv_cache`.
- Encoder disaggregation (`--encoder-only`, `--language-only`).
- With prefill-decode disaggregation: a backend other than `mooncake_tcp` or `nixl` with `SGLANG_DISAGG_STAGING_BUFFER=1` (`fake` moves no KV), a model split over chips, host receive (`--disaggregation-decode-host-receive-threshold` below 1: SGLang receives into a host pool only beside a token pool of separate key and value buffers), decode-side cache offload, which needs a storage backend, KV checksums, which SGLang computes with a CUDA kernel, a `host_pool` retraction backup, which SGLang backs up only from an MHA token pool, and speculative decoding with NIXL.

## Model loading and scheduling

The plugin loads the original checkpoint config with the user's overrides because SGLang rewrites some geometry for its own kernels.

With overlap enabled, SGLang schedules the next step and processes the previous step while the device runs. Recurrent state and embeddings are read back within their step, so the plugin disables overlap for those models. Mixed chunks let one step interleave prompt chunks with running requests' decode rows.

The platform disables CUDA graphs and piecewise CUDA graphs, and sets the scheduling options by model kind:

| Model | Page size | Overlap schedule | Mixed chunks |
| --- | --- | --- | --- |
| Non-recurrent generation | 16 | On, unless you disable it | On |
| Recurrent-state generation | 1 | Off | Off |
| Embedding | 16 | Off | Off |
| Speculative decoding | 16 | Off | Off |

A model that keeps recurrent state also requires `mamba_ssm_dtype` unset or `float32` and `mamba_radix_cache_strategy` `auto` or `no_buffer`, and does not support `enable_int8_mamba_checkpoint`, `enable_linear_replayssm` or `enable_linear_replayssm_spec` yet.
The [SGLang step implementation](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py) defines the scheduling behavior.

## Disaggregated serving

The adapter preserves SGLang's bounded staging ring and transfer-completion lifecycle for NIXL and Mooncake TCP. The prefill side copies each chunk's selected pages into registered staging memory, and decode copies received pages into the device cache before the scheduler publishes or runs the request. Cached prefixes and pages restored from hierarchical cache use the same path. The prefill side pins one chunk per native transfer worker; `SGLANG_DISAGG_STAGING_POOL_SIZE_MB` sets the decode ring size (4096 MiB by default), and SGLang's watermarks control backpressure.

The engine backs a logical ring with one or more pinned allocations, each at most 256 MiB ([HostBufferPool](../engine/python.md#copy-cache-pages-to-host-memory)). For a multi-region ring, the adapter appends a versioned segment table to SGLang's existing peer-registration message and maps each page transfer from the ring offset to its registered allocation. SGLang still chooses chunk sizes, ring offsets and watermarks. Both endpoints must use the Furiosa plugin for multi-region rings because stock SGLang registration carries only one base pointer and size. The extension follows SGLang 0.5.22's registration frame layout, so recheck it whenever the framework pin changes.

Both roles require the same model, engine chip topology (`--tp-size`) and cache page geometry because the adapter transfers raw engine pages without converting attention-TP layouts. The engine owns the chip topology while SGLang's scheduler metadata remains 1; the adapter preserves the peer's actual TP metadata during chunk transfer. The common pinned-host staging path and its per-chunk DMA cost are described in [Integrating frameworks](../engine/frameworks.md#disaggregated-kv-transfer).

See the [Disaggregated KV transfer guide](disaggregated-kv-transfer.md) for NIXL and Mooncake TCP launch recipes. Decode host receive is not enabled; received pages land in the engine cache after transfer completion. Filesystem HiCache remains a separate tier with separate host buffers, so a page may also be copied for the L3 tier when both are enabled. HiCache does not reuse the transfer ring's transient staging regions.

SGLang's early send of a cached prefix records a CUDA event. Prefill roles and servers started with `--enable-pd-role-switch` use non-overlap scheduling. Retraction with `/pause_generation` can receive pages again; memory retraction restores from the decode server's host backup. If the post-transfer device-cache copy fails, the adapter uses SGLang's native failed-transfer path so the request is aborted and its cache rows are released. The memory saver, hierarchical cache on both roles, decode-side radix cache, data-parallel replicas, STANDALONE speculative decoding and role switching work with disaggregation; startup refusals are listed in [Options](#options).

## Speculative decoding

The plugin verifies one chain of drafts a request on a causal attention language model:

```bash
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm NGRAM --speculative-ngram-max-bfs-breadth 1
python -m sglang.launch_server --model-path Qwen/Qwen3-1.7B \
  --speculative-algorithm STANDALONE --speculative-draft-model-path Qwen/Qwen3-0.6B
```

A STANDALONE draft model loads on the target's chips and shares their memory; it must share the target's token-to-id mapping, vocabulary and cache block size, and its window must hold the context.

## Requests

A decoder call takes token IDs and returns each row's greedy token, without the scores of the vocabulary.
The plugin answers a request that asks for any of these with HTTP 400 and the reason, before the scheduler runs it:

- Sampling other than greedy decoding (`temperature` 0 or `top_k` 1), penalties, `min_new_tokens`, `logit_bias` (even an empty one), grammars (`regex`, `json_schema`, `ebnf`, `structural_tag`, and so a `tool_choice` of `required` or a named function), beam search, watermarks, logprobs, sampling masks and a request's own logit processor.
- Input embeddings and embedding overrides (`input_embeds`, `positional_embed_overrides`, `embed_overrides`) in place of token IDs.
- Images, video and audio.
