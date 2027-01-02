# KV cache storage

The vLLM and SGLang plugins expose their native storage tiers over the model's KV pages. Each framework keeps its keys, scheduling, eviction policy and backend lifecycle; the plugin translates pages into batched transfers on the opened device.

## Configure vLLM storage

Use `--kv-offloading-size` for the host tier and `secondary_tiers` inside `kv_connector_extra_config` for storage. Multiple adapted tiers may be configured together; vLLM cascades stores and follows its tier lookup order.

```bash
vllm serve Qwen/Qwen3-0.6B \
  --kv-offloading-size 16 \
  --kv-transfer-config '{"kv_connector_extra_config":{"secondary_tiers":[{"type":"fs","root_dir":"/mnt/kv-cache"}]}}'
```

| Tier | Behavior |
| --- | --- |
| `fs` | Native layer-major chunk files, including alignment padding. Aligned ranges use vLLM's selected `O_DIRECT` policy; unsupported ranges use buffered vectored I/O. |
| `mooncake` | Native block keys and tier lifecycle, with TCP transport and registered host page regions. Requires the plugin's `mooncake` extra and `MOONCAKE_CONFIG_PATH`. |
| `obj` | NIXL OBJ transport and native `store_config`. Pages use generation-keyed fragments and a manifest published after all fragment writes finish. OBJ I/O drains at each scheduling boundary before the next device transfer. |

The object format is specific to Furiosa and does not interoperate with stock vLLM object-store entries. A missing manifest is a cache miss; missing fragments fail the transfer and cause recomputation. Overwrites and interrupted stores can leave unreferenced fragments. Configure operator-managed lifecycle expiry over the prefix, recognizing that it can also expire live manifests or fragments.

The plugin admits `CPUOffloadingSpec` and `TieringOffloadingSpec`, and selects its own spec to bridge the host pages. It rejects arbitrary external tier modules, `example`, `p2p`, and `kvcr`; their native payload or primary-memory contracts have no adapter here. vLLM 0.31 rejects `store_threshold >= 2`. LMCache and disaggregated prefill use separate connector paths.

`canonical_layout` requires a byte-identical page mapping and one engine chip per worker. Without it, pages keep their local chip order. Reuse across different tensor-parallel layouts is unsupported. Full, sliding-window and chunked paged specs map to their native vLLM cache groups. Request tables are reordered back into model spec order, while vLLM retains its group IDs and eviction policies. Serving requires tensor, pipeline and data parallel degrees of one, sleep mode off, and `kv_load_failure_policy=fail`.

## Configure SGLang storage

Enable HiCache and select one backend through `--hicache-storage-backend`. The plugin maps that singular choice into SGLang's native dynamic backend interface.

```bash
python -m sglang.launch_server \
  --model-path Qwen/Qwen3-0.6B \
  --enable-hierarchical-cache --hicache-ratio 2 \
  --hicache-storage-backend file \
  --hicache-storage-backend-extra-config '{"file_storage_path":"/mnt/kv-cache"}'
```

| Backend | Behavior |
| --- | --- |
| `file` | Native file keys and I/O policy with direct views of host pages. |
| `hf3fs` | Native configuration factory and complete-page keys, retaining page exports until its futures finish. |
| `mooncake` | Native keys with TCP and embedded storage over process-owned registered pages. |
| `mori` | Native UMBP store and page descriptors. |
| `nixl` | Native page descriptors and I/O policy. File `O_DIRECT` needs 4096-byte aligned addresses and sizes. |
| `seaweedfs` | Native keys and byte materialization, including its Python `bytes` copy. |

`sim` remains a keys-only benchmark simulator and cannot restore model state. A `dynamic` backend must accept the single FULL host pool and its opaque page contract. The plugin rejects `shm`, `aibrix`, `eic`, `npu_memcache`, `simm` and `tensorcast`, whose native shared-memory or separate K/V layout contracts are not adapted. SGLang's `flexkv`, `mmap` and LMCache paths are outside these adapters.

SGLang shares token assignments across the target's full, sliding and chunked paged cache groups and packs every group into each storage page. Native model calls retain their individual specs and windows; SGLang keeps full request tables in one FULL pool rather than allocating an SWA sidecar. Its token-pool snapshot interface requires one page size and K/V head layout across those groups. The adapter does not register recurrent state, encoder memory, MTP draft pools or cross-TP head-remapping views. Keep the host memory mode `cache`, I/O backend `kernel`, memory layout `page_first`, and memory saver off.

## Transfers and ownership

The opt-models Rust page layout validates whole routes, including sparse layer IDs and independent entry counts per group, before any memory slice or transfer is submitted. It rejects repeated cache objects and overlapping destinations. The opt-python binding slices all host and device tensors inside one native batch call. Python serving I/O scopes batch page exports in allocation/page order and cache fixed region addresses.

The bridge slices a continuous native host tensor into pages. Each page packs selected cache groups in group order, then layers in spec order, then chips in placement order. Native tensor exports guard storage I/O; native `Submitted` handles retain transfer completion. The bridge creates no copy-worker pool or Tokio runtime.

vLLM filesystem data lives under `<root_dir>/furiosa-layout-<fingerprint>`; lookup and payload I/O use that same namespace. Opaque Mooncake and OBJ keys include a fingerprint of the actual cache specs, ordered layers, byte ranges and chip count. Equal-size pages with different layer meaning cannot share entries.

SGLang's persistent submission and completion lanes reserve host pages when work is queued, fence page reuse, and publish each layer's readiness after its copies complete. The decoder waits on the submitted load operation and its native finish event before reading the cache.

The optional `coalescing` flag combines vLLM worker-step loads into one native batch and remains a compatibility flag for SGLang layer loads, which the native API already batches. It uses the current batched device API without an extra host scratch-copy implementation. No NPU benchmark establishes its net benefit.

Host pages require page-locked memory and are capped at 64 MiB per complete page. Storage exports serialize with new DMA submissions across the shared host allocation. Payload I/O also serializes within one pool, including operations on different pages; configured storage workers can serve separate pools but do not establish parallel payload I/O in one pool. Reuse requires matching model weights, cache format and parallel layout. A failed transfer is raised through the framework lifecycle after outstanding work is drained. OBJ cleanup failures retain potentially registered resources and are raised by shutdown, including descriptor and manifest-memory cleanup failures. A setup interruption completes a job whose transfer has not started; an interruption after submission retains its exports until a terminal state is observed.

## Configure Mooncake

Install the selected plugin's `mooncake` extra. Both adapters support `mooncake-transfer-engine-non-cuda>=0.3.12,<0.4.0` and require TCP; SGLang requires embedded mode. SSD offload additionally needs an SSD-enabled Mooncake build and an absolute writable `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`, separate from vLLM filesystem storage.

```json
{
  "metadata_server": "P2PHANDSHAKE",
  "master_server_address": "127.0.0.1:50051",
  "protocol": "tcp",
  "device_name": "",
  "mode": "embedded",
  "global_segment_size": "4gb"
}
```

## Model-side reachability

The bridge can copy arbitrary stable cache entries, including paged windows, multiple groups and recurrent state storage. Frontend model calls preserve the structures supported by the model root. The current model registry admits full-attention decoder checkpoints; its paged metadata path rejects recurrent tables and does not yet implement sliding/chunked attention masking. These model-side limitations are separate from storage backend compatibility. Encoder memory follows the encoder APIs and is not a decoder cache entry. New registered windowed or recurrent model implementations must provide their numerical call semantics before an end-to-end serving claim can be made for them.
