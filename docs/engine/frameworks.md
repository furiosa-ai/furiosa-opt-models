# Integrating frameworks

A serving plugin maps framework scheduling and cache policy onto `opt-engine` for model execution and KV transfers. [Using the engine](python.md) documents the Python interface, and the [serving guide](../serving/index.md) gives launch recipes.

## Map a scheduled chunk to a request

Each scheduled sequence becomes one `engine.decoder.Request`: the blocks that hold it, a list for each cache group, the positions they already hold, its new tokens and the rows to return.
The framework assigns blocks, and the plugin translates its assignment into block IDs:

=== "vLLM"

    vLLM assigns block IDs directly, so they pass through unchanged:

    ```python
    blocks = [2, 5]  # the request's block IDs from vLLM's block table
    # 20 positions cached, in the cache's one group of layers
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

=== "SGLang"

    SGLang assigns token locations, and its page size equals the compiled block size.
    A page's start location divided by the block size is its block ID:

    ```python
    block = decoder.cache.pools[0].block  # tokens one cache block holds
    pages = [32, 80]  # page-start locations from SGLang's request table
    blocks = [location // block for location in pages]  # [2, 5] for blocks of 16 tokens
    request = engine.decoder.Request([blocks], 20, tokens, engine.decoder.Keep.LAST)
    ```

A scheduler step can hold more rows than one call takes, so the plugin splits it into bounded calls in order.
See the [vLLM step implementation](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [SGLang scheduling](../serving/sglang.md#model-loading-and-scheduling).

## Return the rows the framework needs

The plugin chooses which appended rows the decoder returns based on what the framework needs next.

| Chunk | `keep` |
| --- | --- |
| Part of a prompt that continues in a later step | `Keep.NONE`: the call only writes keys and values |
| The last chunk of a prompt, or a decode step | `Keep.LAST`: the row the framework samples from |
| Prompt logprobs or pooling | `Keep.ALL`: every appended row |

A step whose requests are all greedy, without logprobs, penalties or other sampling modifiers, takes its tokens from `Decoder.forward` and keeps them on the device for the next step.
Every other step needs scores for the framework's sampler, which a decoder's calls do not return yet, so the plugins refuse it.
The complete conditions are in each plugin: [`greedy` in vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/__init__.py) and [`device_argmax` in SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/__init__.py).

## Keep the cache allocation alive

The framework owns request lifetimes and block assignments; the engine owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.

## Offload cache pages

Framework adapters own cache selection, keys, eviction and tier lifecycle. They translate scheduled blocks into host-buffer and device-block routes. The engine owns pinned `HostBufferPool` memory and moves bytes between those buffers and the device. `HostStaging` manages bounded reservations and transfer state; `HostStagingGroup` coordinates a shared `Copier` across pools for one cache generation. See [vLLM](../serving/vllm.md#kv-cache-offloading) and [SGLang](../serving/sglang.md#hierarchical-cache) for tier settings and byte formats.

### Copier and host pools

`Cache.layout()` derives a `TransferLayout` from the cache's logical groups, per-layer page sizes and chip count. Pass an ordered subset of logical group IDs to select groups or set their transfer order; groups sharing one block table are packed together. `Copier(cache)` uses all groups in ascending logical-group ID order; pass a selected layout as `Copier(cache, layout=layout)`. `HostBufferPool(layout.buffer_bytes, count)` owns equal-sized logical pinned buffers. Both one logical buffer and each backing allocation must be at most 256 MiB; a cache page larger than this is rejected when its pool is created. By default each logical buffer has its own allocation; set `max_allocation_bytes` to pack adjacent logical buffers into allocations no larger than that value. This ceiling works around the current runtime/driver `ENOMEM` failure for larger DMA-BUF allocations; THP prefaulting is best-effort and does not guarantee physically contiguous DMA memory. The pool checks byte size at copy submission but does not retain the transfer layout. One copier can serve multiple pools with independent capacities and lifetimes.

Layouts are immutable descriptors. A copier rejects a layout whose selected groups or page geometry do not match its cache. At submission it checks that the pool's buffer size matches the copier layout; the pool does not retain a layout or cache identity. Matching layouts guarantee the same byte packing and page routes; they do not prove that two decoder caches contain the same model state or that a host page belongs to a particular cache generation. The framework adapter owns those identities and page assignments.

Device-page reservations are local to a `Copier` instance. Two copiers over the same decoder cache have independent queues and reservations, so the engine does not coordinate their logical page ownership. The caller, or the framework adapter that owns the copiers, must serialize operations that write the same `(layer, device_block)` with any other transfer touching that page. Concurrent `copy_out` reads are safe while the page remains assigned and unchanged. Keep each page assigned until every submitted copy that uses it completes. Runtime range tracking orders physical memory accesses; it does not establish the intended order between independent cache transfers.

`HostBufferPool.buffer(index).access()` returns a writable memoryview. It holds the logical buffer against cache DMA until the view and derived views are released. Packed logical buffers occupy disjoint ranges of their shared allocation; one copy batch does not lock that allocation more than once. Separate worker batches that use buffers from the same allocation still serialize on its host-memory mutex until PDMA completes, even when their byte ranges are disjoint. Separate allocations can transfer concurrently. `HostBufferPool.regions()` returns each pinned allocation's address and size for framework transports that register memory ranges; keep the pool alive while those ranges are registered. The framework remains responsible for coordinating its other host-side users.

### Aligned filesystem I/O

`AlignedFileIO` reads and writes the byte ranges requested by a filesystem tier and probes for `O_DIRECT` at initialization. It enables direct I/O after querying the filesystem's memory and offset alignments and completing an aligned probe. If `statx` does not report direct-I/O alignment, the probe uses the filesystem's reported block size and verifies it with an actual direct read and write. If the filesystem cannot do direct I/O, the adapter warns and uses buffered I/O. A range whose offset or length is not direct-I/O aligned also uses buffered I/O; direct-compatible ranges still use `O_DIRECT`. Direct I/O uses a per-thread aligned scratch buffer: `HostBufferPool` exposes DMA-BUF mappings, which this path does not pass to `O_DIRECT`. Writes copy host-buffer bytes into scratch, and reads copy them back. One batch can reuse a direct and a buffered file handle, and vectors split at the operating system's vector limit.

The alignment probe runs when each `AlignedFileIO` instance is created, and each range checks direct-I/O compatibility. The probe and checks add host work; their performance impact has not been measured.

The vLLM file adapter splits layer ranges into file-I/O batches of at most 64 MiB. This is a strict bound on each batch and its per-worker scratch, not on a host buffer or total file. Larger buffers continue to work through consecutive batches.

### DMA batches and ownership

Each `Copier` owns a six-worker queue, with ordinary DMA batches of up to two distinct host buffers. A batch carries all requested layer routes for its pages. It acquires buffer gates in index order, and a later batch can reuse a buffer.

The queue has no job-count cap. Submission builds each request's chunks and routes eagerly, so queued work retains metadata proportional to its outstanding pages.

Preparing a batch walks its page, group, and layer routes and builds DMA-pair vectors. Host-to-device loads retain one mutable HBM alias per routed destination until DMA completes. These handles and vectors add host-side setup proportional to routed segments; they do not copy cache bytes. This setup cost has not been benchmarked separately.

The direct path transfers bytes between pinned buffers and HBM while holding the relevant buffer gates. Device-to-host reads name the exact HBM ranges, so the runtime orders them after earlier writes to those ranges without a separate serving-level `Forward` token. The copier locks the device context while submitting each DMA batch because the pinned `DmaContext` API is not cloneable. Model forward submissions use the same context lock, so a DMA submit can briefly serialize with a forward submit. The copier releases the lock before waiting for completion; the lock does not serialize DMA execution.

Runtime range tracking is CPU bookkeeping, not a byte copy: each runtime read plans per-chip pieces, records HBM and pinned-host ranges under allocation locks, and checks them against active accesses before DMA. Its work grows with the number of routed layer/page/chip pieces and active overlapping accesses, not the number of bytes. A conflict makes the DMA worker wait asynchronously for the earlier access; disjoint ranges proceed independently. The pinned runtime applies this ordering to every `Runtime::read`, including `DmaContext.to_host()`.

This tracking is a general runtime rule, not a vLLM-specific replacement for `after=Forward`. Launches and transfers can be submitted asynchronously from different workers: an HBM write must finish before a later read of the same bytes, and a DMA write into HBM must finish before a launch reads those bytes. Overlapping accesses that conflict wait; concurrent reads and disjoint ranges can proceed. The same records keep pinned host ranges alive and prevent another DMA from writing the same bytes at the same time.

### Optional coalescing

Coalescing reduces the number of DMA commands by gathering or scattering a copy through temporary pinned memory per chip. The engine merges contiguous device ranges and holds each buffer gate only while reading or writing its bytes. A load gathers before DMA, and a store scatters after DMA. Each scratch allocation is at most 256 MiB; larger packed layouts run in page-aligned windows that reuse the scratch buffer. A windowed request submits more DMA batches than a request that fits in one allocation. Each coalesced request still runs on its own helper thread and runtime outside the six-worker queue, so concurrent requests each reserve up to 256 MiB per chip.

### Runtime command batching

On the channel-DMA path, the runtime groups layer/page segments into DMA-BUF commands by chip and host allocation. A command can carry multiple segments up to the driver's per-command byte limit. Each internal runtime slot holds up to 64 commands; larger command lists use multiple slots in sequence. This limit applies to runtime command descriptors, not to queued jobs.

For a two-page request across eight chips, the runtime creates at most 16 base commands if each chip/host-buffer group fits one driver command. Thirty-two layers produce 512 layer/page/chip segments, but those remain grouped into the same 16 commands. Coalescing uses one staging allocation per chip, so the same request needs at most eight base commands under that size assumption. Larger groups may require additional commands and runtime slots when the total exceeds 64.

No NPU measurement establishes the end-to-end performance of these paths.

### Completion and failures

A `Copy` covers the whole request, including every DMA batch and staging step. Submission returns once the work is queued. Wait for its result before reusing the request's host buffers or device pages. An overlapping device request submitted through the same `Copier` raises `BlockingIOError` while the earlier copy is pending. A failed copy leaves its device pages reserved until that copier shuts down.

Release accessed host-buffer views before calling `Copier.shutdown()`, which drains the queue and joins the workers. Dropping a copier without shutdown closes the queue but detaches its workers so they can drain without blocking Python while an access needs the GIL; an unreleased view can therefore retain a worker and its buffer indefinitely.

`Copy.times()` returns submit, first-start, and completion timestamps in `CLOCK_MONOTONIC` nanoseconds, or zero for a stage that has not happened. Each chunk uses an atomic read-modify-write to elect the first starter; the winner stores the start timestamp atomically without taking a timestamp mutex. Set `HOST_TIMES=1` in the vLLM process to emit `KV_JOB` JSON records to stderr. Each record has `t` (log time), `job`, `store`, `blocks`, `bytes`, and `handed` (handoff time); `copy` is one `[submit, start, end]` tuple or a list of tuples when a job uses multiple copies. `t`, `handed`, and the copy timestamps are monotonic nanoseconds.

## Shared Mooncake storage compatibility

The adapters share engine page-lifetime and result-validation rules while retaining their frameworks' native Store lifecycles. Framework-specific API checks and upgrade lists live in the [SGLang](../serving/sglang.md#mooncake-storage) and [vLLM](../serving/vllm.md#shared-mooncake-store-prefix-cache) references.

### Dependency and version checks

Each plugin manifest owns its framework dependency and optional Mooncake range. The Mooncake contract workflow in `.github/workflows/test.yml` checks that both Mooncake ranges match and tests their minimum and newest allowed stable versions on RNGD.

### Shared pointer and page-format contracts

These invariants apply to both adapters and are implemented once in the shared engine modules.

- `HostRegionGroup` in `furiosa_opt_engine.host_region` retains each allocation owner while its address is registered. Successful unregistration releases it; failed unregistration keeps the group, Store owner, and allocations rooted until process exit.
- Mooncake v0.3.12 synchronous `BatchGet` and `BatchUpsert` drain transfers before returning. Every final per-key integer status, including a negative error status, therefore returns its page slots to staging; the adapter reports failed keys through the framework's normal miss/failure path. `MooncakeIOGuard` in `furiosa_opt_engine.mooncake` retains page views and Store state when a call raises or its result shape, type, or GET byte count is malformed.
- `ENGINE_PAGE_FORMAT_VERSION` in `crates/furiosa-opt-engine/python/furiosa_opt_engine/mooncake.py` changes when serialized page bytes or byte order change. Framework cache identity is separate and is documented in each serving page.
- Existence responses must remain one integer `0` or `1` per key. Reject malformed responses before passing page pointers to a transfer call.

### Transport and contract tests

The current RNGD contract suite establishes TCP storage only. It covers registration, PUT, GET, unregistration, and shutdown with real engine host memory; it does not establish RDMA support or measure performance.

| Framework | Upgrade contract tests |
| --- | --- |
| vLLM | `integrations/furiosa-opt-vllm/tests/test_mooncake_store.py`; `integrations/mooncake-contract-tests/test_vllm.py` |
| SGLang | `integrations/furiosa-opt-sglang/tests/test_cache_transfer.py`; `integrations/furiosa-opt-sglang/tests/test_mooncake.py`; `integrations/mooncake-contract-tests/test_sglang.py` |

Before documenting another storage transport, run the registration and pointer-I/O contracts on RNGD with that transport. Host fakes cannot validate DMA-heap registration. Never simulate RNGD kernels on CPU.
