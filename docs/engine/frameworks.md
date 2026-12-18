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
The full step logic is in [`generation/sequence.py` of vLLM](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/generation/sequence.py) and [of SGLang](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/generation/sequence.py).

## Keep the cache allocation alive

The framework owns request lifetimes and block assignments; the engine owns the cache's device storage.
Evicting a request releases its block assignments, not the cache allocation, and SGLang's offload and relocation copy token rows without moving the allocation.
Within each layer's allocation, block `b` starts at byte offset `b * page_bytes`; the device block table stores signed 32-bit byte offsets, so cache validation limits each layer span to 2 GiB.

## Offload cache pages

Framework adapters own cache selection, keys, eviction and tier lifecycle. They translate scheduled blocks into host-buffer and device-block routes. The engine owns the pinned host memory and moves bytes between those buffers and the device. See [vLLM](../serving/vllm.md#kv-cache-offloading) and [SGLang](../serving/sglang.md#hierarchical-cache) for tier settings and byte formats.

### Copier and host pools

`Cache.layout()` derives a `TransferLayout` from the cache's logical groups, per-layer page sizes and chip count. Pass an ordered subset of logical group IDs to select groups or set their transfer order; groups sharing one block table are packed together. `Copier(cache)` uses all groups in ascending logical-group ID order; pass a selected layout as `Copier(cache, layout=layout)`. `copy_in` and `copy_out` copy every layer in each route by default; set `layer_id` when a framework restores or stores layers independently. `HostBufferPool(layout.buffer_bytes, count)` owns equal-sized pinned buffers, each in its own allocation, with a 64 MiB maximum per buffer. `HostBufferPool.buffer_count_for_budget(page_bytes, budget_bytes)` returns `budget_bytes // page_bytes`, so exposed cache pages never exceed the framework budget. The allocator prefaults 256 MiB groups before allocating individual page buffers, using eight allocator threads. THP prefaulting is best-effort and does not guarantee physically contiguous DMA memory. The pool checks byte size at copy submission but does not retain the transfer layout. One copier can serve multiple pools with independent capacities and lifetimes.

Layouts are immutable descriptors. A copier rejects a layout whose selected groups or page geometry do not match its cache. At submission it checks that the pool's buffer size matches the copier layout; the pool does not retain a layout or cache identity. Matching layouts guarantee the same byte packing and page routes; they do not prove that two decoder caches contain the same model state or that a host page belongs to a particular cache generation. The framework adapter owns those identities and page assignments.

Device-page reservations are local to a `Copier` instance. Two copiers over the same decoder cache have independent queues and reservations, so the engine does not coordinate their logical page ownership. The caller, or the framework adapter that owns the copiers, must serialize operations that write the same `(layer, device_block)` with any other transfer touching that page. Concurrent `copy_out` reads are safe while the page remains assigned and unchanged. Keep each page assigned until every submitted copy that uses it completes. Runtime range tracking orders physical memory accesses; it does not establish the intended order between independent cache transfers.

`HostBufferPool.buffer(index).access()` returns a writable memoryview. It holds that buffer against cache DMA until the view and derived views are released. Each logical page has a separate pinned allocation, and `HostBufferPool.regions()` returns one address and exact size per page for framework transports that register memory ranges; keep the pool alive while those ranges are registered. Ordinary DMA batches acquire buffer locks in index order and hold them through transfer completion. The framework remains responsible for coordinating its other host-side users.

### Framework filesystem I/O

The vLLM adapter uses `CacheFileIO` to write and read its layer-segmented host pages in the native chunk format, including trailing chunk padding. It follows vLLM's `_use_o_direct` selection and uses direct vectored I/O when the filesystem, file offsets, and every page view meet their reported alignment requirements. Unsupported or unaligned ranges use buffered `preadv` and `pwritev`. Neither path adds a userspace payload scratch buffer; buffered fallback retains the operating system's page-cache copy and memory use. SGLang wraps each engine page in a zero-copy byte tensor and delegates file reads and writes to its native `HiCacheFile` methods.

The vLLM adapter groups page views by layer and splits vectors at the operating system's `IOV_MAX`; this bounds each syscall's descriptor count, not total transfer bytes or host-buffer size.

### DMA batches and ownership

Each `Copier` owns a six-worker queue, with ordinary DMA batches of up to two distinct host buffers. A batch carries all requested layer routes for its pages, or only the selected model layer when a framework restores layers independently. It locks buffers in index order through completion, and a later batch can reuse a buffer.

The queue has no job-count cap. Submission builds each request's chunks and routes eagerly, so queued work retains metadata proportional to its outstanding pages.

Preparing a batch walks its page, group, and layer routes and builds DMA-pair vectors. Host-to-device loads retain one mutable HBM alias per routed destination until DMA completes. These handles and vectors add host-side setup proportional to routed segments; they do not copy cache bytes. This setup cost has not been benchmarked separately.

The direct path transfers bytes between pinned buffers and HBM while holding the relevant buffer gates. Device-to-host reads name the exact HBM ranges, so the runtime orders them after earlier writes to those ranges without a separate serving-level `Forward` token. The copier locks the device context while submitting each DMA batch because the pinned `DmaContext` API is not cloneable. Model forward submissions use the same context lock, so a DMA submit can briefly serialize with a forward submit. The copier releases the lock before waiting for completion; the lock does not serialize DMA execution.

Runtime range tracking is CPU bookkeeping, not a byte copy: each runtime read plans per-chip pieces, records HBM and pinned-host ranges under allocation locks, and checks them against active accesses before DMA. Its work grows with the number of routed layer/page/chip pieces and active overlapping accesses, not the number of bytes. A conflict makes the DMA worker wait asynchronously for the earlier access; disjoint ranges proceed independently. The pinned runtime applies this ordering to every `Runtime::read`, including `DmaContext.to_host()`.

This tracking is a general runtime rule, not a vLLM-specific replacement for `after=Forward`. Launches and transfers can be submitted asynchronously from different workers: an HBM write must finish before a later read of the same bytes, and a DMA write into HBM must finish before a launch reads those bytes. Overlapping accesses that conflict wait; concurrent reads and disjoint ranges can proceed. The same records keep pinned host ranges alive and prevent another DMA from writing the same bytes at the same time.

### Optional coalescing

Coalescing reduces the number of DMA commands by gathering or scattering a copy through temporary pinned memory per chip. The engine merges contiguous device ranges and holds each buffer gate only while reading or writing its bytes. A load gathers before DMA, and a store scatters after DMA. Each request allocates one full-request scratch buffer per chip, sized to the routed payload for that request. This adds host-to-host copies and pinned scratch capacity proportional to the request; concurrent requests each allocate their own scratch buffers. Each coalesced request runs on its own helper thread and runtime outside the six-worker queue.

### Runtime command batching

On the channel-DMA path, the runtime groups layer/page segments into DMA-BUF commands by chip and host allocation. A command can carry multiple segments up to the driver's per-command byte limit. Each internal runtime slot holds up to 64 commands; larger command lists use multiple slots in sequence. This limit applies to runtime command descriptors, not to queued jobs.

For a two-page request across eight chips, the runtime creates at most 16 base commands if each chip/host-buffer group fits one driver command. Thirty-two layers produce 512 layer/page/chip segments, but those remain grouped into the same 16 commands. Coalescing uses one staging allocation per chip, so the same request needs at most eight base commands under that size assumption. Larger groups may require additional commands and runtime slots when the total exceeds 64.

No NPU measurement establishes the end-to-end performance of these paths.

### Completion and failures

A `Copy` covers the whole request, including every DMA batch and staging step. Submission returns once the work is queued. Wait for its result before reusing the request's host buffers or device pages. An overlapping device request submitted through the same `Copier` raises `BlockingIOError` while the earlier copy is pending. A failed copy leaves its device pages reserved until that copier shuts down.

Release accessed host-buffer views before calling `Copier.shutdown()`, which drains the queue and joins the workers. Dropping a copier without shutdown closes the queue but detaches its workers so they can drain without blocking Python while an access needs the GIL; an unreleased view can therefore retain a worker and its buffer indefinitely.

`Copy.times()` returns submit, first-start, and completion timestamps in `CLOCK_MONOTONIC` nanoseconds, or zero for a stage that has not happened. Each chunk uses an atomic read-modify-write to elect the first starter; the winner stores the start timestamp atomically without taking a timestamp mutex. Set `HOST_TIMES=1` in the vLLM process to emit `KV_JOB` JSON records to stderr. Each record has `t` (log time), `job`, `store`, `blocks`, `bytes`, and `handed` (handoff time); `copy` is one `[submit, start, end]` tuple or a list of tuples when a job uses multiple copies. `t`, `handed`, and the copy timestamps are monotonic nanoseconds.

## Encoder-only media

The [engine encoder contract](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/crates/furiosa-opt-engine/src/encoder/mod.rs) returns one BF16 `[rows, output_width]` tensor per input item, in input order, with one output row per input row. A model must compute each row independently: the engine leaves unused compiled launch rows uninitialized and discards their outputs. The plugins rely on that contract for engine item-count, rank, and output-width guarantees.

`Encoder(checkpoint)` selects a stateless media encoder directly without a device, separate from `Decoder(checkpoint, ...)` (see the [Python reference](../reference/python.md)); calling `encoder.load(checkpoint, device)` returns caller-owned `Weights` passed to `vision` and `audio`. See [vLLM's admission checks](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-vllm/furiosa_opt_vllm/admission.py) and [SGLang's encoder loader](https://github.com/furiosa-ai/furiosa-opt-models/blob/{{ git.commit }}/integrations/furiosa-opt-sglang/furiosa_opt_sglang/encoder.py).

Both encoder-only loaders use one chip. SGLang rejects `tp_size != 1` during platform config resolution; vLLM now rejects `tensor_parallel_size != 1` before checkpoint verification. Neither silently drops a requested multi-chip layout.

### Framework boundary checks

The frameworks own scheduling, cache lifetime, and EPD token accounting. vLLM's plugin checks output rows against placeholders because it calls the engine outside vLLM's multimodal model callback. SGLang's EPD path owns request cardinality and returned token counts. Adapters validate only processor-specific tensor axes, padding masks, and video grouping needed to build typed engine inputs; nearby comments identify those boundaries. Recheck these hook contracts when updating the pinned [vLLM 0.31.0](https://github.com/vllm-project/vllm/blob/v0.31.0/vllm/v1/worker/utils.py) and [SGLang 0.5.22](https://github.com/sgl-project/sglang/blob/v0.5.22/python/sglang/srt/disaggregation/encoder/server.py) versions.
