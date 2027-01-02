"""Translate vLLM cache routes into native batched tensor copies.

Jobs retain completion until vLLM can reuse the transferred blocks. Native Tensor/Device APIs own
host memory, DMA ordering and completion; the adapter keeps framework page and job translation.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from time import monotonic
from typing import TYPE_CHECKING, TypeAlias, final

import torch
from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingWorkerMetadata,
    TransferJob,
)
from vllm.v1.kv_offload.base import (
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingWorker,
    TransferResult,
)
from vllm.v1.kv_offload.cpu.common import CPULoadStoreSpec
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec

import furiosa_opt_models as engine
from furiosa_opt_models.cache_transfer import (
    PageCopies,
    PageLayout,
    PagePool,
    PendingTransfer,
)
from furiosa_opt_models.cache_transfer import settle as settle_transfers
from furiosa_opt_models.cache_transfer import (
    submit as submit_transfers,
)
from furiosa_opt_vllm.decoder.cache import group_indices
from furiosa_opt_vllm.decoder.cache import layer_spec as assigned
from furiosa_opt_vllm.decoder.cache.offload import pool as host_pool

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
    )
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.kv_offload.base import CanonicalPageMapping


# vLLM's runner-side block descriptor is GPU-named, while this adapter runs on the NPU.
DeviceLoadStoreSpec: TypeAlias = GPULoadStoreSpec


@final
class Worker:
    """The connector's worker side over `host`, as vLLM's offloading worker runs it: a step's
    stores start in the next step, after the step's tokens are read."""

    def __init__(self, host: Host, *, coalescing: bool = False) -> None:
        self.host = host
        self.coalescing = coalescing
        self.deferred: list[tuple[int, TransferJob]] = []
        # job_id -> the request whose blocks the load fills.
        self.loads: dict[int, str] = {}
        self.completed = OffloadingWorkerMetadata()

    def flush(self, metadata: OffloadingConnectorMetadata) -> None:
        """Submit the deferred stores and the step's stores that `metadata` flushes, then wait for
        the flushed jobs, whose blocks the step hands to other requests."""
        flushed = metadata.jobs_to_flush or set()
        self.deferred.extend(
            (job_id, job)
            for job_id in flushed
            if (job := metadata.store_jobs.pop(job_id, None)) is not None
        )
        self.submit()
        self.host.wait(flushed)

    def start(self, metadata: OffloadingConnectorMetadata) -> None:
        """Submit the deferred stores, then the loads of `metadata`."""
        self.submit()
        if self.coalescing and metadata.load_jobs:
            jobs: list[tuple[int, LoadStoreSpec, DeviceLoadStoreSpec]] = []
            for job_id, job in metadata.load_jobs.items():
                assert isinstance(job.dst_spec, DeviceLoadStoreSpec)
                jobs.append((job_id, job.src_spec, job.dst_spec))
            self.host.submit_loads(jobs)
            self.loads.update((job_id, job.req_id) for job_id, job in metadata.load_jobs.items())
            return
        for job_id, job in metadata.load_jobs.items():
            assert isinstance(job.dst_spec, DeviceLoadStoreSpec)
            self.loads[job_id] = job.req_id
            _ = self.host.submit_load(job_id, job.src_spec, job.dst_spec)

    def defer(self, metadata: OffloadingConnectorMetadata) -> None:
        """Keep the stores of `metadata` for the next step."""
        self.deferred.extend(metadata.store_jobs.items())

    def submit(self) -> None:
        deferred, self.deferred = self.deferred, []
        for index, (job_id, job) in enumerate(deferred):
            try:
                assert isinstance(job.src_spec, DeviceLoadStoreSpec)
                _ = self.host.submit_store(job_id, job.src_spec, job.dst_spec)
            except BaseException:
                self.deferred[:0] = deferred[index:]
                raise

    def finished(self) -> set[str]:
        """The requests whose loads ended since the last call, each job's end recorded for
        `report`."""
        received: set[str] = set()
        for result in self.host.get_finished():
            request = self.loads.pop(result.job_id, None)
            stats = self.completed.transfer_stats
            assert result.transfer_size is not None and result.transfer_time is not None
            (stats.store if request is None else stats.load).record(
                result.transfer_size, result.transfer_time
            )
            self.completed.mark_completed(result.job_id)
            if request is not None:
                received.add(request)
        return received

    def report(self) -> OffloadingWorkerMetadata | None:
        """The jobs that ended since the last report, once each."""
        if not self.completed.completed_jobs:
            return None
        report, self.completed = self.completed, OffloadingWorkerMetadata()
        return report

    def release_caches(self, caches: Iterable[engine.decoder.Cache]) -> None:
        """Drain deferred and submitted copies before releasing the current HBM binding."""
        self.submit()
        self.host.wait(set(self.host.jobs.running))
        _ = self.finished()
        if self.deferred or self.loads or self.host.jobs.running:
            raise RuntimeError("offloader still owns cache work while releasing the cache")
        self.host.release_caches(caches)

    def restore_caches(self, caches: Iterable[engine.decoder.Cache]) -> None:
        """Rebind the offloader to vLLM's newly allocated cache generation."""
        self.host.restore_caches(caches)

    def shutdown(self) -> None:
        """Drop the stores not yet submitted, then end the submitted jobs."""
        self.deferred.clear()
        self.host.shutdown()


def _layer_id(name: str) -> int:
    prefix = "layers."
    if not name.startswith(prefix):
        raise ValueError(f"vLLM layer name {name!r} is not an engine layer ID")
    try:
        return int(name.removeprefix(prefix))
    except ValueError as error:
        raise ValueError(f"vLLM layer name {name!r} is malformed") from error


def _metadata_cache_views(caches, config, layer_owner):
    """Describe the token-interleaved K/V rows the model's paged cache stores.

    The kernels' tensor/cache.rs::Blocks declares [Block, KeyValue, Heads, Dimension] storage;
    this meta view presents that same memory with vLLM's K/V axis first. Byte-size checks below
    reject a cache spec with different geometry, and canonical validation requires identity runs.
    """
    views = {}
    for group_id, group in enumerate(config.kv_cache_groups):
        for name in group.layer_names:
            layer = _layer_id(name)
            owner = layer_owner.get(layer)
            if owner is None or owner[0] != group_id:
                raise ValueError(f"engine cache metadata for {name} differs from vLLM's group")
            cache = caches[owner[1]].spec
            spec = assigned(group, name)
            page = cache.entry_bytes
            width = spec.num_kv_heads * spec.head_size
            item = spec.dtype.itemsize
            if page != spec.block_size * 2 * width * item:
                raise ValueError(
                    f"engine page format for {name} differs from vLLM's attention page"
                )
            views[name] = torch.empty_strided(
                (config.num_blocks, 2, spec.block_size, spec.num_kv_heads, spec.head_size),
                (page // item, width, 2 * width, spec.head_size, 1),
                dtype=spec.dtype,
                device="meta",
            )
    return views


def _identity_mapping(mapping: CanonicalPageMapping, page_bytes: int) -> bool:
    """Whether vLLM's canonical page is exactly the engine page byte-for-byte.

    ``derive_canonical_mappings`` verifies its runs tile each page without gaps or overlap, so
    identical run offsets and strides cover the complete page.
    """
    return (
        mapping.local_page_size_bytes == page_bytes
        and mapping.canonical_page_size_bytes == page_bytes
        and mapping.num_writers == 1
        and mapping.writer_index == 0
        and bool(mapping.runs)
        and all(
            run.local_offset == run.canonical_offset and run.local_stride == run.canonical_stride
            for run in mapping.runs
        )
    )


def _require_identity_mapping(
    mapping: CanonicalPageMapping | None, layer_name: str, page_bytes: int
) -> None:
    """Refuse canonical pages that would need a gather or scatter before DMA."""
    if mapping is None or not _identity_mapping(mapping, page_bytes):
        raise ValueError(
            f"vLLM canonical page for {layer_name} is not the engine page byte-for-byte"
        )


@final
class Host(OffloadingWorker):
    """Pinned buffers for vLLM blocks and the engine queue that copies cache pages."""

    def __init__(
        self,
        cache: Iterable[engine.decoder.Cache],
        device: engine.Device,
        chips: int,
        spec: CPUOffloadingSpec,
        vllm_config: VllmConfig,
        kv_cache_config: KVCacheConfig,
        selected_group_ids: tuple[int, ...],
    ) -> None:
        caches = tuple(cache)
        if not caches or chips <= 0 or any(cache.count <= 0 for cache in caches):
            raise ValueError("cache transfer requires positive chip and entry counts")
        self.device_blocks = caches[0].count
        self._cache_generation: tuple[int, ...] | None = tuple(map(id, caches))
        self._cache_count = len(caches)
        self._device = device
        self._chips = chips
        self.blocks = spec.blocks_per_chunk
        self.chunks = spec.num_chunks
        self.row_stride = spec.kv_bytes_per_chunk
        engine_group_indices = group_indices(
            [cache.spec for cache in caches], kv_cache_config.kv_cache_groups
        )
        layer_owner = {
            layer: (engine_group_indices[index], index)
            for index, cache in enumerate(caches)
            for layer in cache.spec.layers
        }

        mappings: dict[str, CanonicalPageMapping] = {}
        if spec.config.canonical_layout:
            if chips != 1:
                raise ValueError("canonical_layout requires one engine chip per vLLM worker")
            mappings = derive_canonical_mappings(
                vllm_config,
                kv_cache_config,
                _metadata_cache_views(caches, kv_cache_config, layer_owner),
            )
            if spec.config.parallel.is_parallelism_agnostic and any(
                not mapping.parallelism_agnostic for mapping in mappings.values()
            ):
                raise ValueError(
                    "vLLM marked canonical pages portable but the engine mapping is "
                    "topology-specific"
                )

        if not selected_group_ids:
            raise ValueError("vLLM selected no cache groups for offloading")
        if self.chunks <= 0 or self.blocks <= 0 or self.row_stride <= 0:
            raise ValueError("offloading allocation cannot hold one cache chunk")
        for group_id in selected_group_ids:
            if not 0 <= group_id < len(kv_cache_config.kv_cache_groups):
                raise ValueError(f"offloading selected unknown KV cache group {group_id}")
        selected_logical_groups = [
            logical_group
            for group_id in selected_group_ids
            for logical_group, native_group in engine_group_indices.items()
            if native_group == group_id
        ]
        self._selected_logical_groups = tuple(selected_logical_groups)
        self.group_indices = {
            group_id: tuple(
                index
                for index, logical_group in enumerate(selected_logical_groups)
                if engine_group_indices[logical_group] == group_id
            )
            for group_id in selected_group_ids
        }
        for group_id in selected_group_ids:
            kv_group = kv_cache_config.kv_cache_groups[group_id]
            names = tuple(kv_group.layer_names)
            layers = [_layer_id(name) for name in names]
            if len(set(layers)) != len(names):
                raise ValueError(f"vLLM group {group_id} has a malformed layer name")
            actual = {layer_id for layer_id, (owner, _) in layer_owner.items() if owner == group_id}
            if set(layers) != actual:
                raise ValueError(
                    f"engine cache layers for KV group {group_id} differ from vLLM's group"
                )

            for name, layer_id in zip(names, layers, strict=True):
                page_bytes = caches[layer_owner[layer_id][1]].spec.entry_bytes
                if assigned(kv_group, name).page_size_bytes != page_bytes:
                    raise ValueError(
                        f"vLLM page size for {name} differs from the engine allocation"
                    )
                if spec.config.canonical_layout:
                    _require_identity_mapping(mappings.get(name), name, page_bytes)

        selected_caches = [caches[index] for index in self._selected_logical_groups]
        allocated_layout = PageLayout.of(selected_caches, chips)
        self.layout = PageLayout.from_specs(
            [cache.spec for cache in selected_caches],
            [cache.count for cache in selected_caches],
            chips,
        )
        if self.layout.fingerprint != allocated_layout.fingerprint:
            raise ValueError("offloading layout differs from its allocated cache pages")
        self.copier: PageCopies | None = PageCopies(caches, device, layout=self.layout)
        try:
            page_capacity = PagePool.buffer_count_for_budget(
                self.layout.buffer_bytes,
                int(spec.extra_config["cpu_bytes_to_use"]),
            )
            if self.chunks * self.blocks > page_capacity:
                raise ValueError(
                    "vLLM offload chunks exceed the host page budget for the engine page layout"
                )
            chunk_bytes = self.layout.buffer_bytes * self.blocks
            if chunk_bytes > self.row_stride:
                raise ValueError(
                    "engine cache pages exceed vLLM's host chunk layout "
                    f"({chunk_bytes} > {self.row_stride} bytes)"
                )
            layer_ranges = self.layout.layer_ranges
            self.group_page_bytes = {
                group_id: sum(
                    size
                    for index in self.group_indices[group_id]
                    for _, size in layer_ranges[index]
                )
                for group_id in selected_group_ids
            }
            by_layer = {
                layer: (offset, size)
                for cache, ranges in zip(selected_caches, layer_ranges, strict=True)
                for layer, (offset, size) in zip(cache.spec.layers, ranges, strict=True)
            }
            file_layout = tuple(
                host_pool.FilePageSegment(*by_layer[_layer_id(name)])
                for group_id in selected_group_ids
                for name in kv_cache_config.kv_cache_groups[group_id].layer_names
            )
            self.host_cache = PagePool(
                self.layout.buffer_bytes,
                self.chunks * self.blocks,
            )
            self.engine_id = spec.config.engine_id
            self.jobs = Jobs()
            host_pool.register(
                self.engine_id, self.host_cache, file_layout, self.layout.fingerprint
            )
        except BaseException:
            if self.copier is not None:
                self.copier.shutdown()
            raise

    @override
    def submit_store(
        self, job_id: int, src_spec: DeviceLoadStoreSpec, dst_spec: LoadStoreSpec
    ) -> bool:
        groups = self._groups(src_spec, dst_spec)
        self.jobs.submit(
            job_id,
            self.transfers(groups, store=True),
            self._size(groups),
        )
        return True

    @override
    def submit_load(
        self, job_id: int, src_spec: LoadStoreSpec, dst_spec: DeviceLoadStoreSpec
    ) -> bool:
        groups = self._groups(dst_spec, src_spec)
        self.jobs.submit(
            job_id,
            self.transfers(groups, store=False),
            self._size(groups),
        )
        return True

    def submit_loads(
        self,
        jobs: Iterable[tuple[int, LoadStoreSpec, DeviceLoadStoreSpec]],
    ) -> None:
        """Coalesce every step load into one engine copy while retaining each vLLM job."""
        grouped = [
            (job_id, self._groups(dst_spec, src_spec)) for job_id, src_spec, dst_spec in jobs
        ]
        pages = [page for _, groups in grouped for page in self.routed_pages(groups)]
        transfer = self._copies().copy_in(pages, self.host_cache)
        self.jobs.submit_batch(
            (
                (
                    job_id,
                    self._size(groups),
                )
                for job_id, groups in grouped
            ),
            (transfer,),
        )

    @override
    def get_finished(self) -> list[TransferResult]:
        return self.jobs.finished()

    @override
    def wait(self, job_ids: set[int]) -> None:
        self.jobs.wait(job_ids)

    @override
    def shutdown(self) -> None:
        failure: BaseException | None = None
        for cleanup in (
            self.jobs.shutdown,
            lambda: self.copier.shutdown() if self.copier is not None else None,
            lambda: host_pool.unregister(self.engine_id, self.host_cache),
        ):
            try:
                cleanup()
            except BaseException as error:
                if failure is None:
                    failure = error
                else:
                    failure = BaseExceptionGroup(
                        "multiple cache shutdown failures", [failure, error]
                    )
        if failure is not None:
            raise failure

    def release_caches(self, caches: Iterable[engine.decoder.Cache]) -> None:
        """End copies into this cache generation while keeping the host tier registered."""
        caches = tuple(caches)
        if self._cache_generation != tuple(map(id, caches)):
            raise ValueError("offloader release names a different cache generation")
        if self.copier is None:
            raise RuntimeError("offloader cache is already released")
        self.copier.shutdown()
        self.copier = None
        self._cache_generation = None

    def restore_caches(self, caches: Iterable[engine.decoder.Cache]) -> None:
        """Bind the retained host tier to a replacement cache generation with identical layout."""
        caches = tuple(caches)
        if self.copier is not None:
            raise RuntimeError("offloader cache is already attached")
        if len(caches) != self._cache_count:
            raise ValueError("replacement offloader cache has a different group count")
        layout = PageLayout.of(
            [caches[index] for index in self._selected_logical_groups], self._chips
        )
        if layout.fingerprint != self.layout.fingerprint:
            raise ValueError("replacement offloader cache differs from the registered layout")
        copier = PageCopies(caches, self._device, layout=self.layout)
        self.copier = copier
        self._cache_generation = tuple(map(id, caches))

    def _copies(self) -> PageCopies:
        if self.copier is None:
            raise RuntimeError("offloader cache copies are released")
        return self.copier

    def transfers(self, groups: list[GroupWork], *, store: bool) -> Iterable[PendingTransfer]:
        """Route host tensor pages across their selected cache groups in one native batch."""
        routed_pages = self.routed_pages(groups)
        transfer = (
            self._copies().copy_out(routed_pages, self.host_cache)
            if store
            else self._copies().copy_in(routed_pages, self.host_cache)
        )
        yield transfer

    def routed_pages(self, groups: list[GroupWork]) -> list[tuple[int, list[tuple[int, int]]]]:
        """Route each job's host buffers across its selected cache groups."""
        pages: dict[int, list[tuple[int, int]]] = {}
        for work in groups:
            for chunk in work.chunks:
                for block, slot in zip(chunk.device_blocks, chunk.host_slots, strict=True):
                    host_buffer_index = chunk.chunk_id * self.blocks + slot
                    pages.setdefault(host_buffer_index, []).extend(
                        (group_index, block) for group_index in self.group_indices[work.group_id]
                    )
        # Preserve the framework's page-pair order when building the native batch.
        return list(pages.items())

    def _groups(self, device: DeviceLoadStoreSpec, host: LoadStoreSpec) -> list[GroupWork]:
        if not isinstance(host, CPULoadStoreSpec):
            raise TypeError(f"expected CPULoadStoreSpec, got {type(host).__name__}")
        group_sizes = device.group_sizes
        if group_sizes is None:
            group_sizes = (len(device.block_ids),)
        block_indices = device.block_indices
        if block_indices is None:
            block_indices = (0,)
        group_sizes = tuple(int(size) for size in group_sizes)
        block_indices = tuple(int(index) for index in block_indices)
        if len(group_sizes) != len(self.group_indices) or len(block_indices) != len(group_sizes):
            raise ValueError("vLLM transfer group ranges differ from selected cache groups")
        if sum(group_sizes) != len(device.block_ids):
            raise ValueError("vLLM transfer block IDs do not match its group ranges")
        if any(size < 0 for size in group_sizes) or any(index < 0 for index in block_indices):
            raise ValueError("vLLM transfer has a negative group size or block index")
        chunk_ids = tuple(int(chunk) for chunk in host.block_ids)
        if any(chunk < 0 or chunk >= self.chunks for chunk in chunk_ids):
            raise ValueError("vLLM transfer names a host chunk outside its allocation")

        groups: list[GroupWork] = []
        block_offset = 0
        chunk_offset = 0
        for group_id, count, start_index in zip(
            self.group_indices, group_sizes, block_indices, strict=True
        ):
            group_blocks = tuple(
                int(block) for block in device.block_ids[block_offset : block_offset + count]
            )
            block_offset += count
            if any(block < 0 or block >= self.device_blocks for block in group_blocks):
                raise ValueError(f"vLLM transfer names a block outside engine group {group_id}")
            if count == 0:
                groups.append(GroupWork(group_id, ()))
                continue

            first_slot = start_index % self.blocks
            chunks_needed = (first_slot + count + self.blocks - 1) // self.blocks
            if chunk_offset + chunks_needed > len(chunk_ids):
                raise ValueError("vLLM host chunks do not cover the requested block range")
            chunks: list[ChunkWork] = []
            group_cursor = 0
            for chunk_position in range(chunks_needed):
                slot_start = first_slot if chunk_position == 0 else 0
                length = min(count - group_cursor, self.blocks - slot_start)
                chunks.append(
                    ChunkWork(
                        chunk_id=chunk_ids[chunk_offset + chunk_position],
                        device_blocks=group_blocks[group_cursor : group_cursor + length],
                        host_slots=tuple(range(slot_start, slot_start + length)),
                    )
                )
                group_cursor += length
            if group_cursor != count:
                raise ValueError(f"vLLM transfer ranges do not cover KV group {group_id}")
            groups.append(GroupWork(group_id, tuple(chunks)))
            chunk_offset += chunks_needed
        if chunk_offset != len(chunk_ids):
            raise ValueError("vLLM host chunks do not match the requested group ranges")
        return groups

    def _size(self, groups: list[GroupWork]) -> int:
        return sum(
            len(chunk.device_blocks) * self.group_page_bytes[group.group_id]
            for group in groups
            for chunk in group.chunks
        )


@dataclass(frozen=True, slots=True)
class ChunkWork:
    chunk_id: int
    device_blocks: tuple[int, ...]
    host_slots: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class GroupWork:
    group_id: int
    chunks: tuple[ChunkWork, ...]


@dataclass(frozen=True, slots=True)
class Job:
    """A submitted store or load: its copies, byte count and submission time."""

    transfers: tuple[PendingTransfer, ...]
    size: int
    started: float

    def done(self) -> bool:
        """Whether every copy ended; drains all copies before raising a failure."""
        for transfer in self.transfers:
            try:
                if not transfer.done():
                    return False
            except Exception as error:
                failure = self.settle()
                if failure is not None and failure is not error:
                    raise failure from error
                raise
        return True

    def settle(self) -> BaseException | None:
        """Wait until every copy ended, then return the first failure among them."""
        return settle_transfers(self.transfers)


@final
class Jobs:
    """Submitted jobs, each reported once after its copies ended.

    A copy that fails raises from the call that finds it, once every copy that call waits for
    ended: it poisoned the memory it touched, and vLLM asserts that each job succeeded.
    """

    def __init__(self) -> None:
        self.running: dict[int, Job] = {}

    def submit(
        self,
        job_id: int,
        transfers: Iterable[PendingTransfer],
        size: int,
    ) -> None:
        """Run job `job_id`, whose copies move `size` bytes: `transfers` submits each copy as it
        is read, and the job keeps it at once. A copy that fails to submit raises once the copies
        submitted before it ended."""
        started = monotonic()
        self.running[job_id] = Job(submit_transfers(transfers), size, started)

    def submit_batch(
        self,
        jobs: Iterable[tuple[int, int]],
        transfers: Iterable[PendingTransfer],
    ) -> None:
        """Submit one shared copy completion for several independently reported jobs."""
        started = monotonic()
        copies = submit_transfers(transfers)
        for job_id, size in jobs:
            self.running[job_id] = Job(copies, size, started)

    def finished(self) -> list[TransferResult]:
        """The jobs whose copies ended since the last call, without waiting."""
        transfer_sets_done: dict[int, bool] = {}
        ended = []
        for job_id, job in self.running.items():
            transfer_set = id(job.transfers)
            done = transfer_sets_done.get(transfer_set)
            if done is None:
                done = transfer_sets_done[transfer_set] = job.done()
            if done:
                ended.append((job_id, job))
        for job_id, _ in ended:
            del self.running[job_id]
        return [
            TransferResult(job_id, True, job.size, monotonic() - job.started)
            for job_id, job in ended
        ]

    def wait(self, job_ids: set[int]) -> None:
        """Wait until the running jobs of `job_ids` ended; `finished` still reports them."""
        self.drain(job_ids & self.running.keys())

    def shutdown(self) -> None:
        """Wait until every running job ended, then forget them."""
        try:
            self.drain(set(self.running))
        finally:
            self.running.clear()

    def drain(self, job_ids: set[int]) -> None:
        """Wait for each copy of the jobs of `job_ids`, then raise the first failure among them."""
        transfer_sets: set[int] = set()
        failures = []
        for job_id in sorted(job_ids):
            job = self.running[job_id]
            transfer_set = id(job.transfers)
            if transfer_set not in transfer_sets:
                transfer_sets.add(transfer_set)
                failures.append(job.settle())
        failure = next((error for error in failures if error is not None), None)
        if failure is not None:
            raise failure
