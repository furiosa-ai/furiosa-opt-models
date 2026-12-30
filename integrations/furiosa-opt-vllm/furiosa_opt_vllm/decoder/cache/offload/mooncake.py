"""vLLM Mooncake secondary tier over the engine's pinned host pages."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
import os
from collections.abc import Iterable, Sequence
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar

from typing_extensions import override
from vllm.distributed.mooncake_store import MooncakeStoreConfig
from vllm.utils.network_utils import get_ip
from vllm.v1.kv_offload.base import (
    Locality,
    LookupResult,
    Medium,
    OffloadingEvent,
    OffloadKey,
    ReqContext,
    RequestOffloadingContext,
    ScheduleEndContext,
)
from vllm.v1.kv_offload.tiering.async_lookup import AsyncLookupManager
from vllm.v1.kv_offload.tiering.backpressure import BackpressureDetector
from vllm.v1.kv_offload.tiering.base import JobResult, SecondaryTierManager, TransferJob
from vllm.v1.kv_offload.tiering.fs.thread_pool import DualQueueThreadPool

from furiosa_opt_vllm.decoder.cache.offload import pool as host_pool

if TYPE_CHECKING:
    from vllm.v1.kv_offload.base import OffloadingSpec

logger = logging.getLogger(__name__)


def _storage_key(key: OffloadKey, namespace: str) -> str:
    return f"furiosa-vllm-v1:{namespace}:{bytes(key).hex()}"


def _namespace(spec: OffloadingSpec, cache_prefix: str | None, layout_fingerprint: str) -> str:
    if cache_prefix is not None and not isinstance(cache_prefix, str):
        raise TypeError("cache_prefix must be a string")
    config = spec.config
    signature = {
        "format": "furiosa-rngd-vllm-tiering-v1",
        "model": config.model.name,
        "dtype": config.model.dtype,
        "layout": config.kv_cache_layout,
        "cache": {
            "tokens_per_hash": config.cache.tokens_per_hash,
            "blocks_per_chunk": config.cache.blocks_per_chunk,
            "worker_bytes_per_block": config.worker_kv_bytes_per_block,
        },
        "groups": [
            {
                "id": group.group_id,
                "tokens_per_block": group.tokens_per_block,
                "layers": group.layer_names,
            }
            for group in config.groups
        ],
        "parallel": {
            "world_size": config.parallel.world_size,
            "tp": config.parallel.tp_size,
            "pp": config.parallel.pp_size,
            "pcp": config.parallel.pcp_size,
            "dcp": config.parallel.dcp_size,
        },
        "cache_prefix": cache_prefix or "",
        "page_layout": layout_fingerprint,
    }
    encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:24]


def _setup_store(
    store: Any,
    config: MooncakeStoreConfig,
    spec: OffloadingSpec,
    preferred_segment: str | None,
) -> Any:
    from mooncake.store import ReplicateConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import rdma_utils

    if preferred_segment is None:
        preferred_segment = rdma_utils.get_configured_preferred_segment(spec.extra_config)
    if config.protocol != "tcp":
        raise ValueError(f"Furiosa Mooncake tier requires protocol='tcp'; got {config.protocol!r}")

    setup_options: dict[str, Any] = {}
    if config.mode == "embedded" and config.enable_offload:
        root = os.environ.get("MOONCAKE_OFFLOAD_FILE_STORAGE_PATH")
        if not root:
            raise ValueError("Mooncake SSD offload requires MOONCAKE_OFFLOAD_FILE_STORAGE_PATH")
        root_path = Path(root)
        if not root_path.is_absolute():
            raise ValueError("MOONCAKE_OFFLOAD_FILE_STORAGE_PATH must be absolute")
        rank_path = root_path / f"dp_{spec.config.parallel.data_parallel_index}"
        rank_path.mkdir(parents=True, exist_ok=True)
        setup_options.update(enable_ssd_offload=True, ssd_offload_path=str(rank_path))
    if config.tenant_id != "default":
        setup_options["tenant_id"] = config.tenant_id

    hostname = rdma_utils.get_requester_local_hostname(get_ip())
    result = store.setup(
        hostname,
        config.metadata_server,
        config.global_segment_size,
        config.local_buffer_size,
        config.protocol,
        config.device_name,
        config.master_server_address,
        **setup_options,
    )
    if result != 0:
        raise RuntimeError("Initialize MooncakeDistributedStore failed")

    replicate = ReplicateConfig()
    if preferred_segment is not None:
        if not isinstance(preferred_segment, str) or not preferred_segment.strip():
            raise ValueError("preferred_segment must be a non-empty string")
        replicate.preferred_segment = preferred_segment.strip()
    elif config.mode == "embedded" and config.enable_offload:
        logger.warning(
            "Mooncake SSD is enabled in embedded mode without preferred_segment; "
            "Mooncake may place some values outside its SSD-backed segment"
        )
    return replicate


class _Lookup(AsyncLookupManager):
    def __init__(self, tier: FuriosaMooncakeTierManager) -> None:
        super().__init__(tier_type=tier.tier_type)
        self._tier = tier

    @override
    def batch_lookup(self, keys: list[OffloadKey], req_context: ReqContext) -> Iterable[bool]:
        del req_context
        values = self._tier.store.batch_is_exist(
            [_storage_key(key, self._tier.namespace) for key in keys]
        )
        if len(values) != len(keys):
            raise RuntimeError("Mooncake lookup returned an unexpected number of statuses")
        return (value == 1 for value in values)


class FuriosaMooncakeTierManager(SecondaryTierManager):
    """Use vLLM's tier policy and Mooncake's native Store API over shared host pages."""

    medium: ClassVar[Medium] = Medium.STORAGE

    def __init__(
        self,
        offloading_spec: OffloadingSpec,
        primary_kv_view: memoryview,
        tier_type: str,
        n_read_threads: int = 16,
        n_write_threads: int = 16,
        enable_kv_events: bool = False,
        locality: str | None = None,
        preferred_segment: str | None = None,
        backpressure_detector: BackpressureDetector | None = None,
        **options: object,
    ) -> None:
        if options:
            raise ValueError(f"unknown Mooncake tier options: {sorted(options)}")
        if type(n_read_threads) is not int or n_read_threads <= 0:
            raise ValueError("n_read_threads must be a positive integer")
        if type(n_write_threads) is not int or n_write_threads <= 0:
            raise ValueError("n_write_threads must be a positive integer")
        super().__init__(
            offloading_spec,
            primary_kv_view,
            tier_type,
            backpressure_detector,
        )
        self.locality = Locality(locality) if locality is not None else None
        self._block_size = primary_kv_view.strides[0]
        self._blocks_per_chunk = offloading_spec.blocks_per_chunk
        self._num_chunks = offloading_spec.num_chunks
        self.events: list[OffloadingEvent] | None = (
            []
            if enable_kv_events and offloading_spec.kv_events_config.enable_kv_cache_events
            else None
        )
        if enable_kv_events and self.events is None:
            logger.warning(
                "enable_kv_events is set for tier '%s' but vLLM KV events are disabled",
                tier_type,
            )

        from mooncake.store import MooncakeDistributedStore

        self.store = MooncakeDistributedStore()
        self._registered_regions: list[int] = []
        self._pool: DualQueueThreadPool | None = None
        self._lookup: _Lookup | None = None
        self._store_keys: dict[int, list[OffloadKey]] = {}
        self._load_keys: dict[int, list[OffloadKey]] = {}
        self._job_bytes: dict[int, int] = {}
        self._load_success: dict[int, list[bool]] = {}

        try:
            config = MooncakeStoreConfig.load_from_config()
            self.replicate_config = _setup_store(
                self.store, config, offloading_spec, preferred_segment
            )
            registration = host_pool.get(offloading_spec.config.engine_id)
            self.host = registration.cache
            self.namespace = _namespace(
                offloading_spec,
                offloading_spec.extra_config.get("cache_prefix"),
                registration.layout_fingerprint,
            )
            if self._blocks_per_chunk <= 0 or self._num_chunks <= 0:
                raise ValueError("Mooncake requires at least one offload chunk")
            if len(self.host) < self._blocks_per_chunk * self._num_chunks:
                raise ValueError("vLLM's offload chunks exceed the engine host buffer pool")
            if self._block_size < self._blocks_per_chunk * self.host.buffer_bytes:
                raise ValueError("engine host pages exceed vLLM's primary-tier chunk size")

            for address, size in self.host.regions():
                result = self.store.register_buffer(address, size)
                if result != 0:
                    raise RuntimeError(
                        f"Mooncake failed to register host region {address:#x} "
                        f"({size} bytes): {result}"
                    )
                self._registered_regions.append(address)
            self._pool = DualQueueThreadPool(
                n_read_threads,
                n_write_threads,
                thread_name_prefix="furiosa_vllm_mooncake",
            )
            self._lookup = _Lookup(self)
        except BaseException as error:
            try:
                self._cleanup()
            except BaseException as cleanup_error:
                error.add_note(f"Mooncake tier setup cleanup also failed: {cleanup_error!r}")
            raise

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        assert self._lookup is not None
        result = self._lookup.lookup(key, req_context)
        if result is None:
            return LookupResult.RETRY
        return LookupResult.HIT if result else LookupResult.MISS

    @override
    def submit_store(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        chunks = [int(value) for value in job_metadata.chunk_ids]
        self._validate_job(keys, chunks)
        job_id = job_metadata.job_id
        if self.events is not None:
            self._store_keys[job_id] = keys
        self._job_bytes[job_id] = len(keys) * self._block_size
        tasks = [partial(self._store_batch, keys, chunks)] if keys else [_noop]
        assert self._pool is not None
        self._pool.enqueue_store(job_id, len(tasks), tasks)

    @override
    def submit_load(self, job_metadata: TransferJob) -> None:
        keys = list(job_metadata.keys)
        chunks = [int(value) for value in job_metadata.chunk_ids]
        self._validate_job(keys, chunks)
        job_id = job_metadata.job_id
        self._load_keys[job_id] = keys
        self._load_success[job_id] = [False] * len(keys)
        self._job_bytes[job_id] = len(keys) * self._block_size
        tasks = [partial(self._load_batch, keys, chunks, job_id)] if keys else [_noop]
        assert self._pool is not None
        self._pool.enqueue_load(job_id, len(tasks), tasks)

    @override
    def get_finished_jobs(self) -> Iterable[JobResult]:
        assert self._pool is not None
        for job_id, success, elapsed in self._pool.get_finished():
            transfer_bytes = self._job_bytes.pop(job_id, None)
            keys = self._load_keys.pop(job_id, None)
            if keys is not None:
                loaded = self._load_success.pop(job_id)
                successful_keys = tuple(key for key, done in zip(keys, loaded, strict=True) if done)
                if not success and self._lookup is not None:
                    self._lookup.mark_miss(
                        tuple(key for key, done in zip(keys, loaded, strict=True) if not done)
                    )
                yield JobResult(
                    job_id=job_id,
                    success=success,
                    successful_keys=(successful_keys if not success and successful_keys else None),
                    transfer_time=elapsed,
                    transfer_bytes=transfer_bytes,
                )
                continue

            stored = self._store_keys.pop(job_id, None)
            if success and stored and self.events is not None:
                self.events.append(
                    OffloadingEvent(
                        keys=stored,
                        medium=self.medium,
                        removed=False,
                        locality=self.locality,
                    )
                )
            yield JobResult(
                job_id=job_id,
                success=success,
                transfer_time=elapsed,
                transfer_bytes=transfer_bytes,
            )

    @override
    def take_events(self) -> Iterable[OffloadingEvent]:
        if self.events is not None:
            yield from self.events
            self.events.clear()

    @override
    def on_request_finished(self, req_context: ReqContext) -> None:
        assert self._lookup is not None
        self._lookup.cleanup(req_context.req_id)

    @override
    def on_schedule_end(self, context: ScheduleEndContext) -> None:
        del context
        assert self._lookup is not None
        self._lookup.flush()

    @override
    def drain_jobs(self) -> None:
        assert self._pool is not None
        self._pool.wait_idle()

    @override
    def shutdown(self) -> None:
        self._cleanup()

    def _validate_job(self, keys: Sequence[OffloadKey], chunks: Sequence[int]) -> None:
        if len(keys) != len(chunks):
            raise ValueError("Mooncake job keys and host chunks differ in count")
        if any(not 0 <= chunk < self._num_chunks for chunk in chunks):
            raise ValueError("Mooncake job names a host chunk outside the vLLM pool")

    def _buffers(self, chunk: int) -> range:
        first = chunk * self._blocks_per_chunk
        return range(first, first + self._blocks_per_chunk)

    def _descriptors(
        self,
        keys: Sequence[OffloadKey],
        chunks: Sequence[int],
        views: ExitStack,
    ) -> tuple[list[str], list[list[int]], list[list[int]]]:
        storage_keys: list[str] = []
        addresses: list[list[int]] = []
        sizes: list[list[int]] = []
        page_views = {
            index: views.enter_context(self.host.buffer(index).access())
            for index in sorted({index for chunk in chunks for index in self._buffers(chunk)})
        }
        for key, chunk in zip(keys, chunks, strict=True):
            storage_keys.append(_storage_key(key, self.namespace))
            page_addresses = []
            page_sizes = []
            for index in self._buffers(chunk):
                view = page_views[index]
                if view.readonly or not view.contiguous:
                    raise ValueError("Mooncake requires writable contiguous engine host pages")
                page_addresses.append(ctypes.addressof(ctypes.c_ubyte.from_buffer(view)))
                page_sizes.append(len(view))
            addresses.append(page_addresses)
            sizes.append(page_sizes)
        return storage_keys, addresses, sizes

    def _record_loads(
        self, job_id: int, start: int, result: Sequence[int], sizes: Sequence[int]
    ) -> None:
        success = self._load_success[job_id]
        if len(result) != len(sizes):
            raise RuntimeError("Mooncake GET returned an unexpected number of statuses")
        for offset, (value, size) in enumerate(zip(result, sizes, strict=True)):
            success[start + offset] = value == size
        if any(not success[start + offset] for offset in range(len(result))):
            raise RuntimeError("Mooncake GET failed to load one or more KV chunks")

    def _store_batch(self, keys: list[OffloadKey], chunks: list[int]) -> None:
        storage_keys = [_storage_key(key, self.namespace) for key in keys]
        existing = self.store.batch_is_exist(storage_keys)
        if len(existing) != len(storage_keys):
            raise RuntimeError("Mooncake EXISTS returned an unexpected number of statuses")
        pending = [index for index, value in enumerate(existing) if value != 1]
        if not pending:
            return
        selected_keys = [keys[index] for index in pending]
        selected_chunks = [chunks[index] for index in pending]
        with ExitStack() as views:
            _, addresses, sizes = self._descriptors(selected_keys, selected_chunks, views)
            results = self.store.batch_put_from_multi_buffers(
                [storage_keys[index] for index in pending],
                addresses,
                sizes,
                self.replicate_config,
            )
        if len(results) != len(pending):
            raise RuntimeError("Mooncake PUT returned an unexpected number of statuses")
        if any(value != 0 for value in results):
            raise RuntimeError("Mooncake PUT failed for one or more KV chunks")

    def _load_batch(self, keys: list[OffloadKey], chunks: list[int], job_id: int) -> None:
        with ExitStack() as views:
            storage_keys, addresses, sizes = self._descriptors(keys, chunks, views)
            results = self.store.batch_get_into_multi_buffers(storage_keys, addresses, sizes)
        expected = [sum(page_sizes) for page_sizes in sizes]
        self._record_loads(job_id, 0, results, expected)

    def _cleanup(self) -> None:
        failures: list[BaseException] = []
        lookup = getattr(self, "_lookup", None)
        self._lookup = None
        if lookup is not None:
            try:
                lookup.shutdown()
            except BaseException as error:
                failures.append(error)

        pool = getattr(self, "_pool", None)
        self._pool = None
        if pool is not None:
            try:
                pool.wait_idle()
            except BaseException as error:
                failures.append(error)
            try:
                pool.shutdown(wait=True)
            except BaseException as error:
                failures.append(error)

        store = getattr(self, "store", None)
        if store is None:
            if failures:
                raise BaseExceptionGroup("Mooncake tier cleanup failed", failures)
            return

        remaining = []
        for address in reversed(self._registered_regions):
            try:
                result = store.unregister_buffer(address)
                if result != 0:
                    raise RuntimeError(
                        f"Mooncake failed to unregister host region {address:#x}: {result}"
                    )
            except BaseException as error:
                remaining.append(address)
                failures.append(error)
        self._registered_regions = list(reversed(remaining))

        try:
            store.close()
        except BaseException as error:
            failures.append(error)
        else:
            self.store = None
            self._registered_regions.clear()

        if failures:
            raise BaseExceptionGroup("Mooncake tier cleanup failed", failures)


def _noop() -> None:
    pass
