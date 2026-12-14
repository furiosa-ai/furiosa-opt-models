"""SGLang's host-pool adapter over the engine cache.

Each pinned buffer holds one whole page across all layers. The adapter submits one layer at a time,
batching that layer's pages through the engine copier so SGLang can start compute as each layer
arrives. SGLang keeps page selection and lifecycle; the adapter records native events after DMA.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from threading import Event, Lock, local
from typing import TYPE_CHECKING, Final, final

import torch
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import HybridCacheController
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    StackBuildResult,
    StackStrategy,
    build_pool_entry,
)
from sglang.srt.mem_cache.pool_host import HostKVCache, HostPoolGroup
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.runtime_context import get_memory
from typing_extensions import override

import furiosa_opt_engine as engine
from furiosa_opt_engine.cache_transfer import settle as settle_copies
from furiosa_opt_sglang.cache import Cache
from furiosa_opt_sglang.diagnostics import trace_transfer, transfer_trace_enabled
from furiosa_opt_sglang.platform import Hierarchical
from furiosa_opt_sglang.transfer import AsyncL2TransferEngine

logger = logging.getLogger(__name__)


@dataclass
class _LoadRoute:
    """One SGLang page batch, reused by its per-layer callbacks."""

    device_indices: torch.Tensor
    host_indices: torch.Tensor
    page_key: _PageKey
    transfers: list[tuple[int, list[tuple[int, int]]]]
    submitted_layers: set[int] = field(default_factory=set)


@dataclass(frozen=True, slots=True, eq=False)
class _PageKey:
    """Content key with a cached hash for repeated per-layer lookups."""

    device: tuple[int, ...]
    host: tuple[int, ...]
    _hash: int = field(init=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash((self.device, self.host)))

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        return self is other or (
            isinstance(other, _PageKey) and self.device == other.device and self.host == other.host
        )


class _HostPageReservation:
    """Reserve host-page access when SGLang queues a transfer, before a worker submits DMA."""

    def __init__(
        self,
        page_ids: tuple[int, ...],
        writes_host: bool,
        dependencies: list[engine.Copy | _HostPageReservation],
        operation_id: int,
        request_label: str | None,
    ) -> None:
        self.operation_id = operation_id
        self.request_label = request_label
        self.page_ids = frozenset(page_ids)
        self.writes_host = writes_host
        self.dependencies = dependencies
        self._finished = Event()
        self._failure: BaseException | None = None
        self._dependencies_waited = False

    def covers(self, page_ids: tuple[int, ...], writes_host: bool) -> bool:
        return writes_host == self.writes_host and set(page_ids) <= self.page_ids

    def wait_dependencies(self) -> None:
        trace_transfer(
            "reservation.wait.begin",
            operation=self.operation_id,
            request=self.request_label,
            pages=sorted(self.page_ids),
            dependencies=len(self.dependencies),
        )
        if not self._dependencies_waited:
            self._failure = settle_copies(self.dependencies)
            self._dependencies_waited = True
        trace_transfer(
            "reservation.wait.end",
            operation=self.operation_id,
            request=self.request_label,
            failed=self._failure is not None,
        )
        if self._failure is not None:
            raise self._failure

    def finish(self, failure: BaseException | None) -> None:
        if self._failure is None:
            self._failure = failure
        self._finished.set()

    def done(self) -> bool:
        return self._finished.is_set()

    def wait(self) -> None:
        self._finished.wait()
        if self._failure is not None:
            raise self._failure


def _take_coalescing_option(
    options: dict[str, object] | None,
) -> tuple[bool, dict[str, object] | None]:
    if options is None:
        return False, None
    storage_options = dict(options)
    coalescing = storage_options.pop("coalescing", False)
    if type(coalescing) is not bool:
        raise ValueError("coalescing must be a boolean")
    return coalescing, storage_options


def _storage_backend_selection(
    storage_backend: str | None,
    storage_options: dict[str, object] | None,
    *,
    page_bytes: int | None = None,
) -> tuple[str | None, dict[str, object] | None]:
    """Select only backends compatible with opaque engine pages."""
    if storage_backend in (None, "sim", "dynamic"):
        return storage_backend, storage_options
    if storage_backend == "shm":
        raise ValueError(
            "SGLang storage backend 'shm' requires a shared-memory HostKVCache; the engine "
            "HostBufferPool pages are process-local and cannot satisfy that contract"
        )

    adapters = {
        "file": ("furiosa_opt_sglang.storage", "FuriosaHiCacheFile"),
        "mooncake": ("furiosa_opt_sglang.mooncake", "FuriosaHiCacheMooncake"),
        "mori": ("furiosa_opt_sglang.umbp", "FuriosaHiCacheUMBPStore"),
        "seaweedfs": ("furiosa_opt_sglang.seaweedfs", "FuriosaHiCacheSeaweedFSStore"),
        "hf3fs": ("furiosa_opt_sglang.hf3fs", "FuriosaHiCacheHF3FS"),
        "nixl": ("furiosa_opt_sglang.nixl", "FuriosaHiCacheNixl"),
    }
    adapter = adapters.get(storage_backend)
    if adapter is None:
        reasons = {
            "aibrix": (
                "AIBrix stores NCLD tensors; the engine exposes opaque pages with interleaved "
                "K/V rows and has no tested strided NCLD page bridge"
            ),
            "eic": (
                "EIC's native MHA path stores separate contiguous _k/_v values, while engine "
                "pages expose one interleaved K/V region"
            ),
            "npu_memcache": (
                "NPU MemCache's native MHA path registers tensor roots and maps separate _k/_v "
                "pointers; engine pages are independent interleaved regions"
            ),
            "simm": (
                "SiMM's native MHA path registers one kv_buffer memory region and builds "
                "contiguous per-component BlockViews; engine pages are separate interleaved "
                "regions"
            ),
            "tensorcast": (
                "TensorCast's native MHA path requires separate contiguous K/V spans and its "
                "allocator mode requires TensorcastHostTensorAllocator; scratch mode needs a "
                "separate configured capacity and staging adapter"
            ),
        }
        reason = reasons.get(storage_backend)
        if reason is not None:
            raise ValueError(f"SGLang storage backend {storage_backend!r} is unsupported: {reason}")
        raise ValueError(
            f"SGLang storage backend {storage_backend!r} has no engine-page adapter; Furiosa "
            "page adapters support 'file', 'hf3fs', 'mooncake', 'mori', 'nixl', and "
            "'seaweedfs'; 'sim' is a keys-only benchmark simulator"
        )
    module_path, class_name = adapter
    options = {
        **(storage_options or {}),
        "backend_name": f"furiosa_{storage_backend}",
        "module_path": module_path,
        "class_name": class_name,
        # SGLang otherwise routes dynamic backends through value-oriented
        # batch_get/set and copies page payloads through temporary tensors.
        "interface_v1": 1,
    }
    if storage_backend == "hf3fs":
        if page_bytes is None or page_bytes <= 0:
            raise ValueError("Furiosa HF3FS requires a positive engine page size")
        options["furiosa_page_bytes"] = page_bytes
    return "dynamic", options


if TYPE_CHECKING:
    from threading import Event

    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
    from sglang.srt.server_args import ServerArgs


@final
class Strategy(StackStrategy):
    """The host-pool stack of the engine's token pool: one host pool of its pages, anchoring the
    radix tree's one component."""

    @override
    def matches(self, kvcache: object, components: set[ComponentType]) -> bool:
        return isinstance(kvcache, Cache) and components == {ComponentType.FULL}

    @override
    def build(
        self,
        *,
        cache: UnifiedRadixCache,
        kvcache: object,
        params: CacheInitParams,
        server_args: ServerArgs,
        load_cache_event: Event,
        storage_backend: str | None = None,
        storage_backend_extra_config: dict[str, object] | None = None,
        prefetch_threshold: int = 256,
        model_name: str | None = None,
        enable_storage_metrics: bool = False,
    ) -> StackBuildResult:
        assert isinstance(kvcache, Cache)
        if params.mtp_draft_device_pools:
            raise ValueError(
                "Furiosa HiCache cannot offload SGLang MTP draft pools: its host pool covers only "
                "the engine-owned target-model KV layers"
            )
        # The scheduler's cache parameters carry its tensor-parallel group.
        assert params.tp_cache_group is not None
        coalescing, storage_options = _take_coalescing_option(storage_backend_extra_config)
        storage = kvcache.storage
        if storage is None:
            raise RuntimeError("the SGLang token pool must retain engine cache storage")
        storage_backend, storage_options = _storage_backend_selection(
            storage_backend, storage_options, page_bytes=storage.layout().buffer_bytes
        )
        storage_backend_extra_config = storage_options
        options = Hierarchical.parse(get_memory())
        host = Host(
            kvcache,
            options.hicache_ratio,
            options.hicache_size,
            params.page_size,
            coalescing=coalescing,
        )
        layers = kvcache.layer_num
        group = HostPoolGroup(
            [
                build_pool_entry(
                    name=PoolName.KV,
                    host_pool=host,
                    device_pool=kvcache,
                    layer_mapping={layer: layer for layer in range(layers)},
                    transfer_layer_id_max=layers,
                    is_anchor=True,
                )
            ]
        )
        controller = HybridCacheController(
            params.token_to_kv_pool_allocator,
            group,
            params.page_size,
            params.tp_cache_group,
            load_cache_event=load_cache_event,
            attn_cp_group=params.attn_cp_cache_group,
            attn_tp_group=params.attn_tp_cache_group,
            pp_group=params.pp_cache_group,
            write_policy=options.hicache_write_policy,
            io_backend=options.hicache_io_backend,
            storage_backend=storage_backend,
            prefetch_threshold=prefetch_threshold,
            model_name=model_name,
            storage_backend_extra_config=storage_backend_extra_config,
            transfer_layer_id_max=layers,
            enable_storage_metrics=enable_storage_metrics,
            host_memory_mode=options.hicache_host_memory_mode,
        )
        transfer_engine = AsyncL2TransferEngine(controller.l2_transfer_engine)
        controller.l2_transfer_engine = transfer_engine
        host.transfer_engine = transfer_engine
        return StackBuildResult(
            host_pool_group=group,
            cache_controller=controller,
            component_host_pools={ComponentType.FULL: host},
            pools_desc="KV",
        )


@final
class Host(HostKVCache):
    """A host tier of `cache`'s pages, `ratio` times its tokens or `size` GB when that is set."""

    def __init__(
        self,
        cache: Cache,
        ratio: float,
        size: int,
        page_size: int,
        *,
        coalescing: bool = False,
    ) -> None:
        # The platform refuses the memory saver beside this tier, so the storage is never released.
        assert cache.storage is not None, "a token pool holds its storage until it is released"
        self.storage_layout = cache.storage.layout()
        self.engine_group_indices = tuple(range(len(self.storage_layout.layer_ranges)))
        layers_by_logical_group: dict[int, list[int]] = {}
        for group in cache.storage.spec.groups:
            layers_by_logical_group.setdefault(group.logical_group, []).extend(group.layers)
        self.group_layer_ids = tuple(
            tuple(layers_by_logical_group[group]) for group in sorted(layers_by_logical_group)
        )
        if len(self.group_layer_ids) != len(self.engine_group_indices):
            raise ValueError("cache storage groups differ from the packed host layout")
        self.copier = engine.Copier(cache.storage)
        item_bytes = cache.dtype.itemsize
        page_bytes = self.storage_layout.buffer_bytes
        if page_size <= 0 or page_bytes % (page_size * item_bytes):
            raise ValueError("the host cache page must align to its token count and storage dtype")
        # SGLang's pool reads these while it allocates the pages.
        self.device_pool = cache
        self.layer_num = self.target_layer_num = cache.layer_num
        self.transfer_engine = None
        self.coalescing = coalescing
        size_per_token = page_bytes // page_size
        if size > 0:
            self._host_budget_bytes = int(size * 1_000_000_000)
        else:
            self._host_budget_bytes = int(cache.size * ratio) * size_per_token
        super().__init__(
            dtype=cache.dtype,
            device_capacity_tokens=cache.size,
            size_per_token=size_per_token,
            start_layer=cache.start_layer,
            end_layer=cache.end_layer,
            host_to_device_ratio=ratio,
            host_size=size,
            page_size=page_size,
            layout="page_first",
            pin_memory=False,
            device="cpu",
        )

    @override
    def _allocate_host_buffer(self) -> None:
        self.page_num = engine.HostBufferPool.buffer_count_for_budget(
            self.storage_layout.buffer_bytes, self._host_budget_bytes
        )
        if self.page_num == 0:
            raise ValueError("SGLang HiCache host budget cannot fit one cache page")
        self.size = self.page_num * self.page_size
        logger.info(
            "SGLang HiCache host capacity: requested %.2f GiB; %d pages "
            "(%.2f GiB usable and pinned)",
            self._host_budget_bytes / (1 << 30),
            self.page_num,
            self.page_num * self.storage_layout.buffer_bytes / (1 << 30),
        )
        self._host_page_locks = [Lock() for _ in range(self.page_num)]
        # Copier submission mutates one shared queue and must have a single caller, even when
        # independent pages are being transferred concurrently.
        self._copier_submit_lock = Lock()
        self._host_page_copies: list[list[tuple[bool, engine.Copy]]] = [
            [] for _ in range(self.page_num)
        ]
        super()._allocate_host_buffer()

    @override
    def alloc(self, need_size: int) -> torch.Tensor | None:
        indices = super().alloc(need_size)
        if indices is None:
            return None
        try:
            self._wait_host_pages(pages(indices, self.page_size))
        except BaseException:
            super().free(indices)
            raise
        return indices

    def _submit_host_page_copy(
        self,
        page_ids: list[int] | tuple[int, ...],
        *,
        writes_host: bool,
        submit: Callable[[], engine.Copy],
        before_submit: Callable[[], None] | None = None,
    ) -> engine.Copy:
        """Order DMA that reuses host-page bytes, while leaving unrelated pages independent."""
        selected = tuple(sorted(set(page_ids)))
        if any(page < 0 or page >= self.page_num for page in selected):
            raise ValueError("cache transfer names a page outside the engine host pool")
        batch = getattr(self, "_copy_batch", None)
        reservation = None if batch is None else getattr(batch, "reservation", None)
        operation_id = None if reservation is None else reservation.operation_id
        if reservation is not None:
            if not reservation.covers(selected, writes_host):
                raise RuntimeError("asynchronous copy exceeds its reserved host pages")
            reservation.wait_dependencies()
            with self._copier_submit_lock:
                trace_transfer(
                    "copier.submit.begin",
                    operation=operation_id,
                    request=None if reservation is None else reservation.request_label,
                    direction="device_to_host" if writes_host else "host_to_device",
                    pages=selected,
                )
                if before_submit is not None:
                    before_submit()
                copy = submit()
                trace_transfer(
                    "copier.submit.end",
                    operation=operation_id,
                    request=None if reservation is None else reservation.request_label,
                    copy=id(copy),
                    pages=selected,
                )
                return copy

        with ExitStack() as locks:
            for page in selected:
                locks.enter_context(self._host_page_locks[page])

            dependencies: list[engine.Copy] = []
            dependency_ids: set[int] = set()
            completed: list[engine.Copy] = []
            completed_ids: set[int] = set()
            for page in selected:
                retained: list[tuple[bool, engine.Copy]] = []
                for previous_writes_host, previous in self._host_page_copies[page]:
                    done = getattr(previous, "done", None)
                    if done is not None and done():
                        previous_id = id(previous)
                        if previous_id not in completed_ids:
                            completed_ids.add(previous_id)
                            completed.append(previous)
                        continue
                    if writes_host or previous_writes_host:
                        previous_id = id(previous)
                        if previous_id not in dependency_ids:
                            dependency_ids.add(previous_id)
                            dependencies.append(previous)
                    else:
                        retained.append((previous_writes_host, previous))
                self._host_page_copies[page] = retained

            to_settle = [*completed, *dependencies]
            failure = settle_copies(to_settle)
            self._remove_host_page_copies(selected, to_settle)
            if failure is not None:
                raise failure

            with self._copier_submit_lock:
                trace_transfer(
                    "copier.submit.begin",
                    operation=operation_id,
                    request=None if reservation is None else reservation.request_label,
                    direction="device_to_host" if writes_host else "host_to_device",
                    pages=selected,
                    dependencies=len(to_settle),
                )
                if before_submit is not None:
                    before_submit()
                copy = submit()
            trace_transfer(
                "copier.submit.end",
                operation=operation_id,
                request=None if reservation is None else reservation.request_label,
                copy=id(copy),
                pages=selected,
            )
            for page in selected:
                self._host_page_copies[page].append((writes_host, copy))
            return copy

    def reserve_async_copy_batch(
        self,
        host_indices: list[torch.Tensor],
        *,
        writes_host: bool,
        operation_id: int,
        request_label: str | None,
    ) -> _HostPageReservation:
        """Track queued page access before the transfer worker can submit its DMA."""
        selected = tuple(
            sorted({page for indices in host_indices for page in pages(indices, self.page_size)})
        )
        if any(page < 0 or page >= self.page_num for page in selected):
            raise ValueError("cache transfer names a page outside the engine host pool")

        dependencies: list[engine.Copy | _HostPageReservation] = []
        dependency_ids: set[int] = set()
        with ExitStack() as locks:
            for page in selected:
                locks.enter_context(self._host_page_locks[page])

            for page in selected:
                retained = []
                for previous_writes_host, previous in self._host_page_copies[page]:
                    if previous.done():
                        dependency = previous
                    elif writes_host or previous_writes_host:
                        dependency = previous
                    else:
                        retained.append((previous_writes_host, previous))
                        continue
                    if id(dependency) not in dependency_ids:
                        dependency_ids.add(id(dependency))
                        dependencies.append(dependency)
                self._host_page_copies[page] = retained

            reservation = _HostPageReservation(
                selected, writes_host, dependencies, operation_id, request_label
            )
            trace_transfer(
                "reservation.created",
                operation=operation_id,
                request=request_label,
                direction="device_to_host" if writes_host else "host_to_device",
                pages=selected,
                dependencies=len(dependencies),
            )
            for page in selected:
                self._host_page_copies[page].append((writes_host, reservation))
        return reservation

    def _wait_host_pages(self, page_ids: list[int] | tuple[int, ...]) -> None:
        selected = tuple(sorted(set(page_ids)))
        if any(page < 0 or page >= self.page_num for page in selected):
            raise ValueError("cache transfer names a page outside the engine host pool")
        with ExitStack() as locks:
            for page in selected:
                locks.enter_context(self._host_page_locks[page])
            self._wait_host_pages_locked(selected)

    def _wait_host_pages_locked(self, page_ids: tuple[int, ...]) -> None:
        """Wait for copies of `page_ids`; callers hold their page locks in ascending order."""
        copies: list[engine.Copy] = []
        copy_ids: set[int] = set()
        for page in page_ids:
            for _, copy in self._host_page_copies[page]:
                copy_id = id(copy)
                if copy_id not in copy_ids:
                    copy_ids.add(copy_id)
                    copies.append(copy)
        failure = settle_copies(copies)
        self._remove_host_page_copies(page_ids, copies)
        if failure is not None:
            raise failure

    def _remove_host_page_copies(
        self, page_ids: tuple[int, ...], copies: list[engine.Copy]
    ) -> None:
        copy_ids = {id(copy) for copy in copies}
        for page in page_ids:
            self._host_page_copies[page] = [
                (writes_host, copy)
                for writes_host, copy in self._host_page_copies[page]
                if id(copy) not in copy_ids
            ]

    @override
    def get_size_per_token(self) -> int:
        return self.size_per_token

    @override
    def init_kv_buffer(self) -> list[engine.HostBufferPool]:
        self.host_cache = engine.HostBufferPool(
            self.storage_layout.buffer_bytes,
            self.page_num,
        )
        self._copy_batch = local()
        return [self.host_cache]

    @override
    def get_hybrid_pool_buffer(self) -> list[engine.HostBufferPool]:
        return [self.host_cache]

    @override
    def destroy(self) -> None:
        transfer_engine = self.transfer_engine
        failure: BaseException | None = None
        try:
            if transfer_engine is not None:
                transfer_engine.shutdown()
        except BaseException as error:
            failure = error
        copier = getattr(self, "copier", None)
        try:
            if copier is not None:
                copier.shutdown()
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure = BaseExceptionGroup("multiple cache shutdown failures", [failure, error])
        self.transfer_engine = None
        self.host_cache = None
        self.copier = None
        try:
            super().destroy()
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure = BaseExceptionGroup("multiple cache shutdown failures", [failure, error])
        if failure is not None:
            raise failure

    @override
    def backup_from_device_all_layer(
        self,
        device_pool: Cache,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        io_backend: str,
    ) -> None:
        device = pages(device_indices, self.page_size)
        host = pages(host_indices, self.page_size)
        if len(device) != len(host):
            raise ValueError("hierarchical cache backup source and destination pages differ")
        # SGLang names one block per full cache page; route it through every engine logical group.
        transfers = [
            (target, [(group, source) for group in self.engine_group_indices])
            for source, target in zip(device, host, strict=True)
        ]
        batch = getattr(self, "_copy_batch", None)
        reservation = None if batch is None else getattr(batch, "reservation", None)
        trace_transfer(
            "d2h.backup.begin",
            operation=None if reservation is None else reservation.operation_id,
            request=None if reservation is None else reservation.request_label,
            pages=host,
            transfer_count=len(transfers),
        )
        self._trace_device_page_payloads(
            transfers,
            direction="device_to_host",
            phase="source_before_copy",
            operation_id=None if reservation is None else reservation.operation_id,
            request_label=None if reservation is None else reservation.request_label,
        )
        copy = self._submit_host_page_copy(
            host,
            writes_host=True,
            submit=lambda: self.copier.copy_out(transfers, self.host_cache),
        )
        self._submit_copy(copy)
        trace_transfer(
            "d2h.backup.end",
            operation=None if reservation is None else reservation.operation_id,
            request=None if reservation is None else reservation.request_label,
            copy=id(copy),
        )

    def trace_completed_device_to_host(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        *,
        operation_id: int,
        request_label: str | None,
    ) -> None:
        """Trace host-page contents after an asynchronous D2H operation has settled."""
        if not transfer_trace_enabled():
            return
        try:
            host_pages = pages(host_indices, self.page_size)
            device_pages = pages(device_indices, self.page_size)
            if len(host_pages) != len(device_pages):
                raise ValueError("backup source and destination pages differ")
            transfers = [
                (
                    host_page,
                    [(group, device_page) for group in self.engine_group_indices],
                )
                for host_page, device_page in zip(host_pages, device_pages, strict=True)
            ]
            self._trace_page_payloads(
                transfers,
                direction="device_to_host",
                phase="destination_after_copy",
                layer_id=None,
                operation_id=operation_id,
                request_label=request_label,
            )
        except Exception as error:
            trace_transfer(
                "page.payload.trace_error",
                direction="device_to_host",
                operation=operation_id,
                request=request_label,
                error=repr(error),
            )

    def _trace_page_payloads(
        self,
        transfers: list[tuple[int, list[tuple[int, int]]]],
        *,
        direction: str,
        phase: str,
        layer_id: int | None,
        operation_id: int | None,
        request_label: str | None,
    ) -> None:
        """Hash host bytes for each routed layer while the transfer trace is enabled."""
        if not transfer_trace_enabled():
            return
        ranges_by_group = self.storage_layout.layer_ranges
        try:
            for host_page, routes in transfers:
                with self.host_cache.buffer(host_page).access() as page_bytes:
                    for group, device_page in routes:
                        layer_ranges = ranges_by_group[group]
                        for group_layer_index, routed_layer_id in enumerate(
                            self.group_layer_ids[group]
                        ):
                            if layer_id is not None and routed_layer_id != layer_id:
                                continue
                            offset, size = layer_ranges[group_layer_index]
                            end = offset + size
                            if end > len(page_bytes):
                                raise ValueError("layer byte range exceeds host page")
                            checksum = hashlib.blake2b(
                                page_bytes[offset:end], digest_size=16
                            ).hexdigest()
                            source_page, destination_page = (
                                (device_page, host_page)
                                if direction == "device_to_host"
                                else (host_page, device_page)
                            )
                            trace_transfer(
                                "page.payload",
                                direction=direction,
                                phase=phase,
                                operation=operation_id,
                                request=request_label,
                                source_page=source_page,
                                destination_page=destination_page,
                                host_page=host_page,
                                group=group,
                                layer_id=routed_layer_id,
                                group_layer_index=group_layer_index,
                                offset=offset,
                                byte_count=size,
                                checksum_algorithm="blake2b-128",
                                checksum=checksum,
                            )
        except Exception as error:
            trace_transfer(
                "page.payload.trace_error",
                direction=direction,
                operation=operation_id,
                request=request_label,
                error=repr(error),
            )

    def _trace_device_page_payloads(
        self,
        transfers: list[tuple[int, list[tuple[int, int]]]],
        *,
        direction: str,
        phase: str,
        operation_id: int | None,
        request_label: str | None,
    ) -> None:
        """Hash each routed HBM layer page around a diagnostic host transfer."""
        if not transfer_trace_enabled():
            return
        storage = self.device_pool.storage
        if storage is None:
            trace_transfer(
                "page.payload.trace_error",
                direction=direction,
                phase=phase,
                operation=operation_id,
                request=request_label,
                error="device cache storage was released",
            )
            return
        page_bytes = self.device_pool.pages.pool.bytes
        try:
            for host_page, routes in transfers:
                for group, device_page in routes:
                    for group_layer_index, layer_id in enumerate(self.group_layer_ids[group]):
                        host_bytes = self.storage_layout.layer_ranges[group][group_layer_index][1]
                        source = storage.layers[layer_id].slice(
                            device_page * page_bytes, page_bytes
                        )
                        host = engine.HostBuffer(host_bytes)
                        source.to_host(host).wait()
                        payload = torch.frombuffer(host, dtype=torch.uint8).numpy()
                        checksum = hashlib.blake2b(payload, digest_size=16).hexdigest()
                        source_page, destination_page = (
                            (device_page, host_page)
                            if direction == "device_to_host"
                            else (host_page, device_page)
                        )
                        trace_transfer(
                            "page.payload",
                            direction=direction,
                            phase=phase,
                            operation=operation_id,
                            request=request_label,
                            source_page=source_page,
                            destination_page=destination_page,
                            host_page=host_page,
                            device_page=device_page,
                            layer_id=layer_id,
                            checksum_algorithm="blake2b-128",
                            checksum=checksum,
                        )
        except Exception as error:
            trace_transfer(
                "page.payload.trace_error",
                direction=direction,
                phase=phase,
                operation=operation_id,
                request=request_label,
                error=repr(error),
            )

    def trace_completed_host_to_device(
        self,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        *,
        operation_id: int,
        request_label: str | None,
    ) -> None:
        """Hash restored HBM pages after every per-layer copy has settled."""
        if not transfer_trace_enabled():
            return
        try:
            host_pages = pages(host_indices, self.page_size)
            device_pages = pages(device_indices, self.page_size)
            if len(host_pages) != len(device_pages):
                raise ValueError("restore source and destination pages differ")
            transfers = [
                (
                    host_page,
                    [(group, device_page) for group in self.engine_group_indices],
                )
                for host_page, device_page in zip(host_pages, device_pages, strict=True)
            ]
            self._trace_device_page_payloads(
                transfers,
                direction="host_to_device",
                phase="destination_after_copy",
                operation_id=operation_id,
                request_label=request_label,
            )
        except Exception as error:
            trace_transfer(
                "page.payload.trace_error",
                direction="host_to_device",
                phase="destination_after_copy",
                operation=operation_id,
                request=request_label,
                error=repr(error),
            )

    @override
    def load_to_device_per_layer(
        self,
        device_pool: Cache,
        host_indices: torch.Tensor,
        device_indices: torch.Tensor,
        layer_id: int,
        io_backend: str,
        *,
        is_draft: bool = False,
    ) -> None:
        if not 0 <= layer_id < self.layer_num:
            raise ValueError("hierarchical cache load names an unknown layer")
        copy_batch = getattr(self, "_copy_batch", None)
        load_routes = None if copy_batch is None else getattr(copy_batch, "load_routes", None)
        # SGLang reuses each transfer's tensors across its per-layer callbacks. Keeping the refs
        # prevents id reuse while this batch memo avoids a CUDA-to-host sync for every layer.
        route_id = (id(device_indices), id(host_indices))
        route = None if load_routes is None else load_routes.get(route_id)
        if (
            route is None
            or route.device_indices is not device_indices
            or route.host_indices is not host_indices
        ):
            device = tuple(pages(device_indices, self.page_size))
            host = tuple(pages(host_indices, self.page_size))
            if len(device) != len(host):
                raise ValueError("hierarchical cache load source and destination pages differ")
            transfers = [
                (target, [(group, source) for group in self.engine_group_indices])
                for source, target in zip(device, host, strict=True)
            ]
            route = _LoadRoute(device_indices, host_indices, _PageKey(device, host), transfers)
            if load_routes is not None:
                load_routes[route_id] = route
        if not route.page_key.device:
            return

        if copy_batch is not None and layer_id in route.submitted_layers:
            return

        reservation = None if copy_batch is None else getattr(copy_batch, "reservation", None)
        trace_transfers: list[tuple[int, list[tuple[int, int]]]] = []
        if transfer_trace_enabled():
            routes_by_host_page: dict[int, list[tuple[int, int]]] = {}
            for device_page, host_routes in route.transfers:
                for group, host_page in host_routes:
                    routes_by_host_page.setdefault(host_page, []).append((group, device_page))
            trace_transfers = list(routes_by_host_page.items())

        def trace_host_source() -> None:
            self._trace_page_payloads(
                trace_transfers,
                direction="host_to_device",
                phase="source_before_copy",
                layer_id=layer_id,
                operation_id=None if reservation is None else reservation.operation_id,
                request_label=None if reservation is None else reservation.request_label,
            )

        copy = self._submit_host_page_copy(
            route.page_key.host,
            writes_host=False,
            before_submit=trace_host_source if transfer_trace_enabled() else None,
            submit=lambda: self.copier.copy_in(
                route.transfers,
                self.host_cache,
                coalesce=self.coalescing,
                layer_id=layer_id,
            ),
        )
        if copy_batch is not None:
            route.submitted_layers.add(layer_id)
            copy_batch.layer_copies.setdefault(layer_id, []).append(copy)
        else:
            copy.wait()

    def begin_async_copy_batch(self, reservation: _HostPageReservation | None = None) -> None:
        if hasattr(self._copy_batch, "copies"):
            raise RuntimeError("nested SGLang cache copy batch")
        self._copy_batch.copies = []
        self._copy_batch.layer_copies = {}
        self._copy_batch.load_routes = {}
        self._copy_batch.reservation = reservation

    def finish_async_copy_batch(self) -> list[engine.Copy]:
        batch = getattr(self, "_copy_batch", None)
        copies = None if batch is None else getattr(batch, "copies", None)
        if copies is None:
            return []
        copies.extend(copy for batch in batch.layer_copies.values() for copy in batch)
        reservation = getattr(batch, "reservation", None)
        trace_transfer(
            "copy_batch.finish",
            operation=None if reservation is None else reservation.operation_id,
            request=None if reservation is None else reservation.request_label,
            copies=len(copies),
        )
        del batch.copies
        del batch.layer_copies
        del batch.load_routes
        del batch.reservation
        return copies

    def finish_layer_copy_batch(self, layer_id: int) -> list[engine.Copy]:
        batch = getattr(self._copy_batch, "layer_copies", None)
        if batch is None:
            return []
        return batch.pop(layer_id, [])

    def _submit_copy(self, copy: engine.Copy) -> None:
        batch = getattr(self, "_copy_batch", None)
        copies = None if batch is None else getattr(batch, "copies", None)
        if copies is not None:
            copies.append(copy)
            reservation = getattr(batch, "reservation", None)
            trace_transfer(
                "copier.queued",
                operation=None if reservation is None else reservation.operation_id,
                request=None if reservation is None else reservation.request_label,
                copy=id(copy),
                queued=len(copies),
            )
            return
        copy.wait()

    @override
    def get_data_page(self, index: int, flat: bool = True) -> torch.Tensor:
        if not flat:
            raise ValueError("the engine cache exposes opaque flat pages to storage")
        page = self._page_index(index)
        page_bytes = self.host_cache.buffer(page).access()
        return torch.frombuffer(page_bytes, dtype=torch.uint8).view(self.dtype)

    def get_page_buffer_meta(self, indices: torch.Tensor) -> tuple[list[int], list[int]]:
        """Return one address and byte extent for each opaque engine cache page."""
        page_indices = pages(indices, self.page_size)
        regions = self.host_cache.regions()
        if len(regions) != self.page_num:
            raise RuntimeError(
                "engine host pool region count differs from its configured page count"
            )
        return (
            [regions[page][0] for page in page_indices],
            [regions[page][1] for page in page_indices],
        )

    @override
    def is_stride_page_aligned(self, page_size_bytes: int = 4096) -> bool:
        if page_size_bytes <= 0:
            return False
        regions = self.host_cache.regions()
        return len(regions) == self.page_num and all(
            address % page_size_bytes == 0 and size % page_size_bytes == 0
            for address, size in regions
        )

    @override
    def get_dummy_flat_data_page(self) -> torch.Tensor:
        item_bytes = self.dtype.itemsize
        return torch.empty(self._page_bytes // item_bytes, dtype=self.dtype, device="cpu")

    @override
    def set_from_flat_data_page(self, index: int, data_page: torch.Tensor) -> None:
        if data_page.device.type != "cpu":
            raise ValueError("the file storage backend returns host pages on CPU")
        page = self._page_index(index)
        source = memoryview(data_page.contiguous().view(torch.uint8).reshape(-1).numpy()).cast("B")
        if len(source) != self._page_bytes:
            raise ValueError("stored page size differs from the engine cache page")
        with self.host_cache.buffer(page).access() as destination:
            destination[:] = source

    @property
    def _page_bytes(self) -> int:
        return self.host_cache.buffer_bytes

    def _page_index(self, index: int) -> int:
        if index < 0 or index % self.page_size:
            raise ValueError("storage pages must start at an aligned token slot")
        page = index // self.page_size
        if page >= self.page_num:
            raise ValueError("storage page is outside the engine host pool")
        return page


# The dtypes in which SGLang's pools name token slots.
SLOTS: Final = frozenset({torch.int32, torch.int64})


def pages(indices: torch.Tensor, size: int) -> list[int]:
    """The pages of `size` token slots whose slots `indices` lists, each page whole and in order."""
    if size <= 0:
        raise ValueError("hierarchical cache page size must be positive")
    if indices.dim() != 1 or indices.dtype not in SLOTS:
        raise ValueError("hierarchical cache transfers name token slots by a 1-D integer tensor")
    if len(indices) % size:
        raise ValueError("hierarchical cache transfers move whole pages")
    rows = indices.reshape(-1, size)
    first = rows[:, :1]
    offsets = torch.arange(size, dtype=rows.dtype, device=rows.device).expand_as(rows)
    valid = (first >= 0) & (first % size == 0) & (rows - first == offsets)
    # Convert the validity flag with the page IDs to pay for one device-to-host sync.
    result = torch.cat(
        ((valid.all().reshape(1).to(indices.dtype)), first.flatten() // size)
    ).tolist()
    if not result[0]:
        raise ValueError("a hierarchical cache page is a page's consecutive token slots")
    return result[1:]
