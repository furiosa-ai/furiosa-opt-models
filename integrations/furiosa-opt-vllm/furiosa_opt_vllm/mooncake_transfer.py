"""Adapt vLLM's Mooncake connector to the engine's unmapped cache memory.

Mooncake keeps its native prefill/decode control plane and registers a bounded pinned host pool.
The adapter stages only the request's pages through the engine's page-copy API.
"""

from __future__ import annotations

import asyncio
import copy
import ctypes
import logging
import threading
from collections.abc import Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
from vllm import envs
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake import mooncake_connector as mooncake
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnector as _MooncakeConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
    MooncakeConnectorMetadata,
    MooncakeXferMetadata,
    MooncakeXferResponse,
    MooncakeXferResponseStatus,
    SendBlockMeta,
)

from furiosa_opt_engine.cache_transfer import (
    HostStaging,
    HostStagingCopy,
    HostStagingPages,
    LayerPageRoutes,
    StagingPageAllocator,
    bounded_staging_capacity,
    cache_staging_capacity,
)
from furiosa_opt_engine.host_region import retain_until_exit
from furiosa_opt_vllm._staging import (
    DEFAULT_STAGING_BUFFER_SIZE_MB,
    STAGING_BUFFER_SIZE_MB,
    staging_budget_bytes,
)
from furiosa_opt_vllm.cache import assigned, transfer_layer_specs
from furiosa_opt_vllm.decoder import Decoder

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorOutput,
        KVConnectorRole,
        KVConnectorTransferResults,
    )
    from vllm.forward_context import ForwardContext
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.runner import Runner


@dataclass(frozen=True, slots=True)
class _Layer:
    """One bounded staging layer and its vLLM cache group."""

    index: int
    group: int
    segments: tuple[torch.Tensor, ...]

    @property
    def view(self) -> torch.Tensor:
        return self.segments[0]


@dataclass(frozen=True, slots=True)
class _PoolRegion:
    """One HostBufferPool allocation and the staging pages it contains."""

    address: int
    size: int
    first_page: int
    page_count: int


@dataclass(frozen=True, slots=True)
class _SegmentRegion:
    """One layer's view into a registered HostBufferPool allocation."""

    allocation: _PoolRegion
    base_addr: int
    block_len: int
    kv_block_len: int

    @property
    def first_page(self) -> int:
        return self.allocation.first_page

    @property
    def page_count(self) -> int:
        return self.allocation.page_count


@dataclass(frozen=True, slots=True)
class _LayerRegions:
    """A layer registered over one or more HostBufferPool allocations."""

    layer_name: str
    layer_index: int
    group_index: int
    segments: tuple[_SegmentRegion, ...]

    @property
    def base_addr(self) -> int:
        return self.segments[0].base_addr

    @property
    def block_len(self) -> int:
        return self.segments[0].block_len

    @property
    def kv_block_len(self) -> int:
        return self.segments[0].kv_block_len


_SEGMENTED_LAYER_MARKER = "::furiosa_host_segment_v1::"


def _encode_segment_layer_name(layer_name: str, region: _PoolRegion) -> str:
    return (
        f"{layer_name}{_SEGMENTED_LAYER_MARKER}"
        f"{region.first_page}:{region.page_count}:{region.address}:{region.size}"
    )


def _decode_segment_layer_name(layer_name: str) -> tuple[str, int, int, int, int]:
    logical_name, marker, encoded = layer_name.partition(_SEGMENTED_LAYER_MARKER)
    if not marker or not logical_name:
        raise ValueError(f"Mooncake layer registration is missing segment metadata: {layer_name}")
    values = encoded.split(":")
    if len(values) != 4:
        raise ValueError(
            f"Mooncake layer registration has malformed segment metadata: {layer_name}"
        )
    try:
        first_page, page_count, address, size = (int(value) for value in values)
    except ValueError:
        raise ValueError(
            f"Mooncake layer registration has malformed segment metadata: {layer_name}"
        ) from None
    if first_page < 0 or page_count <= 0 or address <= 0 or size <= 0:
        raise ValueError(f"Mooncake layer registration has invalid segment bounds: {layer_name}")
    return logical_name, first_page, page_count, address, size


def _parse_segment_regions(
    base_addrs: Sequence[int],
    block_lens: Sequence[int],
    kv_block_lens: Sequence[int],
    layer_names: Sequence[str],
    layer_indices: Sequence[int],
    group_indices: Sequence[int],
) -> tuple[_LayerRegions, ...]:
    """Validate and group per-layer metadata for page-aligned pool segments."""
    lengths = {
        len(base_addrs),
        len(block_lens),
        len(kv_block_lens),
        len(layer_names),
        len(layer_indices),
        len(group_indices),
    }
    if len(lengths) != 1:
        raise ValueError("Mooncake segmented registration arrays have inconsistent lengths")
    if not layer_names:
        return ()

    grouped: dict[tuple[str, int, int], list[_SegmentRegion]] = {}
    for base, block_len, kv_block_len, encoded_name, index, group in zip(
        base_addrs,
        block_lens,
        kv_block_lens,
        layer_names,
        layer_indices,
        group_indices,
        strict=True,
    ):
        name, first_page, page_count, allocation_address, allocation_size = (
            _decode_segment_layer_name(encoded_name)
        )
        allocation = _PoolRegion(allocation_address, allocation_size, first_page, page_count)
        allocation_end = allocation_address + allocation_size
        if (
            block_len <= 0
            or kv_block_len <= 0
            or kv_block_len > block_len
            or allocation_size != page_count * block_len
            or base < allocation_address
            or base >= allocation_end
            or base + (page_count - 1) * block_len + kv_block_len > allocation_end
        ):
            raise ValueError(f"Mooncake layer {name} points outside its registered allocation")
        segment = _SegmentRegion(
            allocation,
            base,
            block_len,
            kv_block_len,
        )
        grouped.setdefault((name, index, group), []).append(segment)

    result = []
    expected_intervals: tuple[tuple[int, int], ...] | None = None
    for (name, index, group), segments in grouped.items():
        segments.sort(key=lambda segment: segment.first_page)
        intervals = tuple(
            (segment.first_page, segment.first_page + segment.page_count) for segment in segments
        )
        if not intervals or intervals[0][0] != 0:
            raise ValueError(f"Mooncake layer {name} does not start at staging page zero")
        if any(left[1] != right[0] for left, right in zip(intervals, intervals[1:], strict=False)):
            raise ValueError(f"Mooncake layer {name} has a gap or overlap between segments")
        if expected_intervals is None:
            expected_intervals = intervals
        elif expected_intervals != intervals:
            raise ValueError("Mooncake layers use different staging segment page ranges")
        first = segments[0]
        if any(
            segment.block_len != first.block_len
            or segment.kv_block_len != first.kv_block_len
            or segment.base_addr - segment.allocation.address
            != first.base_addr - first.allocation.address
            for segment in segments[1:]
        ):
            raise ValueError(f"Mooncake layer {name} has inconsistent segment geometry")
        result.append(_LayerRegions(name, index, group, tuple(segments)))
    result.sort(key=lambda regions: regions.layer_index)
    return tuple(result)


class _SegmentRegistrationEngine:
    """Add every HostBufferPool allocation to vLLM's single registration call."""

    def __init__(self, engine: Any, staging: _CacheStaging, worker: Any) -> None:
        self._engine = engine
        self._staging = staging
        self._worker = worker

    def __getattr__(self, name: str) -> Any:
        return getattr(self._engine, name)

    def batch_register_memory(self, _addresses: Sequence[int], _sizes: Sequence[int]) -> int:
        regions = self._staging.regions
        result = self._engine.batch_register_memory(
            [region.address for region in regions], [region.size for region in regions]
        )
        if result == 0:
            self._staging.register_worker_segments(self._worker)
        return result


@dataclass(frozen=True, slots=True)
class _StagedPages:
    reservation: HostStagingPages
    device_pages_by_layer: dict[int, LayerPageRoutes]
    staging_pages_by_group: list[list[int]]
    device_pages_by_group: list[list[int]]


@dataclass(slots=True)
class _PreparedChunk:
    """One chunk whose DMA copy and transfer parameters are being prepared."""

    staged: _StagedPages
    copy: HostStagingCopy
    source_ptrs: list[int]
    destination_ptrs: list[int]
    lengths: list[int]
    copy_done: bool = False


class _ResponseCapture:
    """Capture the native sender's replies while composing one transfer request."""

    def __init__(self) -> None:
        self.messages: list[bytes] = []

    async def send_multipart(self, parts: Sequence[bytes]) -> None:
        self.messages.append(parts[-1])


def _configured_staging_budget_bytes(config: VllmConfig) -> int:
    transfer_config = config.kv_transfer_config
    extra_config = transfer_config.kv_connector_extra_config if transfer_config else {}
    return staging_budget_bytes(
        extra_config.get(STAGING_BUFFER_SIZE_MB, DEFAULT_STAGING_BUFFER_SIZE_MB)
    )


def _page_bytes_by_layer(config: KVCacheConfig, chips: int) -> dict[str, int]:
    if chips <= 0:
        raise ValueError("Mooncake staging requires at least one chip")
    return {
        name: spec.page_size_bytes * chips
        for name, _group_index, spec in transfer_layer_specs(config)
    }


def _staging_capacity_pages(config: KVCacheConfig, chips: int, budget_bytes: int) -> int:
    page_bytes = sum(_page_bytes_by_layer(config, chips).values())
    return bounded_staging_capacity(page_bytes, budget_bytes, max_pages=config.num_blocks)


class _CacheStaging:
    """A fixed-size pinned staging pool registered with Mooncake."""

    def __init__(self, runner: Runner, config: KVCacheConfig, budget_bytes: int) -> None:
        cache = runner.cache
        model = runner.model
        if cache is None or not isinstance(model, Decoder) or model.model is None:
            raise RuntimeError("Mooncake cache registration requires a loaded engine cache")
        self.runner = runner
        self.chips = model.model.parallel

        group_by_layer = config.transfer_group_index_by_layer
        groups_by_layer: dict[int, int] = {}
        for group in cache.spec.groups:
            for index in group.layers:
                if index in groups_by_layer:
                    raise ValueError(f"engine cache layer {index} appears in multiple groups")
                name = f"layers.{index}"
                try:
                    group_index = group_by_layer[name]
                except KeyError:
                    raise ValueError(f"vLLM has no transfer group for {name}") from None
                groups_by_layer[index] = group_index
        if set(groups_by_layer) != set(range(len(cache.layers))):
            raise ValueError("engine cache groups do not cover every layer exactly once")

        self.group_count = len(config.kv_cache_groups)
        if self.group_count <= 0:
            raise ValueError("Mooncake requires a decoder KV cache")
        page_bytes_by_layer = tuple(pool.bytes * self.chips for pool in cache.spec.pools)
        layer_page_bytes = []
        for group in cache.spec.groups:
            page_bytes = page_bytes_by_layer[group.pool]
            for index in group.layers:
                layer_page_bytes.append((index, page_bytes))
        layer_page_bytes.sort()
        if [index for index, _ in layer_page_bytes] != list(range(len(cache.layers))):
            raise ValueError("engine cache geometry does not cover every Mooncake layer")
        configured_page_bytes = _page_bytes_by_layer(config, self.chips)
        engine_page_bytes = {
            f"layers.{index}": page_bytes for index, page_bytes in layer_page_bytes
        }
        if configured_page_bytes != engine_page_bytes:
            raise ValueError("vLLM and engine cache geometries differ for Mooncake staging")
        if cache.blocks != config.num_blocks:
            raise ValueError("vLLM and engine cache block counts differ for Mooncake staging")
        capacity_pages = cache_staging_capacity(cache, self.chips, budget_bytes)
        # HostPool owns the pinned bytes. Torch views alias each allocation directly and never
        # acquire the per-page access guards used by engine copies or Mooncake transports.
        self.pool = HostStaging(cache, self.chips, capacity_pages)
        layout = self.pool.layout
        pool_regions: list[_PoolRegion] = []
        first_page = 0
        for address, size in self.pool.regions():
            if address <= 0 or size <= 0 or size % layout.page_bytes:
                raise ValueError("HostStaging returned a non-page-aligned allocation")
            page_count = size // layout.page_bytes
            pool_regions.append(_PoolRegion(address, size, first_page, page_count))
            first_page += page_count
        if first_page != layout.capacity_pages:
            raise ValueError("HostStaging allocations do not cover its configured page capacity")

        self.regions = tuple(pool_regions)
        self._region_owners: list[Any] = []
        self._region_views: list[torch.Tensor] = []
        for region in self.regions:
            owner = (ctypes.c_ubyte * region.size).from_address(region.address)
            self._region_owners.append(owner)
            self._region_views.append(torch.frombuffer(owner, dtype=torch.uint8))

        self.layers: dict[str, _Layer] = {}
        for index, page_bytes in layer_page_bytes:
            group = groups_by_layer[index]
            if not 0 <= group < self.group_count:
                raise ValueError(f"vLLM assigned layer {index} to unknown group {group}")
            layer_layout = layout.layers[index]
            views = tuple(
                page_major.as_strided(
                    (region.page_count, page_bytes),
                    (layout.page_bytes, 1),
                    storage_offset=layer_layout.byte_offset,
                )
                for region, page_major in zip(self.regions, self._region_views, strict=True)
            )
            self.layers[f"layers.{index}"] = _Layer(index, group, views)

    @property
    def views(self) -> dict[str, torch.Tensor]:
        """First-segment views used to enter vLLM's native cache registration path."""
        return {name: layer.view for name, layer in self.layers.items()}

    def register_worker_segments(self, worker: Any) -> None:
        """Register every allocation and publish its layer/page interval to Mooncake."""
        worker.kv_caches_base_addr = []
        worker.block_len_per_layer = []
        worker.kv_block_len_per_layer = []
        worker.registered_layer_names = []
        worker.registered_layer_indices = []
        worker.registered_group_indices = []
        for name, layer in self.layers.items():
            layer_offset = self.pool.layout.layers[layer.index].byte_offset
            for region in self.regions:
                worker.kv_caches_base_addr.append(region.address + layer_offset)
                worker.block_len_per_layer.append(self.pool.layout.page_bytes)
                worker.kv_block_len_per_layer.append(layer.view.shape[1])
                worker.registered_layer_names.append(_encode_segment_layer_name(name, region))
                worker.registered_layer_indices.append(layer.index)
                worker.registered_group_indices.append(layer.group)
        worker.seen_base_addresses = [region.address for region in self.regions]

    def try_stage(self, pages_by_group: Sequence[Sequence[int]]) -> _StagedPages | None:
        """Gather pages when a bounded host reservation is available."""
        prepared = self.try_stage_copy(pages_by_group)
        if prepared is None:
            return None
        staged, transfer = prepared
        try:
            transfer.wait()
        except BaseException:
            self.pool.release(staged.reservation)
            raise
        return staged

    def try_stage_copy(
        self, pages_by_group: Sequence[Sequence[int]]
    ) -> tuple[_StagedPages, HostStagingCopy] | None:
        """Submit a page gather without waiting, for bounded send pipelining."""
        cache = self.runner.cache
        if cache is None:
            raise RuntimeError("Mooncake cannot copy while the engine cache is released")

        staged = self._try_reserve(pages_by_group)
        if staged is None:
            return None
        try:
            transfer = self.pool.copy_pages(
                cache, staged.device_pages_by_layer, staged.reservation, to_host=True
            )
        except BaseException:
            self.pool.release(staged.reservation)
            raise
        return staged, transfer

    def try_receive(self, pages_by_group: Sequence[Sequence[int]]) -> _StagedPages | None:
        """Reserve pages for incoming pages, or return `None` when pool is full."""
        staged = self._try_reserve(pages_by_group)
        if staged is None:
            return None
        try:
            self.pool.begin_transport(staged.reservation)
        except BaseException:
            self.pool.release(staged.reservation)
            raise
        return staged

    def _try_reserve(self, pages_by_group: Sequence[Sequence[int]]) -> _StagedPages | None:
        if len(pages_by_group) != self.group_count:
            raise ValueError(
                f"Mooncake supplied {len(pages_by_group)} block groups; expected {self.group_count}"
            )
        page_count = max(map(len, pages_by_group), default=0)
        if page_count == 0:
            raise ValueError("Mooncake cannot reserve staging for an empty request")
        reservation = self.pool.try_acquire(page_count)
        if reservation is None:
            return None
        try:
            normalized = [list(pages) for pages in pages_by_group]
            device_pages_by_layer = {
                layer.index: LayerPageRoutes(
                    normalized[layer.group],
                    list(reservation.indices[: len(normalized[layer.group])]),
                )
                for layer in self.layers.values()
                if normalized[layer.group]
            }
            return _StagedPages(
                reservation,
                device_pages_by_layer,
                [list(reservation.indices[: len(pages)]) for pages in normalized],
                normalized,
            )
        except BaseException:
            self.pool.release(reservation)
            raise

    def begin_send(self, staged: _StagedPages) -> None:
        self.pool.begin_transport(staged.reservation)

    def finish_send(self, staged: _StagedPages) -> None:
        """Release a send reservation after Mooncake reports transfer completion."""
        self.pool.complete_transport(staged.reservation)
        self.pool.release(staged.reservation)

    def finish_receive(self, staged: _StagedPages, *, success: bool) -> BaseException | None:
        """Scatter a successful receive and release its reservation after transfer completion.

        Return a copy error only after release succeeds, so callers can forget the reservation.
        A completion or release error escapes with the reservation still available for cleanup.
        """
        self.pool.complete_transport(staged.reservation)
        copy_error: BaseException | None = None
        try:
            cache = self.runner.cache
            if success and staged.device_pages_by_layer:
                if cache is None:
                    raise RuntimeError("Mooncake cannot copy while the engine cache is released")
                self.pool.copy_pages(
                    cache, staged.device_pages_by_layer, staged.reservation, to_host=False
                ).wait()
        except BaseException as error:
            copy_error = error
        finally:
            try:
                self.pool.release(staged.reservation)
            except BaseException as release_error:
                if copy_error is None:
                    raise
                raise BaseExceptionGroup(
                    "Mooncake receive copy and reservation release failed",
                    [copy_error, release_error],
                ) from None
        return copy_error


class FuriosaMooncakeConnector(_MooncakeConnector):
    """vLLM Mooncake connector whose registered regions are bounded engine-pinned staging."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        self._staging: _CacheStaging | None = None
        self._send_staging: dict[str, _StagedPages] = {}
        self._active_chunk_sends: dict[int, _StagedPages] = {}
        self._staging_lifecycle_lock = threading.Lock()
        self._pending_sends: dict[str, tuple[str, list[list[int]]]] = {}
        self._chunked_transfers: set[str] = set()
        self._chunked_requests: dict[str, str] = {}
        self._receive_staging: dict[str, _StagedPages] = {}
        self._staging_failed_receives: set[str] = set()
        self._uncertain_receives: set[str] = set()
        self._uncertain_receives_lock = threading.Lock()
        self._empty_receives: set[str] = set()
        self._receive_pages: StagingPageAllocator | None = None
        self._receive_reservations: dict[str, HostStagingPages] = {}
        self._active_receives: set[str] = set()
        self._shutdown_started = False
        super().__init__(vllm_config, role, kv_cache_config)
        worker = self.connector_worker
        if worker is not None:
            native_handle_failed_recv = worker._handle_failed_recv
            native_start_load = worker._start_load_kv

            def handle_failed_recv(pull_metas: Any, request_ids: Any, reason: str) -> None:
                # A failed ZMQ receive does not establish whether the producer's synchronous
                # transfer stopped writing to these destination pages. Keep those pages reserved
                # until process exit; explicit FINISH/ERROR responses remain safely releasable.
                if reason.startswith("transfer failed:"):
                    with self._uncertain_receives_lock:
                        self._uncertain_receives.update(request_ids)
                native_handle_failed_recv(pull_metas, request_ids, reason)

            worker._handle_failed_recv = handle_failed_recv
            worker._start_load_kv = partial(self._start_load_kv, worker, native_start_load)
        if worker is not None and not worker.is_kv_consumer:
            # vLLM 0.31 resolves this method dynamically in its sender loop. The wrapper keeps the
            # native path for requests that fit and stages only oversized requests chunk by chunk.
            native_send = worker.send_kv_to_decode
            worker.send_kv_to_decode = partial(self._send_kv_to_decode, worker, native_send)
        if self.connector_scheduler is not None:
            if kv_cache_config is None:
                raise ValueError("Mooncake scheduler requires a KV cache config")
            budget_bytes = _configured_staging_budget_bytes(vllm_config)
            capacity_pages = _staging_capacity_pages(
                kv_cache_config,
                vllm_config.parallel_config.tensor_parallel_size,
                budget_bytes,
            )
            self._receive_pages = StagingPageAllocator(capacity_pages)

    def register_engine_cache(self, runner: Runner, config: KVCacheConfig) -> None:
        """Register a fixed-size staging pool, never a cache-sized host image."""
        if self.connector_worker is None:
            raise RuntimeError("Mooncake cache registration requires a worker connector")
        if self._staging is not None:
            raise RuntimeError("Mooncake staging pool was already registered")
        staging = _CacheStaging(runner, config, _configured_staging_budget_bytes(self.vllm_config))
        self._staging = staging
        worker = self.connector_worker
        self._install_segmented_worker_adapter(worker)
        native_engine = worker.engine
        worker.engine = _SegmentRegistrationEngine(native_engine, staging, worker)
        try:
            super().register_kv_caches(staging.views)
        finally:
            worker.engine = native_engine

    def _install_segmented_worker_adapter(self, worker: Any) -> None:
        native_get_regions = worker._get_transfer_regions

        def get_transfer_regions(
            base_addrs: list[int],
            block_lens: list[int],
            kv_block_lens: list[int],
            layer_names: list[str],
            layer_indices: list[int],
            group_indices: list[int] | None = None,
        ) -> Any:
            if not layer_names or not any(_SEGMENTED_LAYER_MARKER in name for name in layer_names):
                return native_get_regions(
                    base_addrs,
                    block_lens,
                    kv_block_lens,
                    layer_names,
                    layer_indices,
                    group_indices,
                )
            if group_indices is None or len(group_indices) == 0:
                group_indices = [
                    worker.kv_cache_config.transfer_group_index_by_layer.get(
                        _decode_segment_layer_name(name)[0], 0
                    )
                    for name in layer_names
                ]
            layers = _parse_segment_regions(
                base_addrs,
                block_lens,
                kv_block_lens,
                layer_names,
                layer_indices,
                group_indices,
            )
            return native_get_regions(
                [layer.segments[0].base_addr for layer in layers],
                [layer.block_len for layer in layers],
                [layer.kv_block_len for layer in layers],
                [layer.layer_name for layer in layers],
                [layer.layer_index for layer in layers],
                [layer.group_index for layer in layers],
            )

        worker._get_transfer_regions = get_transfer_regions

        async def build_transfer_params(
            ready_reqs: list[tuple[str, Any]],
            metadata: MooncakeXferMetadata,
            local_regions: Any,
            remote_regions: Any,
        ) -> tuple[list[int], list[int], list[int], list[str], str | None]:
            return await self._build_segmented_transfer_params(
                worker, ready_reqs, metadata, local_regions, remote_regions
            )

        worker._build_transfer_params = build_transfer_params

    async def _build_segmented_transfer_params(
        self,
        worker: Any,
        ready_reqs: list[tuple[str, Any]],
        metadata: MooncakeXferMetadata,
        local_regions: Sequence[Any],
        remote_regions: Sequence[Any],
    ) -> tuple[list[int], list[int], list[int], list[str], str | None]:
        """Build native Mooncake descriptors split at source and destination segments."""
        local_layers = _parse_segment_regions(
            worker.kv_caches_base_addr,
            worker.block_len_per_layer,
            worker.kv_block_len_per_layer,
            worker.registered_layer_names,
            worker.registered_layer_indices,
            worker.registered_group_indices,
        )
        remote_layers = _parse_segment_regions(
            metadata.kv_caches_base_addr,
            metadata.block_lens,
            metadata.kv_block_lens,
            metadata.registered_layer_names,
            metadata.registered_layer_indices,
            metadata.registered_group_indices,
        )
        if not local_layers or not remote_layers:
            return [], [], [], [], None
        local_by_key = {
            (layer.layer_name, layer.layer_index, layer.group_index): layer
            for layer in local_layers
        }
        remote_by_key = {
            (layer.layer_name, layer.layer_index, layer.group_index): layer
            for layer in remote_layers
        }
        if len(local_regions) != len(remote_regions):
            raise ValueError("Mooncake segmented transfer regions were not aligned")
        for local, _remote in zip(local_regions, remote_regions, strict=True):
            key = (local.layer_name, local.layer_index, local.group_index)
            if key not in local_by_key or key not in remote_by_key:
                raise ValueError(f"Mooncake has no segment metadata for layer {local.layer_name}")

        source_template = local_layers[0].segments
        destination_template = remote_layers[0].segments
        group_specs = worker.kv_cache_config.transfer_groups
        source_ptrs: list[int] = []
        destination_ptrs: list[int] = []
        lengths: list[int] = []
        errors: list[str] = []
        error_message: str | None = None

        def segment_index(segments: Sequence[_SegmentRegion], block_id: int) -> int:
            if block_id < 0:
                raise ValueError("Mooncake supplied a negative non-null block ID")
            for index, segment in enumerate(segments):
                if segment.first_page <= block_id < segment.first_page + segment.page_count:
                    return index
            raise ValueError("Mooncake block ID is outside registered HostBufferPool regions")

        def checked_address(
            segment: _SegmentRegion,
            block_id: int,
            offset: int,
            length: int,
            block_count: int = 1,
        ) -> int:
            relative_page = block_id - segment.first_page
            if (
                not 0 <= relative_page < segment.page_count
                or block_count <= 0
                or relative_page + block_count > segment.page_count
            ):
                raise ValueError("Mooncake transfer block is outside its HostBufferPool region")
            if offset < 0 or length <= 0 or offset + length > segment.kv_block_len:
                raise ValueError("Mooncake transfer bytes exceed the registered layer page")
            address = segment.base_addr + relative_page * segment.block_len + offset
            end = address + length * block_count
            allocation_end = segment.allocation.address + segment.allocation.size
            if address < segment.allocation.address or end > allocation_end:
                raise ValueError("Mooncake transfer address escapes its HostBufferPool allocation")
            return address

        for request_id, send_meta in ready_reqs:
            output_start = len(source_ptrs)
            try:
                remote_groups = metadata.req_blocks[request_id][1]
                local_groups = [list(group) for group in send_meta.local_block_ids]
                remote_groups = [list(group) for group in remote_groups]
                if len(local_groups) != len(remote_groups):
                    raise ValueError("KV group count mismatch")
                if len(local_groups) != len(group_specs):
                    raise ValueError("KV group count differs from the registered cache")

                for group_index, (local, remote) in enumerate(
                    zip(local_groups, remote_groups, strict=True)
                ):
                    if isinstance(group_specs[group_index].kv_cache_spec, mooncake.MambaSpec):
                        local_groups[group_index] = [
                            block for block in local if block != mooncake.NULL_BLOCK_ID
                        ]
                        remote_groups[group_index] = [
                            block for block in remote if block != mooncake.NULL_BLOCK_ID
                        ]
                    local = local_groups[group_index]
                    remote = remote_groups[group_index]
                    if len(local) < len(remote):
                        raise ValueError("P num blocks less than D")
                    if len(local) > len(remote):
                        local_groups[group_index] = local[-len(remote) :] if remote else []

                if not any(local_groups):
                    continue
                source_blocks = worker._logical_to_kernel_block_ids(local_groups)
                destination_blocks = worker._logical_to_kernel_block_ids(remote_groups)
                if any(
                    len(source) != len(destination)
                    for source, destination in zip(source_blocks, destination_blocks, strict=True)
                ):
                    raise ValueError("logical-to-kernel block mapping changed paired lengths")

                pairs: dict[tuple[int, int], dict[int, tuple[list[int], list[int]]]] = {}
                for group_index, (source, destination) in enumerate(
                    zip(source_blocks, destination_blocks, strict=True)
                ):
                    for source_block, destination_block in zip(source, destination, strict=True):
                        pair = (
                            segment_index(source_template, source_block),
                            segment_index(destination_template, destination_block),
                        )
                        group_pair = pairs.setdefault(pair, {}).get(group_index)
                        if group_pair is None:
                            group_pair = ([], [])
                            pairs[pair][group_index] = group_pair
                        group_pair[0].append(source_block)
                        group_pair[1].append(destination_block)

                for (
                    source_segment_index,
                    destination_segment_index,
                ), blocks_by_group in pairs.items():
                    for local_region, remote_region in zip(
                        local_regions, remote_regions, strict=True
                    ):
                        group_index = local_region.group_index
                        group_blocks = blocks_by_group.get(group_index)
                        if not group_blocks:
                            continue
                        local_layer = local_by_key[
                            (local_region.layer_name, local_region.layer_index, group_index)
                        ]
                        remote_layer = remote_by_key[
                            (remote_region.layer_name, remote_region.layer_index, group_index)
                        ]
                        source_segment = local_layer.segments[source_segment_index]
                        destination_segment = remote_layer.segments[destination_segment_index]
                        local_segment_region = replace(
                            local_region,
                            base_addr=source_segment.base_addr,
                            block_len=source_segment.block_len,
                            kv_block_len=source_segment.kv_block_len,
                        )
                        remote_segment_region = replace(
                            remote_region,
                            base_addr=destination_segment.base_addr,
                            block_len=destination_segment.block_len,
                            kv_block_len=destination_segment.kv_block_len,
                        )
                        should_transfer, source_offset, destination_offset, transfer_len = (
                            worker._get_sender_transfer_plan(
                                local_kv_block_len=source_segment.kv_block_len,
                                remote_kv_block_len=destination_segment.kv_block_len,
                                remote_tp_rank=metadata.remote_tp_rank,
                                remote_tp_size=metadata.remote_tp_size,
                            )
                        )
                        if not should_transfer:
                            continue
                        if (
                            source_offset + transfer_len > source_segment.kv_block_len
                            or destination_offset + transfer_len > destination_segment.kv_block_len
                        ):
                            raise ValueError("Mooncake transfer plan exceeds a layer page")
                        local_blocks, remote_blocks = group_blocks
                        contiguous_sources, contiguous_destinations = (
                            mooncake.group_concurrent_contiguous(local_blocks, remote_blocks)
                        )
                        can_coalesce = mooncake._can_coalesce_block_transfers(
                            local_region_block_len=local_segment_region.block_len,
                            remote_region_block_len=remote_segment_region.block_len,
                            src_region_offset=source_offset,
                            dst_region_offset=destination_offset,
                            transfer_len=transfer_len,
                        )
                        for source_run, destination_run in zip(
                            contiguous_sources, contiguous_destinations, strict=True
                        ):
                            if can_coalesce:
                                source_ptrs.append(
                                    checked_address(
                                        source_segment,
                                        source_run[0],
                                        source_offset,
                                        transfer_len,
                                        len(source_run),
                                    )
                                )
                                destination_ptrs.append(
                                    checked_address(
                                        destination_segment,
                                        destination_run[0],
                                        destination_offset,
                                        transfer_len,
                                        len(destination_run),
                                    )
                                )
                                lengths.append(transfer_len * len(source_run))
                            else:
                                for source_block, destination_block in zip(
                                    source_run, destination_run, strict=True
                                ):
                                    source_ptrs.append(
                                        checked_address(
                                            source_segment,
                                            source_block,
                                            source_offset,
                                            transfer_len,
                                        )
                                    )
                                    destination_ptrs.append(
                                        checked_address(
                                            destination_segment,
                                            destination_block,
                                            destination_offset,
                                            transfer_len,
                                        )
                                    )
                                    lengths.append(transfer_len)
            except (IndexError, KeyError, ValueError) as error:
                del source_ptrs[output_start:]
                del destination_ptrs[output_start:]
                del lengths[output_start:]
                errors.append(request_id)
                if error_message is None:
                    error_message = str(error)

        return source_ptrs, destination_ptrs, lengths, errors, error_message

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        # ActiveKVConnector then passes an empty mapping because engine owns the cache.
        if kv_caches:
            raise ValueError("Furiosa Mooncake registers engine staging, not torch caches")

    def _release_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self._staging is not None:
            self._staging.pool.release_engine_cache(cache)

    def _restore_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self._staging is not None:
            self._staging.pool.restore_engine_cache(cache)

    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        count, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        pages = self._receive_pages
        if count <= 0 or not asynchronous or pages is None:
            return count, asynchronous

        request_id = request.request_id
        page_count = self._request_pages(count)
        if page_count > pages.capacity_pages:
            # Do not depend on vLLM's KV-load failure policy for a request that can never fit.
            self._release_receive(request_id)
            return 0, False

        reservation = self._receive_reservations.get(request_id)
        if reservation is not None:
            if len(reservation.indices) < page_count:
                raise RuntimeError(f"Mooncake receive reservation shrank for request {request_id}")
            return count, asynchronous

        reservation = pages.try_acquire(page_count)
        if reservation is None:
            # vLLM skips this request and asks again after other requests make progress.
            return None, False
        self._receive_reservations[request_id] = reservation
        return count, asynchronous

    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        request_id = request.request_id
        reservation = self._receive_reservations.get(request_id)
        page_count = self._request_pages(num_external_tokens) if num_external_tokens > 0 else 0
        if reservation is not None and len(reservation.indices) < page_count:
            raise RuntimeError(
                f"Mooncake receive reservation is too small for request {request_id}"
            )
        if reservation is None and 0 < page_count <= (
            self._receive_pages.capacity_pages if self._receive_pages else 0
        ):
            raise RuntimeError(
                f"Mooncake receive admission has no reservation for request {request_id}"
            )

        super().update_state_after_alloc(request, blocks, num_external_tokens)
        if page_count > 0:
            if reservation is not None:
                self._active_receives.add(request_id)
        elif request_id not in self._active_receives:
            self._release_receive(request_id)

    def request_finished(
        self, request: Request, block_ids: list[int]
    ) -> tuple[bool, dict[str, Any] | None]:
        result = super().request_finished(request, block_ids)
        if request.request_id not in self._active_receives:
            self._release_receive(request.request_id)
        return result

    def request_finished_all_groups(
        self, request: Request, block_ids: tuple[list[int], ...]
    ) -> tuple[bool, dict[str, Any] | None]:
        result = super().request_finished_all_groups(request, block_ids)
        if request.request_id not in self._active_receives:
            self._release_receive(request.request_id)
        return result

    def update_connector_output(self, connector_output: KVConnectorOutput) -> None:
        super().update_connector_output(connector_output)
        finished = set(connector_output.finished_recving or ())
        failed = set(connector_output.failed_recving or ())
        for request_id in finished | failed:
            self._release_receive(request_id)

    def _request_pages(self, tokens: int) -> int:
        scheduler = self.connector_scheduler
        if tokens <= 0 or scheduler is None:
            return 0
        pages_by_group = []
        for index, group in enumerate(scheduler.kv_cache_config.transfer_groups):
            block_size = assigned(group, group.layer_names[0]).block_size
            pages = (tokens + block_size - 1) // block_size
            if scheduler._is_hma_required and scheduler.blocks_per_sw[index] > 0:
                pages = min(pages, scheduler.blocks_per_sw[index])
            pages_by_group.append(pages)
        return max(pages_by_group, default=0)

    async def _start_load_kv(self, worker: Any, native_start: Any, requests_by_engine: Any) -> None:
        """Wait for receive staging on vLLM's receiver loop, then start native pulls."""
        staging = self._require_staging()
        capacity = staging.pool.layout.capacity_pages
        deadline = asyncio.get_running_loop().time() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        failed_by_engine: dict[str, dict[str, Any]] = {}
        originals: dict[str, list[list[int]]] = {}
        reserved: set[str] = set()

        for remote_engine_id, requests in requests_by_engine.items():
            for request_id, request in requests.items():
                blocks = [list(group) for group in request.local_block_ids]
                if not any(blocks):
                    continue
                originals[request_id] = blocks
                page_count = max(map(len, blocks), default=0)
                if page_count > capacity:
                    failed_by_engine.setdefault(remote_engine_id, {})[request_id] = request
                    continue

                while True:
                    with self._staging_lifecycle_lock:
                        previous = self._receive_staging.get(request_id)
                        if previous is not None:
                            originals[request_id] = previous.device_pages_by_group
                            if blocks == previous.staging_pages_by_group:
                                reserved.add(request_id)
                                break
                            if blocks != previous.device_pages_by_group:
                                raise RuntimeError(
                                    f"Mooncake has overlapping receives for request {request_id}"
                                )
                            request.local_block_ids = previous.staging_pages_by_group
                            reserved.add(request_id)
                            break
                        if self._shutdown_started:
                            failed_by_engine.setdefault(remote_engine_id, {})[request_id] = request
                            break
                        staged = staging.try_receive(blocks)
                        if staged is not None:
                            self._receive_staging[request_id] = staged
                            request.local_block_ids = staged.staging_pages_by_group
                            reserved.add(request_id)
                            break

                    if asyncio.get_running_loop().time() >= deadline:
                        failed_by_engine.setdefault(remote_engine_id, {})[request_id] = request
                        break
                    await asyncio.sleep(0.01)

        if failed_by_engine:
            for _remote_engine_id, failed in failed_by_engine.items():
                worker._handle_failed_recv(
                    failed,
                    list(failed),
                    "Mooncake receive staging exceeded capacity or its wait timeout",
                )
            with self._staging_lifecycle_lock:
                self._staging_failed_receives.update(
                    request_id for failed in failed_by_engine.values() for request_id in failed
                )
            for remote_engine_id, requests in tuple(requests_by_engine.items()):
                failed = failed_by_engine.get(remote_engine_id, {})
                if failed:
                    requests_by_engine[remote_engine_id] = {
                        request_id: request
                        for request_id, request in requests.items()
                        if request_id not in failed
                    }
            requests_by_engine = {
                remote_engine_id: requests
                for remote_engine_id, requests in requests_by_engine.items()
                if requests
            }

        try:
            await native_start(requests_by_engine)
        except Exception as error:
            failed_by_engine = {}
            for remote_engine_id, requests in requests_by_engine.items():
                for request_id, request in requests.items():
                    if request_id not in reserved:
                        continue
                    failed = copy.copy(request)
                    failed.local_block_ids = originals[request_id]
                    failed_by_engine.setdefault(remote_engine_id, {})[request_id] = failed
            if failed_by_engine:
                with self._uncertain_receives_lock:
                    self._uncertain_receives.update(
                        request_id for failed in failed_by_engine.values() for request_id in failed
                    )
                for _remote_engine_id, failed in failed_by_engine.items():
                    worker._handle_failed_recv(failed, list(failed), f"transfer failed: {error}")
                with self._staging_lifecycle_lock:
                    self._staging_failed_receives.update(
                        request_id for failed in failed_by_engine.values() for request_id in failed
                    )
            logger.exception("Could not submit Mooncake receive requests")

    @staticmethod
    def _transfer_metadata(
        metadata: MooncakeXferMetadata,
        requests: dict[str, tuple[str, list[list[int]]]],
    ) -> MooncakeXferMetadata:
        """Copy the native transfer envelope with only the supplied request blocks."""
        return MooncakeXferMetadata(
            remote_hostname=metadata.remote_hostname,
            remote_port=metadata.remote_port,
            remote_tp_size=metadata.remote_tp_size,
            remote_tp_rank=metadata.remote_tp_rank,
            req_blocks=requests,
            kv_caches_base_addr=metadata.kv_caches_base_addr,
            block_lens=metadata.block_lens,
            kv_block_lens=metadata.kv_block_lens,
            registered_layer_names=metadata.registered_layer_names,
            registered_layer_indices=metadata.registered_layer_indices,
            registered_group_indices=metadata.registered_group_indices,
            remote_pp_size=metadata.remote_pp_size,
        )

    @staticmethod
    async def _reply(
        worker: Any,
        identity: bytes,
        socket: Any,
        status: MooncakeXferResponseStatus,
        *,
        ok_reqs: list[str] | None = None,
        err_reqs: list[str] | None = None,
        err_msg: str | None = None,
    ) -> None:
        response = MooncakeXferResponse(
            status=status,
            ok_reqs=ok_reqs or None,
            err_reqs=err_reqs or None,
            err_msg=err_msg,
        )
        await socket.send_multipart((identity, worker._encoder.encode(response)))

    async def _send_kv_to_decode(
        self, worker: Any, native_send: Any, identity: bytes, socket: Any, metadata: Any
    ) -> None:
        """Keep native request accounting and chunk only sends larger than HostStaging."""
        capacity = self._require_staging().pool.layout.capacity_pages
        requests = metadata.req_blocks

        # Preserve vLLM's exact batched path for the common case. If a remote pull arrived before
        # this producer's request-finished metadata, wait below so its eventual size can be read.
        send_metas = {
            transfer_id: worker.reqs_need_send.get(transfer_id)
            for transfer_id, _ in requests.values()
        }
        if requests and all(
            send_meta is not None
            and send_meta.ready.is_set()
            and transfer_id not in self._chunked_transfers
            and max(map(len, send_meta.local_block_ids), default=0) <= capacity
            for transfer_id, send_meta in send_metas.items()
        ):
            await native_send(identity, socket, metadata)
            return

        pending_reqs: dict[str, Any] = {}
        for request_id, (transfer_id, _) in requests.items():
            send_meta = worker.reqs_need_send.get(transfer_id)
            if send_meta is None:
                send_meta = SendBlockMeta(
                    p_req_id="",
                    transfer_id=transfer_id,
                    local_block_ids=[],
                    ready=asyncio.Event(),
                )
                worker.reqs_need_send[transfer_id] = send_meta
            pending_reqs[request_id] = send_meta

        async def wait_ready(request_id: str, send_meta: Any) -> tuple[str, Any]:
            await send_meta.ready.wait()
            return request_id, send_meta

        wait_tasks = {
            asyncio.create_task(wait_ready(request_id, send_meta)): request_id
            for request_id, send_meta in pending_reqs.items()
        }
        while wait_tasks:
            done, pending = await asyncio.wait(
                wait_tasks,
                timeout=envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                for task in wait_tasks:
                    task.cancel()
                expired = list(wait_tasks.values())
                await self._reply(
                    worker,
                    identity,
                    socket,
                    MooncakeXferResponseStatus.FINISH,
                    err_reqs=expired,
                    err_msg="Timeout waiting for P side ready.",
                )
                return

            wait_tasks = {task: wait_tasks[task] for task in pending}
            ready = [task.result() for task in done]
            chunked: list[tuple[str, Any, str, list[list[int]]]] = []
            ordinary: dict[str, tuple[str, list[list[int]]]] = {}
            expired: list[str] = []
            for request_id, send_meta in ready:
                transfer_id = send_meta.transfer_id
                if transfer_id not in worker.reqs_need_send:
                    expired.append(request_id)
                    continue
                source_pages = send_meta.local_block_ids
                is_chunked = (
                    transfer_id in self._chunked_transfers
                    or max(map(len, source_pages), default=0) > capacity
                )
                if is_chunked:
                    remote_pages = requests[request_id][1]
                    chunked.append((request_id, send_meta, transfer_id, remote_pages))
                else:
                    ordinary[request_id] = requests[request_id]

            if ordinary:
                capture = _ResponseCapture()
                await native_send(identity, capture, self._transfer_metadata(metadata, ordinary))
                for raw in capture.messages:
                    response = worker._xfer_resp_decoder.decode(raw)
                    if response.status == MooncakeXferResponseStatus.ERROR:
                        await socket.send_multipart((identity, raw))
                        return
                    status = response.status
                    if status == MooncakeXferResponseStatus.FINISH and (
                        wait_tasks or chunked or expired
                    ):
                        status = MooncakeXferResponseStatus.CONTINUE
                    await self._reply(
                        worker,
                        identity,
                        socket,
                        status,
                        ok_reqs=response.ok_reqs,
                        err_reqs=response.err_reqs,
                        err_msg=response.err_msg,
                    )

            ok_reqs: list[str] = []
            err_reqs: list[str] = []
            err_msgs = ["producer request expired before staging"] if expired else []
            for request_id, send_meta, _transfer_id, remote_pages in chunked:
                send_meta.sending += 1
                if not send_meta.need_send:
                    remote_tp_ranks = worker.transfer_topo.handshake_target_ranks(
                        metadata.remote_tp_size
                    )
                    worker.resolve_need_send(send_meta, remote_tp_ranks, metadata.remote_pp_size)
                try:
                    error = await self._send_request_chunks(
                        worker,
                        identity,
                        socket,
                        metadata,
                        request_id,
                        send_meta,
                        remote_pages,
                    )
                finally:
                    send_meta.sending -= 1

                if error is not None:
                    err_reqs.append(request_id)
                    err_msgs.append(error)
                    continue

                send_meta.sent += 1
                if (
                    send_meta.sent == send_meta.need_send
                    and worker.reqs_need_send.pop(send_meta.transfer_id, None) is not None
                ):
                    worker.finished_sending_reqs.add(send_meta.p_req_id)
                ok_reqs.append(request_id)

            if chunked or expired:
                await self._reply(
                    worker,
                    identity,
                    socket,
                    MooncakeXferResponseStatus.CONTINUE
                    if wait_tasks
                    else MooncakeXferResponseStatus.FINISH,
                    ok_reqs=ok_reqs,
                    err_reqs=[*expired, *err_reqs],
                    err_msg="; ".join(err_msgs) or None,
                )

    async def _send_request_chunks(
        self,
        worker: Any,
        identity: bytes,
        socket: Any,
        metadata: MooncakeXferMetadata,
        request_id: str,
        send_meta: Any,
        remote_pages: list[list[int]],
    ) -> str | None:
        staging = self._require_staging()
        capacity = staging.pool.layout.capacity_pages
        source_pages = [list(group) for group in send_meta.local_block_ids]
        destination_pages = [list(group) for group in remote_pages]
        groups = worker.kv_cache_config.transfer_groups
        if len(source_pages) != len(destination_pages) or len(source_pages) != len(groups):
            return "Mooncake request has a different number of local and remote KV groups"

        remote_tp_ranks = worker.transfer_topo.handshake_target_ranks(metadata.remote_tp_size)
        if metadata.remote_tp_rank not in remote_tp_ranks:
            return (
                f"Mooncake decode rank {metadata.remote_tp_rank} is not paired with producer "
                f"rank {worker.tp_rank}; expected one of {remote_tp_ranks}"
            )
        local_regions = worker._get_transfer_regions(
            worker.kv_caches_base_addr,
            worker.block_len_per_layer,
            worker.kv_block_len_per_layer,
            worker.registered_layer_names,
            worker.registered_layer_indices,
            worker.registered_group_indices,
        )
        remote_regions = worker._get_transfer_regions(
            metadata.kv_caches_base_addr,
            metadata.block_lens,
            metadata.kv_block_lens,
            metadata.registered_layer_names,
            metadata.registered_layer_indices,
            metadata.registered_group_indices,
        )
        local_regions, remote_regions, align_error = mooncake._align_transfer_regions(
            local_regions,
            remote_regions,
            allow_partial_layers=(
                metadata.remote_pp_size > 1 and metadata.remote_pp_size != worker.pp_size
            ),
        )
        validation_error = (
            align_error
            or worker._validate_head_resharding_layout(metadata.remote_tp_size, local_regions)
            or mooncake._validate_asymmetric_region_lengths(
                local_regions=local_regions,
                remote_regions=remote_regions,
                local_tp_size=worker.tp_size,
                remote_tp_size=metadata.remote_tp_size,
                producer_cache_replicated=worker._producer_cache_is_replicated(),
                total_num_kv_heads=(
                    None
                    if worker.use_mla or worker.kv_cache_config.has_mamba_layers
                    else worker.transfer_topo.total_num_kv_heads
                ),
            )
        )
        if validation_error is not None:
            return validation_error

        # Match vLLM's native rules before slicing: remove Mamba null blocks and select the tail
        # of a longer local prefix when the decode side requests only its matched suffix.
        for index, (source, destination) in enumerate(
            zip(source_pages, destination_pages, strict=True)
        ):
            if isinstance(groups[index].kv_cache_spec, mooncake.MambaSpec):
                source = [block for block in source if block != mooncake.NULL_BLOCK_ID]
                destination = [block for block in destination if block != mooncake.NULL_BLOCK_ID]
            if len(source) < len(destination):
                return "Mooncake producer has fewer KV blocks than the decode request"
            if len(source) > len(destination):
                source = source[-len(destination) :] if destination else []
            source_pages[index] = source
            destination_pages[index] = destination

        page_count = max(map(len, destination_pages), default=0)
        loop = asyncio.get_running_loop()
        deadline = loop.time() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
        remote_session = f"{metadata.remote_hostname}:{metadata.remote_port}"
        if page_count == 0:
            return None

        def chunk_end(start: int, index: int) -> int:
            # Two adjacent chunks fit in the pool. For odd capacities, alternate the larger
            # half so the pair still uses every page. A one-page pool necessarily runs serially.
            if capacity == 1:
                chunk_pages = 1
            else:
                chunk_pages = (capacity + 1) // 2 if index % 2 == 0 else capacity // 2
            return min(start + chunk_pages, page_count)

        async def wait_for_copy(prepared: _PreparedChunk) -> None:
            # Copy completion may block on an accelerator event; wait off the sender event loop.
            if prepared.copy_done:
                return
            task = asyncio.create_task(asyncio.to_thread(prepared.copy.wait))
            await asyncio.shield(task)
            prepared.copy_done = True

        async def discard(prepared: _PreparedChunk) -> BaseException | None:
            copy_error: BaseException | None = None
            try:
                await wait_for_copy(prepared)
            except asyncio.CancelledError:
                # The DMA waiter continues in its thread. Keep the reservation reachable until
                # shutdown.
                raise
            except BaseException as error:
                copy_error = error
            try:
                staging.pool.release(prepared.staged.reservation)
            except BaseException as release_error:
                if copy_error is not None:
                    raise BaseExceptionGroup(
                        "Mooncake staging copy and release failed", [copy_error, release_error]
                    ) from None
                raise
            self._forget_chunk_send(prepared.staged)
            return copy_error

        async def prepare(
            start: int, end: int, *, retry: bool
        ) -> tuple[_PreparedChunk | None, str | None]:
            source_chunk = [group[start:end] for group in source_pages]
            destination_chunk = [group[start:end] for group in destination_pages]
            while True:
                with self._staging_lifecycle_lock:
                    if self._shutdown_started:
                        return None, "Mooncake connector is shutting down"
                    submitted = staging.try_stage_copy(source_chunk)
                    if submitted is not None:
                        staged, transfer = submitted
                        self._active_chunk_sends[staged.reservation.identifier] = staged
                if submitted is not None:
                    break
                if not retry:
                    return None, None
                if loop.time() >= deadline:
                    return (
                        None,
                        f"Mooncake staging stayed full while sending request {request_id}; "
                        "the request exceeded the staging wait timeout",
                    )
                await asyncio.sleep(0.01)

            prepared = _PreparedChunk(staged, transfer, [], [], [])
            try:
                chunk_metadata = self._transfer_metadata(
                    metadata,
                    {request_id: (send_meta.transfer_id, destination_chunk)},
                )
                chunk_send_meta = replace(send_meta, local_block_ids=staged.staging_pages_by_group)
                (
                    prepared.source_ptrs,
                    prepared.destination_ptrs,
                    prepared.lengths,
                    err_reqs,
                    err_msg,
                ) = await worker._build_transfer_params(
                    [(request_id, chunk_send_meta)],
                    chunk_metadata,
                    local_regions,
                    remote_regions,
                )
            except BaseException as error:
                try:
                    await discard(prepared)
                except BaseException as cleanup_error:
                    raise BaseExceptionGroup(
                        "Mooncake chunk preparation and staging cleanup failed",
                        [error, cleanup_error],
                    ) from None
                raise
            if err_reqs:
                copy_error = await discard(prepared)
                if copy_error is not None:
                    return None, f"Mooncake staging copy failed: {copy_error}"
                return None, err_msg or "Mooncake rejected a chunk's block mapping"
            return prepared, None

        async def start(prepared: _PreparedChunk) -> asyncio.Future[Any]:
            try:
                await wait_for_copy(prepared)
            except asyncio.CancelledError:
                raise
            except BaseException as copy_error:
                try:
                    await discard(prepared)
                except BaseException as cleanup_error:
                    raise BaseExceptionGroup(
                        "Mooncake staging copy and release failed",
                        [copy_error, cleanup_error],
                    ) from None
                raise copy_error
            if not prepared.source_ptrs:
                await discard(prepared)
                raise RuntimeError(
                    f"Mooncake produced no transfer parameters for request chunk {request_id}"
                )
            staging.begin_send(prepared.staged)
            return worker.sender_loop.run_in_executor(
                worker._sender_executor,
                worker._send_blocks,
                remote_session,
                prepared.source_ptrs,
                prepared.destination_ptrs,
                prepared.lengths,
            )

        async def finish(prepared: _PreparedChunk, transfer: asyncio.Future[Any]) -> str | None:
            # If the sync Mooncake call raises or is cancelled, its remote access is uncertain;
            # leave the tracked reservation for connector shutdown to retain.
            result = await asyncio.shield(transfer)
            staging.finish_send(prepared.staged)
            self._forget_chunk_send(prepared.staged)
            if result != 0:
                return f"Mooncake chunk transfer returned {result}"
            await self._reply(
                worker,
                identity,
                socket,
                MooncakeXferResponseStatus.CONTINUE,
            )
            return None

        index = 0
        start_page = 0
        end_page = chunk_end(start_page, index)
        current, error = await prepare(start_page, end_page, retry=True)
        if error is not None:
            return error
        assert current is not None
        transfer = await start(current)

        while end_page < page_count:
            next_start = end_page
            next_index = index + 1
            next_end = chunk_end(next_start, next_index)
            following, error = await prepare(next_start, next_end, retry=False)
            if error is not None:
                current_error = await finish(current, transfer)
                return current_error or error

            if following is None:
                # Other transfers may own the remaining pages. Finish this chunk to return its
                # reservation, then retry admission instead of holding one half of a full pool
                # hostage.
                current_error = await finish(current, transfer)
                if current_error is not None:
                    return current_error
                following, error = await prepare(next_start, next_end, retry=True)
                if error is not None:
                    return error
                assert following is not None
                current, transfer = following, await start(following)
            else:
                # Common depth-2 pipeline: copy the next chunk while Mooncake sends this one.
                copy_task = asyncio.create_task(wait_for_copy(following))
                copy_result, transfer_result = await asyncio.gather(
                    copy_task,
                    asyncio.shield(transfer),
                    return_exceptions=True,
                )
                if isinstance(transfer_result, BaseException):
                    if not isinstance(copy_result, asyncio.CancelledError):
                        await discard(following)
                    raise transfer_result
                if isinstance(copy_result, BaseException):
                    await discard(following)
                    current_error = await finish(current, transfer)
                    if current_error is not None:
                        return current_error
                    return f"Mooncake staging copy failed: {copy_result}"
                following.copy_done = True

                current_error = await finish(current, transfer)
                if current_error is not None:
                    await discard(following)
                    return current_error
                current, transfer = following, await start(following)

            index = next_index
            start_page, end_page = next_start, next_end

        return await finish(current, transfer)

    def _forget_chunk_send(self, staged: _StagedPages) -> None:
        with self._staging_lifecycle_lock:
            self._active_chunk_sends.pop(staged.reservation.identifier, None)

    def _release_receive(self, request_id: str) -> None:
        reservation = self._receive_reservations.get(request_id)
        if reservation is not None:
            pages = self._receive_pages
            if pages is None:
                raise RuntimeError("Mooncake receive reservation exists without its scheduler pool")
            pages.release(reservation)
            del self._receive_reservations[request_id]
        self._active_receives.discard(request_id)

    def start_load_kv(self, forward_context: ForwardContext, **kwargs: Any) -> None:
        staging = self._require_staging()
        metadata = self._get_connector_metadata()
        staged_sends: dict[str, _StagedPages] = {}
        original_sends = dict(getattr(metadata, "reqs_to_send", {}))
        original_pending_sends = dict(self._pending_sends)
        original_chunked_transfers = set(self._chunked_transfers)
        original_chunked_requests = dict(self._chunked_requests)
        send_candidates = dict(original_pending_sends)
        native_sends = {
            request_id: transfer
            for request_id, transfer in original_sends.items()
            if not any(transfer[1])
        }
        for request_id, transfer in original_sends.items():
            if any(transfer[1]):
                if request_id in send_candidates:
                    raise RuntimeError(f"Mooncake has duplicate pending send {request_id}")
                send_candidates[request_id] = transfer
        deferred_sends: dict[str, tuple[str, list[list[int]]]] = {}
        original_receives: dict[str, list[list[int]]] = {}
        empty_receives: set[str] = set()
        transport_started: set[int] = set()
        native_start_called = False
        native_start_submission_failed = False
        try:
            for request_id, (transfer_id, groups) in send_candidates.items():
                if request_id in self._send_staging:
                    raise RuntimeError(f"Mooncake already stages send request {request_id}")
                page_count = max(map(len, groups), default=0)
                if page_count > staging.pool.layout.capacity_pages:
                    self._chunked_transfers.add(transfer_id)
                    self._chunked_requests[request_id] = transfer_id
                    native_sends[request_id] = (transfer_id, groups)
                    continue
                staged = staging.try_stage(groups)
                if staged is None:
                    deferred_sends[request_id] = (transfer_id, groups)
                    logger.info(
                        "Deferring Mooncake send %s until staging capacity is available", request_id
                    )
                    continue
                staged_sends[request_id] = staged
                staging.begin_send(staged)
                transport_started.add(staged.reservation.identifier)
                native_sends[request_id] = (
                    transfer_id,
                    staged.staging_pages_by_group,
                )

            for requests in getattr(metadata, "reqs_to_recv", {}).values():
                for request_id, request in requests.items():
                    blocks = [list(group) for group in request.local_block_ids]
                    if not any(blocks):
                        empty_receives.add(request_id)
                        continue
                    with self._staging_lifecycle_lock:
                        previous = self._receive_staging.get(request_id)
                    if previous is not None:
                        if previous.device_pages_by_group != blocks:
                            raise RuntimeError(
                                f"Mooncake has overlapping receives for request {request_id}"
                            )
                        request.local_block_ids = previous.staging_pages_by_group
                        continue
                    original_receives[request_id] = blocks

            self._send_staging.update(staged_sends)
            self._empty_receives.update(empty_receives)
            metadata.reqs_to_send.clear()
            metadata.reqs_to_send.update(native_sends)
            # Native request_finished() retains source blocks until worker reports completion.
            self._pending_sends.update(deferred_sends)
            native_start_called = True
            try:
                super().start_load_kv(forward_context, **kwargs)
            except Exception:
                # In pinned vLLM, start_load_kv only submits receive and send coroutines.
                # A synchronous exception means the send submission was not accepted.
                native_start_submission_failed = True
                raise
            for request_id in staged_sends:
                self._pending_sends.pop(request_id, None)
            not_processed = set(getattr(metadata, "reqs_not_processed", ()))
            if not_processed:
                self._chunked_transfers.difference_update(not_processed)
                self._chunked_requests = {
                    request_id: transfer_id
                    for request_id, transfer_id in self._chunked_requests.items()
                    if transfer_id not in not_processed
                }
        except BaseException as start_error:
            cleanup_errors: list[BaseException] = []
            if native_start_called:
                if native_start_submission_failed:
                    # vLLM 0.31.0 submits receives before sends. Keep receives that may have
                    # started, but return unsubmitted send reservations and restore their source
                    # pages.
                    for request_id, staged in staged_sends.items():
                        try:
                            staging.finish_send(staged)
                        except BaseException as error:
                            cleanup_errors.append(error)
                        else:
                            self._send_staging.pop(request_id, None)
                    metadata.reqs_to_send.clear()
                    metadata.reqs_to_send.update(original_sends)
                    self._pending_sends = original_pending_sends
                    self._chunked_transfers = original_chunked_transfers
                    self._chunked_requests = original_chunked_requests
            else:
                self._send_staging.update(staged_sends)
                for request_id, staged in staged_sends.items():
                    try:
                        if staged.reservation.identifier in transport_started:
                            staging.finish_send(staged)
                        else:
                            staging.pool.release(staged.reservation)
                    except BaseException as error:
                        cleanup_errors.append(error)
                    else:
                        self._send_staging.pop(request_id, None)
                self._empty_receives.difference_update(empty_receives)
                self._pending_sends = original_pending_sends
                self._chunked_transfers = original_chunked_transfers
                self._chunked_requests = original_chunked_requests
                metadata.reqs_to_send.clear()
                metadata.reqs_to_send.update(original_sends)
                for request_id, blocks in original_receives.items():
                    for requests in metadata.reqs_to_recv.values():
                        if request_id in requests:
                            requests[request_id].local_block_ids = blocks
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "Mooncake start and rollback failed",
                    [start_error, *cleanup_errors],
                ) from None
            raise

    def get_transfer_results(self, finished_req_ids: set[str]) -> KVConnectorTransferResults:
        result = super().get_transfer_results(finished_req_ids)
        with self._staging_lifecycle_lock:
            staging_failed_receives = set(self._staging_failed_receives)
        if staging_failed_receives:
            # Match Mooncake's native async failure path. vLLM can recompute the
            # prefix locally when its KV load failure policy is `recompute`.
            result.failed_recving.update(staging_failed_receives)
            result.finished_recving.update(staging_failed_receives)
        finished = result.finished_recving
        failed = result.failed_recving
        staging = self._require_staging()
        for request_id in finished | failed:
            with self._staging_lifecycle_lock:
                staged = self._receive_staging.get(request_id)
            if staged is None:
                if request_id in self._empty_receives:
                    self._empty_receives.discard(request_id)
                    continue
                if request_id in finished and request_id not in failed:
                    logger.error(
                        "Mooncake finished receiving %s without staging metadata", request_id
                    )
                    failed.add(request_id)
                continue
            uncertain_lock = getattr(self, "_uncertain_receives_lock", None)
            if uncertain_lock is None:
                uncertain = request_id in getattr(self, "_uncertain_receives", ())
            else:
                with uncertain_lock:
                    uncertain = request_id in self._uncertain_receives
            if uncertain:
                logger.error(
                    "Retaining Mooncake receive staging for %s because peer completion is "
                    "unconfirmed",
                    request_id,
                )
                continue
            try:
                copy_error = staging.finish_receive(
                    staged, success=request_id in finished and request_id not in failed
                )
            except Exception:
                failed.add(request_id)
                logger.exception("Could not scatter Mooncake KV into vLLM request %s", request_id)
            else:
                with self._staging_lifecycle_lock:
                    self._receive_staging.pop(request_id, None)
                if copy_error is not None:
                    if isinstance(copy_error, Exception):
                        failed.add(request_id)
                        logger.error(
                            "Could not scatter Mooncake KV into vLLM request %s",
                            request_id,
                            exc_info=(type(copy_error), copy_error, copy_error.__traceback__),
                        )
                    else:
                        raise copy_error
        for request_id in result.finished_sending:
            staged = self._send_staging.get(request_id)
            if staged is not None:
                staging.finish_send(staged)
                del self._send_staging[request_id]
            transfer_id = self._chunked_requests.pop(request_id, None)
            if transfer_id is not None:
                self._chunked_transfers.discard(transfer_id)
        self._flush_pending_sends(staging)
        with self._staging_lifecycle_lock:
            self._staging_failed_receives.difference_update(staging_failed_receives)
        return result

    def _flush_pending_sends(self, staging: _CacheStaging) -> None:
        if not self._pending_sends:
            return
        worker = self.connector_worker
        if worker is None:
            raise RuntimeError("Mooncake pending sends require a worker connector")

        remaining: dict[str, tuple[str, list[list[int]]]] = {}
        staged_sends: dict[str, _StagedPages] = {}
        transport_started: set[int] = set()
        metadata = MooncakeConnectorMetadata()
        try:
            for request_id, (transfer_id, groups) in self._pending_sends.items():
                page_count = max(map(len, groups), default=0)
                if page_count > staging.pool.layout.capacity_pages:
                    raise RuntimeError(
                        f"Mooncake send {request_id} needs {page_count} staging pages; "
                        f"configured pool holds {staging.pool.layout.capacity_pages}"
                    )
                staged = staging.try_stage(groups)
                if staged is None:
                    remaining[request_id] = (transfer_id, groups)
                    continue
                staged_sends[request_id] = staged
                staging.begin_send(staged)
                transport_started.add(staged.reservation.identifier)
                metadata.reqs_to_send[request_id] = (
                    transfer_id,
                    staged.staging_pages_by_group,
                )
        except BaseException as submission_error:
            # Keep every acquired reservation reachable until its release succeeds, including one
            # whose begin_transport failed before the worker could observe it.
            self._send_staging.update(staged_sends)
            cleanup_errors: list[BaseException] = []
            for request_id, staged in staged_sends.items():
                try:
                    if staged.reservation.identifier in transport_started:
                        staging.finish_send(staged)
                    else:
                        staging.pool.release(staged.reservation)
                except BaseException as error:
                    cleanup_errors.append(error)
                else:
                    self._send_staging.pop(request_id, None)
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "Mooncake send staging and cleanup failed",
                    [submission_error, *cleanup_errors],
                ) from None
            raise

        if not staged_sends:
            return
        self._send_staging.update(staged_sends)
        try:
            worker.start_load_kv(metadata)
        except Exception as submission_error:
            # The pinned vLLM worker only submits this send batch to its event loop. If that
            # synchronous submission fails, no request in the batch can complete; keep the
            # original queue and return every reservation for a later retry.
            cleanup_errors: list[BaseException] = []
            for request_id, staged in staged_sends.items():
                try:
                    staging.finish_send(staged)
                except BaseException as error:
                    cleanup_errors.append(error)
                else:
                    self._send_staging.pop(request_id, None)
            if cleanup_errors:
                raise BaseExceptionGroup(
                    "Mooncake send submission and cleanup failed",
                    [submission_error, *cleanup_errors],
                ) from None
            raise
        except BaseException:
            # An interrupt can arrive after vLLM has accepted the coroutine. Keep reservations
            # tracked until upstream shutdown has drained its worker.
            raise
        self._pending_sends = remaining

    def shutdown(self) -> None:
        with self._staging_lifecycle_lock:
            if self._shutdown_started:
                return
            self._shutdown_started = True
        upstream_error: BaseException | None = None
        try:
            super().shutdown()
        except BaseException as error:
            upstream_error = error

        cleanup_errors: list[BaseException] = []
        for request_id in tuple(self._receive_reservations):
            try:
                self._release_receive(request_id)
            except BaseException as error:
                cleanup_errors.append(error)
                logger.exception("Could not release Mooncake scheduler reservation during shutdown")
        self._pending_sends.clear()

        staging = self._staging
        with self._staging_lifecycle_lock:
            active_chunk_sends = tuple(self._active_chunk_sends.values())
            staged_sends = tuple(self._send_staging.values())
            staged_receives = tuple(self._receive_staging.values())
        unresolved = (*staged_sends, *active_chunk_sends, *staged_receives)
        if staging is not None and unresolved:
            retain_until_exit((staging, unresolved))
            logger.warning(
                "Retaining %d Mooncake staging reservations until process exit because transfer "
                "completion was not confirmed",
                len(unresolved),
            )

        if cleanup_errors:
            errors: list[BaseException] = [*cleanup_errors]
            if upstream_error is not None:
                errors.insert(0, upstream_error)
            raise BaseExceptionGroup("Mooncake connector shutdown failed", errors)
        if not unresolved:
            self._staging = None
        self._empty_receives.clear()
        self._staging_failed_receives.clear()
        if upstream_error is not None:
            raise upstream_error

    def _require_staging(self) -> _CacheStaging:
        if self._staging is None:
            raise RuntimeError("Furiosa Mooncake staging pool was not registered")
        return self._staging
