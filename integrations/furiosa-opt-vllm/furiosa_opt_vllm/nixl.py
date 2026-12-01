"""vLLM's native NIXL protocol over bounded engine-owned staging pages."""

from __future__ import annotations

import ctypes
import threading
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass, replace
from math import prod
from typing import TYPE_CHECKING, Any, cast

import msgspec
import numpy as np
import torch
from typing_extensions import override
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _SHARED_REGION_GROUP_ID,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlBaseConnector as _NixlBaseConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPullConnector as _NixlPullConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector import (
    NixlPushConnector as _NixlPushConnector,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
    NixlConnectorMetadata,
    NixlHandshakePayload,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_scheduler import (
    NixlPushConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.push_worker import (
    NixlPushConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    _is_attention_spec,
)
from vllm.model_executor.models.utils import extract_layer_index

from furiosa_opt_engine.cache_transfer import (
    HostStaging,
    HostStagingCopy,
    HostStagingPages,
    LayerPageRoutes,
    StagingPageAllocator,
    bounded_staging_capacity,
    cache_staging_capacity,
)
from furiosa_opt_vllm import residency
from furiosa_opt_vllm.cache import assigned, transfer_layer_specs
from furiosa_opt_vllm.decoder import Decoder
from furiosa_opt_vllm.transfer import nixl_staging_budget_bytes

_NIXL_TRANSFORM_SCRATCH_BYTES = 4 * 1024 * 1024

if TYPE_CHECKING:
    from collections.abc import Sequence

    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

    import furiosa_opt_engine as engine
    from furiosa_opt_vllm.runner import Runner


@dataclass(frozen=True, slots=True)
class _LayerSegment:
    first_page: int
    page_count: int
    raw: torch.Tensor
    nixl: torch.Tensor


@dataclass(frozen=True, slots=True)
class _Layer:
    index: int
    group: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    page_bytes: int
    segments: tuple[_LayerSegment, ...]

    @property
    def raw(self) -> torch.Tensor:
        return self.segments[0].raw

    @property
    def nixl(self) -> torch.Tensor:
        return self.segments[0].nixl


class EngineCacheViews(dict[str, torch.Tensor]):
    """NIXL views alias the engine's bounded pinned staging pages."""

    def __init__(
        self,
        runner: Runner,
        config: KVCacheConfig,
        budget_bytes: int,
    ) -> None:
        cache = residency.cache(runner)
        model = runner.model
        if cache is None or not isinstance(model, Decoder) or model.model is None:
            raise RuntimeError("NIXL staging requires a loaded engine decoder cache")
        self.runner = runner
        # vLLM sets TP=1 for this adapter. Its NIXL pages are logical pages, as in Layers.copy.
        self.chips = 1
        if cache.blocks != config.num_blocks:
            raise ValueError("vLLM and engine cache block counts differ for NIXL staging")
        self.capacity_pages = _staging_capacity(config, budget_bytes)
        engine_capacity = cache_staging_capacity(
            cache,
            chips=1,
            budget_bytes=budget_bytes,
        )
        if engine_capacity != self.capacity_pages:
            raise ValueError("vLLM and engine cache geometries disagree on bounded capacity")
        self.staging = HostStaging(cache, self.chips, self.capacity_pages)
        layout = self.staging.layout
        self.segments = _tensor_segments(self.staging.regions(), layout.page_bytes)
        self._segment_starts = tuple(segment.first_page for segment in self.segments)
        self.layers: dict[str, _Layer] = {}
        max_page_bytes = max(layer.page_bytes for layer in layout.layers)
        self._transform_batch_pages = min(
            self.capacity_pages, max(1, _NIXL_TRANSFORM_SCRATCH_BYTES // max_page_bytes)
        )
        transform_buffer_bytes = self._transform_batch_pages * max_page_bytes
        self._transform_scratch = bytearray(2 * transform_buffer_bytes)
        self._transform_buffer_bytes = transform_buffer_bytes
        self._transform_lock = threading.Lock()
        for name, group, spec in transfer_layer_specs(config):
            index = extract_layer_index(name)
            if not 0 <= index < len(cache.layers):
                raise ValueError(f"engine cache has no storage for {name}")
            page_bytes = spec.page_size_bytes
            layer_layout = layout.layers[index]
            if page_bytes != layer_layout.page_bytes:
                raise ValueError(
                    f"NIXL page size for {name} is {page_bytes} bytes; "
                    f"engine page size is {layer_layout.page_bytes} bytes"
                )
            shape = (spec.block_size, 2, spec.num_kv_heads, spec.head_size)
            if prod(shape) * spec.dtype.itemsize != page_bytes:
                raise ValueError(f"NIXL page geometry differs from the engine cache for {name}")
            segments = []
            for segment in self.segments:
                raw = segment.page_major.as_strided(
                    (segment.page_count, page_bytes),
                    (layout.page_bytes, 1),
                    storage_offset=layer_layout.byte_offset,
                )
                nixl_view = raw.view(spec.dtype).view(
                    segment.page_count,
                    spec.num_kv_heads,
                    spec.block_size,
                    2 * spec.head_size,
                )
                segments.append(
                    _LayerSegment(segment.first_page, segment.page_count, raw, nixl_view)
                )
            meta_view = torch.empty(
                (
                    layout.capacity_pages,
                    spec.num_kv_heads,
                    spec.block_size,
                    2 * spec.head_size,
                ),
                dtype=spec.dtype,
                device="meta",
            )
            self.layers[name] = _Layer(
                index,
                group,
                shape,
                spec.dtype,
                page_bytes,
                tuple(segments),
            )
            self[name] = meta_view
        layer_indices = {layer.index for layer in self.layers.values()}
        if layer_indices != set(range(len(cache.layers))):
            raise ValueError("NIXL metadata does not cover every transferable engine layer")

    def segment_for_page(self, page: int) -> tuple[int, _LayerSegment]:
        if not 0 <= page < self.capacity_pages:
            raise ValueError(f"NIXL staging page {page} is outside the bounded pool")
        segment_index = bisect_right(self._segment_starts, page) - 1
        segment = self.segments[segment_index]
        return segment_index, segment


@dataclass(frozen=True, slots=True)
class _TensorSegment:
    first_page: int
    page_count: int
    page_major: torch.Tensor


def _tensor_segments(
    regions: Sequence[tuple[int, int]], page_bytes: int
) -> tuple[_TensorSegment, ...]:
    """Map pinned allocation ranges to page-aligned tensor backings."""
    if page_bytes <= 0 or not regions:
        raise ValueError("NIXL staging requires nonempty page-aligned host allocations")
    segments = []
    first_page = 0
    for address, size in regions:
        if address <= 0 or size <= 0 or size % page_bytes:
            raise ValueError("NIXL host allocations must contain whole staging pages")
        backing = (ctypes.c_ubyte * size).from_address(address)
        page_major = torch.frombuffer(backing, dtype=torch.uint8)
        page_count = size // page_bytes
        segments.append(_TensorSegment(first_page, page_count, page_major))
        first_page += page_count
    return tuple(segments)


def _staging_capacity(config: KVCacheConfig, budget_bytes: int) -> int:
    layers = transfer_layer_specs(config)
    bytes_per_page = sum(spec.page_size_bytes for _, _, spec in layers)
    return bounded_staging_capacity(bytes_per_page, budget_bytes, max_pages=config.num_blocks)


def cache_views(runner: Runner, config: KVCacheConfig) -> EngineCacheViews:
    """Build NIXL registration metadata and bounded host staging for this engine cache."""
    return EngineCacheViews(runner, config, nixl_staging_budget_bytes(runner.vllm_config))


@dataclass(slots=True)
class _StagedRequest:
    reservation: HostStagingPages
    source: bool
    pages_by_group: list[dict[int, int]]
    _page_ids_by_group: list[list[int]]
    _free_pages_by_group: list[deque[int]]

    @classmethod
    def create(cls, reservation: HostStagingPages, groups: int, *, source: bool) -> _StagedRequest:
        return cls(
            reservation,
            source,
            [{} for _ in range(groups)],
            [[] for _ in range(groups)],
            [deque(reservation.indices) for _ in range(groups)],
        )

    def add(self, block_ids: BlockIds) -> None:
        if len(block_ids) != len(self.pages_by_group):
            raise ValueError("NIXL block groups differ from bounded staging groups")
        for group, ids in enumerate(block_ids):
            previous = self.pages_by_group[group]
            page_ids = list(dict.fromkeys(ids))
            if len(page_ids) > len(self.reservation.indices):
                raise ValueError("NIXL request exceeds its bounded staging reservation")
            previous_ids = self._page_ids_by_group[group]
            if page_ids == previous_ids:
                continue

            if len(page_ids) > len(previous_ids) and all(
                page == existing for page, existing in zip(page_ids, previous_ids, strict=False)
            ):
                free_pages = self._free_pages_by_group[group]
                new_pages = page_ids[len(previous_ids) :]
                if len(new_pages) > len(free_pages):
                    raise ValueError("NIXL request exceeds its bounded staging reservation")
                for page in new_pages:
                    previous[page] = free_pages.popleft()
                previous_ids.extend(new_pages)
                continue

            current = {page: previous[page] for page in page_ids if page in previous}
            used = set(current.values())
            available = deque(page for page in self.reservation.indices if page not in used)
            for page in page_ids:
                if page not in current:
                    if not available:
                        raise ValueError("NIXL request exceeds its bounded staging reservation")
                    current[page] = available.popleft()
            self.pages_by_group[group] = current
            self._page_ids_by_group[group] = page_ids
            self._free_pages_by_group[group] = available

    def map(self, block_ids: BlockIds) -> tuple[list[int], ...]:
        if len(block_ids) != len(self.pages_by_group):
            raise ValueError("NIXL block groups differ from bounded staging groups")
        try:
            return tuple(
                [self.pages_by_group[group][block_id] for block_id in ids]
                for group, ids in enumerate(block_ids)
            )
        except KeyError as error:
            raise ValueError(f"NIXL block {error.args[0]} has no staging page") from None


@dataclass(frozen=True, slots=True)
class _PendingHostCopy:
    request_id: str
    stage_pages: BlockIds
    reservation: HostStagingPages
    copy: HostStagingCopy


class _BoundedScheduler:
    def __init__(self, config: VllmConfig, engine_id: str, kv_cache_config: KVCacheConfig) -> None:
        super().__init__(config, engine_id, kv_cache_config)
        budget_bytes = nixl_staging_budget_bytes(config)
        capacity_pages = _staging_capacity(kv_cache_config, budget_bytes)
        self._staging_pages = StagingPageAllocator(capacity_pages)
        self._staged_requests: dict[str, _StagedRequest] = {}
        self._pending_receive_reservations: dict[str, HostStagingPages] = {}
        self._cache_config = kv_cache_config

    @override
    def get_num_new_matched_tokens(
        self, request: Request, num_computed_tokens: int
    ) -> tuple[int | None, bool]:
        count, asynchronous = super().get_num_new_matched_tokens(request, num_computed_tokens)
        request_id = request.request_id
        if request_id in self._staged_requests:
            return count, asynchronous

        pending_reservation = self._pending_receive_reservations.get(request_id)
        if count is None or count <= 0 or not asynchronous:
            if pending_reservation is not None:
                self._release(request_id)
            return count, asynchronous

        page_count = self._request_pages(count)
        if page_count > self._staging_pages.capacity_pages:
            if pending_reservation is not None:
                self._release(request_id)
            return 0, False
        if pending_reservation is not None:
            if len(pending_reservation.indices) < page_count:
                raise RuntimeError(f"NIXL receive reservation grew for request {request_id}")
            return count, asynchronous

        reservation = self._staging_pages.try_acquire(page_count)
        if reservation is None:
            return None, False
        self._pending_receive_reservations[request_id] = reservation
        return count, asynchronous

    @override
    def update_state_after_alloc(
        self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int
    ) -> None:
        params = request.kv_transfer_params or {}
        request_id = request.request_id
        needs_push_registration = params.get("do_remote_prefill") and num_external_tokens > 0
        if params.get("do_remote_decode"):
            state = self._staged_requests.get(request_id)
            if state is None:
                state = self._reserve(
                    request_id, self._request_pages(request.num_tokens), source=True
                )
                if state is None:
                    params["do_remote_decode"] = False
            if state is not None:
                state.add(blocks.get_block_ids())
        elif params.get("do_remote_prefill") and num_external_tokens > 0:
            state = self._reserve(
                request_id, self._request_pages(num_external_tokens), source=False
            )
            if state is None:
                raise RuntimeError("NIXL staging reservation was lost after remote admission")
            state.add(tuple(tuple(group) for group in blocks.get_unhashed_block_ids_all_groups()))

        super().update_state_after_alloc(request, blocks, num_external_tokens)

        pending_registrations = getattr(self, "_push_pending_registrations", None)
        if needs_push_registration and pending_registrations is not None:
            registration = pending_registrations[request_id]
            registration["local_block_ids"] = self._mapped(
                request_id, cast("BlockIds", registration["local_block_ids"])
            )

    @override
    def request_finished(
        self, request: Request, block_ids: BlockIds
    ) -> tuple[bool, dict[str, Any] | None]:
        request_id = request.request_id
        state = self._staged_requests.get(request_id)
        if state is not None and state.source:
            state.add(block_ids)
        delay, transfer_params = super().request_finished(request, block_ids)
        if state is None:
            # A match can reserve a reservation before allocation. If the request is aborted at that
            # point, native NIXL has no transfer to report that could release the pending pages.
            self._release(request_id)
            return delay, transfer_params
        if not state.source:
            return delay, transfer_params
        if transfer_params is None:
            self._release(request_id)
            return delay, None

        staged = self._mapped(request_id, cast("BlockIds", transfer_params["remote_block_ids"]))
        transfer_params["remote_block_ids"] = staged
        finished_blocks = getattr(self, "_finished_request_blocks", None)
        if finished_blocks is not None and request_id in finished_blocks:
            finished_blocks[request_id] = staged
        newly_finished = getattr(self, "_newly_finished_push_blocks", None)
        if newly_finished is not None and request_id in newly_finished:
            newly_finished[request_id] = staged
        # Save copies have completed before request_finished; NIXL now reads the reserved
        # host pages.
        return False, transfer_params

    @override
    def build_connector_meta(self, scheduler_output: Any) -> NixlConnectorMetadata:
        metadata = cast(NixlConnectorMetadata, super().build_connector_meta(scheduler_output))
        self._attach_maps(metadata)
        return metadata

    @override
    def update_connector_output(self, connector_output: Any) -> None:
        super().update_connector_output(connector_output)
        for request_id in connector_output.finished_sending or ():
            self._release(request_id)
        finished_receives = connector_output.finished_recving or set()
        for request_id in finished_receives | connector_output.failed_recving:
            self._release(request_id)

    def _request_pages(self, tokens: int) -> int:
        return max(
            (
                ceil_div(tokens, assigned(group, group.layer_names[0]).block_size)
                for group in self._cache_config.transfer_groups
            ),
            default=0,
        )

    def _reserve(self, request_id: str, pages: int, *, source: bool) -> _StagedRequest | None:
        current = self._staged_requests.get(request_id)
        if current is not None:
            return current
        reservation = self._pending_receive_reservations.pop(request_id, None)
        if reservation is None:
            reservation = self._staging_pages.try_acquire(pages)
        if reservation is None:
            return None
        state = _StagedRequest.create(
            reservation, len(self._cache_config.transfer_groups), source=source
        )
        self._staged_requests[request_id] = state
        return state

    def _mapped(self, request_id: str, block_ids: BlockIds) -> tuple[list[int], ...]:
        try:
            return self._staged_requests[request_id].map(block_ids)
        except KeyError:
            raise RuntimeError(f"NIXL request {request_id} has no staging reservation") from None

    def _release(self, request_id: str) -> None:
        state = self._staged_requests.get(request_id)
        if state is not None:
            self._staging_pages.release(state.reservation)
            del self._staged_requests[request_id]
        pending = self._pending_receive_reservations.get(request_id)
        if pending is not None:
            self._staging_pages.release(pending)
            del self._pending_receive_reservations[request_id]

    def _attach_maps(self, metadata: NixlConnectorMetadata) -> None:
        metadata.staging_pages_by_request = {
            request_id: tuple(dict(group) for group in state.pages_by_group)
            for request_id, state in self._staged_requests.items()
        }


def ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


class BoundedNixlPullScheduler(_BoundedScheduler, NixlPullConnectorScheduler):
    pass


class BoundedNixlPushScheduler(_BoundedScheduler, NixlPushConnectorScheduler):
    pass


class _BoundedNixlWorker:
    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not isinstance(kv_caches, EngineCacheViews):
            raise TypeError("vLLM NIXL requires engine-owned bounded cache views")
        self._engine_views = kv_caches
        if self._physical_blocks_per_logical_kv_block != 1:
            raise NotImplementedError("bounded NIXL staging requires one physical page per block")
        if len(kv_caches.segments) > 1 and self._has_mamba:
            raise NotImplementedError("segmented NIXL staging does not support SSM regions")
        if len(kv_caches.segments) > 1 and self.pp_size > 1:
            raise NotImplementedError(
                "segmented NIXL staging currently requires pipeline parallel size 1"
            )

        # Let vLLM register one real region per layer, using the first physical segment. The
        # adapter appends the remaining regions and publishes their page ranges below.
        cache_config = self.kv_cache_config
        capacity_pages = kv_caches.capacity_pages
        first_segment_pages = kv_caches.segments[0].page_count
        self.num_blocks = first_segment_pages
        self._logical_num_blocks = first_segment_pages
        self.kv_cache_config = replace(cache_config, num_blocks=first_segment_pages)
        try:
            super().register_kv_caches(kv_caches)
        finally:
            self.kv_cache_config = cache_config
            self.num_blocks = capacity_pages
            self._logical_num_blocks = capacity_pages

        if len(kv_caches.segments) > 1:
            self._register_staging_segments(kv_caches)

    def _register_staging_segments(self, views: EngineCacheViews) -> None:
        """Expose each pinned allocation as per-layer NIXL regions with global page ranges."""
        if self._has_mamba:
            raise NotImplementedError("segmented NIXL staging does not support SSM regions")

        old_names = tuple(self.region_names)
        if len(old_names) != len(views.layers) or len(set(old_names)) != len(old_names):
            raise RuntimeError("vLLM NIXL registration did not produce one region per layer")

        old_bases = self.kv_caches_base_addr[self.engine_id][self.tp_rank]
        old_counts = tuple(self.region_num_blocks)
        old_group_ids = tuple(self.region_group_ids)
        old_block_lens = tuple(self.block_len_per_layer)
        old_block_strides = tuple(self.block_stride_per_layer)
        old_mem_types = tuple(self.region_mem_types)
        old_mla = tuple(self._region_is_mla)
        if not all(
            len(values) == len(old_names)
            for values in (
                old_bases,
                old_counts,
                old_group_ids,
                old_block_lens,
                old_block_strides,
                old_mem_types,
                old_mla,
            )
        ):
            raise RuntimeError("vLLM NIXL registration produced inconsistent region metadata")

        bases = []
        counts = []
        group_ids = []
        block_lens = []
        block_strides = []
        mem_types = []
        region_names = []
        region_mla = []
        for index, name in enumerate(old_names):
            try:
                layer = views.layers[name]
            except KeyError:
                raise RuntimeError(f"NIXL registered unknown engine cache layer {name}") from None
            for segment_index, segment in enumerate(layer.segments):
                bases.append(old_bases[index] if segment_index == 0 else segment.raw.data_ptr())
                counts.append(segment.page_count)
                group_ids.append(old_group_ids[index])
                block_lens.append(old_block_lens[index])
                block_strides.append(old_block_strides[index])
                mem_types.append(old_mem_types[index])
                region_names.append(name)
                region_mla.append(old_mla[index])

        # The first allocation was registered by vLLM. Register the remaining pinned ranges
        # once each; per-layer regions below point into those shared allocations.
        mem_type = self.region_mem_types[0]
        for segment in views.segments[1:]:
            base = segment.page_major.data_ptr()
            length = segment.page_major.numel()
            descs = self.nixl_wrapper.get_reg_descs([(base, length, 0, "")], mem_type)
            self.nixl_wrapper.register_memory(descs, backends=self.nixl_backends)
            self._registered_descs.append(descs)

        old_handle = self.src_xfer_handles_by_block_size[self.block_size]
        self.nixl_wrapper.release_dlist_handle(old_handle)
        self.kv_caches_base_addr[self.engine_id][self.tp_rank] = bases
        self.num_regions = len(bases)
        self.region_num_blocks = counts
        self.region_group_ids = group_ids
        self.block_len_per_layer = block_lens
        self.block_stride_per_layer = block_strides
        self.region_mem_types = mem_types
        self.region_names = region_names
        self._region_is_mla = region_mla
        self._uses_region_group_mapping = len(set(group_ids)) > 1
        self.num_descs = sum(counts)
        self.dst_num_blocks[self.engine_id] = views.capacity_pages
        self.dst_region_num_blocks[self.engine_id] = counts
        self.dst_region_group_ids[self.engine_id] = group_ids
        self.dst_uses_region_group_mapping[self.engine_id] = self._uses_region_group_mapping
        self.dst_region_mem_types[self.engine_id] = mem_types
        self.region_members = [[name] for name in region_names]

        # vLLM 0.31's descriptor table already supports one count per region. The plugin's
        # matching page→region ranges are implied by repeated layer names and per-region counts.
        self.src_xfer_handles_by_block_size[self.block_size], self.src_blocks_data = (
            self.register_local_xfer_handler(self.block_size)
        )
        payload = self.xfer_handshake_metadata
        metadata = msgspec.msgpack.decode(
            payload.agent_metadata_bytes,
            type=NixlAgentMetadata,
        )
        metadata = replace(
            metadata,
            kv_caches_base_addr=bases,
            num_blocks=views.capacity_pages,
            block_lens=block_lens,
            block_strides=block_strides,
            region_num_blocks=counts,
            region_group_ids=group_ids,
            region_names=region_names,
            region_mem_types=mem_types,
            region_members=self.region_members,
        )
        self.xfer_handshake_metadata = NixlHandshakePayload(
            compatibility_hash=payload.compatibility_hash,
            agent_metadata_bytes=msgspec.msgpack.Encoder().encode(metadata),
        )

    def _compute_desc_ids(
        self,
        block_ids: BlockIds,
        dst_num_blocks: int,
        block_size_ratio: float | None,
        physical_blocks_per_logical: int,
        region_num_blocks: list[int] | None = None,
        region_group_ids: list[int] | None = None,
        uses_region_group_mapping: bool | None = None,
    ) -> np.ndarray:
        region_count = (
            len(region_num_blocks) if region_num_blocks is not None else len(self.region_names)
        )
        if self._has_mamba or (
            len(self._engine_views.segments) == 1 and region_count == len(self._engine_views.layers)
        ):
            return super()._compute_desc_ids(
                block_ids,
                dst_num_blocks,
                block_size_ratio,
                physical_blocks_per_logical,
                region_num_blocks,
                region_group_ids,
                uses_region_group_mapping,
            )
        if physical_blocks_per_logical != 1:
            raise NotImplementedError(
                "segmented NIXL staging requires one physical page per logical block"
            )

        if not region_count:
            return np.empty(0, dtype=np.int64)
        layer_count = len(self._engine_views.layers)
        if region_count % layer_count:
            raise ValueError("NIXL region count is not divisible by the layer count")
        segments_per_layer = region_count // layer_count
        scale = 1 if block_size_ratio is None else int(block_size_ratio)
        if scale <= 0 or (block_size_ratio is not None and scale != block_size_ratio):
            raise ValueError("NIXL block size ratio must be a positive integer")
        counts = [
            count * scale
            for count in (
                region_num_blocks
                if region_num_blocks is not None
                else [dst_num_blocks] * region_count
            )
        ]
        if len(counts) != region_count:
            raise ValueError("NIXL region block counts differ from the region count")
        groups = list(region_group_ids or self.region_group_ids)
        if not groups and region_count == 1:
            groups = [0]
        if len(groups) != region_count:
            raise ValueError("NIXL region groups differ from the region count")

        offsets = np.cumsum([0, *counts[:-1]], dtype=np.int64)
        if len(block_ids) == region_count and groups == list(range(region_count)):
            direct = []
            for region, ids in enumerate(block_ids):
                values = np.asarray(ids, dtype=np.int64)
                if np.any(values < 0) or np.any(values >= counts[region]):
                    raise ValueError("NIXL region-local block ID is outside its segment")
                direct.append(offsets[region] + values)
            return np.concatenate(direct) if direct else np.empty(0, dtype=np.int64)

        region_starts = [0] * region_count
        for layer in range(layer_count):
            start = layer * segments_per_layer
            page_start = 0
            for region in range(start, start + segments_per_layer):
                region_starts[region] = page_start
                page_start += counts[region]
        layer_capacity = sum(counts[:segments_per_layer])

        descriptor_ids = []
        for group_id, group_blocks in enumerate(block_ids):
            values = np.asarray(group_blocks, dtype=np.int64)
            if values.size and (np.any(values < 0) or np.any(values >= layer_capacity)):
                raise ValueError("NIXL block ID is outside the registered staging pages")
            group_regions = [
                region
                for region, region_group in enumerate(groups)
                if region_group in (group_id, _SHARED_REGION_GROUP_ID)
            ]
            if not group_regions and values.size:
                raise ValueError(f"NIXL group {group_id} has no registered region")
            for region in group_regions:
                start = region_starts[region]
                selected = values[(values >= start) & (values < start + counts[region])]
                descriptor_ids.append(offsets[region] + selected - start)
        return np.concatenate(descriptor_ids) if descriptor_ids else np.empty(0, dtype=np.int64)

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
    ) -> None:
        remote_region_count = len(
            nixl_agent_meta.region_num_blocks or nixl_agent_meta.region_names or ()
        )
        if self._has_mamba or (
            len(self._engine_views.segments) == 1
            and remote_region_count == len(self._engine_views.layers)
        ):
            return super()._validate_remote_agent_handshake(
                nixl_agent_meta, remote_tp_size, remote_dcp_size
            )

        local_names = tuple(dict.fromkeys(self.region_names))
        remote_names = tuple(dict.fromkeys(nixl_agent_meta.region_names or ()))
        if local_names != remote_names:
            raise ValueError(
                "segmented NIXL peers must register the same cache layers in the same order"
            )

        local_fields = (
            "block_len_per_layer",
            "block_stride_per_layer",
            "region_group_ids",
            "region_mem_types",
            "region_names",
            "region_num_blocks",
            "_region_is_mla",
            "num_regions",
            "_uses_region_group_mapping",
        )
        saved_local = {name: getattr(self, name) for name in local_fields}
        metadata_fields = (
            "kv_caches_base_addr",
            "block_lens",
            "block_strides",
            "region_num_blocks",
            "region_group_ids",
            "region_names",
            "region_mem_types",
            "region_members",
        )
        saved_remote = {name: getattr(nixl_agent_meta, name) for name in metadata_fields}
        remote_engine_id = nixl_agent_meta.engine_id
        saved_dst_groups = self.dst_region_group_ids[remote_engine_id]
        try:
            local_first = [self.region_names.index(name) for name in local_names]
            remote_first = [
                (nixl_agent_meta.region_names or []).index(name) for name in remote_names
            ]
            remote_groups = saved_remote["region_group_ids"] or [0] * len(
                saved_remote["kv_caches_base_addr"]
            )
            remote_mem_types = saved_remote["region_mem_types"] or [self.nixl_memory_type] * len(
                saved_remote["kv_caches_base_addr"]
            )
            self.block_len_per_layer = [self.block_len_per_layer[i] for i in local_first]
            self.block_stride_per_layer = [self.block_stride_per_layer[i] for i in local_first]
            self.region_group_ids = [self.region_group_ids[i] for i in local_first]
            self.region_mem_types = [self.region_mem_types[i] for i in local_first]
            self.region_names = list(local_names)
            self.region_num_blocks = [self.num_blocks] * len(local_names)
            self._region_is_mla = [self._region_is_mla[i] for i in local_first]
            self.num_regions = len(local_names)
            self._uses_region_group_mapping = len(set(self.region_group_ids)) > 1

            nixl_agent_meta.kv_caches_base_addr = [
                nixl_agent_meta.kv_caches_base_addr[i] for i in remote_first
            ]
            nixl_agent_meta.block_lens = [nixl_agent_meta.block_lens[i] for i in remote_first]
            nixl_agent_meta.block_strides = [nixl_agent_meta.block_strides[i] for i in remote_first]
            nixl_agent_meta.region_num_blocks = [nixl_agent_meta.num_blocks] * len(remote_names)
            nixl_agent_meta.region_group_ids = [remote_groups[i] for i in remote_first]
            nixl_agent_meta.region_names = list(remote_names)
            nixl_agent_meta.region_mem_types = [remote_mem_types[i] for i in remote_first]
            nixl_agent_meta.region_members = [[name] for name in remote_names]
            self.dst_region_group_ids[remote_engine_id] = nixl_agent_meta.region_group_ids
            return super()._validate_remote_agent_handshake(
                nixl_agent_meta, remote_tp_size, remote_dcp_size
            )
        finally:
            for name, value in saved_local.items():
                setattr(self, name, value)
            for name, value in saved_remote.items():
                setattr(nixl_agent_meta, name, value)
            self.dst_region_group_ids[remote_engine_id] = saved_dst_groups

    def _build_fa_local(
        self,
        base_addresses: list[int],
        block_size_ratio: int,
    ) -> np.ndarray:
        if len(self._engine_views.segments) == 1 or self._has_mamba:
            return super()._build_fa_local(base_addresses, block_size_ratio)

        parts = []
        for region, base_address in enumerate(base_addresses):
            block_len = self.block_len_per_layer[region] // block_size_ratio
            logical_blocks = np.repeat(
                np.arange(self.region_num_blocks[region], dtype=np.uint64),
                block_size_ratio,
            )
            split_offsets = np.tile(
                np.arange(block_size_ratio, dtype=np.uint64),
                self.region_num_blocks[region],
            )
            addresses = (
                base_address
                + logical_blocks * self.block_stride_per_layer[region]
                + split_offsets * block_len
            )
            parts.append(self._stack_descs(addresses, block_len, self.device_id))
        return np.concatenate(parts)

    def _build_fa_remote(
        self,
        plan: Any,
        nixl_agent_meta: NixlAgentMetadata,
        block_size_ratio: int,
    ) -> np.ndarray:
        remote_region_count = len(
            nixl_agent_meta.region_num_blocks or nixl_agent_meta.region_names or ()
        )
        if self._has_mamba or (
            len(self._engine_views.segments) == 1
            and remote_region_count == len(self._engine_views.layers)
        ):
            return super()._build_fa_remote(plan, nixl_agent_meta, block_size_ratio)

        fa_group_index = next(
            index
            for index, spec_type in enumerate(self._group_spec_types)
            if _is_attention_spec(spec_type)
        )
        split_reads = len(plan.source_ranks_per_group[fa_group_index])
        remote_counts = nixl_agent_meta.region_num_blocks or [nixl_agent_meta.num_blocks] * len(
            nixl_agent_meta.kv_caches_base_addr
        )
        remote_names = nixl_agent_meta.region_names
        if remote_names is None or len(remote_names) != len(remote_counts):
            raise ValueError("segmented NIXL metadata must name every transfer region")
        local_region_by_name: dict[str, int] = {}
        for index, name in enumerate(self.region_names):
            local_region_by_name.setdefault(name, index)
        device_id = nixl_agent_meta.device_id
        parts = []
        for region, base_address in enumerate(nixl_agent_meta.kv_caches_base_addr):
            name = remote_names[region]
            try:
                local_region = local_region_by_name[name]
            except KeyError:
                raise ValueError(f"NIXL remote names unknown cache layer {name}") from None
            replicated = self._is_region_replicated(local_region)
            local_block_len = self.block_len_per_layer[local_region]
            remote_block_len = local_block_len // block_size_ratio
            num_reads = 1 if replicated else split_reads
            rank_offset = 0 if replicated else plan.rank_offset_factor * remote_block_len
            transfer_len = local_block_len // num_reads
            block_arange = np.arange(remote_counts[region], dtype=np.uint64)
            addresses = (
                base_address + rank_offset + block_arange * nixl_agent_meta.block_strides[region]
            )
            parts.append(self._stack_descs(addresses, transfer_len, device_id))
        return np.concatenate(parts)

    def initialize_host_xfer_buffer(self, kv_caches: dict[str, torch.Tensor]) -> None:
        if not isinstance(kv_caches, EngineCacheViews):
            raise TypeError("vLLM NIXL requires engine-owned bounded cache views")
        self.host_xfer_buffers = {name: layer.nixl for name, layer in kv_caches.layers.items()}

    def save_kv_to_host(self, metadata: NixlConnectorMetadata) -> None:
        pages_by_request = metadata.staging_pages_by_request
        pending: list[_PendingHostCopy] = []
        pending_device_pages: set[tuple[int, int]] = set()
        failures: list[tuple[str, BaseException]] = []
        for request_id, request_meta in metadata.reqs_to_save.items():
            try:
                pages_by_group = pages_by_request.get(request_id)
                if pages_by_group is None:
                    raise RuntimeError(f"NIXL save {request_id} has no bounded staging map")
                logical_pages = cast("BlockIds", request_meta.local_block_ids)
                stage_pages = _map_page_ids(pages_by_group, logical_pages)
                if not any(stage_pages):
                    continue
                request_device_pages = {
                    (group, page) for group, pages in enumerate(logical_pages) for page in pages
                }
                if not pending_device_pages.isdisjoint(request_device_pages):
                    self._drain_host_copies(pending, failures)
                    pending_device_pages.clear()
                    if failures:
                        break
                reservation, copy = self._submit_copy_pages(
                    logical_pages, stage_pages, to_host=True
                )
            except BaseException as error:
                failures.append((f"preparing or submitting NIXL save copy for {request_id}", error))
                break
            pending.append(_PendingHostCopy(request_id, stage_pages, reservation, copy))
            pending_device_pages.update(request_device_pages)

        self._drain_host_copies(pending, failures)

        if failures:
            first_error = failures[0][1]
            for context, error in failures[1:]:
                first_error.add_note(f"{context} also failed: {error!r}")
            raise first_error

    def _drain_host_copies(
        self, pending: list[_PendingHostCopy], failures: list[tuple[str, BaseException]]
    ) -> None:
        for request in pending:
            copy_finished = False
            try:
                request.copy.wait()
                copy_finished = True
            except BaseException as error:
                failures.append((f"waiting for NIXL save copy for {request.request_id}", error))

            if copy_finished:
                try:
                    self._reorder_pages(request.stage_pages, to_nixl=True)
                except BaseException as error:
                    failures.append((f"reordering NIXL save pages for {request.request_id}", error))

            try:
                self._engine_views.staging.release(request.reservation)
            except BaseException as error:
                failures.append(
                    (f"releasing NIXL save reservation for {request.request_id}", error)
                )
        pending.clear()

    def sync_recved_kv_to_device(self, request_id: str, meta: Any) -> None:
        pages_by_group = getattr(self, "_staging_pages_by_request", {}).get(request_id)
        if pages_by_group is None:
            raise RuntimeError(f"NIXL receive {request_id} has no bounded staging map")
        logical_pages = cast("BlockIds", meta.local_block_ids)
        stage_pages = _map_page_ids(pages_by_group, logical_pages)
        self._copy_pages(logical_pages, stage_pages, to_host=False)

    def _copy_pages(self, logical_pages: BlockIds, stage_pages: BlockIds, *, to_host: bool) -> None:
        if not any(stage_pages):
            return
        if not to_host:
            # The engine DMA reads host staging as soon as submitted, so convert NIXL's
            # page layout before scheduling the copy into HBM.
            self._reorder_pages(stage_pages, to_nixl=False)
        reservation, copy = self._submit_copy_pages(logical_pages, stage_pages, to_host=to_host)
        try:
            if to_host:
                copy.wait()
                self._reorder_pages(stage_pages, to_nixl=True)
            else:
                copy.wait()
        finally:
            self._engine_views.staging.release(reservation)

    def _submit_copy_pages(
        self, logical_pages: BlockIds, stage_pages: BlockIds, *, to_host: bool
    ) -> tuple[HostStagingPages, HostStagingCopy]:
        views = self._engine_views
        cache = residency.cache(views.runner)
        if cache is None:
            raise RuntimeError("NIXL cannot copy while the engine cache is released")
        transfers_by_layer: dict[int, LayerPageRoutes] = {}
        for _name, layer in views.layers.items():
            device_pages = logical_pages[layer.group]
            host_pages = stage_pages[layer.group]
            if len(device_pages) != len(host_pages):
                raise ValueError(f"NIXL page map differs for cache group {layer.group}")
            transfers_by_layer[layer.index] = LayerPageRoutes(device_pages, host_pages)

        reservation = views.staging.reserve_pages(
            sorted({page for pages in stage_pages for page in pages})
        )
        try:
            copy = views.staging.copy_pages(cache, transfers_by_layer, reservation, to_host=to_host)
        except BaseException as error:
            try:
                views.staging.release(reservation)
            except BaseException as cleanup_error:
                error.add_note(
                    "releasing NIXL staging reservation after submit failure also failed: "
                    f"{cleanup_error!r}"
                )
            raise
        return reservation, copy

    def _release_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        self._engine_views.staging.release_engine_cache(cache)

    def _restore_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        self._engine_views.staging.restore_engine_cache(cache)

    def _reorder_pages(self, pages_by_group: BlockIds, *, to_nixl: bool) -> None:
        views = self._engine_views
        scratch_bytes = torch.frombuffer(views._transform_scratch, dtype=torch.uint8)
        source_bytes = scratch_bytes[: views._transform_buffer_bytes]
        target_bytes = scratch_bytes[views._transform_buffer_bytes :]
        batches_by_group: dict[int, list[tuple[int, ...]]] = {}
        for group, pages in enumerate(pages_by_group):
            unique_pages = tuple(dict.fromkeys(pages))
            batches = []
            for offset in range(0, len(unique_pages), views._transform_batch_pages):
                batch_pages = unique_pages[offset : offset + views._transform_batch_pages]
                batches.append(batch_pages)
            batches_by_group[group] = batches

        with views._transform_lock:
            for layer in views.layers.values():
                for batch_pages in batches_by_group[layer.group]:
                    pages_by_segment: dict[int, list[int]] = {}
                    for page in batch_pages:
                        segment_index, segment = views.segment_for_page(page)
                        pages_by_segment.setdefault(segment_index, []).append(
                            page - segment.first_page
                        )

                    for segment_index, local_pages in pages_by_segment.items():
                        segment = layer.segments[segment_index]
                        count = len(local_pages)
                        contiguous = all(
                            following == previous + 1
                            for previous, following in zip(
                                local_pages, local_pages[1:], strict=False
                            )
                        )
                        local_indices = (
                            None if contiguous else torch.tensor(local_pages, dtype=torch.long)
                        )
                        engine_pages = segment.raw.view(layer.dtype).view(
                            segment.page_count, *layer.shape
                        )
                        nixl_pages = segment.nixl
                        source = source_bytes[: count * layer.page_bytes].view(layer.dtype)
                        engine_batch = source.view(count, *layer.shape)
                        if local_indices is None:
                            first_page = local_pages[0]
                            if to_nixl:
                                # Gather before writing: the source and destination alias the same
                                # pinned page, but the conversion changes its in-page byte order.
                                engine_batch.copy_(engine_pages[first_page : first_page + count])
                                _engine_pages_to_nixl(
                                    engine_batch, nixl_pages[first_page : first_page + count]
                                )
                            else:
                                nixl_batch = source.view(count, *nixl_pages.shape[1:])
                                nixl_batch.copy_(nixl_pages[first_page : first_page + count])
                                _nixl_pages_to_engine(
                                    nixl_batch, engine_pages[first_page : first_page + count]
                                )
                        else:
                            target = target_bytes[: count * layer.page_bytes].view(layer.dtype)
                            nixl_batch = target.view(count, *nixl_pages.shape[1:])
                            if to_nixl:
                                torch.index_select(engine_pages, 0, local_indices, out=engine_batch)
                                _engine_pages_to_nixl(engine_batch, nixl_batch)
                                nixl_pages.index_copy_(0, local_indices, nixl_batch)
                            else:
                                torch.index_select(nixl_pages, 0, local_indices, out=nixl_batch)
                                _nixl_pages_to_engine(nixl_batch, engine_batch)
                                engine_pages.index_copy_(0, local_indices, engine_batch)

    def start_load_kv(self, metadata: NixlConnectorMetadata, *args: Any, **kwargs: Any) -> Any:
        self._staging_pages_by_request = dict(getattr(metadata, "staging_pages_by_request", {}))
        return super().start_load_kv(metadata, *args, **kwargs)

    def get_transfer_results(self) -> Any:
        results = super().get_transfer_results()
        mappings = getattr(self, "_staging_pages_by_request", {})
        completed = (
            *(results.finished_recving or ()),
            *(results.finished_sending or ()),
            *results.failed_recving,
        )
        for request_id in completed:
            mappings.pop(request_id, None)
        return results


class BoundedNixlPullWorker(_BoundedNixlWorker, NixlPullConnectorWorker):
    def _read_blocks_for_req(self, request_id: str, meta: Any) -> None:
        pages_by_group = self._staging_pages_by_request.get(request_id)
        if pages_by_group is None:
            return super()._read_blocks_for_req(request_id, meta)
        original_logical = meta.local_block_ids
        original_physical = meta.local_physical_block_ids
        meta.local_block_ids = _map_page_ids(pages_by_group, original_logical)
        meta.local_physical_block_ids = meta.local_block_ids
        try:
            super()._read_blocks_for_req(request_id, meta)
        finally:
            meta.local_block_ids = original_logical
            meta.local_physical_block_ids = original_physical


class BoundedNixlPushWorker(_BoundedNixlWorker, NixlPushConnectorWorker):
    pass


def _map_page_ids(
    pages_by_group: Sequence[dict[int, int]], block_ids: BlockIds
) -> tuple[list[int], ...]:
    if len(pages_by_group) != len(block_ids):
        raise ValueError("NIXL block groups differ from bounded staging groups")
    try:
        return tuple(
            [pages_by_group[group][block_id] for block_id in ids]
            for group, ids in enumerate(block_ids)
        )
    except KeyError as error:
        raise ValueError(f"NIXL block {error.args[0]} has no staging page") from None


def _engine_page_to_nixl(source: torch.Tensor, target: torch.Tensor) -> None:
    """Convert `[tokens, K/V, heads, width]` into NIXL's `[heads, tokens, 2 * width]`."""
    width = source.shape[-1]
    target[..., :width].copy_(source[:, 0].permute(1, 0, 2))
    target[..., width:].copy_(source[:, 1].permute(1, 0, 2))


def _nixl_page_to_engine(source: torch.Tensor, target: torch.Tensor) -> None:
    """Convert NIXL's `[heads, tokens, 2 * width]` into `[tokens, K/V, heads, width]`."""
    width = target.shape[-1]
    target[:, 0].copy_(source[..., :width].permute(1, 0, 2))
    target[:, 1].copy_(source[..., width:].permute(1, 0, 2))


def _engine_pages_to_nixl(source: torch.Tensor, target: torch.Tensor) -> None:
    """Convert `[pages, tokens, K/V, heads, width]` into NIXL's page-major views."""
    width = source.shape[-1]
    target[..., :width].copy_(source[:, :, 0].permute(0, 2, 1, 3))
    target[..., width:].copy_(source[:, :, 1].permute(0, 2, 1, 3))


def _nixl_pages_to_engine(source: torch.Tensor, target: torch.Tensor) -> None:
    """Convert batched NIXL pages into `[pages, tokens, K/V, heads, width]`."""
    width = target.shape[-1]
    target[:, :, 0].copy_(source[..., :width].permute(0, 2, 1, 3))
    target[:, :, 1].copy_(source[..., width:].permute(0, 2, 1, 3))


class NixlPullConnector(_NixlPullConnector):
    def __init__(self, config: VllmConfig, role: KVConnectorRole, cache: KVCacheConfig) -> None:
        _NixlBaseConnector.__init__(self, config, role, cache)
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = BoundedNixlPullScheduler(config, self.engine_id, cache)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = BoundedNixlPullWorker(config, self.engine_id, cache)
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def wait_for_save(self) -> None:
        if self.connector_worker is None or not self.connector_worker.use_host_buffer:
            return
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.save_kv_to_host(self._connector_metadata)

    @override
    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def _release_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self.connector_worker is not None:
            self.connector_worker._release_furiosa_engine_cache(cache)

    def _restore_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self.connector_worker is not None:
            self.connector_worker._restore_furiosa_engine_cache(cache)


class NixlPushConnector(_NixlPushConnector):
    def __init__(self, config: VllmConfig, role: KVConnectorRole, cache: KVCacheConfig) -> None:
        _NixlBaseConnector.__init__(self, config, role, cache)
        if config.parallel_config.decode_context_parallel_size > 1:
            raise ValueError("NixlPushConnector does not support decode_context_parallel_size > 1")
        if role == KVConnectorRole.SCHEDULER:
            self.connector_scheduler = BoundedNixlPushScheduler(config, self.engine_id, cache)
        elif role == KVConnectorRole.WORKER:
            self.connector_worker = BoundedNixlPushWorker(config, self.engine_id, cache)
        else:
            raise ValueError(f"Unsupported KVConnectorRole: {role}")

    def wait_for_save(self) -> None:
        if self.connector_worker is None or not self.connector_worker.use_host_buffer:
            return
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.save_kv_to_host(self._connector_metadata)

    @override
    def start_load_kv(self, forward_context: Any, **kwargs: Any) -> None:
        assert self.connector_worker is not None
        assert isinstance(self._connector_metadata, NixlConnectorMetadata)
        self.connector_worker.start_load_kv(self._connector_metadata)

    def _release_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self.connector_worker is not None:
            self.connector_worker._release_furiosa_engine_cache(cache)

    def _restore_furiosa_engine_cache(self, cache: engine.decoder.Cache) -> None:
        if self.connector_worker is not None:
            self.connector_worker._restore_furiosa_engine_cache(cache)


NixlConnector = NixlPullConnector


__all__ = ["NixlConnector", "NixlPullConnector", "NixlPushConnector"]
