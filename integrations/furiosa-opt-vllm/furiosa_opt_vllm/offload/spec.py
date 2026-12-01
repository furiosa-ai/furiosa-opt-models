"""vLLM spec backed by the engine's pinned host buffers and batched DMA queue."""

from __future__ import annotations

import logging
from typing import Any

from typing_extensions import override
from vllm.v1.kv_offload.base import OffloadingManager, OffloadingMetricMetadata
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.tiering.factory import SecondaryTierFactory
from vllm.v1.kv_offload.tiering.manager import (
    CPUPrimaryTierOffloadingManager,
    TieringOffloadingManager,
)
from vllm.v1.kv_offload.tiering.spec import TieringOffloadingSpec

import furiosa_opt_engine as engine

logger = logging.getLogger(__name__)


def _host_capacity(page_bytes: int, budget_bytes: int, blocks_per_chunk: int) -> int:
    """Return the whole vLLM chunks that fit in the engine's rounded slab budget."""
    if page_bytes <= 0 or budget_bytes <= 0 or blocks_per_chunk <= 0:
        raise ValueError("host page size, budget, and blocks per chunk must be positive")
    page_count = engine.HostBufferPool.buffer_count_for_budget(page_bytes, budget_bytes)
    return page_count // blocks_per_chunk


def _tier_config(config: object, extra_config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("each secondary tier configuration must be a dictionary")
    tier_type = config.get("type")
    if tier_type == "fs":
        manager_name = "FuriosaFileSystemTierManager"
        module_path = "furiosa_opt_vllm.offload.storage"
    elif tier_type == "mooncake":
        manager_name = "FuriosaMooncakeTierManager"
        module_path = "furiosa_opt_vllm.offload.mooncake"
    else:
        raise ValueError("Furiosa vLLM supports secondary tier types 'fs' and 'mooncake'")
    options = {**config, "type": manager_name, "module_path": module_path}
    if tier_type == "mooncake" and "preferred_segment" not in options:
        preferred_segment = extra_config.get("preferred_segment")
        if preferred_segment is not None:
            options["preferred_segment"] = preferred_segment
    return options


class _LayoutView:
    """Primary-tier size metadata; cache bytes live in engine-owned pinned buffers."""

    def __init__(self, block_size: int) -> None:
        self.strides = (block_size, 1)

    def release(self) -> None:
        pass


class _LayoutRegion:
    """The Tiering manager's layout contract without allocating a duplicate KV mmap."""

    def __init__(self, block_size: int) -> None:
        self.view = _LayoutView(block_size)

    def create_kv_memoryview(self) -> _LayoutView:
        return self.view

    def cleanup(self) -> None:
        pass


class _PinnedPrimaryTier(CPUPrimaryTierOffloadingManager):
    """vLLM CPU metadata and eviction policy over engine-owned pinned memory."""

    def __init__(self, spec: CPUOffloadingSpec) -> None:
        super().__init__(
            num_chunks=spec.num_chunks,
            mmap_region=_LayoutRegion(spec.kv_bytes_per_chunk),  # type: ignore[arg-type]
            cache_policy=spec.eviction_policy,
            cache_policy_module_path=spec.cache_policy_module_path,
            enable_events=spec.kv_events_config.enable_kv_cache_events,
        )


class FuriosaOffloadingSpec(CPUOffloadingSpec):
    """Keep vLLM's aggregate sizing and scheduler policy; engine slots hold all TP shards."""

    def __init__(self, config: Any) -> None:
        requested_bytes = int(config.extra_config.get("cpu_bytes_to_use", 0))
        page_bytes = config.worker_kv_bytes_per_block * config.parallel.world_size
        max_chunks = 0
        if requested_bytes > 0:
            max_chunks = _host_capacity(page_bytes, requested_bytes, config.cache.blocks_per_chunk)

        super().__init__(config)
        if requested_bytes <= 0 or page_bytes <= 0:
            return

        if max_chunks == 0:
            raise ValueError("cpu_bytes_to_use cannot fit one whole vLLM offload chunk")
        self.num_chunks = max_chunks
        effective_bytes = self.num_chunks * self.blocks_per_chunk * page_bytes
        logger.info(
            "vLLM host KV capacity: requested %.2f GiB; %d chunks (%d pages, %.2f GiB usable)",
            requested_bytes / (1 << 30),
            self.num_chunks,
            self.num_chunks * self.blocks_per_chunk,
            effective_bytes / (1 << 30),
        )

    @property
    def coalescing(self) -> bool:
        """Whether one vLLM step's loads share an engine staging batch."""
        value = self.extra_config.get("coalescing", False)
        if type(value) is not bool:
            raise ValueError("coalescing must be a boolean")
        return value

    @classmethod
    @override
    def build_metric_definitions(
        cls, extra_config: dict[str, Any]
    ) -> dict[str, OffloadingMetricMetadata]:
        secondary_configs = extra_config.get("secondary_tiers")
        if secondary_configs:
            if not isinstance(secondary_configs, list):
                raise ValueError("secondary_tiers must be a list of tier configurations")
            options = dict(extra_config)
            options["secondary_tiers"] = [
                _tier_config(config, extra_config) for config in secondary_configs
            ]
            return TieringOffloadingSpec.build_metric_definitions(options)
        return CPUOffloadingSpec.build_metric_definitions(extra_config)

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is not None:
            return self._manager
        secondary_configs = self.extra_config.get("secondary_tiers", [])
        if not secondary_configs:
            self._manager = super().get_manager()
            return self._manager

        if int(self.extra_config.get("store_threshold", 0)) >= 2:
            raise ValueError("store_threshold is not supported with secondary storage tiers")
        if not isinstance(secondary_configs, list):
            raise ValueError("secondary_tiers must be a list of tier configurations")

        primary = _PinnedPrimaryTier(self)
        secondary_tiers = []
        try:
            for config in secondary_configs:
                options = _tier_config(config, dict(self.extra_config))
                secondary_tiers.append(
                    SecondaryTierFactory.create_secondary_tier(
                        options, primary.get_kv_memoryview(), self
                    )
                )
            self._manager = TieringOffloadingManager(primary, secondary_tiers)
        except BaseException as error:
            cleanup_errors = []
            for resource in (*reversed(secondary_tiers), primary):
                try:
                    resource.shutdown()
                except BaseException as cleanup_error:
                    cleanup_errors.append(cleanup_error)
            if cleanup_errors:
                error.add_note(
                    "offloading setup cleanup failed: "
                    + "; ".join(repr(cleanup_error) for cleanup_error in cleanup_errors)
                )
            raise
        return self._manager
