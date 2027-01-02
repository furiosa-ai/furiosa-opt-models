"""vLLM policy and sizing over native host tensor pages and batched device copies."""

from __future__ import annotations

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


def _tier_config(config: object, extra_config: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(config, dict):
        raise ValueError("each secondary tier configuration must be a dictionary")
    tier_type = config.get("type")
    if tier_type == "fs":
        manager_name = "FuriosaFileSystemTierManager"
        module_path = "furiosa_opt_vllm.decoder.cache.offload.storage"
    elif tier_type == "mooncake":
        manager_name = "FuriosaMooncakeTierManager"
        module_path = "furiosa_opt_vllm.decoder.cache.offload.mooncake"
    elif tier_type == "obj":
        manager_name = "FuriosaObjectStoreTierManager"
        module_path = "furiosa_opt_vllm.decoder.cache.offload.obj"
    elif tier_type == "p2p":
        raise ValueError(
            "Furiosa vLLM P2P is unsupported: vLLM 0.31's peer handshake advertises one "
            "contiguous primary span, which the plugin's metadata-only primary view does not expose"
        )
    elif tier_type == "kvcr":
        raise ValueError(
            "Furiosa vLLM KVCR is unsupported: vLLM 0.31's adapter requires one "
            "contiguous FrameworkDramInput and one descriptor per key, which the plugin's "
            "primary view does not supply; the optional KVCR package API is "
            "not pinned by this plugin"
        )
    else:
        raise ValueError("Furiosa vLLM supports secondary tier types 'fs', 'mooncake', and 'obj'")
    options = {**config, "type": manager_name, "module_path": module_path}
    if tier_type == "mooncake" and "preferred_segment" not in options:
        preferred_segment = extra_config.get("preferred_segment")
        if preferred_segment is not None:
            options["preferred_segment"] = preferred_segment
    return options


class _PrimaryLayout:
    """vLLM stride metadata; cache bytes live in engine-owned pinned buffers."""

    def __init__(self, block_size: int) -> None:
        self.strides = (block_size, 1)

    def create_kv_memoryview(self) -> _PrimaryLayout:
        return self

    def release(self) -> None:
        pass

    def cleanup(self) -> None:
        pass


class _PinnedPrimaryTier(CPUPrimaryTierOffloadingManager):
    """vLLM CPU metadata and eviction policy over engine-owned pinned memory."""

    def __init__(self, spec: CPUOffloadingSpec) -> None:
        super().__init__(
            num_chunks=spec.num_chunks,
            mmap_region=_PrimaryLayout(spec.kv_bytes_per_chunk),  # type: ignore[arg-type]
            cache_policy=spec.eviction_policy,
            cache_policy_module_path=spec.cache_policy_module_path,
            enable_events=spec.kv_events_config.enable_kv_cache_events,
        )


class FuriosaOffloadingSpec(CPUOffloadingSpec):
    """Keep vLLM's aggregate sizing and scheduler policy; engine slots hold all TP shards."""

    def __init__(self, config: Any) -> None:
        requested_bytes = int(config.extra_config.get("cpu_bytes_to_use", 0))
        super().__init__(config)
        if requested_bytes > 0 and self.num_chunks <= 0:
            raise ValueError("cpu_bytes_to_use cannot fit one whole vLLM offload chunk")

    @property
    def coalescing(self) -> bool:
        """Whether one vLLM step's loads share one native device batch."""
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
