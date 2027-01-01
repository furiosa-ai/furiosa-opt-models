"""Bounded host-memory staging settings for vLLM KV-transfer adapters."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from math import prod
from typing import Any, Final

import torch

from furiosa_opt_models.cache_transfer import PageLayout
from furiosa_opt_models.serving.staging import PageStaging
from furiosa_opt_vllm.decoder.cache import group_indices, layer_spec
from furiosa_opt_vllm.disaggregation.transfer import (
    connector_leaves,
    is_mooncake,
    is_nixl,
)

STAGING_BUFFER_SIZE_MB: Final = "staging_buffer_size_mb"
DEFAULT_STAGING_BUFFER_SIZE_MB: Final = 1024


@dataclass(frozen=True, slots=True)
class CacheLayer:
    """One framework layer's view into the shared contiguous staging pages."""

    index: int
    group: int
    shape: tuple[int, ...]
    dtype: torch.dtype
    page_bytes: int
    raw: torch.Tensor
    spec: Any


class CacheStaging:
    """One stable pinned page pool shared by the vLLM NIXL and Mooncake adapters."""

    def __init__(
        self, runner: Any, caches: tuple[Any, ...], config: Any, budget_bytes: int
    ) -> None:
        self.caches = tuple(caches)
        if not self.caches:
            raise RuntimeError("KV transfer staging requires allocated engine caches")
        self.device = runner.loaded.decoder.device
        # vLLM's plugin runs TP=1: its one worker exposes one engine cache page per block.
        chips = 1
        if len(self.device.placement.chips) != chips:
            raise ValueError("vLLM KV transfer staging requires one engine chip per worker")
        if any(cache.count != config.num_blocks for cache in self.caches):
            raise ValueError("vLLM and engine cache block counts differ")
        allocated_layout = PageLayout.of(self.caches, chips)
        self.layout = PageLayout.from_specs(
            [cache.spec for cache in self.caches],
            [cache.count for cache in self.caches],
            chips,
        )
        if self.layout.fingerprint != allocated_layout.fingerprint:
            raise ValueError("staging layout differs from its allocated cache pages")
        configured_page_bytes, self.capacity_pages = self.configured_capacity(config, budget_bytes)
        if configured_page_bytes != self.layout.buffer_bytes:
            raise ValueError("configured KV cache layout differs from allocated engine pages")
        self.staging = PageStaging(
            self.caches, self.device, self.capacity_pages, layout=self.layout
        )
        regions = self.staging.regions()
        if len(regions) != 1 or regions[0][1] != self.capacity_pages * self.layout.buffer_bytes:
            raise RuntimeError("staging requires one contiguous pinned page pool")
        address, size = regions[0]
        owner = (ctypes.c_ubyte * size).from_address(address)
        self._host_owner = owner
        self.page_major = torch.frombuffer(owner, dtype=torch.uint8).view(
            self.capacity_pages, self.layout.buffer_bytes
        )
        model_to_vllm_group = group_indices(
            [cache.spec for cache in self.caches], config.kv_cache_groups
        )
        self.layers: dict[str, CacheLayer] = {}
        for cache_group, (cache, ranges) in enumerate(
            zip(self.caches, self.layout.layer_ranges, strict=True)
        ):
            vllm_group = model_to_vllm_group[cache_group]
            group_spec = config.kv_cache_groups[vllm_group]
            for layer, (offset, page_bytes) in zip(cache.spec.layers, ranges, strict=True):
                name = f"layers.{layer}"
                spec = layer_spec(group_spec, name)
                if spec.page_size_bytes != page_bytes:
                    raise ValueError(f"vLLM page geometry differs from the engine cache for {name}")
                shape = (spec.block_size, 2, spec.num_kv_heads, spec.head_size)
                if prod(shape) * spec.dtype.itemsize != page_bytes:
                    raise ValueError(f"vLLM tensor shape differs from the cache page for {name}")
                raw = self.page_major.as_strided(
                    (self.capacity_pages, page_bytes),
                    (self.layout.buffer_bytes, 1),
                    storage_offset=offset,
                ).view(spec.dtype)
                self.layers[name] = CacheLayer(
                    layer,
                    vllm_group,
                    shape,
                    spec.dtype,
                    page_bytes,
                    raw,
                    spec,
                )
        expected = {layer for cache in self.caches for layer in cache.spec.layers}
        if {layer.index for layer in self.layers.values()} != expected:
            raise ValueError("staging metadata does not cover every engine cache layer")

    @staticmethod
    def configured_capacity(config: Any, budget_bytes: int) -> tuple[int, int]:
        """Return the configured physical page size and bounded page count."""
        if type(budget_bytes) is not int or budget_bytes <= 0:
            raise ValueError("staging budget must be a positive byte count")
        page_bytes = sum(
            layer_spec(group, name).page_size_bytes
            for group in config.kv_cache_groups
            for name in group.layer_names
        )
        if page_bytes <= 0:
            raise ValueError("KV transfer staging requires at least one attention cache layer")
        capacity_pages = min(config.num_blocks, budget_bytes // page_bytes)
        if capacity_pages <= 0:
            raise ValueError("staging budget cannot hold one cache page")
        return page_bytes, capacity_pages

    def release_caches(self, caches: tuple[Any, ...]) -> None:
        """Drop HBM cache bindings without releasing registered host staging pages."""
        if tuple(map(id, caches)) != tuple(map(id, self.caches)):
            raise ValueError("staging release names a different cache generation")
        self.staging.release_caches(caches)
        self.caches = ()

    def restore_caches(self, caches: tuple[Any, ...]) -> None:
        """Bind replacement HBM cache pages to the existing host staging allocation."""
        if self.caches:
            raise RuntimeError("staging cache is already attached")
        self.staging.restore_caches(caches)
        self.caches = caches

    @property
    def views(self) -> dict[str, torch.Tensor]:
        """Return per-layer aliases whose shared storage is the registered contiguous pool."""
        return {name: layer.raw for name, layer in self.layers.items()}


def nixl_staging_budget_bytes(config: Any) -> int:
    """Read the one configured native NIXL child's bounded staging budget."""
    transfer = config.kv_transfer_config
    matches = [entry for entry in connector_leaves(transfer) if is_nixl(entry)]
    if len(matches) != 1:
        raise ValueError("bounded NIXL staging supports exactly one NIXL connector")
    return _staging_budget_bytes(matches[0])


def mooncake_staging_budget_bytes(config: Any) -> int:
    """Read the one configured Mooncake child's bounded staging budget."""
    transfer = config.kv_transfer_config
    matches = [entry for entry in connector_leaves(transfer) if is_mooncake(entry)]
    if len(matches) != 1:
        raise ValueError("bounded Mooncake staging supports exactly one Mooncake connector")
    return _staging_budget_bytes(matches[0])


def _staging_budget_bytes(transfer: Any) -> int:
    extra = (
        transfer.get("kv_connector_extra_config", {})
        if isinstance(transfer, dict)
        else getattr(transfer, "kv_connector_extra_config", {})
    ) or {}
    size_mb = extra.get(STAGING_BUFFER_SIZE_MB, DEFAULT_STAGING_BUFFER_SIZE_MB)
    if type(size_mb) is not int or size_mb <= 0:
        raise ValueError(f"{STAGING_BUFFER_SIZE_MB} must be a positive integer")
    return size_mb * 1024 * 1024


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)
