"""HF3FS HiCache adapter over complete engine cache pages."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
from sglang.srt.mem_cache.storage.hf3fs.storage_hf3fs import HiCacheHF3FS
from typing_extensions import override

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig


class FuriosaHiCacheHF3FS(HiCacheHF3FS):
    """Use HF3FS's flat page path with direct views of engine-owned host pages."""

    def __new__(
        cls,
        storage_config: HiCacheStorageConfig,
        options: Any = None,
    ) -> FuriosaHiCacheHF3FS:
        del options
        extra = storage_config.extra_config or {}
        page_bytes = extra.get("furiosa_page_bytes")
        if type(page_bytes) is not int or page_bytes <= 0:
            raise ValueError("Furiosa HF3FS requires the engine host page byte size")
        native = HiCacheHF3FS.from_env_config(page_bytes, torch.uint8, storage_config)
        # Keep the native instance's initialized clients, metadata manager, workers, and cleanup
        # registrations while dispatching its page callbacks through this thin adapter.
        native.__class__ = cls
        return native

    def __init__(self, storage_config: HiCacheStorageConfig, options: Any = None) -> None:
        # __new__ adopts the fully initialized object returned by the native configuration factory.
        del storage_config, options

    @override
    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        super().register_mem_pool_host(mem_pool_host)
        # Use the native one-object-per-page key convention. The overrides below still pass the
        # live page view to the clients, so this flag only prevents K/V component splitting.
        self.is_zero_copy = False
        self.mha_zero_copy = False

    def _batch_get_preprocess(
        self, keys: list[str], host_indices: torch.Tensor
    ) -> tuple[list[str], list[torch.Tensor]]:
        return keys, self._engine_pages(keys, host_indices)

    def _batch_get_postprocess(
        self,
        host_indices: torch.Tensor,
        values: list[torch.Tensor],
        results: list[bool],
    ) -> list[bool]:
        del host_indices, values
        return results

    def _batch_set_preprocess(
        self, keys: list[str], host_indices: torch.Tensor
    ) -> tuple[list[str], list[torch.Tensor]]:
        return keys, self._engine_pages(keys, host_indices)

    def _engine_pages(self, keys: list[str], host_indices: torch.Tensor) -> list[torch.Tensor]:
        host_pool = self.mem_pool_host
        page_size = host_pool.page_size
        if host_indices.ndim != 1 or len(host_indices) % page_size:
            raise ValueError("HF3FS transfers must name whole engine pages")
        page_offsets = host_indices.reshape(-1)[::page_size].tolist()
        if len(keys) != len(page_offsets):
            raise ValueError("HF3FS key count differs from the number of engine pages")
        page_indices = [host_pool._page_index(offset) for offset in page_offsets]
        # Acquire in the same global order as Copier, then retain each page view in its tensor.
        # Native HF3FS waits for its v1 futures before returning these values.
        views = {}
        ordered = sorted(set(page_indices))
        for page, buffer in zip(ordered, host_pool.host_cache.page_buffers(ordered), strict=True):
            views[page] = torch.from_dlpack(buffer.tensor).view(host_pool.dtype)
        return [views[page] for page in page_indices]

    def batch_get_v1(self, *args, **kwargs):
        with self.mem_pool_host.host_cache.storage_access():
            return super().batch_get_v1(*args, **kwargs)

    def batch_set_v1(self, *args, **kwargs):
        with self.mem_pool_host.host_cache.storage_access():
            return super().batch_set_v1(*args, **kwargs)
