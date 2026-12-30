"""NIXL HiCache adapter over the engine's pinned page regions."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

import torch
from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
from typing_extensions import override

from furiosa_opt_sglang.decoder.cache.offload import pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig


class FuriosaHiCacheNixl(HiCacheNixl):
    """Keep NIXL's keys and transfer lifecycle while describing opaque pages directly."""

    def __init__(self, storage_config: HiCacheStorageConfig, options: Any = None) -> None:
        del options  # NIXL configuration is read from storage_config.extra_config.
        extra = storage_config.extra_config or {}
        super().__init__(storage_config, extra.get("file_path", "/tmp/hicache_storage"))

    @override
    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        if not hasattr(mem_pool_host, "host_cache"):
            raise TypeError("Furiosa NIXL requires SGLang's engine-backed host pool")
        if mem_pool_host.layout not in ("page_first", "page_first_direct"):
            raise ValueError("Furiosa NIXL requires page-first engine host pages")

        # Invoke only HiCacheStorage's registration. The native NIXL method assumes one
        # contiguous torch tensor; this adapter registers each independent engine page instead.
        super(HiCacheNixl, self).register_mem_pool_host(mem_pool_host)
        self._logical_anchor = False
        self.is_zero_copy = True
        if self.needs_page_alignment and not mem_pool_host.is_stride_page_aligned(4096):
            raise ValueError(
                "NIXL O_DIRECT requires every engine host page address and size to be "
                "4096-byte aligned"
            )

        try:
            regions = mem_pool_host.host_cache.regions()
            if len(regions) != mem_pool_host.page_num:
                raise ValueError("engine host pool region count differs from its page count")
            for page, (address, size) in enumerate(regions):
                self._pre_register_host(address, size, f"engine_page_{page}")
        except BaseException:
            self.close()
            raise

    @override
    def _get_key_list_from_meta(self, keys: list[str]) -> list[str]:
        # Match NIXL's native flat-page key convention. Its direct MHA path splits a framework
        # tensor into _k/_v objects; engine pages are opaque complete pages, so preserve the
        # native one-object-per-page keys used by its flat-page path.
        return [self._get_suffixed_key(key) for key in keys]

    @override
    def batch_exists(self, keys: list[str], extra_info: Any = None) -> int:
        present = self._query_keys_exist(self._get_key_list_from_meta(keys))
        for index, exists in enumerate(present):
            if not exists:
                return index
        return min(len(keys), len(present))

    @override
    def _batch_get_postprocess(self, host_indices: torch.Tensor, results: list[bool]) -> list[bool]:
        # NIXL has completed its READ before returning from batch_get_v1. The registered engine
        # page was the destination, so no bounce-buffer copy-back is needed.
        del host_indices
        return results

    @override
    def batch_get_v1(
        self, keys: list[str], host_indices: torch.Tensor, extra_info: Any = None
    ) -> list[bool]:
        with self._access_pages(host_indices, len(keys)):
            return super().batch_get_v1(keys, host_indices, extra_info)

    @override
    def batch_set_v1(
        self, keys: list[str], host_indices: torch.Tensor, extra_info: Any = None
    ) -> list[bool]:
        if self.backup_skip:
            return super().batch_set_v1(keys, host_indices, extra_info)
        with self._access_pages(host_indices, len(keys)):
            return super().batch_set_v1(keys, host_indices, extra_info)

    @override
    def batch_get_v2(self, transfers: list[Any], extra_info: Any = None) -> dict[str, list[bool]]:
        with self._access_transfer_pages(transfers):
            return super().batch_get_v2(transfers, extra_info)

    @override
    def batch_set_v2(self, transfers: list[Any], extra_info: Any = None) -> dict[str, list[bool]]:
        with self._access_transfer_pages(transfers):
            return super().batch_set_v2(transfers, extra_info)

    def _access_pages(self, host_indices: torch.Tensor, page_count: int) -> ExitStack:
        if self.mem_pool_host is None:
            raise RuntimeError("NIXL host pages have not been registered")
        page_indices = pages(host_indices, self.mem_pool_host.page_size)
        if len(page_indices) != page_count:
            raise ValueError("NIXL key count differs from the number of engine pages")
        accesses = ExitStack()
        try:
            for page in sorted(set(page_indices)):
                accesses.enter_context(self.mem_pool_host.host_cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses

    def _access_transfer_pages(self, transfers: list[Any]) -> ExitStack:
        accesses = ExitStack()
        pages_to_access: dict[tuple[int, int], tuple[Any, int]] = {}
        try:
            for transfer in transfers:
                context = self._hybrid_pool_ctx.get(transfer.name)
                host_pool = (
                    context.host_pool
                    if context is not None
                    else getattr(self, "registered_pools", {}).get(transfer.name)
                )
                if (
                    host_pool is None
                    and str(getattr(transfer.name, "value", transfer.name)) == "kv"
                ):
                    host_pool = self.mem_pool_host
                cache = getattr(host_pool, "host_cache", None)
                if cache is None:
                    continue
                keys = transfer.keys or []
                indices = transfer.host_indices
                if not keys or indices is None:
                    continue
                if indices.numel() != len(keys) * host_pool.page_size:
                    continue
                page_indices = pages(indices, host_pool.page_size)
                if len(page_indices) != len(keys):
                    raise ValueError("NIXL v2 key count differs from the number of engine pages")
                for page in page_indices:
                    identity = (id(cache), page)
                    pages_to_access[identity] = (cache, page)
            for _, (cache, page) in sorted(pages_to_access.items()):
                accesses.enter_context(cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses
