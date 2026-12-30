"""SeaweedFS HiCache adapter over the engine's pinned pages."""

from __future__ import annotations

from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from sglang.srt.mem_cache.storage.seaweedfs.seaweedfs_store import SeaweedFSStore
from typing_extensions import override

from furiosa_opt_sglang.decoder.cache.offload import pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig


class FuriosaHiCacheSeaweedFSStore(SeaweedFSStore):
    """Keep SeaweedFS keys and I/O while leasing engine pages through completion."""

    def __init__(self, storage_config: HiCacheStorageConfig, options: Any = None) -> None:
        del options  # SGLang also supplies backend settings in storage_config.extra_config.
        super().__init__(storage_config)

    @override
    def batch_get_v1(
        self, keys: list[str], host_indices: Any, extra_info: Any = None
    ) -> list[bool]:
        with self._access_pages(host_indices, len(keys)):
            return super().batch_get_v1(keys, host_indices, extra_info)

    @override
    def batch_set_v1(
        self, keys: list[str], host_indices: Any, extra_info: Any = None
    ) -> list[bool]:
        with self._access_pages(host_indices, len(keys)):
            return super().batch_set_v1(keys, host_indices, extra_info)

    @override
    def _read_page_v2(self, pool_name: Any, key: str, host_pool: Any, offset: int) -> bool:
        # Native v2 reads into a dummy tensor and then copies into HostKVCache. The engine page
        # view lets SeaweedFS write into the destination directly; get() completes synchronously.
        page = host_pool.get_data_page(offset, flat=True)
        try:
            return self.get(self._component_key(key, pool_name), page) is not None
        finally:
            del page

    @override
    def _write_page_v2(self, pool_name: Any, key: str, host_pool: Any, offset: int) -> bool:
        # Keep SeaweedFS's native serialization and object naming. Its synchronous set() consumes
        # the live page view before the HostBufferPool access lease is released.
        page = host_pool.get_data_page(offset, flat=True)
        try:
            return self.set(self._component_key(key, pool_name), page)
        finally:
            del page

    def _access_pages(self, host_indices: Any, page_count: int) -> ExitStack:
        host_pool = self.mem_pool_host
        cache = getattr(host_pool, "host_cache", None)
        if cache is None:
            raise TypeError("Furiosa SeaweedFS requires the engine-backed host pool")
        page_indices = pages(host_indices, host_pool.page_size)
        if len(page_indices) != page_count:
            raise ValueError("SeaweedFS key count differs from the number of engine pages")

        accesses = ExitStack()
        try:
            for page in sorted(set(page_indices)):
                accesses.enter_context(cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses
