"""UMBP HiCache adapter over the engine's pinned pages."""

from __future__ import annotations

import logging
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any

from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore
from typing_extensions import override

from furiosa_opt_sglang.decoder.cache.offload import pages

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig

logger = logging.getLogger(__name__)


class FuriosaHiCacheUMBPStore(UMBPStore):
    """Use UMBP's native single-object page envelope over registered engine pages."""

    def __init__(self, storage_config: HiCacheStorageConfig, options: Any = None) -> None:
        del options  # Backend settings are read from storage_config.extra_config by UMBPStore.
        super().__init__(storage_config, None)

    @override
    def register_mem_pool_host(self, mem_pool_host: Any) -> None:
        if not hasattr(mem_pool_host, "host_cache"):
            raise TypeError("Furiosa UMBP requires SGLang's engine-backed host pool")
        previous = getattr(mem_pool_host, "stores_page_envelope", False)
        mem_pool_host.stores_page_envelope = True
        try:
            super().register_mem_pool_host(mem_pool_host)
        finally:
            mem_pool_host.stores_page_envelope = previous

    @override
    def _register_host_buffer_for_zero_copy(self, host_pool: Any) -> bool:
        if self.client is None:
            return False
        standalone = bool(getattr(self, "_is_standalone_process", False))
        if getattr(self, "_disable_zero_copy_register", False):
            if standalone:
                raise RuntimeError(
                    "disable_zero_copy_register is not supported in UMBP "
                    "standalone-process mode: there is no staging-buffer fallback path."
                )
            logger.info(
                "UMBPStore: skipping host KV buffer registration because "
                "disable_zero_copy_register=true; using its native staging path."
            )
            return False
        try:
            distributed = bool(self.client.is_distributed())
        except Exception:
            distributed = False
        if not (distributed or standalone):
            return False
        if not hasattr(self.client, "register_memory"):
            return False

        cache = getattr(host_pool, "host_cache", None)
        if cache is None:
            return False
        regions = cache.regions()
        if not regions:
            if standalone:
                raise RuntimeError(
                    "UMBPStore: engine host pool exposes no page allocation to register; "
                    "standalone-process mode has no fallback path."
                )
            return False
        registered = getattr(self, "_registered_regions", set())
        for address, size in regions:
            if address in registered:
                continue
            try:
                ok = bool(self.client.register_memory(address, size))
            except Exception as error:
                if standalone:
                    raise RuntimeError(
                        "UMBPStore could not register an engine host page in "
                        "standalone-process mode"
                    ) from error
                logger.warning("UMBP page registration failed: %s", error)
                return False
            if not ok:
                if standalone:
                    raise RuntimeError("UMBP page registration failed in standalone-process mode")
                logger.warning("UMBP page registration returned false")
                return False
            registered.add(address)
        self._registered_regions = registered
        return all(address in registered for address, _ in regions)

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
        # The native implementation returns before reading host pages for MLA followers.
        if self.is_mla_follower:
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

    @override
    def register_mem_host_pool_v2(self, host_pool: Any, host_pool_name: Any) -> None:
        if str(getattr(host_pool_name, "value", host_pool_name)) != "kv":
            raise ValueError("Furiosa UMBP supports the engine KV pool only")
        super().register_mem_host_pool_v2(host_pool, host_pool_name)

    def _access_pages(self, indices: Any, page_count: int | None = None) -> ExitStack:
        host_pool = self.mem_pool_host
        if indices is None:
            raise ValueError("UMBP host indices are required")
        page_indices = pages(indices, host_pool.page_size)
        if page_count is not None and len(page_indices) != page_count:
            raise ValueError("UMBP key count differs from the number of engine pages")
        accesses = ExitStack()
        try:
            for page in sorted(set(page_indices)):
                accesses.enter_context(host_pool.host_cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses

    def _access_transfer_pages(self, transfers: list[Any]) -> ExitStack:
        accesses = ExitStack()
        pages_to_access: dict[tuple[int, int], tuple[Any, int]] = {}
        try:
            for transfer in transfers:
                host_pool = getattr(self, "registered_pools", {}).get(transfer.name)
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
                    raise ValueError("UMBP v2 key count differs from the number of engine pages")
                for page in page_indices:
                    identity = (id(cache), page)
                    pages_to_access[identity] = (cache, page)
            for _, (cache, page) in sorted(pages_to_access.items()):
                accesses.enter_context(cache.buffer(page).access())
        except BaseException:
            accesses.close()
            raise
        return accesses
