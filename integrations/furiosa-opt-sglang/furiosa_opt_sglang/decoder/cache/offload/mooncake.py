"""SGLang's Mooncake Store backend over its existing engine-backed host pages."""

from __future__ import annotations

import ctypes
import hashlib
import json
import logging
from contextlib import ExitStack
from typing import TYPE_CHECKING, Any, final

from sglang.srt.mem_cache.hicache_storage import (
    HiCacheStorage,
    HiCacheStorageExtraInfo,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import MooncakeStore
from typing_extensions import override

from furiosa_opt_sglang.decoder.cache.offload.adapter import pages as token_pages

if TYPE_CHECKING:
    import torch
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorageConfig
    from sglang.srt.mem_cache.pool_host import HostKVCache

logger = logging.getLogger(__name__)


@final
class FuriosaHiCacheMooncake(MooncakeStore):
    """Store SGLang's host pages by pointer, retaining native keys and callbacks."""

    def __init__(self, storage_config: HiCacheStorageConfig, mem_pool: Any = None) -> None:
        self._engine_host_pool: Any = None
        self._registered_regions: list[int] = []
        self._page_format: str | None = None
        super().__init__(storage_config, mem_pool)

    @override
    def _load_config(self, storage_config: Any = None) -> Any:
        config = super()._load_config(storage_config)
        if config.protocol != "tcp":
            protocol = config.protocol
            raise ValueError(
                "Furiosa Mooncake HiCache requires Mooncake protocol='tcp'; " + f"got {protocol!r}"
            )
        if config.standalone_storage:
            raise ValueError(
                "Furiosa Mooncake HiCache requires embedded storage because SGLang owns the "
                + "registered host pages"
            )
        return config

    @override
    def register_mem_pool_host(self, mem_pool_host: HostKVCache) -> None:
        self._register_host_pool(mem_pool_host)
        HiCacheStorage.register_mem_pool_host(self, mem_pool_host)
        self.registered_pools[PoolName.KV] = mem_pool_host

    @override
    def register_mem_host_pool_v2(self, host_pool: HostKVCache, host_pool_name: str) -> None:
        if host_pool_name != PoolName.KV:
            raise ValueError(
                f"Furiosa Mooncake supports the engine KV pool only, not {host_pool_name}"
            )
        self._register_host_pool(host_pool)
        HiCacheStorage.register_mem_host_pool_v2(self, host_pool, host_pool_name)

    def _register_host_pool(self, host_pool: HostKVCache) -> None:
        if self._engine_host_pool is host_pool:
            if self._page_format is None:
                raise RuntimeError(
                    "previous Mooncake host-pool registration failed; close the backend"
                )
            return
        if self._engine_host_pool is not None:
            raise ValueError("Furiosa Mooncake supports one engine-backed KV host pool")
        cache = getattr(host_pool, "host_cache", None)
        page_size = getattr(host_pool, "page_size", None)
        page_count = getattr(host_pool, "page_num", None)
        layout = getattr(host_pool, "storage_layout", None)
        if (
            cache is None
            or type(page_size) is not int
            or page_size <= 0
            or type(page_count) is not int
            or page_count <= 0
            or layout is None
        ):
            raise TypeError("Mooncake requires SGLang's engine-backed HiCache host pool")
        if (
            len(cache) != page_count
            or cache.buffer_bytes <= 0
            or layout.buffer_bytes != cache.buffer_bytes
        ):
            raise ValueError("SGLang host pool page geometry disagrees with engine host pages")
        if host_pool.layout not in ("page_first", "page_first_direct"):
            raise ValueError("Furiosa Mooncake requires page-first engine host pages")
        if self.should_split_heads:
            raise ValueError("Furiosa Mooncake requires rank-local SGLang KV pages")
        layer_num = getattr(host_pool, "layer_num", None)
        if type(layer_num) is not int or layer_num <= 0:
            raise TypeError("Mooncake requires an engine-backed HiCache host pool with layers")

        signature = {
            "format": "furiosa-rngd-hicache-v1",
            "dtype": str(host_pool.dtype),
            "page_size": page_size,
            "page_bytes": cache.buffer_bytes,
            "layers": layer_num,
            "start_layer": host_pool.start_layer,
            "end_layer": host_pool.end_layer,
            "page_layout": layout.fingerprint,
            "tp_size": self.storage_config.tp_size,
            "pp_size": self.storage_config.pp_size,
            "attn_cp_size": self.storage_config.attn_cp_size,
        }
        encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        page_format = hashlib.sha256(encoded).hexdigest()[:20]

        registered: list[int] = []
        try:
            for address, size in cache.regions():
                result = self.store.register_buffer(address, size)
                if result != 0:
                    raise RuntimeError(
                        "Mooncake failed to register pinned host region "
                        + f"{address:#x} ({size} bytes): {result}"
                    )
                registered.append(address)
        except BaseException as registration_error:
            remaining, cleanup_errors = self._unregister_regions(registered)
            self._registered_regions = remaining
            if remaining:
                # Keep the allocations alive while Mooncake still owns their addresses.
                self._engine_host_pool = host_pool
            if cleanup_errors:
                registration_error.add_note(
                    "Mooncake registration rollback failed: "
                    + "; ".join(repr(error) for error in cleanup_errors)
                )
            raise

        self._engine_host_pool = host_pool
        self._registered_regions = registered
        self._page_format = page_format
        self.gb_per_page: float = cache.buffer_bytes / (1 << 30)

    def _keys(self, keys: list[str]) -> list[str]:
        if self._page_format is None:
            raise RuntimeError("SGLang has not registered the engine host pool")
        rank = self.mla_suffix if self.is_mla_backend else self.mha_suffix
        if not isinstance(rank, str):
            raise ValueError("Furiosa Mooncake requires rank-local SGLang KV pages")
        suffix = f"_{rank}" if rank else ""
        return [f"{key}{suffix}_rngd_{self._page_format}" for key in self._tag_keys(keys)]

    def _host_page_indices(self, keys: list[str], host_indices: torch.Tensor) -> list[int]:
        host_pool = self._engine_host_pool
        if host_pool is None:
            raise RuntimeError("SGLang has not registered the engine host pool")
        page_size = host_pool.page_size
        if host_indices.numel() != len(keys) * page_size:
            raise ValueError("SGLang Mooncake keys and host indices differ in page count")
        pages = token_pages(host_indices, page_size)
        if len(pages) != len(keys):
            raise ValueError("SGLang Mooncake keys and host pages differ in count")
        if any(index < 0 or index >= host_pool.page_num for index in pages):
            raise ValueError("SGLang Mooncake transfer names a host page outside the pool")
        return pages

    @staticmethod
    def _address(view: memoryview) -> int:
        if view.readonly or not view.contiguous:
            raise ValueError("Mooncake requires a writable contiguous engine host page")
        return ctypes.addressof(ctypes.c_ubyte.from_buffer(view))

    @override
    def exists(self, key: str) -> bool:
        result = self._batch_exist(self._keys([key]))
        self._check_results(result, 1, "EXISTS")
        return result[0] == 1

    @override
    def batch_exists(
        self,
        keys: list[str],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> int:
        if not keys:
            return 0
        result = self._batch_exist(self._keys(keys), extra_info)
        self._check_results(result, len(keys), "EXISTS")
        for index, exists in enumerate(result):
            if exists != 1:
                return index
        return len(keys)

    @override
    def batch_exists_v2(
        self,
        keys: list[str],
        pool_transfers: list[PoolTransfer] | None = None,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> PoolTransferResult:
        unsupported = [
            transfer.name for transfer in pool_transfers or [] if transfer.name != PoolName.KV
        ]
        if unsupported:
            raise ValueError(f"Furiosa Mooncake does not support sidecar pools: {unsupported}")
        hits = self.batch_exists(keys, extra_info)
        return PoolTransferResult(
            hits,
            {PoolName.KV: hits} if hits else {},
            list(range(1, hits + 1)),
        )

    @override
    def batch_get_v1(
        self,
        keys: list[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        return self._transfer(keys, host_indices, writing=False, extra_info=extra_info)

    @override
    def batch_set_v1(
        self,
        keys: list[str],
        host_indices: torch.Tensor,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        return self._transfer(keys, host_indices, writing=True, extra_info=extra_info)

    @override
    def batch_get_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        return self._transfer_v2(transfers, writing=False, extra_info=extra_info)

    @override
    def batch_set_v2(
        self,
        transfers: list[PoolTransfer],
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        return self._transfer_v2(transfers, writing=True, extra_info=extra_info)

    def _transfer_v2(
        self,
        transfers: list[PoolTransfer],
        *,
        writing: bool,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> dict[str, list[bool]]:
        results: dict[str, list[bool]] = {}
        for transfer in transfers:
            if transfer.name != PoolName.KV:
                raise ValueError(f"Furiosa Mooncake does not support sidecar pool {transfer.name}")
            if transfer.keys is None or transfer.host_indices is None:
                raise ValueError("Mooncake KV transfers require keys and host indices")
            results[transfer.name] = self._transfer(
                transfer.keys,
                transfer.host_indices,
                writing=writing,
                extra_info=extra_info,
            )
        return results

    def _transfer(
        self,
        keys: list[str],
        host_indices: torch.Tensor,
        *,
        writing: bool,
        extra_info: HiCacheStorageExtraInfo | None = None,
    ) -> list[bool]:
        if not keys:
            return []
        host_pool = self._engine_host_pool
        if host_pool is None:
            raise RuntimeError("SGLang has not registered the engine host pool")
        page_indices = self._host_page_indices(keys, host_indices)
        storage_keys = self._keys(keys)
        succeeded = [False] * len(keys)

        if writing:
            exists = self._batch_exist(storage_keys, extra_info)
            self._check_results(exists, len(keys), "EXISTS")
            pending = [index for index, value in enumerate(exists) if value != 1]
            for index, value in enumerate(exists):
                succeeded[index] = value == 1
        else:
            pending = list(range(len(keys)))
        if not pending:
            return succeeded

        with ExitStack() as views:
            page_views = {}
            for page in sorted({page_indices[index] for index in pending}):
                page_views[page] = views.enter_context(host_pool.host_cache.buffer(page).access())
            pages = [page_views[page_indices[index]] for index in pending]
            addresses = [self._address(view) for view in pages]
            sizes = [len(view) for view in pages]
            selected_keys = [storage_keys[index] for index in pending]
            if writing:
                group_ids = (
                    self._expand_group_ids(selected_keys, 1)
                    if self._can_use_group_semantics()
                    else None
                )
                results = self._put_batch_zero_copy_impl(selected_keys, addresses, sizes, group_ids)
                self._check_results(results, len(pending), "PUT")
                for index, result in zip(pending, results, strict=True):
                    succeeded[index] = result == 0
            else:
                results = self._get_batch_zero_copy_impl(selected_keys, addresses, sizes)
                self._check_results(results, len(pending), "GET")
                for index, result, size in zip(pending, results, sizes, strict=True):
                    succeeded[index] = result == size
        return succeeded

    @staticmethod
    def _check_results(results: list[int], expected: int, operation: str) -> None:
        if len(results) != expected:
            raise RuntimeError(
                f"Mooncake {operation} returned {len(results)} statuses for {expected} keys"
            )
        if any(result < 0 for result in results):
            logger.warning(
                "Mooncake %s failed for %d/%d pages",
                operation,
                sum(result < 0 for result in results),
                expected,
            )

    @override
    def close(self) -> None:
        failure: BaseException | None = None
        if self.store is not None:
            self._registered_regions, errors = self._unregister_regions(self._registered_regions)
            for error in errors:
                failure = (
                    error
                    if failure is None
                    else BaseExceptionGroup("Mooncake shutdown failed", [failure, error])
                )
        try:
            super().close()
        except BaseException as error:
            failure = (
                error
                if failure is None
                else BaseExceptionGroup("Mooncake shutdown failed", [failure, error])
            )
        if failure is not None:
            raise failure

    def _unregister_regions(self, addresses: list[int]) -> tuple[list[int], list[BaseException]]:
        remaining: list[int] = []
        errors: list[BaseException] = []
        if self.store is None:
            return list(addresses), errors
        for address in reversed(addresses):
            try:
                result = self.store.unregister_buffer(address)
                if result != 0:
                    raise RuntimeError(
                        "Mooncake failed to unregister pinned host region "
                        + f"{address:#x}: {result}"
                    )
            except BaseException as error:
                remaining.append(address)
                errors.append(error)
        return list(reversed(remaining)), errors
