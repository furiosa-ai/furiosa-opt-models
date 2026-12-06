"""Engine page leases stay held through native storage API completion."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest


class _Buffer:
    def __init__(self, index: int, access_order: list[int]) -> None:
        self.index = index
        self.access_order = access_order
        self.active = 0

    @contextmanager
    def access(self):
        self.access_order.append(self.index)
        self.active += 1
        try:
            yield memoryview(bytearray(16))
        finally:
            self.active -= 1


class _HostPool:
    page_size = 4

    def __init__(self) -> None:
        self.host_cache = _Cache()

    def buffer(self, index: int) -> _Buffer:
        return self.host_cache.buffer(index)


class _Cache:
    def __init__(self, buffer_count: int = 1) -> None:
        self.access_order: list[int] = []
        self.buffers = [_Buffer(index, self.access_order) for index in range(buffer_count)]

    def buffer(self, index: int) -> _Buffer:
        return self.buffers[index]


@pytest.mark.parametrize(
    ("backend", "operation"),
    [
        ("nixl", "get"),
        ("nixl", "set"),
        ("umbp", "get"),
        ("umbp", "set"),
    ],
)
def test_v2_pointer_storages_hold_page_lease_through_native_call(
    backend: str, operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

    if backend == "nixl":
        try:
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
        except ImportError as error:
            pytest.skip(f"SGLang NIXL optional dependency is unavailable: {error}")

        from furiosa_opt_sglang.nixl import FuriosaHiCacheNixl as Adapter

        native = HiCacheNixl
    else:
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        from furiosa_opt_sglang.umbp import FuriosaHiCacheUMBPStore as Adapter

        native = UMBPStore

    host = _HostPool()
    host.host_cache = _Cache(buffer_count=2)
    store = object.__new__(Adapter)
    store.mem_pool_host = host
    store.registered_pools = {PoolName.KV: host}
    if backend == "nixl":
        store._hybrid_pool_ctx = {}
    transfer = PoolTransfer(
        name=PoolName.KV,
        host_indices=torch.tensor([4, 5, 6, 7, 0, 1, 2, 3]),
        keys=["page1", "page0"],
    )

    def native_call(self: Any, transfers: list[Any], extra_info: Any = None):
        del self, extra_info
        assert transfers[0].keys == ["page1", "page0"]
        assert transfers[0].host_indices.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
        assert [buffer.active for buffer in host.host_cache.buffers] == [1, 1]
        assert host.host_cache.access_order == [0, 1]
        return {PoolName.KV: [True, True]}

    method = f"batch_{operation}_v2"
    monkeypatch.setattr(native, method, native_call)
    assert getattr(store, method)([transfer]) == {PoolName.KV: [True, True]}
    assert [buffer.active for buffer in host.host_cache.buffers] == [0, 0]


@pytest.mark.parametrize("backend", ["nixl", "umbp"])
def test_v1_pointer_storages_acquire_reversed_pages_in_global_order(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    if backend == "nixl":
        try:
            from sglang.srt.mem_cache.storage.nixl.hicache_nixl import HiCacheNixl
        except ImportError as error:
            pytest.skip(f"SGLang NIXL optional dependency is unavailable: {error}")

        from furiosa_opt_sglang.nixl import FuriosaHiCacheNixl as Adapter

        native = HiCacheNixl
    else:
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        from furiosa_opt_sglang.umbp import FuriosaHiCacheUMBPStore as Adapter

        native = UMBPStore

    host = _HostPool()
    host.host_cache = _Cache(buffer_count=2)
    store = object.__new__(Adapter)
    store.mem_pool_host = host
    if backend == "nixl":
        store.backup_skip = False
    else:
        store.is_mla_follower = False
    indices = torch.tensor([4, 5, 6, 7, 0, 1, 2, 3])

    def native_call(self: Any, keys: list[str], host_indices: torch.Tensor, extra_info: Any = None):
        del self, extra_info
        assert keys == ["page1", "page0"]
        assert host_indices.tolist() == [4, 5, 6, 7, 0, 1, 2, 3]
        assert [buffer.active for buffer in host.host_cache.buffers] == [1, 1]
        assert host.host_cache.access_order == [0, 1]
        return [True, True]

    monkeypatch.setattr(native, "batch_get_v1", native_call)
    assert store.batch_get_v1(["page1", "page0"], indices) == [True, True]
    assert [buffer.active for buffer in host.host_cache.buffers] == [0, 0]


@pytest.mark.parametrize("operation", ["get", "set"])
def test_seaweedfs_v1_holds_engine_page_lease_through_native_call(
    operation: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from sglang.srt.mem_cache.storage.seaweedfs.seaweedfs_store import SeaweedFSStore

    from furiosa_opt_sglang.seaweedfs import FuriosaHiCacheSeaweedFSStore

    host = _HostPool()
    store = object.__new__(FuriosaHiCacheSeaweedFSStore)
    store.mem_pool_host = host

    def native_call(self: Any, keys: list[str], indices: torch.Tensor, extra_info: Any = None):
        del self, indices, extra_info
        assert keys == ["page"]
        assert host.buffer(0).active == 1
        return [True]

    method = f"batch_{operation}_v1"
    monkeypatch.setattr(SeaweedFSStore, method, native_call)
    assert getattr(store, method)(["page"], torch.tensor([0, 1, 2, 3])) == [True]
    assert host.buffer(0).active == 0
