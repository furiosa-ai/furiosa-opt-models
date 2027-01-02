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

    def page_buffers(self, indices):
        return [self.buffer(index) for index in indices]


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

        from furiosa_opt_sglang.decoder.cache.offload.nixl import FuriosaHiCacheNixl as Adapter

        native = HiCacheNixl
    else:
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        from furiosa_opt_sglang.decoder.cache.offload.umbp import FuriosaHiCacheUMBPStore as Adapter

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

        from furiosa_opt_sglang.decoder.cache.offload.nixl import FuriosaHiCacheNixl as Adapter

        native = HiCacheNixl
    else:
        from sglang.srt.mem_cache.storage.umbp.umbp_store import UMBPStore

        from furiosa_opt_sglang.decoder.cache.offload.umbp import FuriosaHiCacheUMBPStore as Adapter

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

    from furiosa_opt_sglang.decoder.cache.offload.seaweedfs import FuriosaHiCacheSeaweedFSStore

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


@pytest.mark.parametrize("operation", ["get", "set"])
def test_seaweedfs_v2_serializes_export_with_other_page_submission(operation, monkeypatch):
    from threading import Event, RLock, Thread
    from types import SimpleNamespace

    from sglang.srt.mem_cache.hicache_storage import PoolName

    from furiosa_opt_models.cache_transfer import PagePool
    from furiosa_opt_sglang.decoder.cache.offload.seaweedfs import FuriosaHiCacheSeaweedFSStore

    cache = PagePool.__new__(PagePool)
    cache._guard = RLock()
    cache._storage = object()
    exported, entered, release, attempted, submitted = (Event() for _ in range(5))
    errors = []

    class Page:
        def __init__(self):
            exported.set()

        def __del__(self):
            exported.clear()

    host = SimpleNamespace(host_cache=cache, get_data_page=lambda *_args, **_kwargs: Page())
    store = object.__new__(FuriosaHiCacheSeaweedFSStore)

    def io(_key, page):
        entered.set()
        if not release.wait(2):
            raise TimeoutError("storage I/O was not released")
        return page if operation == "get" else True

    monkeypatch.setattr(store, operation, io)

    def run_storage():
        try:
            callback = store._read_page_v2 if operation == "get" else store._write_page_v2
            assert callback(PoolName.KV, "page", host, 0)
        except BaseException as error:
            errors.append(error)

    def submit_other_page():
        attempted.set()
        try:
            with cache.storage_access():
                if exported.is_set():
                    raise BufferError("allocation still exported by storage I/O")
        except BaseException as error:
            errors.append(error)
        finally:
            submitted.set()

    storage = Thread(target=run_storage)
    storage.start()
    assert entered.wait(2)
    dma = Thread(target=submit_other_page)
    dma.start()
    try:
        assert attempted.wait(2)
        assert not submitted.wait(0.1)
    finally:
        release.set()
        storage.join(2)
        dma.join(2)
    assert not storage.is_alive() and not dma.is_alive()
    assert submitted.is_set() and not exported.is_set()
    assert errors == []


@pytest.mark.parametrize("operation", ["get", "set"])
def test_hf3fs_keeps_page_views_and_guard_until_native_futures_finish(operation, monkeypatch):
    import gc
    import weakref
    from concurrent.futures import Future
    from threading import Event, RLock, Thread
    from types import SimpleNamespace

    import numpy as np
    import torch

    from furiosa_opt_models.cache_transfer import PagePool
    from furiosa_opt_sglang.decoder.cache.offload.hf3fs import FuriosaHiCacheHF3FS

    cache = PagePool.__new__(PagePool)
    cache._guard = RLock()
    cache._buffer_bytes = 16
    cache._count = 2
    cache._storage = np.repeat(np.array([1, 2], dtype=np.uint8), 16)
    cache._allocation = SimpleNamespace(
        buffer=lambda page: cache._storage[page * 16 : (page + 1) * 16],
        buffers=lambda pages: [cache._storage[page * 16 : (page + 1) * 16] for page in pages],
    )
    host = SimpleNamespace(host_cache=cache, page_size=1, dtype=torch.uint8, _page_index=int)
    store = object.__new__(FuriosaHiCacheHF3FS)
    store.mem_pool_host = host
    store.rank, store.bytes_per_page, store.entries = 0, 16, 2
    store.enable_storage_metrics = store.skip_backup = False
    store.ac = SimpleNamespace(next=lambda: 0)
    store.metadata_client = SimpleNamespace(
        get_page_indices=lambda _rank, _keys: [0, 1],
        reserve_and_allocate_page_indices=lambda _rank, _keys: [(False, 0), (False, 1)],
        confirm_write=lambda *_args: None,
    )
    queued, attempted, submitted = (Event() for _ in range(3))
    future = Future()
    pending = []
    references = []

    def enqueue(fn, *args):
        pending.append((fn, args))
        queued.set()
        return future

    def read(offsets, values):
        assert offsets == [0, 16]
        for index, value in enumerate(values):
            value.fill_(index + 4)
        return [16, 16]

    def write(offsets, values):
        assert offsets == [0, 16]
        assert [bytes(value.tolist()) for value in values] == [bytes([1]) * 16, bytes([2]) * 16]
        return [16, 16]

    store.executor = SimpleNamespace(submit=enqueue)
    store.clients = [SimpleNamespace(batch_read=read, batch_write=write)]
    engine_pages = store._engine_pages

    def observe_pages(*args):
        values = engine_pages(*args)
        references.extend(weakref.ref(value) for value in values)
        return values

    monkeypatch.setattr(store, "_engine_pages", observe_pages)
    result, errors = [], []

    def io():
        try:
            result.append(getattr(store, f"batch_{operation}_v1")(["a", "b"], torch.tensor([0, 1])))
        except BaseException as error:
            errors.append(error)

    def dma():
        attempted.set()
        with cache.storage_access():
            submitted.set()

    worker = Thread(target=io)
    worker.start()
    assert queued.wait(2)
    copier = Thread(target=dma)
    copier.start()
    try:
        assert attempted.wait(2)
        assert len(references) == 2 and all(reference() is not None for reference in references)
        assert not submitted.wait(0.1)
    finally:
        try:
            fn, args = pending.pop()
            future.set_result(fn(*args))
            del fn, args
        except BaseException as error:
            future.set_exception(error)
        worker.join(2)
        copier.join(2)
    assert not worker.is_alive() and not copier.is_alive()
    assert result == [[True, True]] and errors == []
    assert submitted.is_set()
    gc.collect()
    assert all(reference() is None for reference in references)
